"""Scalar MPNN, weighted MPNN, and O(3)-equivariant e3nn GNN."""

import math

import torch
from torch import nn
from torch.nn import functional as F


N_RADIAL = 16


def scatter(values, indices, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, indices, values)


def aggregate(messages, receivers, cutoff_weights, num_nodes):
    # Normalize by the geometric neighbor weight, retaining any learned attenuation.
    degree = scatter(cutoff_weights, receivers, num_nodes).clamp_min(1.0)
    return scatter(messages, receivers, num_nodes) / degree[:, None]


class ScalarLayer(nn.Module):
    def __init__(self, width, weighted):
        super().__init__()
        edge_width = 2 * width + N_RADIAL
        self.message = nn.Sequential(nn.Linear(edge_width, width), nn.SiLU(), nn.Linear(width, width))
        self.gate = nn.Linear(edge_width, 1) if weighted else None
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, h, i, j, radial, cutoff_weights, vectors):
        edge_features = torch.cat((h[i], h[j], radial), dim=-1)
        messages = self.message(edge_features)
        weights = cutoff_weights
        if self.gate is not None:
            weights = weights * self.gate(edge_features).squeeze(-1).sigmoid()
        pooled = aggregate(messages * weights[:, None], i, cutoff_weights, len(h))
        return h + self.update(torch.cat((h, pooled), dim=-1))


class EquivariantLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        from e3nn import o3

        self.ir = o3.Irreps(f"{width}x0e + {width // 4}x1o + {width // 4}x2e")
        self.sh = o3.Irreps.spherical_harmonics(2)
        self.scalar = o3.Linear(self.ir, f"{width}x0e")
        self.tp = o3.FullyConnectedTensorProduct(self.ir, self.sh, self.ir, shared_weights=False)
        self.rad = nn.Sequential(nn.Linear(N_RADIAL, width), nn.SiLU(), nn.Linear(width, self.tp.weight_numel))
        self.gate = nn.Sequential(nn.Linear(2 * width + N_RADIAL, width), nn.SiLU(), nn.Linear(width, 1))
        self.pair = o3.FullyConnectedTensorProduct(self.ir, self.ir, self.ir)
        self.update = o3.Linear(self.ir, self.ir)
        # Retain the original projection layout for existing checkpoints.
        self.outgate = nn.Linear(width, self.ir.num_irreps)

    def forward(self, h, i, j, radial, cutoff_weights, vectors):
        from e3nn import o3

        scalars = self.scalar(h)
        edge_features = torch.cat((scalars[i], scalars[j], radial), dim=-1)
        weights = cutoff_weights * self.gate(edge_features).squeeze(-1).sigmoid()
        # Y_l has parity (-1)^l. Tensor products use e3nn's O(3) coupling rules.
        spherical = o3.spherical_harmonics(self.sh, vectors, normalize=True, normalization="component")
        messages = self.tp(h[j], spherical, self.rad(radial)) * weights[:, None]
        pooled = aggregate(messages, i, cutoff_weights, len(h))
        updated = h + self.update(pooled + self.pair(pooled, pooled))
        # SiLU acts only on even scalars. Each higher-order irrep copy is scaled
        # by a single even scalar across its 2l+1 components.
        scalar_slice, *tensor_slices = self.ir.slices()
        gates = self.outgate(self.scalar(updated))[:, scalar_slice.stop :].sigmoid()
        parts = [F.silu(updated[:, scalar_slice])]
        offset = 0
        for (copies, irrep), channels in zip(self.ir[1:], tensor_slices):
            tensors = updated[:, channels].reshape(len(h), copies, irrep.dim)
            parts.append((tensors * gates[:, offset : offset + copies, None]).flatten(1))
            offset += copies
        return torch.cat(parts, dim=-1)


class GNN(nn.Module):
    def __init__(self, kind, width=32, depth=2, cutoff=5.0):
        super().__init__()
        if kind not in ("mpnn", "weighted", "equivariant"):
            raise ValueError(f"Unknown GNN architecture: {kind!r}")
        if not isinstance(width, int) or width < 4 or not isinstance(depth, int) or depth < 1:
            raise ValueError("Width must be an integer >= 4 and depth an integer >= 1")
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("Cutoff must be positive and finite")
        self.kind = kind
        self.width = width
        self.cutoff = cutoff
        self.emb = nn.Embedding(119, width)
        self.ref = nn.Embedding(119, 1)
        nn.init.zeros_(self.ref.weight)
        if kind == "equivariant":
            from e3nn import o3

            self.layers = nn.ModuleList(EquivariantLayer(width) for _ in range(depth))
            self.ir = self.layers[0].ir
            self.read = o3.Linear(self.ir, f"{width}x0e")
        else:
            self.layers = nn.ModuleList(ScalarLayer(width, kind == "weighted") for _ in range(depth))
            self.read = nn.Identity()
        self.head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.register_buffer("centers", torch.linspace(0, cutoff, N_RADIAL))

    def features(self, z, i, j, v):
        distances = v.norm(dim=-1)
        spacing = self.cutoff / (N_RADIAL - 1)
        radial = torch.exp(-((distances[:, None] - self.centers) / spacing).square())
        taper = 0.5 * (1 + torch.cos(torch.pi * distances.clamp(max=self.cutoff) / self.cutoff))
        taper = taper.masked_fill(distances >= self.cutoff, 0)
        h = self.emb(z)
        if self.kind == "equivariant":
            # Atomic identities initialize even scalars. Directional features
            # start at zero and are generated through edge spherical harmonics.
            h = F.pad(h, (0, self.ir.dim - self.width))
        for layer in self.layers:
            h = layer(h, i, j, radial, taper, v)
        return h

    def forward(self, z, i, j, v, g, n):
        h = self.features(z, i, j, v)
        atomic_values = (self.head(self.read(h)) + self.ref(z)).squeeze(-1)
        atom_counts = torch.bincount(g, minlength=n).clamp_min(1)
        return scatter(atomic_values, g, n) / atom_counts


def make_model(kind, width, depth, cutoff, *, ligand_sharing=True):
    """Select a custom architecture with the common graph-batch interface."""
    if kind == "motif":
        from motif_model import MotifGNN

        return MotifGNN(width, depth, cutoff, ligand_sharing=ligand_sharing)
    return GNN(kind, width, depth, cutoff)


def load_model_state(model, state):
    """Read pre-sharing motif checkpoints with the additional terms fixed to zero."""
    if model.kind == "motif":
        sharing = {key: value for key, value in model.state_dict().items() if key.endswith("sharing.weight")}
        if sharing.keys().isdisjoint(state):
            state = {**state, **{key: torch.zeros_like(value) for key, value in sharing.items()}}
    model.load_state_dict(state)
