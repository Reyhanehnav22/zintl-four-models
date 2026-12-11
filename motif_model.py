"""Soft motif matching and a weight-aware motif graph for crystal energies."""

import torch
from torch import nn
from torch.nn import functional as F


MOTIFS = ("tetrahedral", "octahedral", "trigonal_bipyramidal", "square_planar")


def scatter_sum(values, index, size):
    return values.new_zeros((size, *values.shape[1:])).index_add_(0, index, values)


def soft_bins(values, centers, width):
    return (-0.5 * ((values[:, None] - centers) / width).square()).softmax(dim=-1)


def entropic_transport(source, target, centers, epsilon=0.1, steps=20):
    """Fixed-iteration Sinkhorn cost on histogram bins, in log space."""
    log_source = source.clamp_min(1e-8).log()
    log_target = target.clamp_min(1e-8).log()
    cost = (centers[:, None] - centers).abs()
    kernel = -cost / epsilon
    u = torch.zeros_like(log_source)
    v = torch.zeros_like(log_target)
    for _ in range(steps):
        u = log_source - torch.logsumexp(kernel + v.unsqueeze(-2), dim=-1)
        v = log_target - torch.logsumexp(kernel + u.unsqueeze(-1), dim=-2)
    log_coupling = kernel + u.unsqueeze(-1) + v.unsqueeze(-2)
    kl = log_coupling - log_source.unsqueeze(-1) - log_target.unsqueeze(-2)
    return (log_coupling.exp() * (cost + epsilon * kl)).sum(dim=(-1, -2))


def archetypes():
    axes = torch.eye(3)
    tetrahedron = torch.tensor([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
    trigonal = torch.tensor([[1., 0., 0.], [-.5, 3**.5 / 2, 0.], [-.5, -3**.5 / 2, 0.]])
    return (
        F.normalize(tetrahedron, dim=-1),
        torch.cat((axes, -axes)),
        torch.cat((trigonal, axes[2:], -axes[2:])),
        torch.cat((axes[:2], -axes[:2])),
    )


def shared_ligands(receiver, sender, vectors, shell, n, order, counts, offsets):
    """Count soft shared neighbors of each directed edge in the same periodic image."""
    edges = torch.arange(len(receiver), device=receiver.device)
    neighbor_count = counts[receiver]
    owner = torch.repeat_interleave(edges, neighbor_count)
    starts = neighbor_count.cumsum(0) - neighbor_count
    left = order[offsets[receiver[owner]] + torch.arange(len(owner), device=owner.device) - starts[owner]]

    # A common atom index alone is insufficient because it can have multiple images.
    edge_keys = receiver * n + sender
    key_order = edge_keys.argsort()
    sorted_keys = edge_keys[key_order]
    keys = sender[owner] * n + sender[left]
    begin = torch.searchsorted(sorted_keys, keys)
    end = torch.searchsorted(sorted_keys, keys, right=True)
    matches = end - begin
    candidate = torch.repeat_interleave(torch.arange(len(keys), device=keys.device), matches)
    match_offsets = matches.cumsum(0) - matches
    right = key_order[begin[candidate] + torch.arange(len(candidate), device=keys.device) - match_offsets[candidate]]
    centers = owner[candidate]
    left = left[candidate]
    image_error = vectors[left] - vectors[centers] - vectors[right]
    same_image = (image_error.square().sum(dim=-1) <= 1e-8).to(shell.dtype)
    return scatter_sum(shell[left] * shell[right] * same_image, centers, len(receiver))


class MotifLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.sharing = nn.Linear(1, width, bias=False)
        nn.init.zeros_(self.sharing.weight)

    def forward(self, nodes, frequency, cooccurrence, distance, sharing):
        k = nodes.shape[1]
        receiver = nodes[:, :, None].expand(-1, -1, k, -1)
        sender = nodes[:, None, :].expand(-1, k, -1, -1)
        edge = torch.stack((cooccurrence, distance), dim=-1)
        messages = self.message(torch.cat((receiver, sender, edge), dim=-1))
        messages = messages + self.sharing(sharing.unsqueeze(-1))
        weights = cooccurrence * frequency[:, None, :]
        aggregate = (messages * weights.unsqueeze(-1)).sum(dim=2)
        return nodes + self.update(torch.cat((nodes, aggregate), dim=-1))


class MotifGNN(nn.Module):
    kind = "motif"

    def __init__(self, width, depth, cutoff, *, ligand_sharing=True):
        super().__init__()
        self.cutoff = cutoff
        self.ligand_sharing = ligand_sharing
        angle_bins = torch.linspace(-1, 1, 12)
        radial_bins = torch.linspace(1, 2, 8)
        self.register_buffer("angle_bins", angle_bins)
        self.register_buffer("radial_bins", radial_bins)
        initial_angles = []
        coordination = []
        for geometry in archetypes():
            a, b = torch.triu_indices(len(geometry), len(geometry), offset=1)
            cosine = (geometry[a] * geometry[b]).sum(dim=-1)
            initial_angles.append(soft_bins(cosine, angle_bins, .12).mean(dim=0))
            coordination.append(len(geometry) / 6)
        self.angle_logits = nn.Parameter(torch.stack(initial_angles).clamp_min(1e-6).log())
        self.radial_logits = nn.Parameter(
            soft_bins(torch.ones(len(MOTIFS)), radial_bins, .10).clamp_min(1e-6).log()
        )
        self.coordination = nn.Parameter(torch.tensor(coordination))
        self.channel_weights = nn.Parameter(torch.zeros(3))
        self.priors = nn.Parameter(torch.zeros(len(MOTIFS)))
        self.atomic_embedding = nn.Embedding(119, width)
        self.motif_embedding = nn.Parameter(torch.randn(len(MOTIFS), width) * .1)
        self.geometry = nn.Linear(2, width)
        self.layers = nn.ModuleList(MotifLayer(width) for _ in range(depth))
        self.site_energy = nn.Linear(width, 1)
        self.pair_energy = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, 1))
        self.pair_sharing = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.pair_sharing.weight)
        self.reference = nn.Embedding(119, 1)
        nn.init.zeros_(self.reference.weight)

    def signatures(self, n, receiver, vectors, sender=None):
        distance = vectors.norm(dim=-1).clamp_min(1e-8)
        nearest = distance.new_full((n,), float("inf")).scatter_reduce(
            0, receiver, distance, reduce="amin", include_self=True
        )
        ratio = distance / nearest[receiver]
        taper = .5 * (1 + torch.cos(torch.pi * distance.clamp(max=self.cutoff) / self.cutoff))
        shell = torch.sigmoid((1.25 - ratio) / .06) * taper
        degree = scatter_sum(shell, receiver, n)
        radial = scatter_sum(shell[:, None] * soft_bins(ratio, self.radial_bins, .10), receiver, n)
        mean_length = scatter_sum(shell * distance, receiver, n) / degree.clamp_min(1e-8)

        # Enumerate unordered pairs of outgoing neighbor vectors within each site.
        order = receiver.argsort(stable=True)
        counts = torch.bincount(receiver, minlength=n)
        offsets = counts.cumsum(0) - counts
        pairs_per_node = counts * counts
        pair_centers = torch.repeat_interleave(torch.arange(n, device=receiver.device), pairs_per_node)
        pair_offsets = pairs_per_node.cumsum(0) - pairs_per_node
        grid = torch.arange(len(pair_centers), device=receiver.device) - pair_offsets[pair_centers]
        row = grid // counts[pair_centers]
        col = grid % counts[pair_centers]
        keep = row < col
        centers = pair_centers[keep]
        first = order[offsets[centers] + row[keep]]
        second = order[offsets[centers] + col[keep]]
        directions = vectors / distance[:, None]
        cosine = (directions[first] * directions[second]).sum(dim=-1).clamp(-1, 1)
        angle = scatter_sum(
            (shell[first] * shell[second])[:, None] * soft_bins(cosine, self.angle_bins, .12), centers, n
        )
        angle = (angle + 1e-8) / (angle + 1e-8).sum(dim=-1, keepdim=True)
        radial = (radial + 1e-8) / (radial + 1e-8).sum(dim=-1, keepdim=True)
        sharing = None if sender is None else shared_ligands(
            receiver, sender, vectors, shell, n, order, counts, offsets
        )
        return angle, radial, degree, mean_length, distance, taper, sharing

    @torch.no_grad()
    def initialize_dictionary(self, batches):
        """Refine the ideal archetypes from training-only local signatures."""
        degree_seed = self.coordination.detach().clone()
        angle_seed = self.angle_logits.softmax(dim=-1)
        radial_seed = self.radial_logits.softmax(dim=-1)
        masses = torch.zeros_like(degree_seed)
        angle_sum = torch.zeros_like(angle_seed)
        radial_sum = torch.zeros_like(radial_seed)
        degree_sum = torch.zeros_like(degree_seed)
        for z, i, _, vectors, _, _ in batches:
            angle, radial, degree, _, _, _, _ = self.signatures(len(z), i, vectors)
            valid = degree > 1e-6
            angle, radial, degree = angle[valid], radial[valid], degree[valid] / 6
            mismatch = (
                (degree[:, None] - degree_seed).square()
                + (angle[:, None] - angle_seed).square().sum(dim=-1)
                + (radial[:, None] - radial_seed).square().sum(dim=-1)
            )
            memberships = (-mismatch / .08).softmax(dim=-1)
            masses += memberships.sum(dim=0)
            angle_sum += memberships.T @ angle
            radial_sum += memberships.T @ radial
            degree_sum += memberships.T @ degree
        # The ideal motif contributes one pseudo-observation and retains empty types.
        angle = (angle_sum + angle_seed) / (masses[:, None] + 1)
        radial = (radial_sum + radial_seed) / (masses[:, None] + 1)
        self.angle_logits.copy_(angle.clamp_min(1e-8).log())
        self.radial_logits.copy_(radial.clamp_min(1e-8).log())
        self.coordination.copy_((degree_sum + degree_seed) / (masses + 1))
        return masses.tolist()

    @torch.no_grad()
    def dictionary(self, training_mass):
        return {
            "angle_cosine_bins": self.angle_bins.tolist(),
            "radial_ratio_bins": self.radial_bins.tolist(),
            "archetypes": [
                {"name": name, "training_site_mass_at_initialization": mass,
                 "effective_coordination": n * 6, "angle_histogram": a, "radial_histogram": r}
                for name, mass, n, a, r in zip(
                    MOTIFS, training_mass, self.coordination.tolist(),
                    self.angle_logits.softmax(dim=-1).tolist(),
                    self.radial_logits.softmax(dim=-1).tolist(), strict=True,
                )
            ],
        }

    def evaluate_graph(self, z, i, j, vectors, graph, n):
        sender = j if self.ligand_sharing else None
        angle, radial, degree, mean_length, distance, taper, sharing = self.signatures(len(z), i, vectors, sender)
        a = entropic_transport(angle[:, None, :], self.angle_logits.softmax(dim=-1)[None, :, :], self.angle_bins)
        r = entropic_transport(radial[:, None, :], self.radial_logits.softmax(dim=-1)[None, :, :], self.radial_bins)
        shape = (degree[:, None] / 6 - self.coordination).square()
        mismatch = (torch.stack((shape, a, r), dim=-1) * F.softplus(self.channel_weights)).sum(dim=-1)
        assignment = ((self.priors - mismatch) / .15).softmax(dim=-1)
        count = torch.bincount(graph, minlength=n).clamp_min(1)
        masses = scatter_sum(assignment, graph, n)
        frequency = masses / count[:, None]
        site = self.atomic_embedding(z) + self.geometry(torch.stack((degree / 6, mean_length), dim=-1))
        motif_context = scatter_sum(assignment[:, :, None] * site[:, None, :], graph, n)
        nodes = motif_context / masses.clamp_min(1e-8).unsqueeze(-1) + self.motif_embedding

        edge_groups = graph[i]
        product = assignment[i, :, None] * assignment[j, None, :] * taper[:, None, None]
        co_mass = scatter_sum(product, edge_groups, n)
        distance_mass = scatter_sum(product * distance[:, None, None], edge_groups, n)
        mean_distance = distance_mass / co_mass.clamp_min(1e-8) / self.cutoff
        cooccurrence = co_mass / scatter_sum(taper, edge_groups, n).clamp_min(1e-8)[:, None, None]
        mean_sharing = torch.zeros_like(co_mass)
        if sharing is not None:
            sharing_mass = scatter_sum(product * sharing[:, None, None], edge_groups, n)
            mean_sharing = sharing_mass / co_mass.clamp_min(1e-8)
        for layer in self.layers:
            nodes = layer(nodes, frequency, cooccurrence, mean_distance, mean_sharing)
        k = len(MOTIFS)
        pair_features = torch.cat((
            nodes[:, :, None].expand(-1, -1, k, -1),
            nodes[:, None, :].expand(-1, k, -1, -1),
            torch.stack((cooccurrence, mean_distance), dim=-1),
        ), dim=-1)
        positional = (self.site_energy(nodes).squeeze(-1) * frequency).sum(dim=-1)
        pair_values = self.pair_energy(pair_features) + self.pair_sharing(mean_sharing.unsqueeze(-1))
        pair = (pair_values.squeeze(-1) * cooccurrence).sum(dim=(-1, -2))
        baseline = scatter_sum(self.reference(z).squeeze(-1), graph, n) / count
        return positional + pair + baseline, frequency, cooccurrence, mean_sharing

    def forward(self, z, i, j, v, g, n):
        return self.evaluate_graph(z, i, j, v, g, n)[0]
