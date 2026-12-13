"""Task 3 research variant. Existing MotifGNN checkpoints and objectives stay unchanged."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from models import GNN
from motif_model import MOTIFS, MotifGNN, scatter_sum, entropic_transport


class Sparks(MotifGNN):
    def __init__(self, variant='full', width=32, depth=2, cutoff=5.):
        super().__init__(width, depth, cutoff, ligand_sharing=variant != 'no_sharing')
        self.variant = variant
        self.tau = .15
        k = len(MOTIFS)
        self.register_buffer('chemistry', torch.zeros(k, 238))
        self.register_buffer('lengths', torch.zeros(k, 2))
        self.register_buffer('ready', torch.tensor(False))
        self.chemical_weight = nn.Parameter(torch.tensor(-2.))
        self.length_weight = nn.Parameter(torch.tensor(-2.))
        self.sro = nn.Parameter(torch.zeros(2, k, k))
        self.mode = nn.Linear(4, 1, bias=False)
        if variant == 'local_chem':
            self.environ = nn.Sequential(nn.Linear(238,width),nn.SiLU(),nn.Linear(width,width))
            self.preferences = nn.Linear(238,k,bias=False)
        if variant == 'fixed':
            self.atom_branch = GNN('mpnn', width, depth, cutoff)
            self.fusion = nn.Linear(2, 1)

    def anneal(self, epoch, epochs):
        self.tau = .15 if self.variant == 'no_anneal' else .6 * .25**(epoch/max(1, epochs-1))

    def local(self, z, i, j, v, sharing):
        a, r, degree, mean, d, taper, common = self.signatures(len(z), i, v, j if sharing else None)
        nearest = d.new_full((len(z),), float('inf')).scatter_reduce(0, i, d, reduce='amin')
        shell = taper * torch.sigmoid((1.25 - d/nearest[i])/.06)
        species = F.one_hot(z, 119).to(v.dtype)
        neighbors = scatter_sum(shell[:, None]*species[j], i, len(z))/degree[:, None].clamp_min(1e-8)
        chem = torch.cat([species, neighbors], -1)
        var = scatter_sum(shell*(d-mean[i]).square(), i, len(z))/degree.clamp_min(1e-8)
        lengths = torch.stack([mean/self.cutoff, var.clamp_min(0).sqrt()/self.cutoff], -1)
        costs = []
        for p, logits, bins in [(a,self.angle_logits,self.angle_bins),(r,self.radial_logits,self.radial_bins)]:
            costs.append(entropic_transport(p[:,None], logits.softmax(-1)[None], bins))
        shape = (degree[:,None]/6-self.coordination).square()
        if self.ready:
            shape = shape + F.softplus(self.length_weight)*(lengths[:,None]-self.lengths).square().sum(-1)
        mismatch = (torch.stack([shape,*costs],-1)*F.softplus(self.channel_weights)).sum(-1)
        if self.ready and self.variant != 'no_chem':
            mismatch = mismatch + F.softplus(self.chemical_weight)*(chem[:,None]-self.chemistry).square().sum(-1)
        if self.variant == 'local_chem':
            # Equal geometric prototypes on an ideal lattice can have identical
            # chemistry centroids. Learn site-dependent priors from the training batch.
            mismatch = mismatch - self.preferences(chem)
        if self.variant == 'fixed':
            q = F.one_hot(mismatch.argmin(-1), len(MOTIFS)).to(v.dtype)
        else:
            q = ((self.priors-mismatch)/self.tau).softmax(-1)
        return q, chem, lengths, degree, mean, d, taper, common

    @torch.no_grad()
    def refine(self, batches):
        if self.variant == 'fixed':
            return
        self.initialize_dictionary(batches())
        mass = torch.zeros_like(self.coordination)
        for z,i,j,v,_,_ in batches():
            q, chem, lengths, degree, *_ = self.local(z,i,j,v,False)
            q = q*(degree[:,None] > 1e-6)
            mass += q.sum(0)
            self.chemistry += q.T@chem
            self.lengths += q.T@lengths
        self.chemistry /= mass[:,None].clamp_min(1e-8)
        self.lengths /= mass[:,None].clamp_min(1e-8)
        self.ready.fill_(True)

    def explain(self, z, i, j, v, graph, n):
        q, chem, _, degree, mean, d, c, common = self.local(z,i,j,v,self.ligand_sharing)
        count = torch.bincount(graph, minlength=n)
        masses = scatter_sum(q, graph, n)
        freq = masses/count[:,None]
        site = self.atomic_embedding(z)+self.geometry(torch.stack([degree/6,mean],-1))
        if self.variant == 'local_chem':
            site = site+self.environ(chem)
        nodes = scatter_sum(q[:,:,None]*site[:,None],graph,n)/masses[:,:,None].clamp_min(1e-8)+self.motif_embedding
        p = q[i,:,None]*q[j,None,:]*c[:,None,None]
        def pool(x):
            return scatter_sum(x, graph[i], n)
        mass = pool(p)
        distance = pool(p*d[:,None,None])/mass.clamp_min(1e-8)/self.cutoff
        co = mass/pool(c)[:,None,None].clamp_min(1e-8)
        share = torch.zeros_like(co)
        modes = co.new_zeros((*co.shape,4))
        if common is not None:
            share = pool(p*common[:,None,None])/mass.clamp_min(1e-8)
            # Continuous shell-weight indicators, not integer topological labels.
            basis = (-(common[:,None].clamp(max=3)-torch.arange(4,device=z.device))**2/.25).softmax(-1)
            modes = pool(p[...,None]*basis[:,None,None,:])/mass[...,None].clamp_min(1e-8)
            modes = modes - torch.tensor([1.,0.,0.,0.],device=z.device)
        shells = []
        for mask in (d < .7*self.cutoff, d >= .7*self.cutoff):
            total = pool(c*mask)[:,None,None]
            shells.append(pool(p*mask[:,None,None])/total.clamp_min(1e-8))
        shells = torch.stack(shells,1)
        for layer in self.layers:
            nodes = layer(nodes, freq, co, distance, share)
        k = len(MOTIFS)
        features = torch.cat([nodes[:,:,None].expand(-1,-1,k,-1),
                              nodes[:,None].expand(-1,k,-1,-1), torch.stack([co,distance],-1)],-1)
        J = self.pair_energy(features).squeeze(-1)+self.pair_sharing(share[...,None]).squeeze(-1)
        J = J+self.mode(modes).squeeze(-1)
        J = .5*(J+J.transpose(1,2))
        J = J*(1-torch.eye(k,device=z.device))*(self.variant != 'no_pair')
        eps = self.site_energy(nodes).squeeze(-1)
        single = freq*eps
        pairs = (freq[:,:,None]*freq[:,None,:]*J).triu(1)
        phi = (shells*self.sro).sum((1,2,3))*(self.variant != 'no_phi')
        base = scatter_sum(self.reference(z).squeeze(-1),graph,n)/count
        energy = base+single.sum(-1)+pairs.sum((1,2))+phi
        if self.variant == 'fixed':
            atom = self.atom_branch(z,i,j,v,graph,n)
            energy = self.fusion(torch.stack([energy,atom],1)).squeeze(-1)
        return dict(energy=energy, assignment=q, frequency=freq, shells=shells, site=single,
                    pair=pairs, epsilon=eps, J=J, baseline=base, phi=phi, sharing=share, co=co)

    def forward(self,*batch):
        return self.explain(*batch)['energy']

    def objective(self, out, target):
        residual = target-out['energy']
        loss = F.smooth_l1_loss(out['energy'], target)
        if self.variant not in ('no_ubem','fixed'):
            loss = loss + .25*residual.relu().square().mean()
        if self.variant not in ('no_sparse','fixed'):
            q = out['assignment']
            loss = loss - .005*(q*q.clamp_min(1e-12).log()).sum(-1).mean()/math.log(len(MOTIFS))
        return loss
