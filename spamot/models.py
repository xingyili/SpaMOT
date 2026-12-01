"""SpaMOT modality-specific encoders and conditional Transformer denoiser.

These compact PyTorch implementations follow the supplied graph VGAE,
graph VQ/RQ autoencoder and conditional denoising modules. No PyG extensions
are needed; graph softmax and aggregation use native scatter operations.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SpatialGAT(nn.Module):
    def __init__(self, input_dim, output_dim, heads=2):
        super().__init__()
        self.heads, self.output_dim = heads, output_dim
        self.project = nn.Linear(input_dim, heads*output_dim, bias=False)
        self.source_attention = nn.Parameter(torch.empty(heads, output_dim))
        self.target_attention = nn.Parameter(torch.empty(heads, output_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.source_attention)
        nn.init.xavier_uniform_(self.target_attention)

    def forward(self, x, edges):
        n = len(x); src, dst = edges
        h = self.project(x).view(n, self.heads, self.output_dim)
        score = F.leaky_relu((h*self.source_attention).sum(-1)[src] +
                             (h*self.target_attention).sum(-1)[dst], 0.2)
        index = dst[:, None].expand(-1, self.heads)
        maxima = score.new_full((n, self.heads), -torch.inf)
        maxima.scatter_reduce_(0, index, score.detach(), reduce='amax', include_self=True)
        weights = torch.exp(score - maxima[dst])
        sums = weights.new_zeros((n, self.heads)).scatter_add_(0, index, weights)
        weights = weights / sums[dst].clamp_min(1e-12)
        messages = h[src] * weights[:, :, None]
        out = h.new_zeros(h.shape)
        out.index_add_(0, dst, messages)
        return out.mean(1) + self.bias


class PeakAutoencoder(nn.Module):
    def __init__(self, n_peaks, hidden_dim=128, latent_dim=50):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_peaks, hidden_dim), nn.LayerNorm(hidden_dim),
                                     nn.GELU(), nn.Linear(hidden_dim, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                     nn.GELU(), nn.Linear(hidden_dim, n_peaks))

    def forward(self, x): return self.decoder(self.encoder(x))


class SpatialVGAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32):
        super().__init__()
        self.feature_mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                         nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.2),
                                         nn.Linear(hidden_dim, 64), nn.LeakyReLU(0.2))
        self.gat = SpatialGAT(64, 64)
        self.mu = SpatialGAT(64, latent_dim, heads=1)
        self.logvar = SpatialGAT(64, latent_dim, heads=1)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                     nn.GELU(), nn.Linear(hidden_dim, input_dim))

    def encode(self, x, edges):
        h = F.leaky_relu(self.gat(self.feature_mlp(x), edges), 0.2)
        return self.mu(h, edges), self.logvar(h, edges).clamp(-10, 10)

    def forward(self, x, edges):
        mu, logvar = self.encode(x, edges)
        z = mu + torch.exp(0.5*logvar)*torch.randn_like(mu) if self.training else mu
        return self.decoder(z), mu, logvar, z


class SpatialVQAutoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=32, codebook_size=32, levels=1):
        super().__init__()
        self.gat1 = SpatialGAT(input_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gat2 = SpatialGAT(hidden_dim, latent_dim)
        self.norm2 = nn.LayerNorm(latent_dim)
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, latent_dim) for _ in range(levels)])
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                     nn.GELU(), nn.Linear(hidden_dim, input_dim))
        self.initialized = False

    def encode(self, x, edges):
        return self.norm2(self.gat2(F.gelu(self.norm1(self.gat1(x, edges))), edges))

    def quantize(self, h, temperature=0.1):
        residual = h; parts, ids = [], []; loss = h.new_zeros(()); entropy = h.new_zeros(())
        for codebook in self.codebooks:
            e = codebook.weight
            distance = residual.square().sum(1, keepdim=True) + e.square().sum(1)[None] - 2*residual@e.T
            nearest = distance.argmin(1)
            if self.training:
                weights = F.gumbel_softmax(-distance, tau=temperature, hard=False, dim=1)
                q = weights@e
                usage = weights.mean(0).clamp_min(1e-8)
                entropy = entropy + (usage*usage.log()).sum()
            else: q = codebook(nearest)
            loss = loss + F.mse_loss(q, residual.detach()) + 0.25*F.mse_loss(residual, q.detach())
            parts.append(q); ids.append(nearest); residual = residual-q
        return torch.stack(parts).sum(0), torch.stack(ids, dim=1), loss, entropy

    def forward(self, x, edges, temperature=0.1):
        h = self.encode(x, edges)
        q, ids, loss, entropy = self.quantize(h, temperature)
        return self.decoder(q), h, q, ids, loss, entropy


class GraphConditionAligner(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super().__init__()
        self.encoder1 = SpatialGAT(input_dim, 64)
        self.encoder2 = SpatialGAT(64, latent_dim, heads=1)
        self.decoder1 = SpatialGAT(latent_dim, 64)
        self.decoder2 = SpatialGAT(64, input_dim, heads=1)

    def forward(self, x, edges):
        z = self.encoder2(F.elu(self.encoder1(x, edges)), edges)
        recon = self.decoder2(F.elu(self.decoder1(z, edges)), edges)
        return z, recon


def sinusoidal_time(t, dim):
    half = dim//2
    freq = torch.exp(-math.log(10000)*torch.arange(half, device=t.device)/half)
    values = t[:, None].float()*freq[None]
    emb = torch.cat([values.cos(), values.sin()], dim=-1)
    return F.pad(emb, (0, dim-emb.shape[1]))


class ConditionalDiTBlock(nn.Module):
    """Target self-attention → clean-condition cross-attention → FFN.

    This is a cross-attention diffusion Transformer block, not adaLN-Zero.
    Attention operates over latent coordinates within each spot.
    """
    def __init__(self, dim, heads):
        super().__init__()
        self.target_norm = nn.LayerNorm(dim)
        self.condition_norm = nn.LayerNorm(dim)
        self.self_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim*4),
                                 nn.SiLU(), nn.Linear(dim*4, dim))

    def forward(self, target, condition):
        h = self.target_norm(target)
        target = target+self.self_attention(h, h, h, need_weights=False)[0]
        q, kv = self.target_norm(target), self.condition_norm(condition)
        target = target+self.cross_attention(q, kv, kv, need_weights=False)[0]
        return target+self.ffn(target)


class ConditionalDenoiser(nn.Module):
    def __init__(self, target_dim, condition_dim, dim=64, layers=3, heads=4):
        super().__init__()
        self.dim = dim
        self.target_projection = nn.Linear(1, dim)
        self.condition_projection = nn.Linear(1, dim)
        self.target_position = nn.Parameter(torch.randn(1, target_dim, dim)*0.02)
        self.condition_position = nn.Parameter(torch.randn(1, condition_dim, dim)*0.02)
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim))
        self.blocks = nn.ModuleList([ConditionalDiTBlock(dim, heads) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(), nn.Linear(dim, 1))

    def forward(self, noisy_target, t, clean_condition):
        h = self.target_projection(noisy_target[..., None])+self.target_position
        c = self.condition_projection(clean_condition[..., None])+self.condition_position
        h = h+self.time_mlp(sinusoidal_time(t, self.dim))[:, None]
        for block in self.blocks: h = block(h, c)
        return self.output(h).squeeze(-1)


class ResidualDenoiser(nn.Module):
    """Conditional mean plus DiT residual; follows the repo's residual route."""
    def __init__(self,cond,target,dim=64,layers=2,residual=True):
        super().__init__();self.residual=residual
        self.mean=nn.Sequential(nn.Linear(cond,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,target))
        self.dit=ConditionalDenoiser(target,cond,dim,layers,4)

    def forward(self,noisy,t,c):return self.dit(noisy,t,c)
