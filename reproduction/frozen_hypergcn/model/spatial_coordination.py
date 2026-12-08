"""Parameter-free same-time motion coordination for Hyper-GCN proposals."""
import torch
import torch.nn as nn


class CoordinationMetric(nn.Module):
    """Reuse a HYPERGC block's to_V projection; owns no trainable parameters."""
    def __init__(self, num_heads, hidden_channels, num_physical, eps=1e-8):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.num_physical = num_physical
        self.eps = eps

    def forward(self, x_physical, to_v):
        # [N,C,T,Vp] -> frame-wise shared projection [N,H,T,Vp,d]
        n, c, t, v = x_physical.shape
        if v != self.num_physical:
            raise ValueError('Unexpected physical-joint count')
        frame = x_physical.permute(0, 2, 1, 3).reshape(n * t, c, v)
        projected = to_v(frame)
        projected = projected.view(
            n, t, self.num_heads, self.hidden_channels, v)
        projected = projected.permute(0, 2, 1, 4, 3).contiguous()

        motion = projected[:, :, 1:] - projected[:, :, :-1]
        centered = motion - motion.mean(dim=2, keepdim=True)
        vectors = centered.permute(0, 1, 3, 2, 4).flatten(3)
        norm = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        valid = norm.squeeze(-1) >= self.eps
        normalized = vectors / norm.clamp_min(self.eps)
        rho = normalized @ normalized.transpose(-1, -2)
        valid_pair = valid.unsqueeze(-1) & valid.unsqueeze(-2)
        rho = torch.where(valid_pair, rho, torch.zeros_like(rho))
        rho = rho.clamp(-1.0, 1.0)
        strength = rho.abs()
        distance = 1.0 - strength
        return {
            'projected': projected,
            'motion': motion,
            'rho_signed': rho,
            'coordination_strength': strength,
            'coordination_distance': distance,
            'valid_motion': valid,
        }


def mean_scale_match(semantic, coordination, eps=1e-8):
    """Match physical off-diagonal means independently per sample/head."""
    v = semantic.size(-1)
    offdiag = ~torch.eye(v, dtype=torch.bool, device=semantic.device)
    sem_mean = semantic.masked_select(offdiag).view(
        *semantic.shape[:2], -1).mean(-1, keepdim=True).unsqueeze(-1)
    coord_mean = coordination.masked_select(offdiag).view(
        *coordination.shape[:2], -1).mean(-1, keepdim=True).unsqueeze(-1)
    scale = (sem_mean / (coord_mean + eps)).detach()
    return coordination * scale, scale
