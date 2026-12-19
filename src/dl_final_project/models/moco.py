"""MoCo v3 (Chen, Xie & He, ICCV 2021) components: projector/predictor MLPs, momentum encoder, InfoNCE loss.

Single-GPU version: negatives are the other samples in the batch (no queue, no all-gather), as in MoCo v3.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn


def build_mlp(num_layers: int, in_dim: int, hidden_dim: int, out_dim: int, last_bn: bool = True) -> nn.Sequential:
    """Linear-BN-ReLU blocks; the last layer has BN without affine parameters if ``last_bn`` (MoCo v3 heads)."""
    layers = []
    for i in range(num_layers):
        d_in = in_dim if i == 0 else hidden_dim
        d_out = out_dim if i == num_layers - 1 else hidden_dim
        layers.append(nn.Linear(d_in, d_out, bias=False))
        if i < num_layers - 1:
            layers += [nn.BatchNorm1d(d_out), nn.ReLU(inplace=True)]
        elif last_bn:
            layers.append(nn.BatchNorm1d(d_out, affine=False))
    return nn.Sequential(*layers)


class MoCoEncoder(nn.Module):
    """Backbone + projector. Its ``backbone.*`` keys match the DINO checkpoint layout, so fine-tuning reuses them."""

    def __init__(self, backbone: nn.Module, proj_dim: int = 256, mlp_dim: int = 4096):
        super().__init__()
        self.backbone = backbone
        self.projector = build_mlp(3, backbone.embed_dim, mlp_dim, proj_dim, last_bn=True)

    def forward(self, x: torch.Tensor, n_views: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """``x`` holds ``n_views`` views stacked along the batch. The backbone (LayerNorm only for a ViT) runs on
        all of them at once; the BatchNorm projector runs per view, as in the MoCo v3 reference code, so a query
        and its positive key never share batch statistics."""
        feats = self.backbone(x)
        z = torch.cat([self.projector(f) for f in feats.chunk(n_views)])
        return feats, z


class MoCoV3(nn.Module):
    """Base encoder (backbone + projector + predictor) trained against an EMA momentum encoder (no predictor)."""

    def __init__(self, backbone: nn.Module, proj_dim: int = 256, mlp_dim: int = 4096, temperature: float = 0.2):
        super().__init__()
        self.base = MoCoEncoder(backbone, proj_dim, mlp_dim)
        self.predictor = build_mlp(2, proj_dim, mlp_dim, proj_dim, last_bn=False)
        self.momentum = copy.deepcopy(self.base)
        for p in self.momentum.parameters():
            p.requires_grad_(False)
        # Momentum encoder sees no stochastic depth (as the DINO teacher)
        for m in self.momentum.modules():
            if hasattr(m, "drop_prob"):
                m.drop_prob = 0.0
        self.temperature = temperature

    @torch.no_grad()
    def update_momentum(self, m: float) -> None:
        b_params = list(self.base.parameters())
        m_params = list(self.momentum.parameters())
        torch._foreach_mul_(m_params, m)
        torch._foreach_add_(m_params, b_params, alpha=1 - m)

    def contrastive_loss(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """InfoNCE: the positive for q[i] is k[i]; the other B-1 keys in the batch are negatives."""
        q = F.normalize(q.float(), dim=1)
        k = F.normalize(k.float(), dim=1)
        logits = q @ k.T / self.temperature
        labels = torch.arange(q.shape[0], device=q.device)
        # The 2*tau factor follows the MoCo v3 reference code (keeps gradient scale independent of tau)
        return F.cross_entropy(logits, labels) * 2 * self.temperature

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Symmetrised loss over the two views. Returns (loss, backbone features of both views)."""
        feats, z = self.base(torch.cat([x1, x2]), n_views=2)
        q1, q2 = (self.predictor(z_v) for z_v in z.chunk(2))
        with torch.no_grad():
            _, k = self.momentum(torch.cat([x1, x2]), n_views=2)
            k1, k2 = k.chunk(2)
        loss = self.contrastive_loss(q1, k2) + self.contrastive_loss(q2, k1)
        return loss, feats
