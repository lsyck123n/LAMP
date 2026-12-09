"""Language-Modulated Dynamic Routing (LMDR)."""
import torch
import torch.nn as nn
from typing import Tuple

EPS = 1e-8


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class GlobalCompletion(nn.Module):
    """
    Use global token as query to attend to fused tokens (or any token set).
    Inputs:
        g: (B, C)
        tokens: (B, S, C)
    Output:
        g_out: (B, C)
    """
    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, g: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        q = g.unsqueeze(0)                 # (1, B, C)
        k = tokens.permute(1, 0, 2)        # (S, B, C)
        out, _ = self.mha(q, k, k)         # (1, B, C)
        out = out.squeeze(0)               # (B, C)
        return self.norm(g + out)


class TextGate(nn.Module):
    """
    Channel-wise vector gate computed from (global_feature, text_embedding).
    Returns gated global and gate vector for regularization.
    """
    def __init__(self, dim: int, hidden: int = None, alpha_init: float = 0.5):
        super().__init__()
        if hidden is None:
            hidden = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim * 2, hidden),
            QuickGELU(),
            nn.Linear(hidden, dim)
        )
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def forward(self, g: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        g: (B, C)
        t: (B, C) or (C,)
        returns:
            g_hat: (B, C)
            gate: (B, C) in (0,1)
        """
        if t.dim() == 1:
            t = t.unsqueeze(0).expand_as(g)
        x = torch.cat([g, t], dim=-1)         # (B, 2C)
        gate = torch.sigmoid(self.mlp(x))     # (B, C)
        g_hat = g + self.alpha * (g * gate)   # enhancement-style gating (kept as-is)
        return g_hat, gate


class TextQueryRouter(nn.Module):
    """
    Scheme-B router: text as Query, modality globals as Key/Value, using attention to produce
    modality weights w_R, w_N, w_T.

    Inputs:
        gR, gN, gT: (B, C)  (typically after some cross-modal/global completion + text gating)
        tR, tN, tT: (B, C) or (C,)
    Output:
        weights: (B, 3) soft weights that sum to 1 across modalities
    """
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0, use_concat_text: bool = True):
        super().__init__()
        self.use_concat_text = use_concat_text

        # build text query projection
        if use_concat_text:
            self.text_proj = nn.Sequential(
                nn.Linear(dim * 3, dim),
                QuickGELU(),
                nn.LayerNorm(dim),
            )
        else:
            # mean pooling over (tR,tN,tT) -> dim, then proj
            self.text_proj = nn.Sequential(
                nn.Linear(dim, dim),
                QuickGELU(),
                nn.LayerNorm(dim),
            )

        self.mha = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)

    def forward(
        self,
        gR: torch.Tensor, gN: torch.Tensor, gT: torch.Tensor,
        tR: torch.Tensor, tN: torch.Tensor, tT: torch.Tensor
    ) -> torch.Tensor:

        B = gR.shape[0]

        def _expand_text(t: torch.Tensor) -> torch.Tensor:
            if t.dim() == 1:
                return t.unsqueeze(0).expand(B, -1)
            return t

        tR = _expand_text(tR)
        tN = _expand_text(tN)
        tT = _expand_text(tT)

        # build text query
        if self.use_concat_text:
            tq = self.text_proj(torch.cat([tR, tN, tT], dim=-1))  # (B, C)
        else:
            tq = self.text_proj((tR + tN + tT) / 3.0)             # (B, C)

        # attention shapes for nn.MultiheadAttention: (L, N, E)
        q = tq.unsqueeze(0)                                       # (1, B, C)
        k = torch.stack([gR, gN, gT], dim=1).permute(1, 0, 2)      # (3, B, C)
        v = k                                                      # (3, B, C)

        _, attn_w = self.mha(q, k, v, need_weights=True)           # attn_w: (B,1,3)
        weights = attn_w.squeeze(1)                                # (B, 3), already softmaxed across 3

        return weights


class LanguageModulatedDynamicRouting(nn.Module):
    """
    Language-conditioned routing and fusion head.
    Inputs:
        RGB_cash, NI_cash, TI_cash: (B, N, C)
        RGB_global, NI_global, TI_global: (B, C)
        t_R, t_N, t_T: text embeddings per modality (B, C) or (C,)
    Output:
        fused_concat: (B, 3*C) -> concatenation of [w_R * gR, w_N * gN, w_T * gT]
    """
    def __init__(
        self,
        feat_dim: int,
        global_heads: int = 8,
        gate_hidden: int = None,
        gate_alpha: float = 0.5,
        gate_l1_weight: float = 1e-4,
        gate_entropy_weight: float = 1e-3,
        router_heads: int = 8,
        router_dropout: float = 0.1,
        router_use_concat_text: bool = True,
    ):
        super().__init__()
        self.r_global_comp = GlobalCompletion(feat_dim, num_heads=global_heads)
        self.n_global_comp = GlobalCompletion(feat_dim, num_heads=global_heads)
        self.t_global_comp = GlobalCompletion(feat_dim, num_heads=global_heads)

        self.text_gate_r = TextGate(feat_dim, hidden=gate_hidden, alpha_init=gate_alpha)
        self.text_gate_n = TextGate(feat_dim, hidden=gate_hidden, alpha_init=gate_alpha)
        self.text_gate_t = TextGate(feat_dim, hidden=gate_hidden, alpha_init=gate_alpha)

        # Scheme-B: text-query attention router (replaces ModalWeighting)
        self.router = TextQueryRouter(
            dim=feat_dim, num_heads=router_heads, dropout=router_dropout, use_concat_text=router_use_concat_text
        )

        # simple post MLPs (kept)
        input_dim = feat_dim
        self.mlp_r = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            QuickGELU(),
            nn.BatchNorm1d(input_dim),
        )
        self.mlp_n = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            QuickGELU(),
            nn.BatchNorm1d(input_dim),
        )
        self.mlp_t = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            QuickGELU(),
            nn.BatchNorm1d(input_dim),
        )

        # gate regularization weights
        self.gate_l1_weight = gate_l1_weight
        self.gate_entropy_weight = gate_entropy_weight

    @staticmethod
    def _compute_gate_entropy(gate: torch.Tensor) -> torch.Tensor:
        g = gate.clamp(min=EPS, max=1.0 - EPS)
        ent = -(g * torch.log(g) + (1 - g) * torch.log(1 - g))
        return ent.mean()

    @staticmethod
    def _compute_gate_l1(gate: torch.Tensor) -> torch.Tensor:
        return gate.abs().mean()

    def forward(
        self,
        RGB_cash: torch.Tensor, NI_cash: torch.Tensor, TI_cash: torch.Tensor,
        RGB_global: torch.Tensor, NI_global: torch.Tensor, TI_global: torch.Tensor,
        t_R: torch.Tensor, t_N: torch.Tensor, t_T: torch.Tensor
    ):
        all_tokens = torch.cat([RGB_cash, NI_cash, TI_cash], dim=1)  # (B, S, C)

        # Global completion: each modality global attends to token set (shared K/V)
        gR_tilde = self.r_global_comp(RGB_global, all_tokens)
        gN_tilde = self.n_global_comp(NI_global, all_tokens)
        gT_tilde = self.t_global_comp(TI_global, all_tokens)

        # Text-guided gates (per-modality)
        gR_hat, gateR = self.text_gate_r(gR_tilde, t_R)
        gN_hat, gateN = self.text_gate_n(gN_tilde, t_N)
        gT_hat, gateT = self.text_gate_t(gT_tilde, t_T)

        # Router weights: text as Query, modality globals as Key/Value (Scheme B)
        weights = self.router(gR_hat, gN_hat, gT_hat, t_R, t_N, t_T)
        wR = weights[:, 0:1]
        wN = weights[:, 1:2]
        wT = weights[:, 2:3]

        # post-MLP
        gR_hat = self.mlp_r(gR_hat)
        gN_hat = self.mlp_n(gN_hat)
        gT_hat = self.mlp_t(gT_hat)

        # weighted modality vectors
        w_gR = wR * gR_hat
        w_gN = wN * gN_hat
        w_gT = wT * gT_hat

        fused_concat = torch.cat([w_gR, w_gN, w_gT], dim=-1)  # (B, 3*C)

        if self.training:
            # gate regularization
            l1_R = self._compute_gate_l1(gateR)
            l1_N = self._compute_gate_l1(gateN)
            l1_T = self._compute_gate_l1(gateT)
            ent_R = self._compute_gate_entropy(gateR)
            ent_N = self._compute_gate_entropy(gateN)
            ent_T = self._compute_gate_entropy(gateT)

            l1_mean = (l1_R + l1_N + l1_T) / 3.0
            ent_mean = (ent_R + ent_N + ent_T) / 3.0

            loss_gate_l1 = self.gate_l1_weight * l1_mean
            loss_gate_ent = self.gate_entropy_weight * ent_mean
            total_loss = loss_gate_l1 + loss_gate_ent

            return fused_concat, total_loss

        return fused_concat
