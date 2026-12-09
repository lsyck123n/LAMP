import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger("LAMP.train")


def pairwise_squared(x, y=None):
    if y is None:
        y = x
    x2 = (x * x).sum(dim=1, keepdim=True)
    y2 = (y * y).sum(dim=1, keepdim=True).t()
    return (x2 + y2 - 2.0 * (x @ y.t())).clamp_min(0.0)


def robust_log_sinkhorn(a, b, C, eps, max_iter=50):
    device = C.device
    eps_now = float(eps)
    for attempt in range(3):
        try:
            logK = -C / (eps_now + 1e-12)
            log_u = torch.zeros_like(a, device=device)
            log_v = torch.zeros_like(b, device=device)
            log_a = torch.log(a + 1e-20)
            log_b = torch.log(b + 1e-20)
            for _ in range(max_iter):
                log_u = log_a - torch.logsumexp(logK + log_v.unsqueeze(0), dim=1)
                log_v = log_b - torch.logsumexp(logK + log_u.unsqueeze(1), dim=0)
            logT = logK + log_u.unsqueeze(1) + log_v.unsqueeze(0)
            if not torch.isfinite(logT).all():
                raise RuntimeError("logT non-finite")
            T = torch.exp(logT)
            tsum = T.sum()
            if (not torch.isfinite(tsum)) or (tsum < 1e-30):
                raise RuntimeError(f"T sum invalid: {tsum}")
            T = T / (tsum + 1e-16)
            return T
        except Exception as e:
            logger.warning(f"Sinkhorn attempt eps={eps_now:.2e} failed: {e}")
            eps_now *= 10.0
    logger.error("Sinkhorn fallback used: outer product coupling")
    T = a.unsqueeze(1) * b.unsqueeze(0)
    T = T / (T.sum() + 1e-16)
    return T


def fgw_structural_cost(D_A, D_B, T, a, b):
    """Linearized squared-loss GW cost for a fixed transport plan."""
    const_a = (D_A.square() @ a).unsqueeze(1)
    const_b = (D_B.square() @ b).unsqueeze(0)
    cross = D_A @ T @ D_B.t()
    return (const_a + const_b - 2.0 * cross).clamp_min(0.0)


def project_coupling(T, a, b, max_iter=50):
    """Project a non-negative coupling back to the requested marginals."""
    for _ in range(max_iter):
        T = T * (a / T.sum(dim=1).clamp_min(1e-16)).unsqueeze(1)
        T = T * (b / T.sum(dim=0).clamp_min(1e-16)).unsqueeze(0)
    return T


def structure_aware_sinkhorn(a, b, feature_cost, D_A, D_B, gamma, eps,
                             sinkhorn_maxiter=50, fgw_maxiter=50,
                             tol=1e-4, damping=0.5):
    """
    Compute a stable entropic FGW coupling by fixed-point linearization.

    The coupling is intentionally solved without autograd. The final FGW loss
    is evaluated with this fixed coupling, which follows the envelope-theorem
    treatment commonly used for optimal-transport losses and avoids retaining
    a large graph through all Sinkhorn iterations.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if fgw_maxiter < 1:
        raise ValueError("fgw_maxiter must be at least 1")
    if not 0.0 < damping <= 1.0:
        raise ValueError("damping must be in (0, 1]")

    with torch.no_grad():
        T = a.unsqueeze(1) * b.unsqueeze(0)
        detached_feature = feature_cost.detach()
        detached_D_A = D_A.detach()
        detached_D_B = D_B.detach()
        for _ in range(fgw_maxiter):
            structural_cost = fgw_structural_cost(
                detached_D_A, detached_D_B, T, a, b
            )
            # The factor 2 is the gradient of the quadratic GW term with
            # respect to the transport plan.
            linearized_cost = (
                (1.0 - gamma) * detached_feature
                + 2.0 * gamma * structural_cost
            )
            linearized_cost = torch.nan_to_num(
                linearized_cost, nan=1e4, posinf=1e4, neginf=0.0
            ).clamp(min=0.0, max=1e4)
            T_new = robust_log_sinkhorn(
                a, b, linearized_cost, eps, sinkhorn_maxiter
            )
            T_next = (1.0 - damping) * T + damping * T_new
            if (T_next - T).abs().max().item() < tol:
                T = T_next
                break
            T = T_next

        T = project_coupling(T.clamp_min(0.0), a, b)
        T = T / T.sum().clamp_min(1e-16)
        return T


def safe_mean(tensor):
    if tensor.numel() == 0:
        return float("nan")
    m = tensor.mean()
    return float(m.detach().cpu()) if torch.isfinite(m) else float("nan")


class FusedGeometricPrototypeAlignment(nn.Module):
    """
    Stable prototype-level FGW alignment:
      - normalizes prototypes and computes the alignment in float32;
      - lets both feature and structural costs update the transport plan;
      - uses a damped, fixed-iteration Sinkhorn approximation;
      - returns a finite non-negative transport cost for AMP training.
    """

    def __init__(self,
                 num_classes: int,
                 feat_dim: int,
                 momentum: float = 0.9,
                 alpha: float = 0.5,
                 sinkhorn_eps: float = 0.3,
                 sinkhorn_maxiter: int = 50,
                 lambda_vv: float = 1.0,
                 lambda_tv: float = 0.5,
                 fallback_penalty: float = 1e2,
                 fgw_maxiter: int = 50,
                 fgw_tol: float = 1e-4,
                 fgw_damping: float = 0.5):
        super().__init__()
        assert num_classes > 0 and feat_dim > 0
        self.num_classes = int(num_classes)
        self.feat_dim = int(feat_dim)
        self.momentum = float(momentum)
        self.alpha = float(alpha)
        self.sinkhorn_eps = float(sinkhorn_eps)
        self.sinkhorn_maxiter = int(sinkhorn_maxiter)
        self.lambda_vv = float(lambda_vv)
        self.lambda_tv = float(lambda_tv)
        self.fallback_penalty = float(fallback_penalty)
        self.fgw_maxiter = int(fgw_maxiter)
        self.fgw_tol = float(fgw_tol)
        self.fgw_damping = float(fgw_damping)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha/gamma must be in [0, 1]")
        if self.sinkhorn_eps <= 0.0:
            raise ValueError("sinkhorn_eps must be positive")

        # fixed-size prototype buffers
        self.register_buffer("proto_rgb", torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer("proto_ni", torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer("proto_ti", torch.zeros(self.num_classes, self.feat_dim))
        self.register_buffer("proto_valid", torch.zeros(self.num_classes, dtype=torch.bool))
        self.register_buffer("proto_counts", torch.zeros(self.num_classes, dtype=torch.long))

    @staticmethod
    def _squeeze_feat(x):
        if x is None:
            return None
        if x.dim() == 3 and x.size(1) == 1:
            return x.squeeze(1)
        return x

    @torch.no_grad()
    def _ema_update_buffer(self, proto_buf: torch.Tensor, feats: torch.Tensor, labels: torch.Tensor):
        """
        Update fixed-size proto buffer with EMA. Ensure stored prototypes are normalized.
        """
        if feats is None or feats.numel() == 0:
            return
        feats = F.normalize(feats, dim=1)
        uniq = labels.unique()
        for c in uniq:
            c_int = int(c.item())
            if c_int < 0 or c_int >= self.num_classes:
                continue
            mask = (labels == c)
            if mask.sum().item() == 0:
                continue
            mean_feat = feats[mask].mean(dim=0)
            if not self.proto_valid[c_int]:
                proto_buf[c_int].copy_(mean_feat)
                self.proto_valid[c_int] = True
            else:
                proto_buf[c_int].mul_(self.momentum).add_(mean_feat * (1.0 - self.momentum))
            # normalize row to unit norm
            proto_buf[c_int].div_(proto_buf[c_int].norm(p=2).clamp_min(1e-8))
            self.proto_counts[c_int] += int(mask.sum().item())

    @staticmethod
    def _batch_class_prototypes(feats: torch.Tensor, labels: torch.Tensor):
        """
        Return dict: class_id -> normalized mean prototype (D,)
        """
        res = {}
        if feats is None or feats.numel() == 0:
            return res, []
        uniq = labels.unique()
        for c in uniq:
            mask = (labels == c)
            if mask.sum().item() == 0:
                continue
            mean_feat = feats[mask].mean(dim=0)
            mean_feat = F.normalize(mean_feat.unsqueeze(0), dim=1).squeeze(0)  # enforce L2 norm
            res[int(c.item())] = mean_feat
        cls_list = sorted(res.keys())
        return res, cls_list

    @torch.cuda.amp.autocast(enabled=False)
    def _fgw_pair(self, protoA: torch.Tensor, protoB: torch.Tensor, tag: str):
        """
        Generic FGW between protoA (nA,D) and protoB (nB,D). Both are expected normalized.
        Returns scalar loss (finite, float32).
        """
        device = protoA.device
        nA = protoA.size(0)
        nB = protoB.size(0)
        if nA < 2 or nB < 2:
            return torch.tensor(0.0, device=device, dtype=torch.float32)

        # Use float32 for the transport solve even when the outer model uses AMP.
        protoA = F.normalize(protoA.float(), dim=1)
        protoB = F.normalize(protoB.float(), dim=1)

        C_feat = pairwise_squared(protoA, protoB)
        D_A = pairwise_squared(protoA).clamp(min=0.0, max=4.0)
        D_B = pairwise_squared(protoB).clamp(min=0.0, max=4.0)
        a = torch.full(
            (nA,), 1.0 / nA, device=device, dtype=protoA.dtype
        )
        b = torch.full(
            (nB,), 1.0 / nB, device=device, dtype=protoB.dtype
        )

        T = structure_aware_sinkhorn(
            a, b, C_feat, D_A, D_B, self.alpha, self.sinkhorn_eps,
            sinkhorn_maxiter=self.sinkhorn_maxiter,
            fgw_maxiter=self.fgw_maxiter,
            tol=self.fgw_tol,
            damping=self.fgw_damping,
        )

        feat_cost = (T * C_feat).sum()
        structural_matrix = fgw_structural_cost(D_A, D_B, T, a, b)
        struct_cost = (T * structural_matrix).sum()
        loss = (1.0 - self.alpha) * feat_cost + self.alpha * struct_cost

        if (not torch.isfinite(loss)) or loss.detach().abs().item() > 1e4:
            logger.error(
                f"[FGW-{tag}] invalid loss; using differentiable feature "
                f"fallback. feat_mean={safe_mean(C_feat):.6f}, "
                f"feat_cost={safe_mean(feat_cost):.6f}, "
                f"struct_cost={safe_mean(struct_cost):.6f}"
            )
            fallback = torch.diagonal(C_feat).mean() if nA == nB else C_feat.mean()
            loss = torch.nan_to_num(
                fallback, nan=self.fallback_penalty,
                posinf=self.fallback_penalty, neginf=0.0
            )

        return loss.clamp(min=0.0, max=1e4).to(dtype=torch.float32)

    def _fgw_class2class_batch(self, batch_protos_A: dict, batch_protos_B: dict, tag: str):
        setA = set(batch_protos_A.keys())
        setB = set(batch_protos_B.keys())
        inter = sorted(list(setA.intersection(setB)))
        if len(inter) < 2:
            # safe zero
            device = next(iter(batch_protos_A.values())).device if batch_protos_A else torch.device("cpu")
            return torch.tensor(0.0, device=device, dtype=torch.float32)
        protoA = torch.stack([batch_protos_A[c] for c in inter], dim=0)  # (k,D)
        protoB = torch.stack([batch_protos_B[c] for c in inter], dim=0)
        return self._fgw_pair(protoA, protoB, tag)

    def _fgw_text2visual(self, batch_text_protos: dict, proto_buf: torch.Tensor, tag: str):
        valid_cls = [c for c in batch_text_protos.keys() if self.proto_valid[c]]
        if len(valid_cls) < 1:
            return torch.tensor(0.0, device=proto_buf.device, dtype=torch.float32)
        text_list = []
        vis_list = []
        for c in sorted(valid_cls):
            text_list.append(batch_text_protos[c])       # already normalized in _batch_class_prototypes
            vis_list.append(proto_buf[c].detach())       # detached to prevent visual updates
        text_proto = torch.stack(text_list, dim=0)
        vis_proto = torch.stack(vis_list, dim=0)
        # Use the same fused feature/structure objective as the visual pairs;
        # the detached EMA side prevents this term from updating visual features.
        return self._fgw_pair(text_proto, vis_proto, tag)

    def forward(self,
                RGB_global,
                NI_global,
                TI_global,
                RGB_t_global,
                NI_t_global,
                TI_t_global,
                labels,
                RGB_tv_global=None,
                NI_tv_global=None,
                TI_tv_global=None):
        device = labels.device
        # squeeze shapes if (B,1,D)
        RGB_global = self._squeeze_feat(RGB_global).to(device)
        NI_global = self._squeeze_feat(NI_global).to(device)
        TI_global = self._squeeze_feat(TI_global).to(device)
        RGB_t_global = self._squeeze_feat(RGB_t_global).to(device)
        NI_t_global = self._squeeze_feat(NI_t_global).to(device)
        TI_t_global = self._squeeze_feat(TI_t_global).to(device)
        RGB_tv_global = (
            RGB_global if RGB_tv_global is None
            else self._squeeze_feat(RGB_tv_global).to(device)
        )
        NI_tv_global = (
            NI_global if NI_tv_global is None
            else self._squeeze_feat(NI_tv_global).to(device)
        )
        TI_tv_global = (
            TI_global if TI_tv_global is None
            else self._squeeze_feat(TI_tv_global).to(device)
        )

        B = labels.size(0)
        if B == 0:
            return torch.tensor(0.0, device=device, dtype=torch.float32), None

        # Batch-level class prototypes (normalized)
        rgb_batch_protos, _ = self._batch_class_prototypes(RGB_global, labels)
        ni_batch_protos, _ = self._batch_class_prototypes(NI_global, labels)
        ti_batch_protos, _ = self._batch_class_prototypes(TI_global, labels)

        # Text batch-level per-class prototypes (normalized)
        rgb_text_protos, _ = self._batch_class_prototypes(RGB_t_global, labels)
        ni_text_protos, _ = self._batch_class_prototypes(NI_t_global, labels)
        ti_text_protos, _ = self._batch_class_prototypes(TI_t_global, labels)

        # Text-visual FGPA uses CLIP-space visual prototypes. The buffers keep
        # their existing keys; only their representation semantics change.
        with torch.no_grad():
            if RGB_tv_global is not None:
                self._ema_update_buffer(self.proto_rgb, RGB_tv_global, labels)
            if NI_tv_global is not None:
                self._ema_update_buffer(self.proto_ni, NI_tv_global, labels)
            if TI_tv_global is not None:
                self._ema_update_buffer(self.proto_ti, TI_tv_global, labels)

        # Visual-Visual FGW (class-class on batch prototypes)
        loss_vv = torch.tensor(0.0, device=device, dtype=torch.float32)
        try:
            loss_vv = loss_vv + self._fgw_class2class_batch(rgb_batch_protos, ni_batch_protos, "RGB-NI")
            loss_vv = loss_vv + self._fgw_class2class_batch(rgb_batch_protos, ti_batch_protos, "RGB-TI")
            loss_vv = loss_vv + self._fgw_class2class_batch(ni_batch_protos, ti_batch_protos, "NI-TI")
        except Exception as e:
            logger.exception(f"Exception in visual-visual FGW: {e}")
            loss_vv = torch.tensor(self.fallback_penalty, device=device, dtype=torch.float32)

        # Text -> Visual FGW
        loss_tv = torch.tensor(0.0, device=device, dtype=torch.float32)
        try:
            loss_tv = loss_tv + self._fgw_text2visual(rgb_text_protos, self.proto_rgb, "T-RGB")
            loss_tv = loss_tv + self._fgw_text2visual(ni_text_protos, self.proto_ni, "T-NI")
            loss_tv = loss_tv + self._fgw_text2visual(ti_text_protos, self.proto_ti, "T-TI")
        except Exception as e:
            logger.exception(f"Exception in text->visual FGW: {e}")
            loss_tv = torch.tensor(self.fallback_penalty, device=device, dtype=torch.float32)

        total_loss = self.lambda_vv * loss_vv + self.lambda_tv * loss_tv

        # The two FGW terms are non-negative; keep the aggregate bounded for AMP.
        total_loss_clamped = total_loss.clamp(min=0.0, max=1e4).to(dtype=torch.float32)

        return total_loss_clamped
