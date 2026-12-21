"""Per-hook subspace basis builders and vectorized batched concept-swap edits."""

from __future__ import annotations

import torch

KNOWN_EDIT_RULES = (
    "legacy_pinv",
    "positive_pinv",
    "positive_qr",
    "sign_guarded",
    "pos_sign_guarded",
    "microlens_swap",
)

KNOWN_POSITION_MASKS = ("all", "user_only", "user_ramp32")


def decode_step_gain(position_mask: str, step: int) -> float:
    """Return scalar edit gain for decode step >= 1 under a position mask."""
    if position_mask == "all":
        return 1.0
    if position_mask == "user_only":
        return 0.0
    if position_mask == "user_ramp32":
        return min(1.0, max(0.0, float(step)) / 32.0)
    raise ValueError(f"Unknown position_mask: {position_mask!r}")


def user_token_mask(rendered: str, user_text: str, tok) -> list[float]:
    """Return per-token 1.0/0.0 mask selecting only `user_text` inside a rendered chat prompt."""
    start = rendered.rfind(user_text)
    if start < 0:
        raise ValueError("user_text not found in rendered prompt")
    end = start + len(user_text)
    enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    mask = [1.0 if (e > start and s < end) else 0.0 for s, e in enc["offset_mapping"]]
    if not any(mask):
        raise ValueError("user_token_mask matched zero tokens")
    return mask


def strip_rule_suffix(name: str) -> tuple[str, str | None]:
    for r in KNOWN_EDIT_RULES:
        suf = f"__{r}"
        if name.endswith(suf):
            return name[: -len(suf)], r
    return name, None


def rule_of(name: str, default_rule: str) -> str:
    _, r = strip_rule_suffix(name)
    return r if r is not None else default_rule


def base_lens(name: str) -> str:
    core, _ = strip_rule_suffix(name)
    return core.split("@")[0].split(":")[0]


def part_of(name: str) -> str | None:
    core, _ = strip_rule_suffix(name)
    return core.split("@")[1].split(":")[0] if "@" in core else None


def build_part_basis(V_part: torch.Tensor, ns: int) -> dict[str, torch.Tensor]:
    """Compute exact per-hook pseudoinverse and orthonormal source subspace."""
    Vf = V_part.double()
    P = torch.linalg.pinv(Vf).T.float()  # [width, K], satisfies Vf.T @ P == I_K
    V_src = Vf[:, :ns]
    u, s, _ = torch.linalg.svd(V_src, full_matrices=False)
    keep = s > (1e-6 * s[0] if s.numel() and s[0] > 0 else 0.0)
    Q_src = u[:, keep].float()
    src_norms = V_src.norm(dim=0, keepdim=True).clamp_min(1e-12)
    src_mean = (V_src / src_norms).sum(dim=1)
    v_src_dir = (src_mean / src_mean.norm().clamp_min(1e-12)).float()
    v_tgt = Vf[:, ns]
    v_tgt_dir = (v_tgt / v_tgt.norm().clamp_min(1e-12)).float()
    return {
        "V": Vf.float(),
        "P": P,
        "Q_src": Q_src,
        "v_src_dir": v_src_dir,
        "v_tgt_dir": v_tgt_dir,
    }


def compute_edit_delta(
    x: torch.Tensor,
    part_basis: dict[str, torch.Tensor],
    ns: int,
    *,
    add: bool,
    remove: bool,
    rule: str = "legacy_pinv",
    latch: bool = False,
    alphas: torch.Tensor | None = None,
    norm_cap: float | None = None,
    mean_h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute coordinate-swap delta for activations x [..., width] (supports optional residual centering)."""
    xf = x.float()
    if mean_h is not None:
        xf = xf - mean_h.float()
    if rule == "positive_qr":
        Q_src = part_basis["Q_src"]
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        src_score = xf @ v_src_dir
        gate = src_score > 0
        if latch:
            gate = gate & (src_score > (xf @ v_tgt_dir))
        proj_c = xf @ Q_src
        proj_src = proj_c @ Q_src.T
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - proj_src
        if add:
            delta = delta + proj_c.norm(dim=-1, keepdim=True) * v_tgt_dir
        delta = delta * gate.unsqueeze(-1).to(xf.dtype)
    elif rule == "sign_guarded":
        # Wang & Reid (2026): x_G = x + |x^T a|(b - a)
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        mag = (xf @ v_src_dir).abs().unsqueeze(-1)
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - mag * v_src_dir
        if add:
            delta = delta + mag * v_tgt_dir
    elif rule == "pos_sign_guarded":
        # Multi-layer residual-safe sign-guarded edit: clamp negative reads to 0.
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        mag = (xf @ v_src_dir).clamp_min(0.0).unsqueeze(-1)
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - mag * v_src_dir
        if add:
            delta = delta + mag * v_tgt_dir
    elif rule == "microlens_swap":
        # Zahedi, Zhu & Wu (2026): h' = h - (h . a) a + s |h . a| b
        v_src_dir = part_basis["v_src_dir"]
        v_tgt_dir = part_basis["v_tgt_dir"]
        proj = (xf @ v_src_dir).unsqueeze(-1)
        delta = torch.zeros_like(xf)
        if remove:
            delta = delta - proj * v_src_dir
        if add:
            delta = delta + proj.abs() * v_tgt_dir
    elif rule == "positive_pinv":
        V, P = part_basis["V"], part_basis["P"]
        c = xf @ P
        c_src = c[..., :ns]
        src_sum = c_src.sum(-1, keepdim=True)
        gate = src_sum > 0
        if latch:
            gate = gate & (src_sum > c[..., ns : ns + 1])
        c_pos = c_src.clamp_min(0)
        d = torch.zeros_like(c)
        if remove:
            d[..., :ns] = -c_pos
        if add:
            d[..., ns] = c_pos.sum(-1)
        delta = (d @ V.T) * gate.to(xf.dtype)
    elif rule == "legacy_pinv":
        V, P = part_basis["V"], part_basis["P"]
        c = xf @ P
        d = torch.zeros_like(c)
        if remove:
            d[..., :ns] = -c[..., :ns]
        if add:
            d[..., ns] = c[..., :ns].sum(-1)
        delta = d @ V.T
    else:
        raise ValueError(f"Unknown edit rule: {rule!r}")

    if alphas is not None:
        a = alphas
        while a.ndim < delta.ndim:
            a = a.unsqueeze(-1)
        delta = a * delta
    if norm_cap is not None:
        max_norm = norm_cap * x.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        d_norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        delta = delta * (max_norm / d_norm).clamp_max(1.0)
    return delta


class FusedLegacyPinvContext:
    """Vectorized low-rank bmm hook context for rule='legacy_pinv' (0.00e+00 diff vs compute_edit_delta)."""

    def __init__(
        self,
        row_meta: list[tuple[object, float]],
        group_specs: dict[object, tuple[dict, int, bool, bool]],
        layers: list[int],
        keys: tuple[str, ...],
        dev: torch.device,
        mean_h: dict[int, torch.Tensor] | None = None,
    ):
        B = len(row_meta)
        k_max = max((group_specs[gkey][1] for gkey, _ in row_meta if gkey is not None), default=1)
        self.layers = layers
        self.keys = keys
        self.mean_h = mean_h
        self.pos_gain: torch.Tensor | float | None = None
        self.A: dict[int, dict[str, torch.Tensor]] = {}
        self.B_T: dict[int, dict[str, torch.Tensor]] = {}

        for l in layers:
            self.A[l] = {}
            self.B_T[l] = {}
            for key in keys:
                first_pb = next(iter(group_specs.values()))[0][l][key]
                width = first_pb["V"].shape[0]
                A_all = torch.zeros((B, width, k_max), device=dev, dtype=torch.float32)
                B_all = torch.zeros((B, width, k_max), device=dev, dtype=torch.float32)
                cache_g: dict[object, tuple[torch.Tensor, torch.Tensor]] = {}
                for r, (gkey, alpha) in enumerate(row_meta):
                    if gkey is None or alpha == 0.0:
                        continue
                    if gkey not in cache_g:
                        basis, ns, add, remove = group_specs[gkey]
                        pb = basis[l][key]
                        A_g = pb["P"][:, :ns]
                        B_g = torch.zeros_like(A_g)
                        if remove:
                            B_g = B_g - pb["V"][:, :ns]
                        if add:
                            B_g = B_g + pb["V"][:, ns : ns + 1]
                        cache_g[gkey] = (A_g, B_g)
                    A_g, B_g = cache_g[gkey]
                    ns_r = A_g.shape[1]
                    A_all[r, :, :ns_r] = A_g
                    B_all[r, :, :ns_r] = float(alpha) * B_g
                self.A[l][key] = A_all
                self.B_T[l][key] = B_all.transpose(1, 2).contiguous()

    def apply(self, x: torch.Tensor, layer: int, key: str) -> torch.Tensor:
        if isinstance(self.pos_gain, (int, float)) and self.pos_gain == 0.0:
            return x
        xf = x.float()
        if self.mean_h is not None and key == "resid":
            xf = xf - self.mean_h[layer].float()
        h = torch.bmm(xf, self.A[layer][key])
        delta = torch.bmm(h, self.B_T[layer][key])
        if self.pos_gain is not None:
            delta = delta * self.pos_gain
        return x + delta.to(x.dtype)

    def compact(self, keep_t: torch.Tensor) -> None:
        for l in self.layers:
            for key in self.keys:
                self.A[l][key] = self.A[l][key].index_select(0, keep_t)
                self.B_T[l][key] = self.B_T[l][key].index_select(0, keep_t)


FUSED_RANK1_RULES = ("sign_guarded", "pos_sign_guarded", "microlens_swap")


class FusedRank1Context:
    """Vectorized rank-1 bmm hook context for sign_guarded / pos_sign_guarded / microlens_swap (~3x faster than Python loop)."""

    def __init__(
        self,
        row_meta: list[tuple[object, float]],
        group_specs: dict[object, tuple[dict, int, bool, bool]],
        layers: list[int],
        keys: tuple[str, ...],
        dev: torch.device,
        *,
        rule: str,
        mean_h: dict[int, torch.Tensor] | None = None,
    ):
        assert rule in FUSED_RANK1_RULES, f"Unsupported fused rank-1 rule: {rule!r}"
        B = len(row_meta)
        self.layers = layers
        self.keys = keys
        self.rule = rule
        self.mean_h = mean_h
        self.pos_gain: torch.Tensor | float | None = None
        self.A: dict[int, dict[str, torch.Tensor]] = {}
        self.B_rem: dict[int, dict[str, torch.Tensor]] = {}
        self.B_add: dict[int, dict[str, torch.Tensor]] = {}
        self.B_sum: dict[int, dict[str, torch.Tensor]] = {}

        for l in layers:
            self.A[l], self.B_rem[l], self.B_add[l], self.B_sum[l] = {}, {}, {}, {}
            for key in keys:
                first_pb = next(iter(group_specs.values()))[0][l][key]
                width = first_pb["V"].shape[0]
                A_all = torch.zeros((B, width, 1), device=dev, dtype=torch.float32)
                B_rem_all = torch.zeros((B, 1, width), device=dev, dtype=torch.float32)
                B_add_all = torch.zeros((B, 1, width), device=dev, dtype=torch.float32)
                for r, (gkey, alpha) in enumerate(row_meta):
                    if gkey is None or alpha == 0.0:
                        continue
                    basis, _ns, add, remove = group_specs[gkey]
                    pb = basis[l][key]
                    a_dir = pb["v_src_dir"]
                    b_dir = pb["v_tgt_dir"]
                    A_all[r, :, 0] = a_dir
                    fa = float(alpha)
                    if remove:
                        B_rem_all[r, 0, :] = -fa * a_dir
                    if add:
                        B_add_all[r, 0, :] = fa * b_dir
                self.A[l][key] = A_all
                self.B_rem[l][key] = B_rem_all
                self.B_add[l][key] = B_add_all
                self.B_sum[l][key] = (B_rem_all + B_add_all).contiguous()

    def apply(self, x: torch.Tensor, layer: int, key: str) -> torch.Tensor:
        if isinstance(self.pos_gain, (int, float)) and self.pos_gain == 0.0:
            return x
        xf = x.float()
        if self.mean_h is not None and key == "resid":
            xf = xf - self.mean_h[layer].float()
        proj = torch.bmm(xf, self.A[layer][key])  # [B, T, 1]
        if self.rule == "sign_guarded":
            delta = torch.bmm(proj.abs(), self.B_sum[layer][key])
        elif self.rule == "pos_sign_guarded":
            delta = torch.bmm(proj.clamp_min(0.0), self.B_sum[layer][key])
        else:  # microlens_swap
            delta = torch.bmm(proj, self.B_rem[layer][key]) + torch.bmm(proj.abs(), self.B_add[layer][key])
        if self.pos_gain is not None:
            delta = delta * self.pos_gain
        return x + delta.to(x.dtype)

    def compact(self, keep_t: torch.Tensor) -> None:
        for l in self.layers:
            for key in self.keys:
                self.A[l][key] = self.A[l][key].index_select(0, keep_t)
                self.B_rem[l][key] = self.B_rem[l][key].index_select(0, keep_t)
                self.B_add[l][key] = self.B_add[l][key].index_select(0, keep_t)
                self.B_sum[l][key] = self.B_sum[l][key].index_select(0, keep_t)
