"""CPU check: compare batched pooled fits with individual output derivatives on tiny Qwen3."""

import torch
from diagonal_attention import _DIAG_ATTN_NAME, attention_impl_mode
from fit.fast_slow_jlens import compute_uniform_window_jacobian
from fit.omega_jlens import compute_omega_window_jacobians
from fit.pooled import capture, pooled
from transformers import Qwen3Config, Qwen3ForCausalLM
from workspace_lens.lrp import apply_lrp_rules, lrp_rule_config_for_mode

torch.manual_seed(0)
config = Qwen3Config(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=24,
    head_dim=8,
    num_hidden_layers=3,
    num_attention_heads=2,
    num_key_value_heads=1,
)
model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
ids = torch.randint(32, (2, 20))
actual = pooled(model, ids, [1], rows=3)
with apply_lrp_rules(model, lrp_rule_config_for_mode("rlens")):
    target, sites = capture(model, ids, [1], 2)
    for row in range(config.hidden_size):
        ordered = [sites[1, name] for name in ("resid", "mlp", "attn")]
        grad = torch.autograd.grad(target[:, 16:-1, row].sum(), ordered, retain_graph=True)
        resid, mlp, attn = [g[:, 16:-1].mean((0, 1)) for g in grad]
        torch.testing.assert_close(actual["resid_pooled"][1][row], resid)
        torch.testing.assert_close(actual["wide_pooled"][1][row], torch.cat([mlp, attn]))
print("All 16 rows match: residual, MLP, attention; two windows, partial last batch.")

positions = torch.arange(16, 19)
with attention_impl_mode(model, "eager"):
    total, _ = compute_uniform_window_jacobian(model, ids[:1], [1], positions, 3)
    real, _, _ = compute_omega_window_jacobians(model, ids[:1], [1], positions, [("zero", 0.0, False)], 3)
    torch.testing.assert_close(total[1], real["zero"][1])
    target, sites = capture(model, ids[:1], [1], 1)
    diagonal = torch.stack(
        [torch.autograd.grad(target[0, i, 0], sites[1, "resid"], retain_graph=True)[0][0, i] for i in positions]
    ).mean(0)
with attention_impl_mode(model, _DIAG_ATTN_NAME):
    fast, _ = compute_uniform_window_jacobian(model, ids[:1], [1], positions, 3)
    torch.testing.assert_close(fast[1][0], diagonal)
print("Zero frequency matches total; same-position derivative matches fast row 0.")
