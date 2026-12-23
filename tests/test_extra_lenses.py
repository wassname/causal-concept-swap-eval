"""CPU unit tests for causal_concept_swap.editing + scripts/01_run_eval.py extra-lens rules and stability."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from causal_concept_swap import editing

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_eval_01", REPO / "scripts/01_run_eval.py")
LOCAL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LOCAL)


def test_package_and_runner_share_single_implementation():
    assert LOCAL.compute_edit_delta is editing.compute_edit_delta
    assert LOCAL.FusedLegacyPinvContext is editing.FusedLegacyPinvContext
    assert LOCAL.build_part_basis is editing.build_part_basis


def test_rule_and_name_parsing():
    assert editing.base_lens("jpp") == "jpp"
    assert editing.rule_of("jpp", "legacy_pinv") == "legacy_pinv"
    assert editing.base_lens("jpp__sign_guarded") == "jpp"
    assert editing.rule_of("jpp__sign_guarded", "legacy_pinv") == "sign_guarded"
    assert editing.base_lens("gain_uc_jpp__pos_sign_guarded") == "gain_uc_jpp"
    assert editing.rule_of("gain_uc_jpp__pos_sign_guarded", "legacy_pinv") == "pos_sign_guarded"
    assert editing.part_of("wide_pooled@attn__microlens_swap") == "attn"
    assert editing.base_lens("wide_pooled@attn__microlens_swap") == "wide_pooled"
    assert editing.rule_of("wide_pooled@attn__microlens_swap", "legacy_pinv") == "microlens_swap"


def test_sign_guarded_pos_sign_guarded_and_microlens_swap():
    d = 32
    a = torch.zeros(d)
    a[0] = 1.0
    b = torch.zeros(d)
    b[1] = 1.0
    pb = editing.build_part_basis(torch.stack([a, b], dim=1), ns=1)

    x = torch.zeros(1, 2, d)
    x[0, 0, 0] = 3.0
    x[0, 1, 0] = -2.0

    # sign_guarded: x + |x^T a| (b - a)
    d_sg = editing.compute_edit_delta(x, pb, ns=1, add=True, remove=True, rule="sign_guarded")
    assert torch.allclose(d_sg[0, 0], 3.0 * (b - a), atol=1e-6)
    assert torch.allclose(d_sg[0, 1], 2.0 * (b - a), atol=1e-6)

    # microlens_swap: h - (h . a) a + |h . a| b
    d_ml = editing.compute_edit_delta(x, pb, ns=1, add=True, remove=True, rule="microlens_swap")
    assert torch.allclose(d_ml[0, 0], -3.0 * a + 3.0 * b, atol=1e-6)
    assert torch.allclose(d_ml[0, 1], +2.0 * a + 2.0 * b, atol=1e-6)

    # pos_sign_guarded stays bounded across 15 stacked residual layers where sign_guarded explodes
    d_psg = editing.compute_edit_delta(x, pb, ns=1, add=True, remove=True, rule="pos_sign_guarded")
    assert torch.allclose(d_psg[0, 0], 3.0 * (b - a), atol=1e-6)
    assert torch.allclose(d_psg[0, 1], torch.zeros(d), atol=1e-6)

    alpha = torch.tensor([1.4142])
    h_sg = (3.0 * a)[None, None, :].clone()
    h_psg = (3.0 * a)[None, None, :].clone()
    for _ in range(15):
        h_sg = h_sg + editing.compute_edit_delta(h_sg, pb, ns=1, add=True, remove=True, rule="sign_guarded", alphas=alpha)
        h_psg = h_psg + editing.compute_edit_delta(h_psg, pb, ns=1, add=True, remove=True, rule="pos_sign_guarded", alphas=alpha)
    assert h_sg.norm().item() > 1e5
    assert h_psg.norm().item() < 10.0


def test_centered_fused_matches_compute_edit_delta():
    g = torch.Generator().manual_seed(7)
    d = 40
    pb = editing.build_part_basis(torch.randn(d, 3, generator=g), ns=2)
    mean_h = torch.randn(d, generator=g) * 5.0
    x = torch.randn(2, 5, d, generator=g)

    basis = {14: {"resid": pb}}
    group_specs = {("itemA", "edit"): (basis, 2, True, True), ("itemA", "ctrl_only"): (basis, 2, False, True)}
    row_meta = [(("itemA", "edit"), 1.25), (("itemA", "ctrl_only"), 0.75)]
    ctx = editing.FusedLegacyPinvContext(row_meta, group_specs, [14], ("resid",), torch.device("cpu"), mean_h={14: mean_h})

    out_fused = ctx.apply(x, 14, "resid")
    ref0 = editing.compute_edit_delta(
        x[0:1], pb, 2, add=True, remove=True, rule="legacy_pinv", alphas=torch.tensor([1.25]), mean_h=mean_h
    )
    ref1 = editing.compute_edit_delta(
        x[1:2], pb, 2, add=False, remove=True, rule="legacy_pinv", alphas=torch.tensor([0.75]), mean_h=mean_h
    )
    assert torch.allclose(out_fused, x + torch.cat([ref0, ref1], dim=0), atol=1e-5)


def test_fused_rank1_exact_parity_and_compaction():
    g = torch.Generator().manual_seed(13)
    d = 48
    pb0 = editing.build_part_basis(torch.randn(d, 4, generator=g), ns=3)
    pb1 = editing.build_part_basis(torch.randn(d, 3, generator=g), ns=2)
    mean_h = torch.randn(d, generator=g) * 2.0
    group_specs = {
        ("a", "edit"): ({14: {"resid": pb0}}, 3, True, True),
        ("a", "ctrl_only"): ({14: {"resid": pb0}}, 3, False, True),
        ("b", "add_only"): ({14: {"resid": pb1}}, 2, True, False),
    }
    row_meta = [
        (("a", "edit"), 1.4142),
        (("a", "ctrl_only"), 0.7071),
        (("b", "add_only"), 2.0),
        (None, 0.0),
    ]
    x = torch.randn(len(row_meta), 6, d, generator=g)
    keep_t = torch.tensor([0, 2], dtype=torch.long)

    for rule in editing.FUSED_RANK1_RULES:
        ctx = editing.FusedRank1Context(
            row_meta, group_specs, [14], ("resid",), torch.device("cpu"), rule=rule, mean_h={14: mean_h}
        )
        out_fused = ctx.apply(x, 14, "resid")
        out_ref = x.clone()
        for r, (gk, alpha) in enumerate(row_meta):
            if gk is None or alpha == 0.0:
                continue
            basis, ns, add, remove = group_specs[gk]
            delta = editing.compute_edit_delta(
                x[r : r + 1], basis[14]["resid"], ns, add=add, remove=remove, rule=rule,
                alphas=torch.tensor([alpha]), mean_h=mean_h,
            )
            out_ref[r : r + 1] = x[r : r + 1] + delta
        assert torch.allclose(out_fused, out_ref, atol=1e-5), f"Parity failed for {rule}"

        ctx.compact(keep_t)
        out_c = ctx.apply(x.index_select(0, keep_t), 14, "resid")
        assert torch.allclose(out_c, out_ref.index_select(0, keep_t), atol=1e-5), f"Compact failed for {rule}"


def test_compact_cache_handles_standard_and_hybrid_linear_attention_layers():
    class StdLayer:
        def __init__(self, k):
            self.k = k

        def batch_select_indices(self, keep_t):
            self.k = self.k.index_select(0, keep_t)

    class LinearAttnLayer:
        def __init__(self, conv_states, recurrent_states):
            self.conv_states = conv_states
            self.recurrent_states = recurrent_states

    class FakeHybridCache:
        def __init__(self, layers):
            self.layers = layers

    keep = torch.tensor([0, 2], dtype=torch.long)
    std = StdLayer(torch.arange(12).reshape(4, 3))
    lin_dict = LinearAttnLayer(
        conv_states={0: torch.arange(16).reshape(4, 4)},
        recurrent_states={0: torch.arange(20).reshape(4, 5)},
    )
    lin_list = LinearAttnLayer(
        conv_states=[torch.arange(8).reshape(4, 2), None],
        recurrent_states=[torch.arange(12).reshape(4, 3)],
    )
    cache = FakeHybridCache([std, lin_dict, lin_list])
    LOCAL.compact_cache(cache, keep)

    assert torch.equal(std.k, torch.tensor([[0, 1, 2], [6, 7, 8]]))
    assert torch.equal(lin_dict.conv_states[0], torch.tensor([[0, 1, 2, 3], [8, 9, 10, 11]]))
    assert torch.equal(lin_dict.recurrent_states[0], torch.tensor([[0, 1, 2, 3, 4], [10, 11, 12, 13, 14]]))
    assert torch.equal(lin_list.conv_states[0], torch.tensor([[0, 1], [4, 5]]))
    assert lin_list.conv_states[1] is None
    assert torch.equal(lin_list.recurrent_states[0], torch.tensor([[0, 1, 2], [6, 7, 8]]))


def test_position_mask_helpers_and_fused_pos_gain():
    assert editing.decode_step_gain("all", 1) == 1.0
    assert editing.decode_step_gain("user_only", 1) == 0.0
    assert editing.decode_step_gain("user_ramp32", 0) == 0.0
    assert editing.decode_step_gain("user_ramp32", 16) == 0.5
    assert editing.decode_step_gain("user_ramp32", 32) == 1.0
    assert editing.decode_step_gain("user_ramp32", 64) == 1.0

    class MockTok:
        def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=True):
            assert not add_special_tokens and return_offsets_mapping
            # Split into fixed spans: header | user | footer
            u_start = text.index("Hello")
            u_end = u_start + len("Hello world")
            spans = [(0, u_start), (u_start, u_start + 5), (u_start + 5, u_end), (u_end, len(text))]
            return {"input_ids": [1, 2, 3, 4], "offset_mapping": spans}

    rendered = "<|im_start|>user\nHello world<|im_end|>\n<|im_start|>assistant\n<think>\n"
    assert editing.user_token_mask(rendered, "Hello world", MockTok()) == [0.0, 1.0, 1.0, 0.0]

    g = torch.Generator().manual_seed(99)
    d = 32
    pb = editing.build_part_basis(torch.randn(d, 3, generator=g), ns=2)
    group_specs = {("a", "edit"): ({14: {"resid": pb}}, 2, True, True)}
    row_meta = [(("a", "edit"), 1.5), (("a", "edit"), 1.0)]
    x = torch.randn(2, 4, d, generator=g)
    mask = torch.tensor([[[0.0], [1.0], [1.0], [0.0]], [[1.0], [0.0], [0.5], [0.0]]])

    for ctx in (
        editing.FusedLegacyPinvContext(row_meta, group_specs, [14], ("resid",), torch.device("cpu")),
        editing.FusedRank1Context(row_meta, group_specs, [14], ("resid",), torch.device("cpu"), rule="pos_sign_guarded"),
    ):
        full = ctx.apply(x, 14, "resid")
        delta = full - x

        ctx.pos_gain = mask
        masked = ctx.apply(x, 14, "resid")
        assert torch.allclose(masked, x + delta * mask, atol=1e-5)

        ctx.pos_gain = 0.0
        assert torch.equal(ctx.apply(x, 14, "resid"), x)

        ctx.pos_gain = 0.25
        assert torch.allclose(ctx.apply(x, 14, "resid"), x + 0.25 * delta, atol=1e-5)


def test_rollout_model_label_and_layer_override():
    from causal_concept_swap.rollout import LAYERS, LensBundle, resolve_model_label

    assert resolve_model_label("/hf/hub/models--Qwen--Qwen3.5-4B/snapshots/abc123") == "Qwen/Qwen3.5-4B"
    assert resolve_model_label("/tmp/custom-model") == "custom-model"
    assert LensBundle.layers_for(None, "self_lens", [16]) == [16]
    assert LensBundle.layers_for(None, "gain_uc_jpp__pos_sign_guarded", {"gain_uc_jpp": [15, 20]}) == [15, 20]
    assert LensBundle.layers_for(None, "jpp", None) == LAYERS


def test_v_proj_kv_value_hook_prefix_mask_and_fused_parity(tmp_path):
    from contextlib import ExitStack

    from transformers import Qwen3Config, Qwen3ForCausalLM

    from causal_concept_swap.rollout import (
        CompactHookContext,
        LensBundle,
        RolloutRunner,
    )

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=24, head_dim=8,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    v_width = model.model.layers[1].self_attn.v_proj.out_features
    bundle_path = tmp_path / "kv_bundle.pt"
    torch.save(
        {
            "meta": {"mv_lens": {"space": "v_proj"}},
            "mv_lens": {1: torch.randn(cfg.hidden_size, v_width)},
        },
        bundle_path,
    )

    class TinyTok:
        def convert_tokens_to_ids(self, _s):
            return 0

        def encode(self, _s, add_special_tokens=False):
            return [1]

    plan = {"layers": [1], "edit_rule": "pos_sign_guarded", "n_samples": 1}
    bundle = LensBundle(model, torch.device("cpu"), bundle_path)
    assert bundle.space_of("mv_lens") == "v_proj"
    runner = RolloutRunner(
        model, TinyTok(), bundle, plan, dev=torch.device("cpu"),
        max_batch_rows=4, compact_every=4, position_mask="user_only",
    )
    basis = bundle.build_basis_gpu("mv_lens__pos_sign_guarded", [2, 3], 4, raw_layers=[1], model_layers=model.model.layers)
    group_specs = {("p", "edit"): (basis, 2, True, True)}
    row_meta = [(("p", "edit"), 1.5)]
    ids = torch.tensor([[5, 6, 7, 8]])
    mask = torch.tensor([[[0.0], [1.0], [1.0], [0.0]]])

    with torch.inference_mode():
        base_out = model(input_ids=ids, use_cache=True)
        fused_ctx = runner._build_hook_ctx("mv_lens__pos_sign_guarded", row_meta, group_specs)
        fused_ctx.pos_gain = mask
        with ExitStack() as st:
            runner.register_hooks(st, "mv_lens__pos_sign_guarded", fused_ctx)
            fused_out = model(input_ids=ids, use_cache=True)

        ref_ctx = CompactHookContext(row_meta, group_specs, torch.device("cpu"))
        ref_ctx.pos_gain = mask
        with ExitStack() as st:
            runner.register_hooks(st, "mv_lens__pos_sign_guarded", ref_ctx)
            ref_out = model(input_ids=ids, use_cache=True)

    assert torch.allclose(fused_out.logits, ref_out.logits, atol=1e-5)
    assert not torch.allclose(fused_out.logits[:, -1], base_out.logits[:, -1], atol=1e-5)
    # Unmasked token 0 in KV-cache V must remain untouched while masked tokens 1..2 change
    v_base = base_out.past_key_values.layers[1].values
    v_fused = fused_out.past_key_values.layers[1].values
    assert torch.allclose(v_fused[:, :, 0, :], v_base[:, :, 0, :], atol=1e-6)
    assert not torch.allclose(v_fused[:, :, 1:3, :], v_base[:, :, 1:3, :], atol=1e-5)


def test_kv_proj_and_q_proj_hooks_and_meta_layers(tmp_path):
    from contextlib import ExitStack

    from transformers import Qwen3Config, Qwen3ForCausalLM

    from causal_concept_swap.rollout import (
        CompactHookContext,
        LensBundle,
        RolloutRunner,
    )

    torch.manual_seed(1)
    cfg = Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=24, head_dim=8,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    q_w = model.model.layers[1].self_attn.q_proj.out_features
    k_w = model.model.layers[1].self_attn.k_proj.out_features
    v_w = model.model.layers[1].self_attn.v_proj.out_features
    bundle_path = tmp_path / "qkv_bundle.pt"
    torch.save(
        {
            "meta": {
                "mkv_lens": {"space": "kv_proj", "layers": [1]},
                "mq_lens": {"space": "q_proj", "layers": [1]},
            },
            "mkv_lens": {1: torch.randn(cfg.hidden_size, k_w + v_w)},
            "mq_lens": {1: torch.randn(cfg.hidden_size, q_w)},
        },
        bundle_path,
    )

    class TinyTok:
        def convert_tokens_to_ids(self, _s):
            return 0

        def encode(self, _s, add_special_tokens=False):
            return [1]

    bundle = LensBundle(model, torch.device("cpu"), bundle_path)
    assert bundle.space_of("mkv_lens") == "kv_proj"
    assert bundle.space_of("mq_lens") == "q_proj"
    assert bundle.layers_for("mkv_lens__pos_sign_guarded", None) == [1]

    plan = {"edit_rule": "pos_sign_guarded", "n_samples": 1}
    runner = RolloutRunner(
        model, TinyTok(), bundle, plan, dev=torch.device("cpu"),
        max_batch_rows=4, compact_every=4, position_mask="user_only",
    )
    ids = torch.tensor([[5, 6, 7, 8]])
    mask = torch.tensor([[[0.0], [1.0], [1.0], [0.0]]])

    with torch.inference_mode():
        base_out = model(input_ids=ids, use_cache=True)
        for lname in ("mkv_lens__pos_sign_guarded", "mq_lens__pos_sign_guarded"):
            basis = bundle.build_basis_gpu(lname, [2, 3], 4, raw_layers=None, model_layers=model.model.layers)
            group_specs = {("p", "edit"): (basis, 2, True, True)}
            row_meta = [(("p", "edit"), 1.5)]
            fused_ctx = runner._build_hook_ctx(lname, row_meta, group_specs)
            fused_ctx.pos_gain = mask
            with ExitStack() as st:
                runner.register_hooks(st, lname, fused_ctx)
                fused_out = model(input_ids=ids, use_cache=True)
            ref_ctx = CompactHookContext(row_meta, group_specs, torch.device("cpu"))
            ref_ctx.pos_gain = mask
            with ExitStack() as st:
                runner.register_hooks(st, lname, ref_ctx)
                ref_out = model(input_ids=ids, use_cache=True)
            assert torch.allclose(fused_out.logits, ref_out.logits, atol=1e-5)
            if lname.startswith("mkv_lens"):
                assert not torch.allclose(fused_out.logits[:, -1], base_out.logits[:, -1], atol=1e-5)
                k_base, v_base = base_out.past_key_values.layers[1].keys, base_out.past_key_values.layers[1].values
                k_fused, v_fused = fused_out.past_key_values.layers[1].keys, fused_out.past_key_values.layers[1].values
                assert torch.allclose(k_fused[:, :, 0, :], k_base[:, :, 0, :], atol=1e-6)
                assert torch.allclose(v_fused[:, :, 0, :], v_base[:, :, 0, :], atol=1e-6)
                assert not torch.allclose(k_fused[:, :, 1:3, :], k_base[:, :, 1:3, :], atol=1e-5)
                assert not torch.allclose(v_fused[:, :, 1:3, :], v_base[:, :, 1:3, :], atol=1e-5)
            else:
                # q_proj at the final layer only affects masked positions 1..2, not unmasked 0 or 3
                assert torch.allclose(fused_out.logits[:, 0], base_out.logits[:, 0], atol=1e-6)
                assert torch.allclose(fused_out.logits[:, -1], base_out.logits[:, -1], atol=1e-6)
                assert not torch.allclose(fused_out.logits[:, 1:3], base_out.logits[:, 1:3], atol=1e-5)
