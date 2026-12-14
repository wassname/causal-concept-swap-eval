"""Same-position attention derivatives, adapted from workshop_exp_fast_slow_j.py."""

from contextlib import contextmanager

import torch
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

_DIAG_ATTN_NAME = "concept_swap_diag_grad_eager"


def diag_grad_eager_attention_forward(
    module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
):
    key = key.repeat_interleave(module.num_key_value_groups, dim=1)
    value = value.repeat_interleave(module.num_key_value_groups, dim=1)
    if query.shape[-2] != key.shape[-2]:
        raise ValueError("Diagonal gradients require equal query and key lengths")
    # Keep all forward values, but differentiate K and V only at the query's position.
    scores = (query @ key.detach().transpose(2, 3)) * scaling
    scores = scores + torch.diag_embed((query * (key - key.detach())).sum(-1) * scaling)
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(-1, dtype=torch.float32).to(query.dtype)
    weights = torch.nn.functional.dropout(weights, p=dropout, training=module.training)
    diagonal = weights.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    out = weights @ value.detach() + diagonal * (value - value.detach())
    return out.transpose(1, 2).contiguous(), weights


@contextmanager
def attention_impl_mode(model, impl_name):
    if impl_name == _DIAG_ATTN_NAME and impl_name not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(impl_name, diag_grad_eager_attention_forward)
        ALL_MASK_ATTENTION_FUNCTIONS.register(impl_name, ALL_MASK_ATTENTION_FUNCTIONS["eager"])
    configs = {id(m.config): m.config for m in model.modules() if hasattr(m, "config")}
    previous = [(cfg, cfg._attn_implementation) for cfg in configs.values()]
    try:
        for cfg, _ in previous:
            cfg._attn_implementation = impl_name
        yield
    finally:
        for cfg, previous_impl in previous:
            cfg._attn_implementation = previous_impl
