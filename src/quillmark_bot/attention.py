"""Faster attention for writing answers one token at a time (grouped-query attention, GQA).

The model has 16 query heads sharing 4 key/value heads. On this Windows PyTorch build none of SDPA's fast
kernels accept that while generating (no flash attention in the build, cuDNN needs head size <= 128,
the memory-efficient kernel refuses unequal head counts), so it fell back to its slowest path: copying
the whole ~6,400-token key/value cache 4x in each of the 8 full-attention layers, for every token.
That was 21 of the ~45 ms of GPU work per token (eval/profile_tokens.py).

With one new token the 4 query heads that share a key/value head can be treated as 4 queries against
that one head instead: the same arithmetic, no copies, and two plain matrix multiplies.
Measured 2.46 -> 0.20 ms per layer, results equal within bf16 rounding.
Reading the prompt (more than one new token) still goes through the standard SDPA path.
"""
import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import sdpa_mask

GQA_DECODE = "sdpa_gqa_decode"


def gqa_decode_attention(module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                         attention_mask: torch.Tensor | None, dropout: float = 0.0, scaling: float | None = None,
                         **kwargs) -> tuple[torch.Tensor, None]:
    """Shapes as in transformers: query (batch, heads, tokens, dim), key/value (batch, kv_heads, length, dim).
    Returns (batch, tokens, heads, dim), like sdpa_attention_forward."""
    batch, heads, tokens, dim = query.shape
    kv_heads = key.shape[1]
    if tokens != 1 or heads == kv_heads or dropout > 0.0 or kwargs.get("output_attentions"):
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      **kwargs)

    # Query head h uses key/value head h // groups (as transformers' repeat_kv lays them out), so
    # (batch, heads, 1, dim) -> (batch, kv_heads, groups, dim): each group becomes `groups` queries
    groups = heads // kv_heads
    q = query.reshape(batch, kv_heads, groups, dim)
    scores = torch.matmul(q, key.transpose(-1, -2)) * (scaling if scaling is not None else dim ** -0.5)
    if attention_mask is not None:  # (batch, 1, 1, length): broadcasts over heads and groups
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attention_mask
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(value.dtype)
    out = torch.matmul(weights, value)  # (batch, kv_heads, groups, dim)
    return out.reshape(batch, heads, 1, dim).transpose(1, 2).contiguous(), None


AttentionInterface.register(GQA_DECODE, gqa_decode_attention)
AttentionMaskInterface.register(GQA_DECODE, sdpa_mask)  # same masks as standard SDPA
