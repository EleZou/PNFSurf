"""Split attention queries only; every query retains every key and value."""
import torch
import torch.nn.functional as F

ORIGINAL = F.scaled_dot_product_attention
COUNTERS = {'partitioned_calls': 0, 'max_query_tokens': 0, 'max_key_tokens': 0}


def bounded_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                      is_causal=False, scale=None, enable_gqa=False, query_chunk=512):
    if query.shape[-2] <= 1024:
        return ORIGINAL(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    if dropout_p != 0 or is_causal or torch.is_grad_enabled():
        raise RuntimeError('Query partitioning is restricted to noncausal, dropout-free inference')
    COUNTERS['partitioned_calls'] += 1
    COUNTERS['max_query_tokens'] = max(COUNTERS['max_query_tokens'], query.shape[-2])
    COUNTERS['max_key_tokens'] = max(COUNTERS['max_key_tokens'], key.shape[-2])
    output = torch.empty((*query.shape[:-1], value.shape[-1]), device=query.device, dtype=query.dtype)
    for begin in range(0, query.shape[-2], query_chunk):
        end = min(begin + query_chunk, query.shape[-2])
        mask = attn_mask
        if mask is not None and mask.shape[-2] != 1:
            mask = mask[..., begin:end, :]
        output[..., begin:end, :] = ORIGINAL(query[..., begin:end, :], key, value,
            attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=enable_gqa)
    return output


def install():
    F.scaled_dot_product_attention = bounded_attention
    return COUNTERS
