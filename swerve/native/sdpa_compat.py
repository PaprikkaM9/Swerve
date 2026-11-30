"""Explicit PyTorch SDPA alternative to the external FlashAttention extension.

Preserves FlashAttention's rectangular, bottom-right causal convention and
padding/window masks. Installed only in this process; upstream files stay intact.
Floating-point results and runtime may differ from the external FA2 kernel.
"""
import torch
import torch.nn.functional as F


def attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.,
              softmax_scale=None, q_scale=None, causal=False,
              window_size=(-1, -1), deterministic=False,
              dtype=torch.bfloat16, version=None, fa_version=None):
    original_dtype = q.dtype
    half_dtypes = (torch.float16, torch.bfloat16)
    q, k, v = [x if x.dtype in half_dtypes else x.to(dtype) for x in (q, k, v)]
    q, k = q.to(v.dtype), k.to(v.dtype)
    if q_scale is not None:
        q = q * q_scale
    batch, nq, _, _ = q.shape
    nk = k.shape[1]
    mask = None
    if causal or window_size != (-1, -1) or q_lens is not None or k_lens is not None:
        qlen = torch.full((batch, 1, 1), nq, device=q.device) if q_lens is None else q_lens.to(q.device).reshape(batch, 1, 1)
        klen = torch.full((batch, 1, 1), nk, device=q.device) if k_lens is None else k_lens.to(q.device).reshape(batch, 1, 1)
        qi = torch.arange(nq, device=q.device)[None, :, None]
        ki = torch.arange(nk, device=q.device)[None, None, :]
        aligned = qi + klen - qlen
        mask = (qi < qlen) & (ki < klen)
        if causal:
            mask = mask & (ki <= aligned)
        if window_size[0] >= 0:
            mask = mask & (ki >= aligned - window_size[0])
        if window_size[1] >= 0:
            mask = mask & (ki <= aligned + window_size[1])
        mask = mask[:, None]
    result = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        attn_mask=mask, dropout_p=dropout_p, scale=softmax_scale,
        enable_gqa=q.shape[2] != k.shape[2],
    )
    return result.transpose(1, 2).contiguous().to(original_dtype)


def install():
    import wan.modules.attention as module
    import wan.modules.model as model
    import wan.modules.causal_model as causal_model
    module.attention = attention
    module.flash_attention = attention
    model.flash_attention = attention
    causal_model.attention = attention

