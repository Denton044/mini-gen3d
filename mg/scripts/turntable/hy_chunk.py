"""Run hunyuan/hy_run.py with attention computed in query chunks: the same maths, with bounded memory on MPS.

    <hunyuan python> hy_chunk.py <hy_run.py> <its arguments>"""
import runpy
import sys

import torch
import torch.nn.functional as F

_sdpa, CHUNK = F.scaled_dot_product_attention, 1024


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if attn_mask is not None or is_causal or dropout_p or q.device.type != "mps" or q.shape[-2] * k.shape[-2] < 4e6:
        return _sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
    return torch.cat([torch.cat([_sdpa(q[b:b + 1, ..., i:i + CHUNK, :], k[b:b + 1], v[b:b + 1], **kw)
                                 for i in range(0, q.shape[-2], CHUNK)], -2) for b in range(q.shape[0])], 0)


F.scaled_dot_product_attention = sdpa
a = torch.randn(2, 4, 3000, 64, device="mps")
err = (sdpa(a, a, a) - _sdpa(a, a, a)).abs().max().item()
if err > 1e-3:
    raise SystemExit(f"chunked attention differs from the original by {err}")
del a
torch.mps.empty_cache()
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
