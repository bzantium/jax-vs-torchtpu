"""Pallas splash attention for the JAX side, configured like torch.tpu.ops.splash_sdpa (TorchTPU
0.2.0 wraps the same kernel): causal MultiHeadMask, block sizes min(512, seq), fused backward,
vmapped over the batch, q scaled by 1/sqrt(head_dim). Inputs and output are (B, T, H, D)."""
import functools

import jax
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as sk
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as sm


@functools.lru_cache(maxsize=None)
def _kernel(seq, heads):
    # Built outside any trace: the kernel holds mask metadata arrays, which would otherwise be
    # tracers cached across jit calls (UnexpectedTracerError).
    with jax.ensure_compile_time_eval():
        return _make(seq, heads)


def _make(seq, heads):
    b = min(512, seq)
    sizes = sk.BlockSizes(block_q=b, block_kv=b, block_kv_compute=b, block_q_dkv=b, block_kv_dkv=b,
                          block_kv_dkv_compute=b, block_q_dq=None, block_kv_dq=None, use_fused_bwd_kernel=True)
    mask = sm.MultiHeadMask(masks=(sm.CausalMask(shape=(seq, seq)),) * heads)
    return sk.make_splash_mha(mask=mask, head_shards=1, q_seq_shards=1, block_sizes=sizes)


def splash_attention(q, k, v):
    B, T, H, D = q.shape
    q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    out = jax.vmap(_kernel(T, H))(q * (D ** -0.5), k, v)
    return out.transpose(0, 2, 1, 3)
