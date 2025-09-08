import jax
import jax.numpy as jnp
from typing import Optional, Callable, Tuple, Dict

"""
Minimal Lightning Attention (LA) initial implementation in JAX.

Core idea (from arXiv:2401.04658, Lightning Attention-2):
- Split attention into intra-block (exact softmax within each tile) and inter-block (linearized using a kernel feature map), enabling linear complexity in sequence length with constant memory for streaming across blocks.

This file provides a simple, readable reference implementation without extra libraries beyond JAX.

Shapes:
- Q, K, V: [batch, seq, heads, dim]
- Returns: same shape as Q

Notes:
- Intra-block: standard causal softmax attention (exact) within a block of size B.
- Inter-block: linearized attention for interactions with all previous blocks using a positive feature map phi(x) (default: elu(x)+1), with proper kernel normalization.
- Running state (for streaming) keeps S = sum(phi(K)^T @ V) and Z = sum(phi(K)^T 1) over previous tokens.
"""


def _elu_feature_map(x: jnp.ndarray) -> jnp.ndarray:
    """Positive feature map phi(x) for linear attention.

    phi(x) = elu(x) + 1, applied elementwise.
    Keeps feature dimension unchanged.
    """
    return jax.nn.elu(x) + 1.0


def _causal_mask_block(b: int) -> jnp.ndarray:
    """Lower-triangular mask for a block of size b -> [b, b] boolean."""
    return jnp.tril(jnp.ones((b, b), dtype=bool))


def _softmax_masked(x: jnp.ndarray, mask: jnp.ndarray, axis: int = -1) -> jnp.ndarray:
    """Masked softmax along an axis. mask is boolean, broadcastable to x.

    For masked positions, we set logits to a large negative value.
    """
    neg_inf = -1e9 if x.dtype in (jnp.float32, jnp.float64) else jnp.finfo(jnp.float32).min
    x_masked = jnp.where(mask, x, neg_inf)
    return jax.nn.softmax(x_masked, axis=axis)


def _prepare_feature_map(feature_map: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None) -> Callable[[jnp.ndarray], jnp.ndarray]:
    if feature_map is None:
        return _elu_feature_map
    return feature_map


def lightning_attention(
    q: jnp.ndarray,
    k: jnp.ndarray,
    v: jnp.ndarray,
    *,
    block_size: int = 128,
    causal: bool = True,
    feature_map: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = None,
    init_state: Optional[Dict[str, jnp.ndarray]] = None,
    eps: float = 1e-6,
) -> Tuple[jnp.ndarray, Dict[str, jnp.ndarray]]:
    """Blockwise Lightning Attention (initial, readable version).

    Args:
      q, k, v: JAX arrays of shape [B, N, H, D]
      block_size: tile size B_t for intra-block exact attention
      causal: if True, apply causal masking within the block
      feature_map: positive feature map phi(x) for linearized inter-block attention
      init_state: optional running state with keys 'S' and 'Z' for streaming
        - S: [B, H, D, D] accumulated sum over previous tokens of phi(K)^T @ V
        - Z: [B, H, D] accumulated sum over previous tokens of phi(K)^T 1
      eps: numerical stability for kernel normalization

    Returns:
      output: [B, N, H, D]
      state: dict with updated 'S' and 'Z' for potential streaming usage
    """
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4, "q,k,v must be [B,N,H,D]"
    B, N, H, D = q.shape
    assert k.shape == (B, N, H, D) and v.shape == (B, N, H, D), "Shapes of k and v must match q"
    assert block_size > 0, "block_size must be positive"

    phi = _prepare_feature_map(feature_map)

    # Initialize running inter-block summaries (S, Z)
    if init_state is not None:
        S = init_state.get("S")
        Z = init_state.get("Z")
        assert S is not None and Z is not None, "init_state must contain 'S' and 'Z'"
        assert S.shape == (B, H, D, D) and Z.shape == (B, H, D), "Invalid init_state shapes"
    else:
        S = jnp.zeros((B, H, D, D), dtype=q.dtype)
        Z = jnp.zeros((B, H, D), dtype=q.dtype)

    out = jnp.zeros_like(q)

    num_blocks = (N + block_size - 1) // block_size
    scale = 1.0 / jnp.sqrt(jnp.asarray(D, dtype=q.dtype))

    for blk in range(num_blocks):
        start = blk * block_size
        end = min((blk + 1) * block_size, N)
        b = end - start

        q_blk = q[:, start:end, :, :]  # [B, b, H, D]
        k_blk = k[:, start:end, :, :]  # [B, b, H, D]
        v_blk = v[:, start:end, :, :]  # [B, b, H, D]

        # Intra-block exact attention (with optional causal mask)
        # scores: [B, H, b, b]
        scores = jnp.einsum("bqhd,bkhd->bhqk", q_blk, k_blk) * scale
        if causal:
            mask = _causal_mask_block(b)  # [b, b]
            mask = mask[None, None, :, :]  # [1,1,b,b] broadcast to [B,H,b,b]
            attn = _softmax_masked(scores, mask, axis=-1)
        else:
            attn = jax.nn.softmax(scores, axis=-1)
        o_intra = jnp.einsum("bhqk,bkhd->bqhd", attn, v_blk)  # [B, b, H, D]

        # Inter-block linearized attention using running summaries (S, Z) from previous blocks only
        # phi_q: [B, b, H, D]
        phi_q = phi(q_blk)
        # numerator: [B, b, H, D] = phi_q @ S  (with S: [B, H, D, D])
        nume = jnp.einsum("bqhd,bhde->bqhe", phi_q, S)
        # denom: [B, b, H] = phi_q @ Z
        deno = jnp.einsum("bqhd,bhd->bqh", phi_q, Z)
        o_inter = nume / (deno[..., None] + eps)

        # Aggregate intra + inter
        out = out.at[:, start:end, :, :].set(o_intra + o_inter)

        # Update running summaries with current block (these should not affect current inter-block output)
        # phi_k: [B, b, H, D]
        phi_k = phi(k_blk)
        # S_blk: [B, H, D, D] = sum_t phi(k_t) (outer) v_t
        S_blk = jnp.einsum("bthd,bthm->bhdm", phi_k, v_blk)
        # Z_blk: [B, H, D] = sum_t phi(k_t)
        Z_blk = jnp.sum(phi_k, axis=1)

        S = S + S_blk
        Z = Z + Z_blk

    state = {"S": S, "Z": Z}
    return out, state


__all__ = [
    "lightning_attention",
]


if __name__ == "__main__":
    # Quick sanity check
    key = jax.random.PRNGKey(0)
    B, N, H, D = 2, 256, 4, 64
    k1, k2, k3 = jax.random.split(key, 3)
    q = jax.random.normal(k1, (B, N, H, D))
    k = jax.random.normal(k2, (B, N, H, D))
    v = jax.random.normal(k3, (B, N, H, D))
    y, _ = lightning_attention(q, k, v, block_size=128, causal=True)
    print("Output shape:", y.shape)
