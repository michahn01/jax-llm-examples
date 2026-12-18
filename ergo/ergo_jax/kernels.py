# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Modular kernel dispatch mechanism and some kernel backends for Amazon Ergo."""

from collections.abc import Sequence
import dataclasses
from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


def which_platform(cfg: Any) -> str:
    """Returns the platform name ('tpu', 'gpu', 'cpu') for the configured mesh."""
    if cfg.mesh is not None:
        return cfg.mesh.devices.reshape(-1)[0].platform
    return jax.devices()[0].platform


def _is_quant(x: Any) -> bool:
    return type(x).__name__ == "QuantArray"


def _einsum(subscripts: str, lhs: jax.Array, rhs: Any, out_sharding: P | None = None) -> jax.Array:
    kw = {"out_sharding": out_sharding} if out_sharding is not None else {}
    if _is_quant(rhs):
        scale = jnp.expand_dims(rhs.scale, rhs.scale_expand_dims)
        if rhs.out_scaling:
            return jnp.einsum(subscripts, lhs, rhs.quant, **kw) * scale
        return jnp.einsum(subscripts, lhs * scale, rhs.quant, **kw)
    return jnp.einsum(subscripts, lhs, rhs, **kw)


def _logical_to_physical(logical: tuple, rules: Any) -> P:
    spec = jax.tree.map(lambda x: getattr(rules, x) if x is not None else None, logical)
    flat_axes = jax.tree.leaves(spec)
    if len(set(flat_axes)) != len(flat_axes):
        raise ValueError(f"Colliding physical axes from translating logical spec {logical} -> {spec}")
    return P(*spec)


def _make_attention_mask(
    q_len: int,
    k_len: int,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    causal: bool,
    sliding_window: int | None = None,
) -> jax.Array:
    segment_mask = (q_segment_ids[:, :, None] == kv_segment_ids[:, None, :])[:, None, :, :]
    if causal:
        qk = (1, 1, q_len, k_len)
        q_positions = jax.lax.broadcasted_iota(jnp.int32, qk, 2) + q_offset[:, None, None, None]
        kv_positions = (jax.lax.broadcasted_iota(jnp.int32, qk, 3) + kv_offset[:, None, None, None]) % k_len
        causal_mask = q_positions >= kv_positions
        if sliding_window is not None:
            causal_mask = causal_mask & ((q_positions - kv_positions) < sliding_window)
        return segment_mask & causal_mask
    return segment_mask


#################################################
# Kernel specification and selection
#################################################


@dataclasses.dataclass(frozen=True)
class KernelSpec:
    """Describes a single kernel backend for an op."""

    name: str
    fn: Callable
    can_use: Callable[..., bool] = lambda **_: True


def select_kernel(specs: Sequence[KernelSpec], choice: str, **ctx: Any) -> KernelSpec:
    """Selects a kernel backend by name or picks the first eligible one for 'auto'."""
    if choice == "auto":
        for spec in specs:
            if spec.can_use(**ctx):
                return spec
        raise ValueError(f"No eligible kernel found for {ctx}; candidates: {[s.name for s in specs]}")

    for spec in specs:
        if spec.name == choice:
            if not spec.can_use(**ctx):
                raise ValueError(f"Kernel {choice!r} cannot be used for {ctx}")
            return spec
    raise ValueError(f"Unknown kernel {choice!r}; available: {[s.name for s in specs]}")


#################################################
# Attention backends
#################################################


def attention_xla(
    q: jax.Array,
    k: Any,
    v: Any,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    cfg: Any,
    sliding_window: int | None = None,
) -> jax.Array:
    """Pure JAX grouped query attention."""
    b, qh, t, d = q.shape
    _, kh, T, _ = k.shape
    scale = cfg.head_dim**-0.5
    l2p = lambda *logical: _logical_to_physical(logical, cfg.rules)
    q_spec = l2p("batch", "q_heads", None, None)
    qg_spec = l2p("batch", "kv_heads", None, None, None)

    q_ = q.reshape((b, kh, qh // kh, t, d), out_sharding=qg_spec)
    qk = _einsum("bhgtd,bhTd->bhgtT", q_, k, out_sharding=qg_spec) * scale
    qk = qk.reshape((b, qh, t, T), out_sharding=q_spec)

    mask = _make_attention_mask(t, T, q_segment_ids, kv_segment_ids, q_offset, kv_offset, cfg.causal, sliding_window)
    qk = jnp.where(mask, qk, -1e30)
    attn = jax.nn.softmax(qk.astype(jnp.float32), axis=-1).astype(q.dtype)

    attn_ = attn.reshape((b, kh, qh // kh, t, T), out_sharding=qg_spec)
    qkv = _einsum("bhgtN,bhNd->bhgtd", attn_, v, out_sharding=qg_spec).astype(cfg.dtype)
    return qkv.reshape((b, qh, t, d), out_sharding=q_spec)


def attention_splash(
    q: jax.Array,
    k: Any,
    v: Any,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    cfg: Any,
    sliding_window: int | None = None,
) -> jax.Array:
    """TPU Pallas Splash Attention for prefill."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as splash
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as mask_lib

    k_arr, k_scale = (k.quant, k.scale) if _is_quant(k) else (k, None)
    v_arr, v_scale = (v.quant, v.scale) if _is_quant(v) else (v, None)

    assert q.shape[-3] % k_arr.shape[-3] == 0
    scale = cfg.head_dim**-0.5
    l2p = lambda *logical: _logical_to_physical(logical, cfg.rules)

    q_shape = q.shape
    kv_repeats = q.shape[-3] // k_arr.shape[-3]
    q_heads_axes = set(jax.tree.leaves(l2p("q_heads")))
    kv_heads_axes = set(jax.tree.leaves(l2p("kv_heads")))
    extra_q_axes = tuple(q_heads_axes - kv_heads_axes) or (None,)
    q_spec = P(*(l2p("batch", "kv_heads") + extra_q_axes + l2p("sequence", "head_dim")))
    q_grouped = jax.lax.reshape(
        q, (q.shape[:-3] + (k_arr.shape[-3], kv_repeats, q.shape[-2], q.shape[-1])), out_sharding=q_spec
    )

    in_specs = (
        q_spec,
        l2p("batch", "kv_heads", "sequence", "head_dim"),
        l2p("batch", "kv_heads", "sequence", "head_dim"),
        l2p("batch", "sequence"),
        l2p("batch", "sequence"),
        l2p("batch"),
        l2p("batch"),
        None if k_scale is None else l2p("batch", "kv_heads", "sequence"),
        None if v_scale is None else l2p("batch", "kv_heads", "sequence"),
    )

    @partial(jax.shard_map, mesh=cfg.mesh, in_specs=in_specs, out_specs=q_spec, check_vma=False)
    def _fn(q_, k_, v_, q_seg, kv_seg, q_off, kv_off, k_sc, v_sc) -> jax.Array:
        q_seq, kv_seq = q_.shape[-2], v_.shape[-2]

        # When the seq is small, use a smaller tile dimension to let
        # splash skip the upper triangle
        max_blk = 256 if q_seq <= 512 else 512

        block_q, block_kv = min(q_seq, max_blk), min(kv_seq, max_blk)
        block_sizes = splash.BlockSizes(block_q=block_q, block_kv=block_kv, block_kv_compute=min(max_blk, block_kv))

        if k_sc is not None:
            k_ = (k_ * k_sc[..., None]).astype(jnp.bfloat16)
        if v_sc is not None:
            v_ = (v_ * v_sc[..., None]).astype(jnp.bfloat16)

        segment_ids = splash.SegmentIds(q=q_seg.astype(jnp.int32), kv=kv_seg.astype(jnp.int32))

        # static mask for fresh prefill (q_offset == kv_offset), letting Splash skip masked tiles
        if cfg.causal:
            static_mask = mask_lib.CausalMask((q_seq, kv_seq))
            if sliding_window is not None:
                static_mask = mask_lib.LogicalAnd(
                    static_mask, mask_lib.LocalMask((q_seq, kv_seq), (sliding_window, None), 0)
                )
        else:
            static_mask = mask_lib.FullMask((q_seq, kv_seq))
        static_mask = mask_lib.MultiHeadMask([static_mask for _ in range(q_.shape[-3])])
        static_mqa = splash.make_splash_mqa_single_device(mask=static_mask, block_sizes=block_sizes)
        static_vmap = jax.vmap(jax.vmap(static_mqa, in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, 0))

        def _run_static(q_in, k_in, v_in, seg):
            out = static_vmap(q_in, k_in, v_in, seg)
            return jnp.where((seg.q != 0)[:, None, None, :, None], out, 0.0)

        # dynamic mask fallback for chunked prefill where q_offset != kv_offset
        def _run_dynamic(q_in, k_in, v_in, seg):
            dyn_mask = _make_attention_mask(q_seq, kv_seq, seg.q, seg.kv, q_off, kv_off, cfg.causal, sliding_window)[
                :, 0, :, :
            ]
            dyn_mask_3d = jnp.broadcast_to(dyn_mask[:, None, :, :], (dyn_mask.shape[0], q_.shape[-3], q_seq, kv_seq))
            dyn_mqa = lambda q_h, k_h, v_h, s, m: splash.make_splash_mqa_single_device(mask=m, block_sizes=block_sizes)(
                q_h, k_h, v_h, s
            )
            dyn_vmap = jax.vmap(jax.vmap(dyn_mqa, in_axes=(0, 0, 0, None, None)), in_axes=(0, 0, 0, 0, 0))
            out = dyn_vmap(q_in, k_in, v_in, seg, dyn_mask_3d)
            return jnp.where(jnp.any(dyn_mask, axis=-1)[:, None, None, :, None], out, 0.0)

        if q_offset is kv_offset:
            return _run_static(q_ * scale, k_, v_, segment_ids)
        is_static = jnp.all(q_off == kv_off)
        return jax.lax.cond(is_static, _run_static, _run_dynamic, q_ * scale, k_, v_, segment_ids)

    out = _fn(q_grouped, k_arr, v_arr, q_segment_ids, kv_segment_ids, q_offset, kv_offset, k_scale, v_scale)
    return jax.lax.reshape(out.astype(cfg.dtype), q_shape, out_sharding=l2p("batch", "q_heads", "sequence", "head_dim"))


def attention_cudnn(
    q: jax.Array,
    k: Any,
    v: Any,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    cfg: Any,
    sliding_window: int | None = None,
) -> jax.Array:
    """GPU cuDNN Flash Attention via jax.nn.dot_product_attention."""
    k_arr, k_scale = (k.quant, k.scale) if _is_quant(k) else (k, None)
    v_arr, v_scale = (v.quant, v.scale) if _is_quant(v) else (v, None)

    scale = cfg.head_dim**-0.5
    l2p = lambda *logical: _logical_to_physical(logical, cfg.rules)
    q_spec = l2p("batch", "q_heads", "sequence", "head_dim")
    in_specs = (
        q_spec,
        l2p("batch", "kv_heads", "sequence", "head_dim"),
        l2p("batch", "kv_heads", "sequence", "head_dim"),
        l2p("batch", "sequence"),
        l2p("batch", "sequence"),
        l2p("batch"),
        l2p("batch"),
        None if k_scale is None else l2p("batch", "kv_heads", "sequence"),
        None if v_scale is None else l2p("batch", "kv_heads", "sequence"),
    )

    @partial(jax.shard_map, mesh=cfg.mesh, in_specs=in_specs, out_specs=q_spec, check_vma=False)
    def _fn(q_, k_, v_, q_seg, kv_seg, q_off, kv_off, k_sc, v_sc) -> jax.Array:
        if k_sc is not None:
            k_ = (k_ * k_sc[..., None]).astype(q_.dtype)
        if v_sc is not None:
            v_ = (v_ * v_sc[..., None]).astype(q_.dtype)

        mask = _make_attention_mask(
            q_.shape[-2], k_.shape[-2], q_seg, kv_seg, q_off, kv_off, cfg.causal, sliding_window
        )
        # jax.nn.dot_product_attention expects (B, T, H, D)
        out = jax.nn.dot_product_attention(
            q_.swapaxes(1, 2),
            k_.swapaxes(1, 2),
            v_.swapaxes(1, 2),
            mask=mask,
            scale=scale,
            implementation="cudnn",
        ).swapaxes(1, 2)
        return jnp.where(jnp.any(mask, axis=-1)[..., None], out, 0.0)

    return _fn(q, k_arr, v_arr, q_segment_ids, kv_segment_ids, q_offset, kv_offset, k_scale, v_scale).astype(cfg.dtype)


#################################################
# MoE grouped matmul backends
#################################################


def moe_gmm_xla(
    lhs: jax.Array,
    rhs: Any,
    group_sizes: jax.Array,
    topk_idx: jax.Array,
    cfg: Any,
) -> jax.Array:
    """Pure JAX grouped matmul via jax.lax.ragged_dot."""
    assert lhs.ndim == 2 and rhs.ndim == 3
    group_sizes = group_sizes.astype(jnp.int32)
    with jax.named_scope("ragged_dot"):
        if _is_quant(rhs):
            scale = jnp.take_along_axis(rhs.scale, topk_idx[:, None], axis=-2)
            ret = jax.lax.ragged_dot(lhs, rhs.quant, group_sizes) * scale
        else:
            ret = jax.lax.ragged_dot(lhs, rhs, group_sizes)
    return ret.astype(cfg.dtype)


def moe_gmm_decode_ragged_dot(
    lhs: jax.Array,
    rhs: Any,
    group_sizes: jax.Array,
    topk_idx: jax.Array,
    cfg: Any,
) -> jax.Array:
    """TPU Pallas decode_ragged_dot grouped matmul for small token counts."""
    from .decode_ragged_dot import decode_ragged_dot

    assert lhs.ndim == 2 and rhs.ndim == 3
    group_sizes = group_sizes.astype(jnp.int32)
    block_n = 64 if lhs.shape[0] >= 64 and lhs.shape[0] % 64 == 0 else lhs.shape[0]
    tiling = dict(block_g=1, block_n=block_n, block_compute=8, block_out=min(256, rhs.shape[-1]))
    with jax.named_scope("decode_ragged_dot"):
        if _is_quant(rhs):
            scale = jnp.take_along_axis(rhs.scale, topk_idx[:, None], axis=-2)
            ret = decode_ragged_dot(lhs, rhs.quant, group_sizes, **tiling) * scale
        else:
            ret = decode_ragged_dot(lhs, rhs, group_sizes, **tiling)
    return ret.astype(cfg.dtype)


#################################################
# Backend lists for the ops
#################################################

# Note: the auto kernel dispatch mechanism loops through these lists
# and picks the first one that's eligible. So, for cases where multiple kernels
# may be eligible based on the platform & shape conditions, place the more desirable
# kernels earlier in the list.

# Otherwise, the exact kernel that should be used can also be specified by name
# (e.g., "splash") in the model's Config rather than using "auto" to rely on the
# auto kernel dispatch mechanism.

PREFILL_ATTN_KERNELS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="splash",
        fn=attention_splash,
        can_use=lambda *, platform, q_len, kv_len, head_dim, **_: (
            platform == "tpu"
            and q_len >= 128
            and q_len % 128 == 0
            and kv_len >= 128
            and kv_len % 128 == 0
            and head_dim % 128 == 0
        ),
    ),
    KernelSpec(
        name="cudnn",
        fn=attention_cudnn,
        can_use=lambda *, platform, q_len, head_dim, **_: platform == "gpu" and q_len > 1 and head_dim <= 128,
    ),
    KernelSpec(name="xla", fn=attention_xla),
)

DECODE_ATTN_KERNELS: tuple[KernelSpec, ...] = (
    KernelSpec(name="xla", fn=attention_xla),
)

MOE_GMM_KERNELS: tuple[KernelSpec, ...] = (
    KernelSpec(name="xla", fn=moe_gmm_xla),
    KernelSpec(
        name="decode_ragged_dot",
        fn=moe_gmm_decode_ragged_dot,
        can_use=lambda *, platform, num_tokens, k, m, **_: (
            platform == "tpu" and num_tokens <= 1024 and num_tokens % 8 == 0 and k % 128 == 0 and m % 128 == 0
        ),
    ),
)


#################################################
# Op dispatch entrypoints
#################################################


def attention(
    q: jax.Array,
    k: Any,
    v: Any,
    q_segment_ids: jax.Array,
    kv_segment_ids: jax.Array,
    q_offset: jax.Array,
    kv_offset: jax.Array,
    cfg: Any,
    sliding_window: int | None = None,
) -> jax.Array:
    """Dispatches grouped query attention to the selected backend."""
    is_decode = q.shape[-2] == 1
    specs = DECODE_ATTN_KERNELS if is_decode else PREFILL_ATTN_KERNELS
    choice = cfg.decode_attn_kernel if is_decode else cfg.prefill_attn_kernel
    spec = select_kernel(
        specs,
        choice,
        platform=which_platform(cfg),
        q_len=q.shape[-2],
        kv_len=k.shape[-2],
        head_dim=q.shape[-1],
    )
    return spec.fn(q, k, v, q_segment_ids, kv_segment_ids, q_offset, kv_offset, cfg, sliding_window)


def moe_gmm(
    lhs: jax.Array,
    rhs: Any,
    group_sizes: jax.Array,
    topk_idx: jax.Array,
    cfg: Any,
) -> jax.Array:
    """Dispatches MoE grouped matmul to the selected backend."""
    spec = select_kernel(
        MOE_GMM_KERNELS,
        cfg.moe_gmm_kernel,
        platform=which_platform(cfg),
        num_tokens=lhs.shape[0],
        num_groups=rhs.shape[0],
        k=rhs.shape[1],
        m=rhs.shape[2],
    )
    return spec.fn(lhs, rhs, group_sizes, topk_idx, cfg)
