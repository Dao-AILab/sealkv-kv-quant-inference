"""In-process patches that add the ``sealkv`` KV-cache dtype to vLLM 0.16 and route decode
attention to ``SealKVAttentionBackend``.

Call :func:`apply_sealkv_patches` before ``vllm.LLM(...)``. Repeated calls are no-ops.
"""
from __future__ import annotations
import typing
import torch

DTYPE_STR = "sealkv"
_PATCHED = False


def _patch_cachedtype_literal():
    import vllm.config.cache as cache_mod
    args = typing.get_args(cache_mod.CacheDType)
    if DTYPE_STR not in args:
        cache_mod.CacheDType = typing.Literal[args + (DTYPE_STR,)]  # type: ignore[valid-type]
    cc = cache_mod.CacheConfig
    if not getattr(cc, "_sealkv_init_patched", False):
        _orig_init = cc.__init__

        def _patched_init(self, *a, **kw):
            swap = kw.get("cache_dtype") == DTYPE_STR
            if swap:
                kw = dict(kw); kw["cache_dtype"] = "auto"
            _orig_init(self, *a, **kw)
            if swap:
                object.__setattr__(self, "cache_dtype", DTYPE_STR)

        cc.__init__ = _patched_init
        cc._sealkv_init_patched = True
    try:  # argparse --kv-cache-dtype choices come from the dataclass field .type
        import vllm.engine.arg_utils as _au
        _au.CacheDType = cache_mod.CacheDType
        f = cc.__dataclass_fields__.get("cache_dtype")
        if f is not None:
            f.type = cache_mod.CacheDType
        ef = _au.EngineArgs.__dataclass_fields__.get("kv_cache_dtype")
        if ef is not None:
            ef.type = cache_mod.CacheDType
        if hasattr(_au, "_compute_kwargs") and hasattr(_au._compute_kwargs, "cache_clear"):
            _au._compute_kwargs.cache_clear()
    except Exception as e:  # pragma: no cover
        import vllm.logger as _l
        _l.init_logger(__name__).warning("sealkv argparse patch failed: %s", e)


def _patch_str_dtype_map():
    import vllm.utils.torch_utils as tu
    tu.STR_DTYPE_TO_TORCH_DTYPE.setdefault(DTYPE_STR, torch.uint8)


def _patch_selector_validation():
    import vllm.config.cache as cache_mod
    import vllm.v1.attention.selector as sel
    if hasattr(sel, "CacheDType"):
        sel.CacheDType = cache_mod.CacheDType


def _patch_get_kv_cache_spec():
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backend import AttentionType
    from .spec import SealKVFullAttentionSpec
    if getattr(Attention, "_sealkv_spec_patched", False):
        return
    _orig = Attention.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        if getattr(vllm_config.cache_config, "cache_dtype", "auto") != DTYPE_STR:
            return _orig(self, vllm_config)
        assert self.attn_type == AttentionType.DECODER, "sealkv: DECODER only"
        return SealKVFullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=self.head_size_v,
            dtype=torch.uint8,
        )

    Attention.get_kv_cache_spec = get_kv_cache_spec
    Attention._sealkv_spec_patched = True


def _patch_spec_manager_map():
    import vllm.v1.core.single_type_kv_cache_manager as st
    from .spec import SealKVFullAttentionSpec
    st.spec_manager_map[SealKVFullAttentionSpec] = st.FullAttentionManager


def _patch_rocm_selector():
    if not torch.version.hip:
        return
    from vllm.platforms.rocm import RocmPlatform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    original = RocmPlatform.get_attn_backend_cls.__func__

    @classmethod
    def select(cls, selected_backend, attn_selector_config):
        if (selected_backend == AttentionBackendEnum.CUSTOM
                and attn_selector_config.kv_cache_dtype == DTYPE_STR
                and not attn_selector_config.use_mla and not attn_selector_config.use_sparse):
            return selected_backend.get_path()
        return original(cls, selected_backend, attn_selector_config)

    RocmPlatform.get_attn_backend_cls = select


def _register_backend():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
    register_backend(AttentionBackendEnum.CUSTOM,
                     "sealkv_vllm.backend.SealKVAttentionBackend")


def apply_sealkv_patches():
    global _PATCHED
    if _PATCHED:
        return
    _patch_cachedtype_literal()
    _patch_str_dtype_map()
    _patch_selector_validation()
    _patch_get_kv_cache_spec()
    _patch_spec_manager_map()
    _register_backend()
    _patch_rocm_selector()
    _PATCHED = True
    import vllm.logger as _l
    _l.init_logger(__name__).info("sealkv patches applied.")
