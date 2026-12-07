"""Fused decode-kernel loaders (``k4v4``, ``k4v2``, ``k2v2``) and their shared build/env
helpers (``_build``, ``_env``). Nothing is imported eagerly here: each submodule is imported
explicitly (``from sealkv.kernels import k4v4``), so importing ``sealkv.kernels`` itself never
builds an extension or touches a GPU."""
