"""Random in-layout store builders and byte-accounting helpers for the three fused decode
kernels. Nothing here is imported eagerly: ``make_args`` allocates CUDA tensors, so it is only
called from inside a function, never at import time."""
