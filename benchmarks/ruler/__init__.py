"""Vendored RULER needle-in-a-haystack data generation (see ``README.md``).

Importing this package uses neither the network nor a GPU. :func:`prepare_niah.get_haystack` and
:func:`prepare_niah.generate_samples` read local files through ``benchmarks/data/loader.py`` and
download nothing. The changes from upstream are listed in the header comment of ``prepare_niah.py``.
"""
