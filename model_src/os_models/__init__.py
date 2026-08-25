"""Checkout directory for open-source model repositories.

Adapters in `os_models.py` expect cloned upstream repos (VALL-E X, Bark,
Capacitron, and friends) to live here, so `OS_ROOT_DIR` can put them on
`sys.path` at import time. Clones are intentionally untracked.

This package defines no classes or global variables.
"""
