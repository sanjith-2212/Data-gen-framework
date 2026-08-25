"""Entry point for `python -m pipeline`.

Delegates straight to `pipeline.cli.main`; the exit status becomes the process
exit code. Defines no classes or global variables.
"""
from pipeline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
