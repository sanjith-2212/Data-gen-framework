"""Locally hosted TTS HTTP services.

Some open-weight models are cheaper to run behind a small local API than to
load inside every worker process. Modules here expose those models over HTTP so
an adapter can talk to them the same way it talks to a cloud provider.

Submodules:
    kokoro_server: FastAPI service wrapping Kokoro-82M.

This package defines no classes or global variables.
"""
