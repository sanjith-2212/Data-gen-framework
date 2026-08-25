"""Shared fixtures. Nothing here touches S3 or loads a real model."""
from __future__ import annotations

from pathlib import Path

import pytest

from axory.config import settings
from axory.ledger import Ledger


@pytest.fixture
def staging(tmp_path: Path) -> Path:
    directory = tmp_path / "staging"
    directory.mkdir()
    return directory


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    db = Ledger(tmp_path / "test.db")
    yield db
    db.close()


@pytest.fixture
def override_settings():
    """Point `settings` at a temp directory for one test, then put it back.

    `Settings` is a frozen dataclass — deliberately, so nothing mutates the run
    configuration halfway through a job — which means monkeypatch cannot touch
    it. Tests that must redirect the staging or corpus directory go through
    `object.__setattr__` here, in one place, with a guaranteed restore.
    """
    saved: dict[str, object] = {}

    def apply(**fields):
        for name, value in fields.items():
            saved.setdefault(name, getattr(settings, name))
            object.__setattr__(settings, name, value)

    yield apply
    for name, value in saved.items():
        object.__setattr__(settings, name, value)


@pytest.fixture
def allocation_row():
    from axory.plan import AllocationRow

    def build(name: str = "TestModel", hours: float = 1.0, **overrides):
        fields = dict(
            index=1, name=name, n_languages=1, voice_category="A",
            voice_detail="preset", diversity_score=1.0, speed=1.0,
            framework="none", target_hours=hours, gpu_hours=0.1,
            auto_languages=("en",), notes="",
        )
        fields.update(overrides)
        return AllocationRow(**fields)

    return build
