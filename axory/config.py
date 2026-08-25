"""Central configuration for the Axory 84-model synthetic audio run.

Everything tunable lives here so no other module reaches into os.environ for a
path, bucket, or threshold. Import `settings` (a module-level singleton) rather
than re-reading the environment.

CREDENTIAL NOTE (important, load-bearing): the repo's `.env` carries
AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY for a *different, now-dead* account
(they resolve to InvalidAccessKeyId and point at `dataset-demo-bucket-26`).
The working credentials for `detectifai-data` are the default profile in
~/.aws/credentials. `load_environment()` therefore strips the AWS keys out of
the process environment after reading `.env`, so boto3's credential chain falls
through to the shared-credentials file instead of picking up the dead keys and
failing every upload. Do not "fix" this by re-exporting them.

Global variables:
    settings: The singleton `Settings` instance every other module imports.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Credentials that must never survive into the process environment, because a
# stale value silently wins over the correct one in boto3's chain.
_SCRUBBED_ENV_KEYS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
)


def load_environment() -> None:
    """Read `.env` into os.environ, then remove the dead AWS keys.

    Idempotent and safe to call from any entry point. Values already present in
    the real environment win over `.env` (standard dotenv semantics), so an
    operator can still override anything from the shell.
    """
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
    for key in _SCRUBBED_ENV_KEYS:
        os.environ.pop(key, None)


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Resolved runtime configuration. Frozen so nothing mutates it mid-run."""

    # ---- S3: the ONLY writable location for this project -------------------
    bucket: str = "detectifai-data"
    prefix: str = "fake/v1"
    rejected_prefix: str = "fake/v1/_rejected"
    region: str = "ap-south-1"

    # ---- S3: read-only reference corpus for voice-cloning references -------
    ref_bucket: str = "mlaad-audio-dataset-239861160828-ap-south-1-an"
    # Preference order. `real` is genuine human speech and the best cloning
    # reference; `fake` is other generators' output and only a last resort.
    ref_prefixes: tuple[str, ...] = ("real", "pretrain-real", "fake")

    # ---- Local paths -------------------------------------------------------
    repo_root: Path = REPO_ROOT
    config_dir: Path = REPO_ROOT / "config_v1"
    work_dir: Path = REPO_ROOT / "work"
    staging_dir: Path = REPO_ROOT / "work" / "staging"
    corpus_dir: Path = REPO_ROOT / "work" / "corpus"
    refspk_dir: Path = REPO_ROOT / "work" / "refspk"
    weights_dir: Path = REPO_ROOT / "work" / "weights"
    venvs_dir: Path = REPO_ROOT / "work" / "venvs"
    log_dir: Path = REPO_ROOT / "logs"
    ledger_path: Path = REPO_ROOT / "work" / "axory.db"

    # ---- Planning inputs ---------------------------------------------------
    allocation_xlsx: Path = REPO_ROOT / "info" / "axory_data_generation_plan_84models.xlsx"
    transcript_manifest: Path = REPO_ROOT / "info" / "transcript_manifest.json"

    # ---- Clip shape (operator-confirmed: ~5 s average, 11 s hard ceiling) --
    target_clip_sec: float = 5.0
    max_clip_sec: float = 11.0
    min_clip_sec: float = 1.0
    words_per_minute: int = 150

    # ---- Disk guard --------------------------------------------------------
    # Only 250 GB total, and a full run is ~2.4 M clips. Staged audio has to
    # leave for S3 continuously; weights have to be evicted between models.
    disk_high_water_pct: float = 0.75
    disk_low_water_pct: float = 0.55
    max_staging_gb: float = 20.0
    min_free_gb: float = 25.0

    # ---- Concurrency -------------------------------------------------------
    upload_workers: int = 16
    gpu_count: int = 2
    # The ceiling the smoke ladder may climb to, not a target: `smoke.discover`
    # caps it per model from the VRAM one copy actually holds, and stops as soon
    # as a rung stops paying for itself. Set high enough that a CPU-only model
    # on 56 cores is limited by the cores rather than by this number.
    max_model_instances: int = 48

    # ---- Audio output ------------------------------------------------------
    # FLAC at each model's native sample rate: lossless, roughly half the bytes
    # of WAV, and preserves the high-frequency vocoder artifacts a spoof
    # detector actually keys on (resampling to 16 kHz destroys them).
    audio_format: str = "flac"
    resample_hz: int = 0  # 0 == keep native

    # ---- Alerting ----------------------------------------------------------
    alert_backend: str = "ntfy"
    ntfy_topic: str = ""
    ntfy_server: str = "https://ntfy.sh"
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    alert_phone: str = "+919840965453"

    # ---- Solver recipe LLM -------------------------------------------------
    # Most of the 84 models are not loadable by any generic transformers path —
    # 43 distinct upstream projects, each with its own API. The solver's last
    # tier reads a repo's README and has an LLM write a load/synthesize recipe,
    # which is then cached under `.cache/tts_recipes/` and reused forever.
    #
    # These knobs exist because the repo's `.env` carries the *previous*
    # machine's settings: `SCRIPT_LLM_BASE_URL` points at an Ollama host that is
    # not reachable from here, and each unreachable attempt costs a 180-second
    # connect timeout times four retries — twelve minutes wasted per model, on
    # every model. Axory therefore sets the solver's LLM environment explicitly
    # for its workers rather than inheriting whatever `.env` happens to hold.
    solver_llm_enabled: bool = True
    solver_llm_backend: str = "anthropic"
    solver_llm_model: str = ""
    solver_llm_base_url: str = ""
    solver_llm_retries: int = 2

    # ---- Misc --------------------------------------------------------------
    hf_token: str = ""
    git_pat: str = ""
    git_remote: str = "https://github.com/sanjith-2212/Data-gen-framework"
    dataset_version: str = "v1"
    metadata_filename: str = "metadata.csv"
    metadata_delimiter: str = "|"

    directories: tuple[Path, ...] = field(default_factory=tuple, repr=False)

    @classmethod
    def from_env(cls) -> "Settings":
        load_environment()
        return cls(
            bucket=_env("AXORY_BUCKET", "detectifai-data"),
            prefix=_env("AXORY_PREFIX", "fake/v1"),
            rejected_prefix=_env("AXORY_REJECTED_PREFIX", "fake/v1/_rejected"),
            region=_env("AWS_REGION", "ap-south-1"),
            target_clip_sec=_env_float("AXORY_TARGET_CLIP_SEC", 5.0),
            max_clip_sec=_env_float("AXORY_MAX_CLIP_SEC", 11.0),
            min_clip_sec=_env_float("AXORY_MIN_CLIP_SEC", 1.0),
            max_staging_gb=_env_float("AXORY_MAX_STAGING_GB", 20.0),
            min_free_gb=_env_float("AXORY_MIN_FREE_GB", 25.0),
            upload_workers=_env_int("AXORY_UPLOAD_WORKERS", 16),
            gpu_count=_env_int("AXORY_GPU_COUNT", 2),
            max_model_instances=_env_int("AXORY_MAX_MODEL_INSTANCES", 48),
            alert_backend=_env("AXORY_ALERT_BACKEND", "ntfy"),
            ntfy_topic=_env("AXORY_NTFY_TOPIC", ""),
            ntfy_server=_env("AXORY_NTFY_SERVER", "https://ntfy.sh"),
            telegram_bot_token=_env("TELEGRAM_BOT_TOKEN", ""),
            telegram_chat_id=_env("TELEGRAM_CHAT_ID", ""),
            solver_llm_enabled=_env_bool("AXORY_SOLVER_LLM", True),
            solver_llm_backend=_env("AXORY_SOLVER_LLM_BACKEND", "anthropic"),
            solver_llm_model=_env("AXORY_SOLVER_LLM_MODEL", ""),
            solver_llm_base_url=_env("AXORY_SOLVER_LLM_BASE_URL", ""),
            solver_llm_retries=_env_int("AXORY_SOLVER_LLM_RETRIES", 2),
            hf_token=_env("HF_TOKEN", ""),
            # Operator said the PAT would land in GIT_PAT; GITHUB_TOKEN is the
            # pre-existing name in .env. Accept either rather than hard-failing
            # a push over which of two names the token happens to use.
            git_pat=_env("GIT_PAT", "") or _env("GITHUB_TOKEN", ""),
        )

    def ensure_dirs(self) -> None:
        for path in (
            self.work_dir, self.staging_dir, self.corpus_dir, self.refspk_dir,
            self.weights_dir, self.venvs_dir, self.log_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        self.export_solver_env()

    def export_solver_env(self) -> None:
        """Point the legacy solver's caches at our work directory, everywhere.

        `tts_env` and `model_cache` each default to `<repo>/.cache/envs` and are
        redirected by `TTS_ENV_DIR`, which only `runners.pool` was setting. So a
        worker spawned by the pool built its virtualenvs in `work/venvs` and
        anything else — a bare probe, `smoke`, a one-off script — silently built
        a second copy of the same env somewhere else. Two eight-gigabyte trees
        for one model on a 250 GB disk, and a repair applied to one of them that
        the other never sees.

        Setting it here means every entry point that touches `settings` agrees,
        while an operator's own `TTS_ENV_DIR` still wins.
        """
        os.environ.setdefault("TTS_ENV_DIR", str(self.venvs_dir))

    def s3_key(self, language: str, model_slug: str, filename: str) -> str:
        return f"{self.prefix}/{language}/{model_slug}/{filename}"

    def s3_uri(self, language: str, model_slug: str, filename: str) -> str:
        return f"s3://{self.bucket}/{self.s3_key(language, model_slug, filename)}"

    def meta_path_field(self, language: str, model_slug: str, filename: str) -> str:
        """The `path` column value, matching the reference bucket's `./fake/...` style."""
        return f"./{self.prefix}/{language}/{model_slug}/{filename}"


settings = Settings.from_env()

# At import, not only from `ensure_dirs()`: importing `axory.config` is the one
# thing every entry point does, and the solver's env directory has to be the
# same one no matter which of them is running.
settings.export_solver_env()
