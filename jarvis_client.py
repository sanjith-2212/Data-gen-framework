"""Env-driven Jarvis API client with configurable paths and JSON payload templates."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import requests


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _bool_env(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if not raw:
        return default
    return raw.lower() in ("1", "true", "yes", "on")


def _split_env(name: str, default: str) -> list[str]:
    raw = _env(name, default)
    return [part.strip().lower() for part in raw.split(",") if part.strip()]


def _dot_get(payload: Any, path: str, default: Any = None) -> Any:
    cur = payload
    for part in [p for p in path.split(".") if p]:
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
            continue
        return default
    return cur


def _render_template(template: str, values: dict[str, Any]) -> str:
    return template.format(**{k: "" if v is None else v for k, v in values.items()})


def _render_json(template: str, values: dict[str, Any]) -> dict[str, Any]:
    rendered = _render_template(template, values)
    return json.loads(rendered) if rendered.strip() else {}


@dataclass
class JarvisClient:
    base_url: str
    api_key: str
    instance_id: str
    auth_header: str
    auth_prefix: str
    start_path: str
    status_path: str
    submit_path: str
    run_status_path: str
    start_method: str
    status_method: str
    submit_method: str
    run_status_method: str
    start_payload_template: str
    submit_payload_template: str
    ready_values: list[str]
    run_success_values: list[str]
    run_failure_values: list[str]
    instance_state_path: str
    run_state_path: str
    run_id_path: str
    remote_workdir: str
    remote_python: str
    remote_command_template: str
    verify_tls: bool
    poll_seconds: float
    ready_timeout_seconds: int
    run_timeout_seconds: int

    @classmethod
    def from_env(cls) -> "JarvisClient":
        return cls(
            base_url=_env("JARVIS_API_BASE_URL"),
            api_key=_env("JARVIS_API_KEY"),
            instance_id=_env("JARVIS_INSTANCE_ID"),
            auth_header=_env("JARVIS_API_AUTH_HEADER", "Authorization"),
            auth_prefix=_env("JARVIS_API_AUTH_PREFIX", "Bearer"),
            start_path=_env("JARVIS_START_PATH", "/instances/{instance_id}/start"),
            status_path=_env("JARVIS_STATUS_PATH", "/instances/{instance_id}"),
            submit_path=_env("JARVIS_SUBMIT_PATH", "/instances/{instance_id}/commands"),
            run_status_path=_env("JARVIS_RUN_STATUS_PATH", "/runs/{run_id}"),
            start_method=_env("JARVIS_START_METHOD", "POST"),
            status_method=_env("JARVIS_STATUS_METHOD", "GET"),
            submit_method=_env("JARVIS_SUBMIT_METHOD", "POST"),
            run_status_method=_env("JARVIS_RUN_STATUS_METHOD", "GET"),
            start_payload_template=_env("JARVIS_START_PAYLOAD_TEMPLATE", "{\"instance_id\":\"{instance_id}\"}"),
            submit_payload_template=_env(
                "JARVIS_SUBMIT_PAYLOAD_TEMPLATE",
                "{\"instance_id\":\"{instance_id}\",\"command\":\"{command}\"}",
            ),
            ready_values=_split_env("JARVIS_READY_VALUES", "ready,running,active"),
            run_success_values=_split_env("JARVIS_RUN_SUCCESS_VALUES", "succeeded,success,completed"),
            run_failure_values=_split_env("JARVIS_RUN_FAILURE_VALUES", "failed,error,cancelled"),
            instance_state_path=_env("JARVIS_INSTANCE_STATE_PATH", "status"),
            run_state_path=_env("JARVIS_RUN_STATE_PATH", "status"),
            run_id_path=_env("JARVIS_RUN_ID_PATH", "id"),
            remote_workdir=_env("JARVIS_REMOTE_WORKDIR"),
            remote_python=_env("JARVIS_REMOTE_PYTHON", "python"),
            remote_command_template=_env(
                "JARVIS_REMOTE_COMMAND_TEMPLATE",
                "cd {workdir} && {python} -m pipeline jarvis-run {args} --remote-mode",
            ),
            verify_tls=not _bool_env("JARVIS_SKIP_TLS_VERIFY", False),
            poll_seconds=float(_env("JARVIS_POLL_SECONDS", "10")),
            ready_timeout_seconds=int(_env("JARVIS_READY_TIMEOUT_SECONDS", "900")),
            run_timeout_seconds=int(_env("JARVIS_RUN_TIMEOUT_SECONDS", "43200")),
        )

    def validate(self) -> None:
        missing = []
        for name, value in (
            ("JARVIS_API_BASE_URL", self.base_url),
            ("JARVIS_API_KEY", self.api_key),
            ("JARVIS_INSTANCE_ID", self.instance_id),
            ("JARVIS_REMOTE_WORKDIR", self.remote_workdir),
        ):
            if not value:
                missing.append(name)
        if missing:
            raise RuntimeError("Missing required Jarvis env vars: " + ", ".join(missing))

    def _headers(self) -> dict[str, str]:
        value = self.api_key
        if self.auth_prefix:
            value = f"{self.auth_prefix} {value}"
        return {"Content-Type": "application/json", self.auth_header: value}

    def _url(self, path_template: str, **values: Any) -> str:
        path = _render_template(path_template, values)
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return self.base_url.rstrip("/") + "/" + path.lstrip("/")

    def _request(
        self,
        method: str,
        path_template: str,
        *,
        payload_template: str = "",
        values: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        values = values or {}
        url = self._url(path_template, **values)
        json_payload = _render_json(payload_template, values) if payload_template else None
        resp = requests.request(
            method.upper(),
            url,
            headers=self._headers(),
            json=json_payload,
            timeout=180,
            verify=self.verify_tls,
        )
        resp.raise_for_status()
        if not resp.text.strip():
            return {}
        try:
            return resp.json()
        except ValueError:
            return {"raw_text": resp.text}

    def start_instance(self) -> dict[str, Any]:
        return self._request(
            self.start_method,
            self.start_path,
            payload_template=self.start_payload_template,
            values={"instance_id": self.instance_id},
        )

    def get_instance_status(self) -> dict[str, Any]:
        return self._request(
            self.status_method,
            self.status_path,
            values={"instance_id": self.instance_id},
        )

    def wait_until_ready(self) -> dict[str, Any]:
        started = time.time()
        while True:
            payload = self.get_instance_status()
            state = str(_dot_get(payload, self.instance_state_path, "")).strip().lower()
            if state in self.ready_values:
                return payload
            if time.time() - started > self.ready_timeout_seconds:
                raise TimeoutError(f"Jarvis instance did not reach ready state, last state={state!r}")
            time.sleep(self.poll_seconds)

    def build_remote_command(self, pipeline_args: list[str]) -> str:
        safe_args = " ".join(json.dumps(arg) for arg in pipeline_args)
        return _render_template(
            self.remote_command_template,
            {
                "instance_id": self.instance_id,
                "workdir": self.remote_workdir,
                "python": self.remote_python,
                "args": safe_args,
            },
        )

    def submit_command(self, command: str) -> dict[str, Any]:
        return self._request(
            self.submit_method,
            self.submit_path,
            payload_template=self.submit_payload_template,
            values={"instance_id": self.instance_id, "command": command},
        )

    def wait_for_run(self, submit_payload: dict[str, Any]) -> dict[str, Any]:
        run_id = _dot_get(submit_payload, self.run_id_path)
        if not run_id:
            return submit_payload
        started = time.time()
        while True:
            payload = self._request(
                self.run_status_method,
                self.run_status_path,
                values={"instance_id": self.instance_id, "run_id": run_id},
            )
            state = str(_dot_get(payload, self.run_state_path, "")).strip().lower()
            if state in self.run_success_values:
                return payload
            if state in self.run_failure_values:
                raise RuntimeError(f"Jarvis remote run failed with state={state!r}: {payload}")
            if time.time() - started > self.run_timeout_seconds:
                raise TimeoutError(f"Jarvis remote run timed out, last state={state!r}")
            time.sleep(self.poll_seconds)
