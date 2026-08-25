"""Blocker notifications for unattended runs.

The operator will not be watching the terminal: "I dont want you to monitor
everything when the main run begins". So anything that actually stops progress
has to push itself out of the box. This module is the only place that decides
how.

Backends, tried in order of what is actually configured:
    ntfy      — default. No credentials at all: publish to a topic URL and the
                phone app (or a browser tab) subscribes to it. Chosen because
                there are no SMS credentials on this host and India's DLT rules
                block unregistered senders to +91 numbers, so an SMS backend
                would have failed silently at the worst possible moment.
    telegram  — used automatically if TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID
                are set. Longer messages than SMS, delivery receipts.
    log       — terminal fallback so a missing backend never raises.

De-duplication matters more than it looks: a crash loop can rediscover the same
blocker hundreds of times a minute, and a notification channel that gets muted
because it spammed is a channel that will be ignored when it finally matters.
`_SUPPRESS_WINDOW_SEC` collapses repeats of the same key.

Global variables:
    _SENT_AT: alert key -> monotonic timestamp of the last send, for dedup.
    _SUPPRESS_WINDOW_SEC: Repeat suppression window, 30 minutes.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Optional

from axory.config import settings
from axory.logging_setup import event, get_logger

log = get_logger("axory.alerts")

_SENT_AT: dict[str, float] = {}
_LOCK = threading.Lock()
_SUPPRESS_WINDOW_SEC = 1800.0


def _post(url: str, data: bytes, headers: dict[str, str], timeout: int = 20) -> bool:
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
        log.warning("alert transport failed url=%s err=%s", url, exc)
        return False


def _send_ntfy(title: str, body: str, priority: str) -> bool:
    if not settings.ntfy_topic:
        return False
    url = f"{settings.ntfy_server.rstrip('/')}/{settings.ntfy_topic}"
    headers = {
        "Title": title[:200],
        # ntfy rejects non-ASCII header values; the body carries the detail
        # anyway, so a transliterated title is an acceptable trade.
        "Priority": priority,
        "Tags": "warning",
        "Content-Type": "text/plain; charset=utf-8",
    }
    headers["Title"] = headers["Title"].encode("ascii", "replace").decode("ascii")
    return _post(url, body.encode("utf-8"), headers)


def _send_telegram(title: str, body: str) -> bool:
    if not (settings.telegram_bot_token and settings.telegram_chat_id):
        return False
    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    payload = json.dumps({
        "chat_id": settings.telegram_chat_id,
        "text": f"*{title}*\n\n{body}"[:4000],
        "parse_mode": "Markdown",
    }).encode("utf-8")
    return _post(url, payload, {"Content-Type": "application/json"})


def alert(
    title: str,
    body: str = "",
    *,
    key: Optional[str] = None,
    priority: str = "high",
    force: bool = False,
) -> bool:
    """Push a blocker notification. Returns True if any backend accepted it.

    `key` controls de-duplication; it defaults to the title, so two different
    failures with the same headline collapse into one. Pass a distinct key
    (e.g. including the model name) when you want them kept apart.
    """
    dedup_key = key or title
    now = time.monotonic()
    if not force:
        with _LOCK:
            last = _SENT_AT.get(dedup_key)
            if last is not None and (now - last) < _SUPPRESS_WINDOW_SEC:
                log.debug("alert suppressed (within window) key=%s", dedup_key)
                return False
            _SENT_AT[dedup_key] = now

    event("alert.raised", title=title, key=dedup_key, priority=priority)
    log.error("ALERT: %s :: %s", title, body.replace("\n", " ")[:500])

    delivered = False
    if settings.telegram_bot_token and settings.telegram_chat_id:
        delivered = _send_telegram(title, body) or delivered
    if settings.ntfy_topic:
        delivered = _send_ntfy(title, body, priority) or delivered

    if not delivered:
        log.error(
            "alert NOT delivered to any backend (configure AXORY_NTFY_TOPIC or "
            "TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID); message was: %s :: %s", title, body
        )
    return delivered


def subscribe_hint() -> str:
    """Human-readable instructions for receiving these alerts."""
    lines = []
    if settings.ntfy_topic:
        lines.append(
            f"ntfy: subscribe at {settings.ntfy_server.rstrip('/')}/{settings.ntfy_topic} "
            f"(or open the ntfy app and add topic '{settings.ntfy_topic}')"
        )
    if settings.telegram_bot_token and settings.telegram_chat_id:
        lines.append(f"telegram: chat_id={settings.telegram_chat_id}")
    if not lines:
        lines.append("no alert backend configured — set AXORY_NTFY_TOPIC in .env")
    return "\n".join(lines)
