"""Shared read-only watchdog and black-box state manager for Antigravity <-> Codex monitoring.

Governance (locked by user):
  - Antigravity: Strategic lead (major decisions, hardware/backbone calls, end-to-end oversight).
    May edit code, but all code edits MUST be reviewed by Codex.
  - Codex: Code maintainer/reviewer & step-by-step execution monitor.
  - Single active GPU owner at a time to prevent double allocation or directory overwrites.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPS_DIR = ROOT / "artifacts/ops"
DEFAULT_STATE_PATH = DEFAULT_OPS_DIR / "run_state.json"
DEFAULT_LOG_PATH = DEFAULT_OPS_DIR / "handoff_log.jsonl"
DEFAULT_LEASE_TTL_MIN = 30.0


@contextmanager
def _file_lock(path: Path, *, timeout_sec: float = 10.0):
    """Small cross-platform exclusive lock for the shared JSON state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    handle = None
    while handle is None:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            handle = os.fdopen(fd, "w", encoding="utf-8")
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out acquiring state lock {path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        handle.close()
        path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_state(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"State file not found: {path}. Run with --init first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _lease_expired(state: dict, *, now: datetime | None = None, ttl_min: float = DEFAULT_LEASE_TTL_MIN) -> bool:
    updated = _parse_iso(state.get("lease_updated_utc"))
    if updated is None:
        return True
    current = now or _utc_now()
    return (current - updated).total_seconds() >= ttl_min * 60.0


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def init_ops_files(
    state_path: Path = DEFAULT_STATE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    *,
    force: bool = False,
) -> dict:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = _utc_now().isoformat()
    initial_state = {
        "schema_version": 1,
        "governance": {
            "strategic_lead_and_global_monitor": "antigravity",
            "code_reviewer_and_step_monitor": "codex",
            "code_review_required_by": "codex",
        },
        "active_gpu_owner": None,
        "lease_token": None,
        "status": "idle",
        "stage": "pre_gpu_local_verified",
        "base_model": None,
        "gpu_host": None,
        "gpu_model": None,
        "tmux_session": None,
        "remote_run_dir": None,
        "last_step": 0,
        "last_loss": None,
        "last_checkpoint": None,
        "last_heartbeat_utc": None,
        "local_archive_synced": True,
        "lease_updated_utc": now_iso,
        "next_planned_step": "Await Codex code review -> download 3,013 B1 query images -> rent L40S/A800 for <1h arena",
    }
    if force or not state_path.exists():
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(initial_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(state_path)
    if force or not log_path.exists():
        append_handoff_event(
            log_path,
            actor="antigravity",
            event="ops_initialized",
            summary="Initialized shared Antigravity <-> Codex black-box state (idle, zero GPU allocated).",
        )
    return json.loads(state_path.read_text(encoding="utf-8"))


def append_handoff_event(
    log_path: Path,
    *,
    actor: str,
    event: str,
    summary: str,
    extra: dict | None = None,
) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "utc_ts": _utc_now().isoformat(),
        "actor": actor,
        "event": event,
        "summary": summary,
    }
    if extra:
        entry["extra"] = extra
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def acquire_gpu_owner(
    state_path: Path = DEFAULT_STATE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    *,
    owner: str,
    lease_ttl_min: float = DEFAULT_LEASE_TTL_MIN,
    gpu_model: str | None = None,
    gpu_host: str | None = None,
    stage: str | None = None,
) -> tuple[dict, str]:
    """Atomically acquire the single active GPU lease and return `(state, token)`."""
    if owner not in {"antigravity", "codex"}:
        raise ValueError(f"Unsupported GPU owner {owner!r}")
    lock = state_path.with_name(state_path.name + ".lock")
    with _file_lock(lock):
        state = _read_state(state_path)
        previous = state.get("active_gpu_owner")
        if previous and previous != owner and not _lease_expired(state, ttl_min=lease_ttl_min):
            raise RuntimeError(f"GPU lease is owned by {previous!r}; explicit handoff is required")
        token = str(state.get("lease_token") or "") if previous == owner else secrets.token_hex(16)
        now = _utc_now().isoformat()
        state.update(
            {
                "active_gpu_owner": owner,
                "lease_token": token,
                "lease_updated_utc": now,
                "status": "running",
            }
        )
        if gpu_model is not None:
            state["gpu_model"] = gpu_model
        if gpu_host is not None:
            state["gpu_host"] = gpu_host
        if stage is not None:
            state["stage"] = stage
        _atomic_write_json(state_path, state)
    append_handoff_event(
        log_path,
        actor=owner,
        event="gpu_owner_acquired",
        summary=f"Acquired GPU lease for {owner}",
        extra={"lease_token": token, "gpu_model": gpu_model, "gpu_host": gpu_host, "stage": stage},
    )
    return state, token


def sync_run_state(
    state_path: Path,
    *,
    owner: str,
    lease_token: str,
    stage: str,
    step: int,
    loss: float | None = None,
    status: str = "running",
    extra: dict | None = None,
) -> dict:
    """Update the shared state only when the caller owns the current lease."""
    lock = state_path.with_name(state_path.name + ".lock")
    with _file_lock(lock):
        state = _read_state(state_path)
        if state.get("active_gpu_owner") != owner or state.get("lease_token") != lease_token:
            raise RuntimeError("GPU lease mismatch while syncing run state")
        now = _utc_now().isoformat()
        state.update(
            {
                "status": status,
                "stage": stage,
                "last_step": int(step),
                "last_loss": round(float(loss), 6) if loss is not None else None,
                "last_heartbeat_utc": now,
                "lease_updated_utc": now,
            }
        )
        if extra:
            state.update(extra)
        _atomic_write_json(state_path, state)
    return state


def release_gpu_owner(
    state_path: Path = DEFAULT_STATE_PATH,
    log_path: Path = DEFAULT_LOG_PATH,
    *,
    owner: str,
    lease_token: str,
    status: str = "idle",
) -> dict:
    """Release the current lease after verifying owner and token."""
    lock = state_path.with_name(state_path.name + ".lock")
    with _file_lock(lock):
        state = _read_state(state_path)
        if state.get("active_gpu_owner") != owner or state.get("lease_token") != lease_token:
            raise RuntimeError("GPU lease mismatch while releasing run state")
        state.update(
            {
                "active_gpu_owner": None,
                "lease_token": None,
                "lease_updated_utc": _utc_now().isoformat(),
                "status": status,
            }
        )
        _atomic_write_json(state_path, state)
    append_handoff_event(
        log_path,
        actor=owner,
        event="gpu_owner_released",
        summary=f"Released GPU lease for {owner}",
    )
    return state


def evaluate_health(
    state: dict,
    heartbeat: dict | None = None,
    *,
    now: datetime | None = None,
    yellow_stale_min: float = 10.0,
    orange_stale_min: float = 15.0,
    red_stale_min: float = 20.0,
    min_disk_orange_gb: float = 30.0,
    min_disk_red_gb: float = 15.0,
    max_nrfr_alert: float = 35.0,
    max_degradation_alert: float = 8.0,
    max_keep_rate_alert: float = 0.75,
) -> dict:
    """Classify current run health into GREEN / YELLOW / ORANGE / RED with concrete reasons."""
    cur_now = now or _utc_now()
    status = str(state.get("status") or "idle").lower()
    alerts: list[tuple[str, str]] = []  # (severity, message)

    gpu_model = str(state.get("gpu_model") or "")
    if "T4" in gpu_model.upper():
        alerts.append(("RED", f"Forbidden T4 GPU detected ({gpu_model}); release allocation immediately per AGENTS.md"))

    if status in ("idle", "completed"):
        severity = "RED" if any(s == "RED" for s, _ in alerts) else "GREEN"
        return {
            "severity": severity,
            "status": status,
            "stage": state.get("stage"),
            "active_gpu_owner": state.get("active_gpu_owner"),
            "alerts": [m for _, m in alerts],
            "stale_minutes": None,
        }

    if status == "paused":
        paused_severity = "RED" if any(s == "RED" for s, _ in alerts) else "GREEN"
        return {
            "severity": paused_severity,
            "status": "paused",
            "stage": state.get("stage"),
            "active_gpu_owner": state.get("active_gpu_owner"),
            "alerts": [m for _, m in alerts]
            + ["Paused by user; do NOT allocate GPU or resume without explicit user instruction."],
            "stale_minutes": None,
        }

    hb_ts_str = (heartbeat or {}).get("utc_ts") or state.get("last_heartbeat_utc")
    hb_ts = _parse_iso(hb_ts_str)
    stale_min: float | None = None
    if hb_ts is None:
        alerts.append(("ORANGE", "Active run has no recorded heartbeat timestamp"))
    else:
        stale_min = max(0.0, (cur_now - hb_ts).total_seconds() / 60.0)
        if stale_min >= red_stale_min:
            alerts.append(("RED", f"Heartbeat stale for {stale_min:.1f} min (>= {red_stale_min:.0f} min)"))
        elif stale_min >= orange_stale_min:
            alerts.append(("ORANGE", f"Heartbeat stale for {stale_min:.1f} min (>= {orange_stale_min:.0f} min)"))
        elif stale_min >= yellow_stale_min:
            alerts.append(("YELLOW", f"Heartbeat stale for {stale_min:.1f} min (>= {yellow_stale_min:.0f} min)"))

    if heartbeat:
        disk_gb = heartbeat.get("disk_free_gb")
        if disk_gb is not None:
            if float(disk_gb) < min_disk_red_gb:
                alerts.append(("RED", f"Critical low disk space: {disk_gb} GB (< {min_disk_red_gb} GB)"))
            elif float(disk_gb) < min_disk_orange_gb:
                alerts.append(("ORANGE", f"Low disk space: {disk_gb} GB (< {min_disk_orange_gb} GB)"))
        if heartbeat.get("nrfr") is not None and float(heartbeat["nrfr"]) > max_nrfr_alert:
            alerts.append(("ORANGE", f"Visual NRFR alert: {heartbeat['nrfr']}% > {max_nrfr_alert}%"))
        if (
            heartbeat.get("degradation_rate") is not None
            and float(heartbeat["degradation_rate"]) > max_degradation_alert
        ):
            alerts.append(
                ("ORANGE", f"Top-1 degradation spike: {heartbeat['degradation_rate']}% > {max_degradation_alert}%")
            )
        if heartbeat.get("keep_rate") is not None and float(heartbeat["keep_rate"]) > max_keep_rate_alert:
            alerts.append(("ORANGE", f"KEEP collapse alert: {heartbeat['keep_rate']} > {max_keep_rate_alert}"))

    order = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}
    top_sev = "GREEN"
    for sev, _ in alerts:
        if order[sev] > order[top_sev]:
            top_sev = sev

    return {
        "severity": top_sev,
        "status": status,
        "stage": (heartbeat or {}).get("stage") or state.get("stage"),
        "active_gpu_owner": state.get("active_gpu_owner"),
        "step": (heartbeat or {}).get("step", state.get("last_step")),
        "loss": (heartbeat or {}).get("loss", state.get("last_loss")),
        "disk_free_gb": (heartbeat or {}).get("disk_free_gb"),
        "stale_minutes": round(stale_min, 2) if stale_min is not None else None,
        "alerts": [m for _, m in alerts],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--heartbeat", type=Path, default=None, help="Optional synced heartbeat.json path.")
    parser.add_argument("--init", action="store_true", help="Initialize ops state & handoff log if absent.")
    parser.add_argument("--log-event", type=str, default=None, help="Append an event name to handoff_log.jsonl.")
    parser.add_argument("--handoff-to", choices=("antigravity", "codex"), default=None)
    parser.add_argument("--actor", choices=("antigravity", "codex", "user"), default="antigravity")
    parser.add_argument("--summary", type=str, default="")
    parser.add_argument("--lease-token", type=str, default=None)
    args = parser.parse_args()

    if args.init:
        st = init_ops_files(args.state, args.log)
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return

    if args.log_event:
        entry = append_handoff_event(
            args.log, actor=args.actor, event=args.log_event, summary=args.summary or args.log_event
        )
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        return

    if args.handoff_to:
        st = _read_state(args.state)
        prev = st.get("active_gpu_owner")
        if prev == args.handoff_to:
            raise RuntimeError(f"GPU lease is already owned by {args.handoff_to!r}")
        if prev and args.lease_token and st.get("lease_token") != args.lease_token:
            raise RuntimeError("Current GPU lease token does not match")
        if prev and st.get("status") == "running" and not _lease_expired(st):
            raise RuntimeError("Active GPU lease is still fresh; stop or explicitly expire it before handoff")
        lock = args.state.with_name(args.state.name + ".lock")
        with _file_lock(lock):
            st = _read_state(args.state)
            prev = st.get("active_gpu_owner")
            if prev and args.lease_token and st.get("lease_token") != args.lease_token:
                raise RuntimeError("Current GPU lease token does not match")
            if prev == args.handoff_to:
                raise RuntimeError(f"GPU lease is already owned by {args.handoff_to!r}")
            if prev and st.get("status") == "running" and not _lease_expired(st):
                raise RuntimeError("Active GPU lease is still fresh; stop or explicitly expire it before handoff")
            st["active_gpu_owner"] = args.handoff_to
            st["lease_token"] = secrets.token_hex(16)
            st["lease_updated_utc"] = _utc_now().isoformat()
            st["status"] = "running"
            _atomic_write_json(args.state, st)
        append_handoff_event(
            args.log,
            actor=args.actor,
            event="gpu_owner_handoff",
            summary=args.summary or f"Handoff active_gpu_owner: {prev} -> {args.handoff_to}",
            extra={"from": prev, "to": args.handoff_to, "lease_token": st["lease_token"]},
        )
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return

    if not args.state.is_file():
        raise FileNotFoundError(f"State file not found: {args.state}. Run with --init first.")
    state = json.loads(args.state.read_text(encoding="utf-8"))
    hb = json.loads(args.heartbeat.read_text(encoding="utf-8")) if args.heartbeat and args.heartbeat.is_file() else None
    report = evaluate_health(state, hb)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    exit_codes = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}
    sys.exit(exit_codes.get(report["severity"], 2))


if __name__ == "__main__":
    main()
