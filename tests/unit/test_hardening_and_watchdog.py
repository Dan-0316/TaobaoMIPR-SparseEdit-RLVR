from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/prepare"))
sys.path.insert(0, str(ROOT / "scripts/cloud"))
sys.path.insert(0, str(ROOT / "scripts/ops"))

import common as cloud_common  # noqa: E402
import download_mipr  # noqa: E402
import watchdog  # noqa: E402
from taobao_mipr.pipeline.prompts import (  # noqa: E402
    encode_file_data_url,
    load_query_image_pil,
    resize_image_max_side,
)


def test_hf_endpoint_override_and_resumable_zip_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    assert download_mipr.get_hf_base() == "https://hf-mirror.com/datasets/leequeue/MIPR/resolve/main/data"

    # Build a real valid zip bytes buffer and test HTTP 206 Range resume + testzip verification
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("query_images/1.jpg", b"fake-jpeg-bytes")
    full_bytes = buf.getvalue()
    split_at = len(full_bytes) // 2

    dst = tmp_path / "query_images.zip"
    part = dst.with_name(dst.name + ".part")
    part.write_bytes(full_bytes[:split_at])

    seen_headers: list[dict] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: bytes) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size: int = 1024):
            yield self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_get(url: str, headers: dict | None = None, stream: bool = True, timeout: int = 60):
        seen_headers.append(dict(headers or {}))
        return _FakeResp(206, full_bytes[split_at:])

    monkeypatch.setattr(download_mipr.requests, "get", fake_get)
    out = download_mipr._download_with_resume("https://hf-mirror.com/test.zip", dst, verify_zip=True)
    assert out == dst and dst.is_file() and not part.exists()
    assert seen_headers[0]["Range"] == f"bytes={split_at}-"

    # Corrupt zip must raise and delete `.part` without touching final destination
    bad_dst = tmp_path / "corrupt.zip"
    monkeypatch.setattr(download_mipr.requests, "get", lambda *a, **k: _FakeResp(200, b"not-a-zip"))
    with pytest.raises(zipfile.BadZipFile):
        download_mipr._download_with_resume("https://hf-mirror.com/bad.zip", bad_dst, verify_zip=True)
    assert not bad_dst.exists()
    assert not bad_dst.with_name(bad_dst.name + ".part").exists()


def test_unified_image_max_side_resize(tmp_path: Path) -> None:
    img_dir = tmp_path / "query_images"
    img_dir.mkdir(parents=True)
    big_path = img_dir / "big.jpg"
    Image.new("RGB", (2400, 1200), color=(20, 120, 220)).save(big_path, format="JPEG")

    small = resize_image_max_side(Image.new("RGB", (400, 300)), max_side=768)
    assert small.size == (400, 300)

    loaded = load_query_image_pil(tmp_path, "big.jpg", max_side=768)
    assert loaded.size == (768, 384)

    data_url = encode_file_data_url(big_path, max_side=768)
    assert data_url.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
    assert decoded.size == (768, 384)

    # Small non-JPEG inputs use the same RGB/JPEG path as training too.
    png_path = img_dir / "small.png"
    Image.new("RGBA", (64, 32), color=(20, 120, 220, 128)).save(png_path, format="PNG")
    small_url = encode_file_data_url(png_path, max_side=768)
    assert small_url.startswith("data:image/jpeg;base64,")
    small_decoded = Image.open(io.BytesIO(base64.b64decode(small_url.split(",", 1)[1])))
    assert small_decoded.mode == "RGB" and small_decoded.size == (64, 32)


def test_cloud_common_attn_fallback_meta_and_heartbeat(tmp_path: Path) -> None:
    attn = cloud_common.select_attn_implementation("flash_attention_2")
    assert attn in ("flash_attention_2", "sdpa")
    assert cloud_common.select_attn_implementation("sdpa") == "sdpa"

    meta_path = cloud_common.write_run_meta(
        tmp_path,
        stage="stage2_sft",
        base_model="Qwen/Qwen3.8-27B",
        cfg={"seed": 42},
        gpu_info={"gpu_name": "NVIDIA L40S", "total_vram_gb": 48.0, "free_vram_gb": 46.0},
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["stage"] == "stage2_sft"
    assert meta["gpu"]["gpu_name"] == "NVIDIA L40S"

    hb_path = cloud_common.write_heartbeat(tmp_path, stage="stage2_sft", step=50, loss=0.42)
    hb = json.loads(hb_path.read_text(encoding="utf-8"))
    assert hb["step"] == 50
    assert hb["loss"] == pytest.approx(0.42)
    assert hb["disk_free_gb"] > 0


def test_watchdog_health_levels_and_handoff(tmp_path: Path) -> None:
    state_path = tmp_path / "run_state.json"
    log_path = tmp_path / "handoff_log.jsonl"
    st = watchdog.init_ops_files(state_path, log_path)
    assert st["status"] == "idle"
    assert st["governance"]["strategic_lead_and_global_monitor"] == "antigravity"
    assert st["governance"]["code_reviewer_and_step_monitor"] == "codex"
    assert watchdog.evaluate_health(st)["severity"] == "GREEN"

    now = datetime(2026, 12, 26, 10, 0, 0, tzinfo=timezone.utc)
    running = {
        "status": "running",
        "stage": "stage2_sft",
        "active_gpu_owner": "codex",
        "gpu_model": "NVIDIA L40S",
    }

    # Fresh heartbeat -> GREEN
    hb_ok = {"utc_ts": (now - timedelta(minutes=2)).isoformat(), "step": 100, "disk_free_gb": 120.0}
    assert watchdog.evaluate_health(running, hb_ok, now=now)["severity"] == "GREEN"

    # 12 min stale -> YELLOW
    hb_y = {"utc_ts": (now - timedelta(minutes=12)).isoformat(), "step": 100, "disk_free_gb": 120.0}
    assert watchdog.evaluate_health(running, hb_y, now=now)["severity"] == "YELLOW"

    # 16 min stale or NRFR spike -> ORANGE
    hb_o = {"utc_ts": (now - timedelta(minutes=3)).isoformat(), "step": 100, "disk_free_gb": 120.0, "nrfr": 40.0}
    assert watchdog.evaluate_health(running, hb_o, now=now)["severity"] == "ORANGE"

    # 25 min stale or T4 -> RED
    hb_r = {"utc_ts": (now - timedelta(minutes=25)).isoformat(), "step": 100, "disk_free_gb": 120.0}
    assert watchdog.evaluate_health(running, hb_r, now=now)["severity"] == "RED"
    assert watchdog.evaluate_health({**running, "gpu_model": "Tesla T4"}, hb_ok, now=now)["severity"] == "RED"

    # Paused state stays GREEN with explicit no-resume warning
    paused_rep = watchdog.evaluate_health({**running, "status": "paused"}, now=now)
    assert paused_rep["severity"] == "GREEN"
    assert "Paused by user" in paused_rep["alerts"][0]


def test_watchdog_gpu_lease_is_exclusive_and_syncs(tmp_path: Path) -> None:
    state_path = tmp_path / "run_state.json"
    log_path = tmp_path / "handoff_log.jsonl"
    watchdog.init_ops_files(state_path, log_path)
    state, token = watchdog.acquire_gpu_owner(
        state_path, log_path, owner="codex", gpu_model="NVIDIA L40S", stage="arena"
    )
    assert state["active_gpu_owner"] == "codex"
    with pytest.raises(RuntimeError, match="owned by 'codex'"):
        watchdog.acquire_gpu_owner(state_path, log_path, owner="antigravity")
    synced = watchdog.sync_run_state(
        state_path, owner="codex", lease_token=token, stage="arena", step=3, loss=0.42
    )
    assert synced["last_step"] == 3 and synced["last_loss"] == pytest.approx(0.42)
    released = watchdog.release_gpu_owner(state_path, log_path, owner="codex", lease_token=token)
    assert released["active_gpu_owner"] is None and released["status"] == "idle"


def test_representative_fixture_reaches_requested_size() -> None:
    if not (ROOT / "data/raw/manifest.json").is_file():
        pytest.skip("Full MIPR dataset not downloaded under data/raw; run scripts/prepare/download_mipr.py first.")
    qids = download_mipr.select_representative_qids(ROOT / "data/raw", target_size=80)
    assert len(qids) == 80
    assert len(set(qids)) == 80


def test_download_query_images_resumes_after_429_and_strictly_audits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image_buf = io.BytesIO()
    Image.new("RGB", (8, 6), color=(20, 120, 220)).save(image_buf, format="JPEG")
    payload = image_buf.getvalue()
    split = len(payload) // 2
    raw_dir = tmp_path / "raw"
    images_dir = tmp_path / "images"
    raw_dir.mkdir()
    (images_dir / "query_images").mkdir(parents=True)
    monkeypatch.setattr(
        download_mipr,
        "load_mipr_dataset",
        lambda *args, **kwargs: SimpleNamespace(queries={"1": SimpleNamespace(image_url="1.jpg")}),
    )
    monkeypatch.setattr(download_mipr, "get_hf_base", lambda: "https://example.test/data")
    monkeypatch.setattr(download_mipr.time, "sleep", lambda _: None)

    part = images_dir / "query_images" / "1.jpg.part"
    part.write_bytes(payload[:split])
    calls: list[dict] = []

    class Response:
        def __init__(self, status: int, body: bytes, headers: dict[str, str]):
            self.status_code = status
            self._body = body
            self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def close(self):
            return None

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def iter_content(self, chunk_size=1024):
            yield self._body

    class Session:
        def mount(self, *args, **kwargs):
            return None

        def get(self, url, headers=None, stream=True, timeout=30):
            calls.append(dict(headers or {}))
            if len(calls) == 1:
                return Response(429, b"", {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
            return Response(206, payload[split:], {"Content-Range": f"bytes {split}-{len(payload)-1}/{len(payload)}", "ETag": '"v1"'})

    monkeypatch.setattr(download_mipr.requests, "Session", Session)
    summary = download_mipr.download_query_images(raw_dir, images_dir, workers=1, retries=2)
    assert summary["verified"] == 1 and summary["missing_count"] == 0 and summary["corrupted_count"] == 0
    assert calls[1]["Range"] == f"bytes={split}-"
    assert (images_dir / "query_images" / "1.jpg").is_file()


def test_download_query_images_strict_audit_rejects_corrupt_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    raw_dir = tmp_path / "raw"
    images_dir = tmp_path / "images"
    raw_dir.mkdir()
    monkeypatch.setattr(
        download_mipr,
        "load_mipr_dataset",
        lambda *args, **kwargs: SimpleNamespace(queries={"1": SimpleNamespace(image_url="1.jpg")}),
    )
    monkeypatch.setattr(download_mipr, "get_hf_base", lambda: "https://example.test/data")
    monkeypatch.setattr(download_mipr.time, "sleep", lambda _: None)

    class Session:
        def get(self, *args, **kwargs):
            class Response:
                status_code = 200
                headers = {}
                def __enter__(self): return self
                def __exit__(self, *args): return False
                def close(self): return None
                def raise_for_status(self): return None
                def iter_content(self, chunk_size=1024): yield b"not-an-image"
            return Response()

    monkeypatch.setattr(download_mipr.requests, "Session", Session)
    with pytest.raises(RuntimeError, match="Query image audit failed"):
        download_mipr.download_query_images(raw_dir, images_dir, workers=1, retries=1)
