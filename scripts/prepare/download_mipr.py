"""Download official MIPR static files, build the pinned 80-query fixture,
and optionally stage B1 query images (3,013 unique) or B2 Top-6 product thumbnails.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import zipfile

from PIL import Image
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.adapters.mipr_loader import (
    export_subset_fixture,
    load_mipr_dataset,
    sha256_file,
)
from taobao_mipr.pipeline.prompts import detect_image_mime, resolve_query_image_path

def get_hf_base() -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return f"{endpoint}/datasets/leequeue/MIPR/resolve/main/data"


def get_file_urls() -> dict[str, str]:
    base = get_hf_base()
    return {
        "mipr_query.jsonl": f"{base}/mipr_query.jsonl",
        "mipr_corpus.jsonl": f"{base}/mipr_corpus.jsonl",
        "mipr_annotation.jsonl": f"{base}/mipr_annotation.jsonl",
        "qwen3_vl_embedding_8b_top50.json": f"{base}/baseline/qwen3_vl_embedding_8b_top50.json",
        "qwen3_vl_reranker_8b_top50.json": f"{base}/baseline/qwen3_vl_reranker_8b_top50.json",
    }


def _retry_after_seconds(value: str | None, fallback: float) -> float:
    if not value:
        return fallback
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
            return max(0.0, delay)
        except (TypeError, ValueError, OverflowError):
            return fallback


def _download_with_resume(
    url: str,
    dst: Path,
    *,
    timeout: int = 300,
    chunk_size: int = 262144,
    verify_zip: bool = False,
    session: requests.Session | None = None,
    retries: int = 4,
) -> Path:
    """Download atomically via `.part` file with HTTP Range resume and optional zip integrity check."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    etag_path = part.with_name(part.name + ".etag")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}

    client = session or requests
    with client.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        if resp.status_code == 429 and retries > 1:
            delay = _retry_after_seconds(resp.headers.get("Retry-After"), min(30.0, 5.0 * (2 ** (4 - retries))))
            resp.close()
            time.sleep(min(90.0, max(1.0, delay)))
            return _download_with_resume(
                url, dst, timeout=timeout, chunk_size=chunk_size, verify_zip=verify_zip,
                session=session, retries=retries - 1,
            )
        if resp.status_code == 416 and existing > 0:
            # Partial file already equals or exceeds remote length; retry from scratch if corrupt.
            part.unlink(missing_ok=True)
            return _download_with_resume(
                url, dst, timeout=timeout, chunk_size=chunk_size, verify_zip=verify_zip,
                session=session, retries=retries,
            )
        resp.raise_for_status()
        response_headers = getattr(resp, "headers", {}) or {}
        etag = response_headers.get("ETag")
        if existing and etag and etag_path.exists() and etag_path.read_text(encoding="utf-8") != etag:
            part.unlink(missing_ok=True)
            etag_path.unlink(missing_ok=True)
            return _download_with_resume(
                url, dst, timeout=timeout, chunk_size=chunk_size, verify_zip=verify_zip,
                session=session, retries=retries,
            )
        if existing and resp.status_code == 206:
            content_range = response_headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", content_range)
            if match and int(match.group(1)) != existing:
                raise ValueError(f"HTTP Range resumed at {match.group(1)}, expected {existing}")
        mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
        with part.open(mode) as out:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    out.write(chunk)

        if etag:
            etag_path.write_text(etag, encoding="utf-8")
        expected_size = None
        content_range = response_headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes\s+\d+-(\d+)/(\d+)", content_range)
        if match:
            expected_size = int(match.group(2))
        elif response_headers.get("Content-Length"):
            expected_size = (existing if mode == "ab" else 0) + int(response_headers["Content-Length"])
        if expected_size is not None and part.stat().st_size != expected_size:
            raise IOError(f"Downloaded size mismatch for {url}: {part.stat().st_size} != {expected_size}")

    if verify_zip:
        try:
            with zipfile.ZipFile(part, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise zipfile.BadZipFile(f"Corrupt zip member: {bad}")
        except Exception:
            part.unlink(missing_ok=True)
            etag_path.unlink(missing_ok=True)
            raise

    part.replace(dst)
    etag_path.unlink(missing_ok=True)
    return dst


def download_raw(raw_dir: Path) -> dict:
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_files: dict[str, dict] = {}
    for filename, url in get_file_urls().items():
        dst = raw_dir / filename
        if not dst.exists():
            print(f"Downloading {filename} from {url} ...")
            _download_with_resume(url, dst, timeout=120, chunk_size=131072)
        manifest_files[filename] = {
            "url": url,
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }
    manifest = {"dataset": "leequeue/MIPR", "files": manifest_files}
    (raw_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def audit_query_images(raw_dir: Path, images_dir: Path, *, strict: bool = False) -> dict:
    """Verify staged B1 query images (MIME, dimensions, SHA-256) and write image_manifest.json."""
    ds = load_mipr_dataset(raw_dir, check_manifest=True)
    unique_urls = sorted({q.image_url for q in ds.queries.values()})
    records: dict[str, dict] = {}
    missing: list[str] = []
    corrupted: dict[str, str] = {}

    for img_url in unique_urls:
        path = resolve_query_image_path(images_dir, img_url)
        if path is None:
            missing.append(img_url)
            continue
        try:
            raw = path.read_bytes()
            mime = detect_image_mime(path, raw)
            with Image.open(path) as im:
                width, height = im.size
            records[img_url] = {
                "path": str(path.relative_to(images_dir)).replace("\\", "/"),
                "mime": mime,
                "width": width,
                "height": height,
                "bytes": len(raw),
                "sha256": sha256_file(path),
            }
        except Exception as exc:
            corrupted[img_url] = str(exc)

    summary = {
        "total_unique_query_images": len(unique_urls),
        "verified": len(records),
        "missing_count": len(missing),
        "corrupted_count": len(corrupted),
        "missing": missing[:50],
        "corrupted": corrupted,
        "images": records,
    }
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "query_images_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if strict and (
        summary["verified"] != summary["total_unique_query_images"]
        or summary["missing_count"]
        or summary["corrupted_count"]
    ):
        raise RuntimeError(
            "Query image audit failed: "
            f"verified={summary['verified']}/{summary['total_unique_query_images']}, "
            f"missing={summary['missing_count']}, corrupted={summary['corrupted_count']}"
        )
    return summary


def download_query_images(raw_dir: Path, images_dir: Path, *, workers: int = 16, retries: int = 4) -> dict:
    """Download official MIPR `data/images/query_images/<name>` files (3,013 unique B1 query images)."""
    ds = load_mipr_dataset(raw_dir, check_manifest=True)
    unique_urls = sorted({q.image_url for q in ds.queries.values()})
    target_dir = images_dir / "query_images"
    target_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"{get_hf_base()}/images/query_images"

    pending: list[str] = []
    for img_url in unique_urls:
        out_file = target_dir / Path(img_url).name
        if out_file.is_file() and out_file.stat().st_size > 0:
            try:
                detect_image_mime(out_file, out_file.read_bytes()[:32])
                continue
            except Exception:
                out_file.unlink(missing_ok=True)
        pending.append(img_url)

    print(f"Staging B1 query images from {base_url} (total={len(unique_urls)}, to_download={len(pending)}, workers={workers}) ...")
    thread_local = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            thread_local.session = sess
        return sess

    def _fetch_one(img_url: str) -> tuple[str, str | None]:
        name = Path(img_url).name
        out_file = target_dir / name
        url = f"{base_url}/{img_url}"
        last_err: str | None = None
        for attempt in range(retries):
            try:
                _download_with_resume(
                    url, out_file, timeout=30, session=_get_session(), retries=retries - attempt,
                )
                raw = out_file.read_bytes()
                if not raw:
                    raise IOError("Empty response body")
                detect_image_mime(out_file, raw[:32])
                with Image.open(out_file) as image:
                    image.verify()
                return img_url, None
            except Exception as exc:
                out_file.unlink(missing_ok=True)
                last_err = str(exc)
                if attempt + 1 < retries:
                    time.sleep(min(8.0, 1.0 * (2**attempt)))
        return img_url, last_err

    failed: dict[str, str] = {}
    if pending:
        done = 0
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_fetch_one, img_url) for img_url in pending]
            for fut in as_completed(futs):
                img_url, err = fut.result()
                done += 1
                if err is not None:
                    failed[img_url] = err
                if done % 250 == 0 or done == len(pending):
                    print(f"  progress: {done}/{len(pending)} downloaded (failed={len(failed)})", flush=True)

    if failed:
        print(f"Download failures ({len(failed)}): {list(failed.items())[:10]}", file=sys.stderr)
    return audit_query_images(raw_dir, images_dir, strict=True)


def select_representative_qids(raw_dir: Path, target_size: int = 80) -> list[str]:
    """Select real MIPR queries covering iconic cases, shared-image groups, N1/N2 traps, and L1 anchors."""
    ds = load_mipr_dataset(raw_dir)
    selected: list[str] = []
    seen: set[str] = set()

    def add(qid: str) -> None:
        if qid in ds.queries and qid not in seen:
            seen.add(qid)
            selected.append(qid)

    for qid in ("4", "7", "1", "2", "13", "16"):
        add(qid)

    img_counts = Counter(q.image_url for q in ds.queries.values())
    shared_imgs = [img for img, cnt in img_counts.most_common() if cnt >= 2]
    for img in shared_imgs[:6]:
        for q in sorted(ds.queries.values(), key=lambda x: int(x.qid)):
            if q.image_url == img:
                add(q.qid)

    for qid in sorted(ds.queries.keys(), key=int):
        if len(selected) >= int(target_size * 0.65):
            break
        grades = ds.annotations.get(qid, {})
        top10 = [r.did for r in ds.reranker_run[qid].ranked[:10]]
        if not top10:
            continue
        if grades.get(top10[0]) in ("N1", "N2") and any(grades.get(d) == "L1" for d in top10):
            add(qid)

    for qid in sorted(ds.queries.keys(), key=int):
        if len(selected) >= target_size:
            break
        grades = ds.annotations.get(qid, {})
        top10 = [r.did for r in ds.reranker_run[qid].ranked[:10]]
        if top10 and grades.get(top10[0]) == "L1":
            add(qid)

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--fixture-dir", type=Path, default=Path("data/fixtures"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--fixture-size", type=int, default=80)
    parser.add_argument("--workers", type=int, default=16, help="Concurrent workers for query image download.")
    parser.add_argument("--download-query-images", action="store_true", help="Download B1 3,013 query images.")
    parser.add_argument("--audit-query-images", action="store_true", help="Audit locally staged B1 query images.")
    args = parser.parse_args()

    if args.download_query_images:
        summary = download_query_images(args.raw_dir, args.images_dir, workers=args.workers)
        print(json.dumps({k: v for k, v in summary.items() if k != "images"}, ensure_ascii=False, indent=2))
        return
    if args.audit_query_images:
        summary = audit_query_images(args.raw_dir, args.images_dir, strict=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "images"}, ensure_ascii=False, indent=2))
        return

    raw_manifest = download_raw(args.raw_dir)
    qids = select_representative_qids(args.raw_dir, target_size=args.fixture_size)
    ds = load_mipr_dataset(args.raw_dir)
    fixture_manifest = export_subset_fixture(
        ds,
        qids,
        args.fixture_dir,
        source_meta={"dataset": "leequeue/MIPR", "subset_qids": len(qids), "raw_files": list(raw_manifest["files"])},
    )
    print(f"Prepared {fixture_manifest['num_queries']} queries in {args.fixture_dir}")


if __name__ == "__main__":
    main()
