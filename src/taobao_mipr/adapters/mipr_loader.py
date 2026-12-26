from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

from taobao_mipr.domain.schemas import (
    ALL_GRADES,
    ProductRecord,
    QueryRecord,
    RankedItem,
    RankingEntry,
)

REQUIRED_FILES = (
    "mipr_query.jsonl",
    "mipr_corpus.jsonl",
    "mipr_annotation.jsonl",
    "qwen3_vl_embedding_8b_top50.json",
    "qwen3_vl_reranker_8b_top50.json",
)


@dataclass
class MIPRDataset:
    queries: dict[str, QueryRecord]
    corpus: dict[str, ProductRecord]
    annotations: dict[str, dict[str, str]]
    embedding_run: dict[str, RankingEntry]
    reranker_run: dict[str, RankingEntry]

    @property
    def treecate(self) -> dict[str, str]:
        return {item_id: prod.treecate_full_path for item_id, prod in self.corpus.items()}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_baseline_path(data_dir: Path, filename: str) -> Path:
    direct = data_dir / filename
    if direct.exists():
        return direct
    nested = data_dir / "baseline" / filename
    if nested.exists():
        return nested
    raise FileNotFoundError(f"Missing baseline file {filename} under {data_dir}")


def load_ranking_file(path: Path) -> dict[str, RankingEntry]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, RankingEntry] = {}
    for entry in raw:
        qid = str(entry["qid"])
        if qid in out:
            raise ValueError(f"Duplicate qid {qid!r} in ranking file {path}")
        ranked: list[RankedItem] = []
        seen_dids: set[str] = set()
        for item in entry["ranked"]:
            did = str(item["did"])
            if did in seen_dids:
                raise ValueError(f"Duplicate candidate did {did!r} for qid={qid} in {path}")
            seen_dids.add(did)
            if "score" not in item or item["score"] is None:
                raise ValueError(f"Missing score for qid={qid}, did={did} in {path}")
            score = float(item["score"])
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for qid={qid}, did={did} in {path}")
            ranked.append(RankedItem(did=did, score=score))
        out[qid] = RankingEntry(qid=qid, ranked=ranked)
    return out


def verify_manifest(data_dir: Path, manifest_path: Path | None = None) -> dict[str, str]:
    manifest_file = manifest_path or (data_dir / "manifest.json")
    if not manifest_file.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_file}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"Manifest {manifest_file} must declare a non-empty 'files' mapping")

    missing_required = [fn for fn in REQUIRED_FILES if fn not in files]
    if missing_required:
        raise ValueError(f"Manifest {manifest_file} missing required files: {missing_required}")

    mismatches: dict[str, str] = {}
    verified: dict[str, str] = {}
    for rel_name, expected in files.items():
        target = data_dir / rel_name
        if not target.exists() and rel_name.endswith("_top50.json"):
            target = data_dir / "baseline" / rel_name
        if not target.exists():
            mismatches[rel_name] = "missing"
            continue
        actual = sha256_file(target)
        expected_hash = expected["sha256"] if isinstance(expected, dict) else str(expected)
        if actual != expected_hash:
            mismatches[rel_name] = f"expected={expected_hash}, actual={actual}"
        else:
            verified[rel_name] = actual
    if mismatches:
        raise ValueError(f"Manifest checksum verification failed: {mismatches}")
    return verified


def load_mipr_dataset(data_dir: Path | str, check_manifest: bool = False) -> MIPRDataset:
    root = Path(data_dir)
    if check_manifest:
        verify_manifest(root)

    queries: dict[str, QueryRecord] = {}
    with (root / "mipr_query.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["idx"])
            if qid in queries:
                raise ValueError(f"Duplicate query idx={qid!r} in mipr_query.jsonl")
            queries[qid] = QueryRecord(
                qid=qid,
                query=str(row["query"]),
                image_url=str(row["image_url"]),
                image_hash=row.get("image_hash"),
            )

    corpus: dict[str, ProductRecord] = {}
    with (root / "mipr_corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            item_id = str(row["item_id"])
            if item_id in corpus:
                raise ValueError(f"Duplicate corpus item_id={item_id!r} in mipr_corpus.jsonl")
            corpus[item_id] = ProductRecord(
                item_id=item_id,
                title=str(row["title"]),
                pict_url=str(row.get("pict_url", "")),
                treecate_full_path=str(row.get("treecate_full_path", "")),
            )

    annotations: dict[str, dict[str, str]] = {}
    with (root / "mipr_annotation.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row["idx"])
            if qid in annotations:
                raise ValueError(f"Duplicate annotation idx={qid!r} in mipr_annotation.jsonl")
            grades: dict[str, str] = {}
            for item in row["items"]:
                item_id = str(item["item_id"])
                if item_id in grades:
                    raise ValueError(
                        f"Duplicate annotation item_id={item_id!r} for qid={qid} in mipr_annotation.jsonl"
                    )
                grade = str(item["final_grade"])
                if grade not in ALL_GRADES:
                    raise ValueError(f"Unexpected grade {grade!r} for qid={qid}")
                grades[item_id] = grade
            annotations[qid] = grades

    embedding_run = load_ranking_file(_resolve_baseline_path(root, "qwen3_vl_embedding_8b_top50.json"))
    reranker_run = load_ranking_file(_resolve_baseline_path(root, "qwen3_vl_reranker_8b_top50.json"))
    return MIPRDataset(
        queries=queries,
        corpus=corpus,
        annotations=annotations,
        embedding_run=embedding_run,
        reranker_run=reranker_run,
    )


def export_subset_fixture(
    dataset: MIPRDataset,
    selected_qids: Iterable[str],
    out_dir: Path | str,
    source_meta: dict | None = None,
) -> dict:
    """Slice a self-contained offline fixture preserving exact official JSON schemas."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    qids = [str(q) for q in selected_qids]

    needed_items: set[str] = set()
    for qid in qids:
        for run in (dataset.embedding_run, dataset.reranker_run):
            if qid in run:
                needed_items.update(r.did for r in run[qid].ranked)
        needed_items.update(dataset.annotations.get(qid, {}).keys())

    with (out / "mipr_query.jsonl").open("w", encoding="utf-8") as f:
        for qid in qids:
            q = dataset.queries[qid]
            row = {"idx": q.qid, "query": q.query, "image_url": q.image_url}
            if q.image_hash:
                row["image_hash"] = q.image_hash
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out / "mipr_corpus.jsonl").open("w", encoding="utf-8") as f:
        for item_id in sorted(needed_items):
            if item_id not in dataset.corpus:
                continue
            p = dataset.corpus[item_id]
            f.write(
                json.dumps(
                    {
                        "item_id": p.item_id,
                        "title": p.title,
                        "pict_url": p.pict_url,
                        "treecate_full_path": p.treecate_full_path,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    with (out / "mipr_annotation.jsonl").open("w", encoding="utf-8") as f:
        for qid in qids:
            items = [
                {"item_id": item_id, "final_grade": grade}
                for item_id, grade in dataset.annotations.get(qid, {}).items()
            ]
            f.write(json.dumps({"idx": qid, "items": items}, ensure_ascii=False) + "\n")

    for filename, run_map in (
        ("qwen3_vl_embedding_8b_top50.json", dataset.embedding_run),
        ("qwen3_vl_reranker_8b_top50.json", dataset.reranker_run),
    ):
        payload = [
            {
                "qid": qid,
                "ranked": [{"did": r.did, "score": r.score} for r in run_map[qid].ranked],
            }
            for qid in qids
            if qid in run_map
        ]
        (out / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    manifest = {
        "source": source_meta or {"dataset": "leequeue/MIPR", "subset_qids": len(qids)},
        "num_queries": len(qids),
        "num_corpus_items": len(needed_items),
        "files": {
            fn: {"bytes": (out / fn).stat().st_size, "sha256": sha256_file(out / fn)}
            for fn in REQUIRED_FILES
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
