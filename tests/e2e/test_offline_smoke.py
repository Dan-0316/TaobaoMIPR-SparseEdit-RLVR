from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

from taobao_mipr.adapters.mipr_loader import load_mipr_dataset
from taobao_mipr.domain.schemas import SplitAssignment
from taobao_mipr.domain.splits import assert_no_leakage

ROOT = Path(__file__).resolve().parents[2]


def test_offline_post_training_smoke_e2e_and_no_network(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", lambda *args: pytest.fail("unexpected network"))
    cmd = [
        sys.executable,
        "-B",
        str(ROOT / "scripts/run_offline_smoke.py"),
        "--data-dir",
        str(ROOT / "data/fixtures"),
        "--output-dir",
        str(tmp_path),
        "--export-data",
    ]
    subprocess.run(cmd, check=True, cwd=tmp_path)

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    ds = load_mipr_dataset(ROOT / "data/fixtures", check_manifest=True)
    split = SplitAssignment.model_validate(report["split"])
    assert_no_leakage(ds, split)

    assert len(report["sha256"]) == 5
    assert report["data_stats"]["stage2_sft_count"] == len(split.train)
    assert report["data_stats"]["stage1_alite_count"] > 0
    assert report["data_stats"]["stage2_dpo_count"] > 0

    # Check exported files exist
    for fn in (
        "stage1_alite_train.jsonl",
        "stage2_sft_train.jsonl",
        "stage2_dpo_train.jsonl",
        "split.json",
        "report.json",
        "report.md",
    ):
        assert (tmp_path / fn).is_file()

    # Check 3 frozen core tables + 1 permutation audit + dual risk-coverage curves
    assert set(report["core_table_1_test"]) == {
        "Embedding_Base",
        "Official_8B_Reranker",
        "Simulated_TwoTier_Sparse",
        "Oracle_Top20_Sparse",
    }
    assert "all_l1_unseen" in report["core_table_2_seen_unseen"]
    assert "deictic" in report["core_table_3_visual_credit"]
    assert len(report["supp_audit_1_permutation"]["seeds"]) == 5
    assert set(report["dev_risk_coverage_curves"]) == {"single_pass", "two_tier_k3"}
    assert "核心表 1" in md and "核心表 2" in md and "补充审计 1" in md
    # Oracle Top-20 Sparse must beat Embedding Base cleanly with 0 degradation
    assert (
        report["core_table_1_test"]["Oracle_Top20_Sparse"]["metrics"]["ndcg@10"]
        >= report["core_table_1_test"]["Embedding_Base"]["metrics"]["ndcg@10"]
    )
    assert report["core_table_1_test"]["Oracle_Top20_Sparse"]["metrics"]["degradation_rate"] == 0.0
