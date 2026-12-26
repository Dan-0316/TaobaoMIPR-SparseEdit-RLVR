from __future__ import annotations

from pathlib import Path
import re

import pytest

from taobao_mipr.adapters.mipr_loader import MIPRDataset, load_mipr_dataset
from taobao_mipr.domain.actions import execute_action
from taobao_mipr.domain.schemas import (
    CandidateMapping,
    ProductRecord,
    QueryRecord,
    RankedItem,
    RankingEntry,
    SplitAssignment,
)
from taobao_mipr.domain.splits import make_split
from taobao_mipr.evaluation.reward import compute_reward
from taobao_mipr.pipeline.data_builder import (
    build_stage1_alite_examples,
    build_stage2_dpo_pairs,
    build_stage2_sft_examples,
)
from taobao_mipr.pipeline.prompts import detect_image_mime, load_query_image_pil

DATA = Path(__file__).resolve().parents[2] / "data"
HEX16 = re.compile(r"\b[0-9a-f]{16}\b")


def _mini_dataset(same_image: bool = False) -> MIPRDataset:
    queries = {
        "1": QueryRecord(qid="1", query="拧紧需要搭配什么工具", image_url="img_a.jpg"),
        "2": QueryRecord(
            qid="2",
            query="想换成带USB接口的怎么选",
            image_url="img_a.jpg" if same_image else "img_b.jpg",
        ),
    }
    corpus = {
        "0000000000000001": ProductRecord(item_id="0000000000000001", title="不锈钢卡箍", pict_url="p1.jpg", treecate_full_path="五金-卡箍"),
        "0000000000000002": ProductRecord(item_id="0000000000000002", title="多功能扳手", pict_url="p2.jpg", treecate_full_path="五金-扳手"),
        "0000000000000003": ProductRecord(item_id="0000000000000003", title="未标注商品", pict_url="p3.jpg", treecate_full_path="五金-其他"),
        "0000000000000004": ProductRecord(item_id="0000000000000004", title="错尺寸扳手", pict_url="p4.jpg", treecate_full_path="五金-扳手"),
        "0000000000000005": ProductRecord(item_id="0000000000000005", title="池外套筒扳手", pict_url="p5.jpg", treecate_full_path="五金-扳手"),
        "0000000000000006": ProductRecord(item_id="0000000000000006", title="池外美标错扳手", pict_url="p6.jpg", treecate_full_path="五金-扳手"),
    }
    annotations = {
        # d3 is UNK; d5(L1) & d6(N1) are outside top-4!
        "1": {
            "0000000000000001": "N2",
            "0000000000000002": "L1",
            "0000000000000004": "N1",
            "0000000000000005": "L1",
            "0000000000000006": "N1",
        },
        "2": {
            "0000000000000002": "L1",
            "0000000000000001": "N2",
            "0000000000000004": "N1",
        },
    }
    emb = {
        "1": RankingEntry(
            qid="1",
            ranked=[
                RankedItem(did="0000000000000001", score=0.9),
                RankedItem(did="0000000000000003", score=0.85),
                RankedItem(did="0000000000000004", score=0.8),
                RankedItem(did="0000000000000002", score=0.7),
            ],
        ),
        "2": RankingEntry(
            qid="2",
            ranked=[
                RankedItem(did="0000000000000002", score=0.9),
                RankedItem(did="0000000000000001", score=0.8),
                RankedItem(did="0000000000000004", score=0.7),
            ],
        ),
    }
    return MIPRDataset(queries=queries, corpus=corpus, annotations=annotations, embedding_run=emb, reranker_run=emb)


def test_stage1_alite_uses_out_of_pool_minimal_contrastives_and_enforces_no_leakage():
    ds = _mini_dataset(same_image=False)
    split = SplitAssignment(train=["1"], dev=["2"], test=[])
    alite = build_stage1_alite_examples(ds, split, partition="train", top_k=4, max_packs_per_query=2)
    assert len(alite) == 2
    assert all(ex["qid"] == "1" and ex["pool_source"] == "out_of_top20_alite" for ex in alite)
    assert all(ex["out_of_top20_items"] >= 1 for ex in alite)
    # Must unlock out-of-pool L1/N1 items (0000...0005 and 0000...0006)
    assert any(ex["out_of_top20_items"] >= 1 for ex in alite)
    # Zero raw 16-hex dids in user or assistant messages
    for ex in alite:
        user_txt = ex["messages"][1]["content"][1]["text"]
        asst_txt = ex["messages"][2]["content"]
        assert not HEX16.search(user_txt)
        assert not HEX16.search(asst_txt)
        assert "<best>" in asst_txt and "<n1>" in asst_txt and "<n2>" in asst_txt

    # Shared-image leakage must raise even with empty group_map
    leaky_ds = _mini_dataset(same_image=True)
    with pytest.raises(ValueError, match="Group leakage"):
        build_stage1_alite_examples(leaky_ds, SplitAssignment(train=["1"], dev=["2"], test=[], group_map={}))


def test_stage2_sft_and_dpo_preserve_all_train_queries_and_hide_raw_dids():
    ds = load_mipr_dataset(DATA / "fixtures", check_manifest=True)
    split = make_split(ds, seed=42)
    sft = build_stage2_sft_examples(ds, split, partition="train", top_k=20, seed=42)
    # Retain 100% of split.train queries (preserving orig Top-1=L1 safety anchors)
    assert len(sft) == len(split.train)
    assert {r["qid"] for r in sft} == set(split.train)

    for row in sft:
        user_text = row["messages"][1]["content"][-1]["text"]
        asst_text = row["messages"][2]["content"]
        assert not HEX16.search(user_text), f"Raw did leaked in user text for {row['qid']}"
        assert not HEX16.search(asst_text), f"Raw did leaked in assistant text for {row['qid']}"
        assert "<think>" not in asst_text
        # Every target action must be executable and strictly safe with reward >= 0
        mapping = CandidateMapping.model_validate(row["mapping"])
        ex = execute_action(asst_text, ds.embedding_run[row["qid"]], mapping, top_k=20)
        assert ex.valid and not ex.used_fallback
        rb = compute_reward(ex, ds.embedding_run[row["qid"]], ds.annotations[row["qid"]], ds.treecate)
        assert rb.tier == "safe" and rb.total >= 0.0

    dpo = build_stage2_dpo_pairs(ds, split, partition="train", top_k=20, max_pairs_per_query=2, min_reward_margin=0.08)
    assert len(dpo) > 0
    assert {p["qid"] for p in dpo} <= set(split.train)
    for pair in dpo:
        assert pair["chosen_reward"] - pair["rejected_reward"] >= 0.08 - 1e-6
        assert pair["chosen"] != pair["rejected"]
        assert not HEX16.search(pair["chosen"]) and not HEX16.search(pair["rejected"])


def test_image_mime_and_visual_audit_conditions(tmp_path: Path):
    qdir = tmp_path / "query_images"
    qdir.mkdir()
    webp = qdir / "sample.webp"
    webp.write_bytes(b"RIFF\x10\x00\x00\x00WEBPVP8 ")
    assert detect_image_mime(webp, webp.read_bytes()) == "image/webp"

    # Blank probe requires no file on disk
    blank = load_query_image_pil(tmp_path, "missing.jpg", condition="blank")
    assert blank.size == (224, 224)

    # Normal & blur probes work on valid JPEG/PNG
    from PIL import Image

    img_a = qdir / "a.jpg"
    img_b = qdir / "b.jpg"
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(img_a, format="JPEG")
    Image.new("RGB", (64, 64), color=(0, 0, 255)).save(img_b, format="JPEG")
    assert load_query_image_pil(tmp_path, "a.jpg", condition="normal").size == (64, 64)
    assert load_query_image_pil(tmp_path, "a.jpg", condition="blur").size == (64, 64)
    mm = load_query_image_pil(tmp_path, "a.jpg", condition="mismatch", mismatch_image_url="b.jpg")
    assert mm.getpixel((32, 32))[2] > 200  # Blue channel from mismatched image b.jpg
