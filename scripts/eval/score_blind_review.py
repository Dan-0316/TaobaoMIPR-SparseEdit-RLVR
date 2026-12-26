"""Unseal and score completed 80-query blind human review sheets (win/tie/loss + Cohen's kappa)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    if not labels_a or len(labels_a) != len(labels_b):
        return 0.0
    n = len(labels_a)
    po = sum(a == b for a, b in zip(labels_a, labels_b, strict=True)) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    cats = set(ca) | set(cb)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if pe >= 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def score_blind_review(sheet: list[dict], sealed_key: dict) -> dict:
    left_name = sealed_key["left_name"]
    right_name = sealed_key["right_name"]
    items = sealed_key["items"]

    outcomes = Counter()
    by_stratum: dict[str, Counter] = {}
    r1_overlap: list[str] = []
    r2_overlap: list[str] = []
    mipr_agree = 0
    mipr_comparable = 0

    grade_rank = {"L1": 4, "L2": 3, "N2": 2, "N1": 1, "N3": 0, "UNK": -1}

    for row in sheet:
        bid = row["bundle_id"]
        choice = (row.get("rater1_choice") or "").strip().upper()
        if choice not in ("A", "B", "TIE"):
            continue
        meta = items[bid]
        winner = "TIE" if choice == "TIE" else (meta["A_model"] if choice == "A" else meta["B_model"])
        outcomes[winner] += 1
        by_stratum.setdefault(meta["stratum"], Counter())[winner] += 1

        c2 = (row.get("rater2_choice") or "").strip().upper()
        if c2 in ("A", "B", "TIE"):
            r1_overlap.append(choice)
            r2_overlap.append(c2)

        ga = grade_rank.get(meta["A_top1_mipr_grade"], -1)
        gb = grade_rank.get(meta["B_top1_mipr_grade"], -1)
        if ga != gb and choice in ("A", "B"):
            mipr_comparable += 1
            mipr_winner = "A" if ga > gb else "B"
            if choice == mipr_winner:
                mipr_agree += 1

    rated = sum(outcomes.values())
    raw_agree = (
        sum(a == b for a, b in zip(r1_overlap, r2_overlap, strict=True)) / len(r1_overlap) * 100.0
        if r1_overlap
        else None
    )
    kappa = cohens_kappa(r1_overlap, r2_overlap) if r1_overlap else None
    return {
        "left_name": left_name,
        "right_name": right_name,
        "rated_count": rated,
        "outcomes": dict(outcomes),
        "right_win_rate": outcomes[right_name] / rated * 100.0 if rated else 0.0,
        "left_win_rate": outcomes[left_name] / rated * 100.0 if rated else 0.0,
        "tie_rate": outcomes["TIE"] / rated * 100.0 if rated else 0.0,
        "by_stratum": {k: dict(v) for k, v in by_stratum.items()},
        "cross_check_n": len(r1_overlap),
        "inter_rater_agreement_pct": round(raw_agree, 2) if raw_agree is not None else None,
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "mipr_label_agreement_pct": round(mipr_agree / mipr_comparable * 100.0, 2)
        if mipr_comparable
        else None,
        "mipr_comparable_n": mipr_comparable,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--sealed-key", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    sheet = json.loads(args.sheet.read_text(encoding="utf-8"))
    sealed_key = json.loads(args.sealed_key.read_text(encoding="utf-8"))
    summary = score_blind_review(sheet, sealed_key)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
