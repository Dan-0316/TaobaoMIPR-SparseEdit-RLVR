"""Build a self-contained, zero-leakage offline HTML UI for 80-query blind human review.

Blinding guarantee:
  - Reads `image_url` from `blind_key_SEALED.json` ONLY to locate local query images in
    `--images-dir` and embed them as compact base64 JPEG thumbnails.
  - NEVER writes `A_model`, `B_model`, `stratum`, `qid`, `cross_check`, or MIPR grades into
    the generated HTML.
  - Exports rated results in the exact JSON schema accepted by `scripts/eval/score_blind_review.py`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from taobao_mipr.pipeline.prompts import load_query_image_pil


def _encode_image_data_uri(images_dir: Path, image_url: str, *, max_side: int = 480) -> str:
    img = load_query_image_pil(images_dir, image_url, max_side=max_side)
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=84, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_blind_review_html(
    sheet: list[dict],
    sealed_key: dict,
    *,
    images_dir: Path,
    title: str = "TaobaoMIPR 80 题双盲人工评测打分台",
    max_side: int = 480,
) -> str:
    items_meta = sealed_key["items"]
    payload: list[dict] = []
    for row in sheet:
        bid = row["bundle_id"]
        image_url = items_meta[bid]["image_url"]
        try:
            img_uri = _encode_image_data_uri(images_dir, image_url, max_side=max_side)
        except FileNotFoundError:
            img_uri = ""
        # Strictly blind fields only: zero model names, zero MIPR grades, zero strata.
        payload.append(
            {
                "bundle_id": bid,
                "query": row["query"],
                "image_ref": row["image_ref"],
                "image_data_uri": img_uri,
                "list_A_top5": row["list_A_top5"],
                "list_B_top5": row["list_B_top5"],
                "rater1_choice": row.get("rater1_choice", ""),
                "rater2_choice": row.get("rater2_choice", ""),
            }
        )

    storage_key = "mipr_blind_review_" + hashlib.sha256(
        json.dumps([r["bundle_id"] + r["query"] for r in payload], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:12]
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
    background: #F1F5F9;
    color: #0F172A;
  }}
  header {{
    background: linear-gradient(135deg, #0F2744, #1B365D 60%, #0F766E);
    color: #FFF;
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    position: sticky;
    top: 0;
    z-index: 20;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.18);
  }}
  header h1 {{ margin: 0; font-size: 16px; font-weight: 700; }}
  .sub {{ font-size: 12px; color: #CBD5E1; margin-top: 2px; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  select, button {{
    font-family: inherit;
    font-size: 13px;
    border-radius: 7px;
    border: 1px solid rgba(255,255,255,0.28);
    padding: 6px 11px;
    cursor: pointer;
  }}
  select {{ background: #FFF; color: #0F172A; font-weight: 600; }}
  .btn-top {{ background: rgba(255,255,255,0.14); color: #FFF; font-weight: 600; }}
  .btn-top:hover {{ background: rgba(255,255,255,0.25); }}
  .btn-export {{ background: #10B981; border-color: #059669; color: #FFF; font-weight: 700; }}
  .btn-export:hover {{ background: #059669; }}
  .progress-bar-wrap {{
    background: #E2E8F0;
    height: 6px;
    width: 100%;
  }}
  .progress-bar {{
    background: linear-gradient(90deg, #0F766E, #10B981);
    height: 100%;
    width: 0%;
    transition: width 0.2s;
  }}
  main {{
    max-width: 1320px;
    margin: 16px auto;
    padding: 0 16px 28px 16px;
  }}
  .meta-strip {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    background: #FFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 16px;
    margin-bottom: 14px;
  }}
  .qid-pill {{
    background: #1B365D;
    color: #FFF;
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13px;
  }}
  .same-pill {{
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FDE68A;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
  }}
  .diff-pill {{
    background: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 330px 1fr 1fr;
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1024px) {{
    .grid {{ grid-template-columns: 1fr; }}
  }}
  .panel {{
    background: #FFF;
    border: 1px solid #CBD5E1;
    border-radius: 11px;
    padding: 14px;
    box-shadow: 0 1px 4px rgba(15,23,42,0.05);
  }}
  .query-text {{
    font-size: 17px;
    font-weight: 700;
    color: #0F2744;
    background: #F8FAFC;
    border-left: 4px solid #0F766E;
    padding: 10px 12px;
    border-radius: 6px;
    margin-bottom: 12px;
    line-height: 1.45;
  }}
  .query-img {{
    width: 100%;
    max-height: 390px;
    object-fit: contain;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    display: block;
  }}
  .list-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 8px;
    margin-bottom: 10px;
    border-bottom: 2px solid #E2E8F0;
    font-size: 15px;
    font-weight: 800;
    color: #1B365D;
  }}
  .panel.selected-A {{ border: 2.5px solid #2563EB; background: #EFF6FF; }}
  .panel.selected-B {{ border: 2.5px solid #0F766E; background: #F0FDFA; }}
  .item-card {{
    border: 1px solid #E2E8F0;
    background: #FFF;
    border-radius: 8px;
    padding: 9px 11px;
    margin-bottom: 8px;
    transition: opacity 0.15s;
  }}
  .item-card.shared-item {{
    opacity: 0.48;
    background: #F8FAFC;
    border-style: dashed;
  }}
  .item-card.unique-A {{
    border-left: 4px solid #2563EB;
    background: #F8FAFF;
  }}
  .item-card.unique-B {{
    border-left: 4px solid #0F766E;
    background: #F2FDFB;
  }}
  .item-card.rank1 {{
    border: 2px solid #F59E0B;
    background: #FFFBEB;
    opacity: 1 !important;
  }}
  .tag-diff {{
    font-size: 10.5px;
    font-weight: 700;
    padding: 1px 6px;
    border-radius: 999px;
    margin-left: auto;
    flex-shrink: 0;
  }}
  .tag-uniq-a {{ background: #DBEAFE; color: #1D4ED8; }}
  .tag-uniq-b {{ background: #CCFBF1; color: #0F766E; }}
  .tag-shared {{ background: #E2E8F0; color: #475569; }}
  .item-top {{
    display: flex;
    align-items: baseline;
    gap: 7px;
    margin-bottom: 4px;
  }}
  .rank-tag {{
    background: #1E293B;
    color: #FFF;
    font-size: 11px;
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 999px;
    flex-shrink: 0;
  }}
  .item-card.rank1 .rank-tag {{
    background: #D97706;
  }}
  .item-title {{
    font-size: 13.5px;
    font-weight: 600;
    line-height: 1.4;
    color: #0F172A;
  }}
  .item-cat {{
    font-size: 11.5px;
    color: #64748B;
    margin-left: 36px;
  }}
  .vote-bar {{
    margin-top: 16px;
    background: #FFF;
    border: 1px solid #CBD5E1;
    border-radius: 11px;
    padding: 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: center;
    gap: 12px;
  }}
  .vote-btn {{
    min-width: 170px;
    padding: 11px 18px;
    font-size: 15px;
    font-weight: 800;
    border-radius: 9px;
    border: 2px solid transparent;
    transition: transform 0.08s;
  }}
  .vote-btn:active {{ transform: scale(0.98); }}
  .vote-a {{ background: #EFF6FF; color: #1D4ED8; border-color: #93C5FD; }}
  .vote-a.active {{ background: #2563EB; color: #FFF; border-color: #1D4ED8; }}
  .vote-tie {{ background: #F8FAFC; color: #334155; border-color: #CBD5E1; }}
  .vote-tie.active {{ background: #475569; color: #FFF; border-color: #334155; }}
  .vote-b {{ background: #F0FDFA; color: #0F766E; border-color: #5EEAD4; }}
  .vote-b.active {{ background: #0F766E; color: #FFF; border-color: #115E59; }}
  .nav-btn {{
    background: #F1F5F9;
    color: #0F172A;
    border: 1px solid #CBD5E1;
    padding: 9px 14px;
    font-weight: 600;
  }}
  .nav-btn:hover {{ background: #E2E8F0; }}
  .shortcuts {{
    text-align: center;
    font-size: 12px;
    color: #64748B;
    margin-top: 8px;
  }}
  .jump-strip {{
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    justify-content: center;
  }}
  .dot {{
    width: 28px;
    height: 24px;
    font-size: 11px;
    font-weight: 700;
    border-radius: 5px;
    border: 1px solid #CBD5E1;
    background: #FFF;
    color: #475569;
    padding: 0;
  }}
  .dot.rated {{ background: #DCFCE7; border-color: #86EFAC; color: #166534; }}
  .dot.cur {{ background: #1B365D; border-color: #1B365D; color: #FFF; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{title}</h1>
    <div class="sub">严格隐藏模型身份（零泄漏）· 进度自动存于本地浏览器 · 导出后直接接入 <code>score_blind_review.py</code> 拆封计分</div>
  </div>
  <div class="controls">
    <select id="filterSelect" title="按 A/B 客观差异度筛选（零泄漏盲审）">
      <option value="all">全部题目（80 题）</option>
      <option value="diff_top1">只看 Top-1 不同</option>
      <option value="big_diff">只看大差距题（Top-1不同且差≥3条）</option>
    </select>
    <select id="raterSelect" title="切换评审角色">
      <option value="rater1_choice">主评审（rater1）</option>
      <option value="rater2_choice">交叉复核（rater2）</option>
    </select>
    <button class="btn-top" id="btnNextUnrated" title="快捷键 U">下一未评题 (U)</button>
    <button class="btn-top" id="btnImport">导入已有 JSON</button>
    <input type="file" id="fileImport" accept=".json" style="display:none" />
    <button class="btn-export" id="btnExport">导出盲审结果 JSON</button>
  </div>
</header>
<div class="progress-bar-wrap"><div class="progress-bar" id="progBar"></div></div>

<main>
  <div class="meta-strip">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <span class="qid-pill" id="lblId">B001</span>
      <span id="lblIndex" style="font-weight:700;color:#334155;">1 / 80</span>
      <span class="diff-pill" id="lblDiffBadge"></span>
      <span class="same-pill" id="lblSame" style="display:none;">Top-1 相同（可只扫下方高亮差异项）</span>
    </div>
    <div id="lblStats" style="font-size:13px;font-weight:600;color:#0F766E;"></div>
  </div>

  <div class="grid">
    <div class="panel">
      <div class="list-hdr"><span>用户图文查询</span><span style="font-size:12px;color:#64748B;">先看图再看榜</span></div>
      <div class="query-text" id="qText"></div>
      <img class="query-img" id="qImg" alt="用户查询图" />
      <div style="margin-top:10px;font-size:12px;color:#475569;line-height:1.5;">
        <b>盲审打分原则（大白话）：</b><br/>
        1. 重点看 <b>Top-1（金框）</b> 是否真正符合“查询图 + 文字意图”；<br/>
        2. 若 Top-1 差不多，再看第 2–5 名整体相关性与错配垃圾商品多少；<br/>
        3. 难分高下或完全一致选 <b>平局 (TIE)</b>。
      </div>
    </div>

    <div class="panel" id="panelA">
      <div class="list-hdr"><span>榜单 A（Top-5）</span><span style="font-size:12px;color:#2563EB;">快捷键 A</span></div>
      <div id="listA"></div>
    </div>

    <div class="panel" id="panelB">
      <div class="list-hdr"><span>榜单 B（Top-5）</span><span style="font-size:12px;color:#0F766E;">快捷键 B</span></div>
      <div id="listB"></div>
    </div>
  </div>

  <div class="vote-bar">
    <button class="nav-btn" id="btnPrev">← 上一题</button>
    <button class="vote-btn vote-a" id="btnVoteA">榜单 A 更好 (A)</button>
    <button class="vote-btn vote-tie" id="btnVoteT">平局 / 难分高下 (T)</button>
    <button class="vote-btn vote-b" id="btnVoteB">榜单 B 更好 (B)</button>
    <button class="nav-btn" id="btnNext">下一题 →</button>
  </div>
  <div class="shortcuts">快捷键：<b>A</b>=选 A · <b>T</b>=平局 · <b>B</b>=选 B（选中后自动跳下一题）· <b>← / →</b>=切换题目 · <b>U</b>=跳到下一未评题</div>
  <div class="jump-strip" id="jumpStrip"></div>
</main>

<script>
const ITEMS = {data_json};
const STORAGE_KEY = {json.dumps(storage_key)};

let idx = 0;
let raterField = "rater1_choice";
let filterMode = "all";
let choices = {{}};

function itemDiffInfo(it) {{
  const setA = new Set(it.list_A_top5.map(x => x.title));
  const setB = new Set(it.list_B_top5.map(x => x.title));
  let shared = 0;
  for (const t of setA) if (setB.has(t)) shared++;
  const diffTop1 = it.list_A_top5[0].title !== it.list_B_top5[0].title;
  const diffCount = 5 - shared;
  return {{ diffTop1, diffCount, setA, setB }};
}}

function visibleIndices() {{
  const out = [];
  for (let i = 0; i < ITEMS.length; i++) {{
    const d = itemDiffInfo(ITEMS[i]);
    if (filterMode === "all") out.push(i);
    else if (filterMode === "diff_top1" && d.diffTop1) out.push(i);
    else if (filterMode === "big_diff" && d.diffTop1 && d.diffCount >= 3) out.push(i);
  }}
  return out.length ? out : [0];
}}

function loadSaved() {{
  try {{
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) choices = JSON.parse(raw) || {{}};
  }} catch (e) {{ choices = {{}}; }}
  for (const it of ITEMS) {{
    if (!choices[it.bundle_id]) choices[it.bundle_id] = {{ rater1_choice: it.rater1_choice || "", rater2_choice: it.rater2_choice || "" }};
  }}
}}

function saveLocal() {{
  try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(choices)); }} catch (e) {{}}
}}

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function shortCat(cat) {{
  const parts = String(cat || "").split("-").filter(Boolean);
  return parts.length <= 2 ? parts.join(" › ") : parts.slice(-2).join(" › ");
}}

function renderList(el, arr, otherSet, side) {{
  el.innerHTML = arr.map(x => {{
    const isShared = otherSet.has(x.title);
    const cls = ["item-card"];
    if (x.rank === 1) cls.push("rank1");
    if (isShared) cls.push("shared-item");
    else cls.push(side === "A" ? "unique-A" : "unique-B");
    const tag = isShared
      ? '<span class="tag-diff tag-shared">两边都有</span>'
      : (side === "A" ? '<span class="tag-diff tag-uniq-a">仅 A 有</span>' : '<span class="tag-diff tag-uniq-b">仅 B 有</span>');
    return `
      <div class="${{cls.join(" ")}}">
        <div class="item-top">
          <span class="rank-tag">Top-${{x.rank}}</span>
          <span class="item-title">${{esc(x.title)}}</span>
          ${{tag}}
        </div>
        <div class="item-cat" title="${{esc(x.category)}}">${{esc(shortCat(x.category))}}</div>
      </div>
    `;
  }}).join("");
}}

function render() {{
  const vis = visibleIndices();
  if (!vis.includes(idx)) idx = vis[0];
  const posInVis = vis.indexOf(idx);
  const it = ITEMS[idx];
  const d = itemDiffInfo(it);
  const curChoice = (choices[it.bundle_id] || {{}})[raterField] || "";
  document.getElementById("lblId").textContent = it.bundle_id;
  document.getElementById("lblIndex").textContent = `当前视图第 ${{posInVis + 1}} / ${{vis.length}} 题（总第 ${{idx + 1}} 题）`;
  document.getElementById("qText").textContent = it.query;
  const imgEl = document.getElementById("qImg");
  if (it.image_data_uri) {{ imgEl.src = it.image_data_uri; imgEl.style.display = "block"; }}
  else {{ imgEl.style.display = "none"; }}

  const diffBadge = document.getElementById("lblDiffBadge");
  diffBadge.textContent = d.diffTop1 ? `Top-1 不同 · 前5差异 ${{d.diffCount}}/5 条` : `Top-1 相同 · 前5差异 ${{d.diffCount}}/5 条`;
  diffBadge.className = d.diffTop1 ? "diff-pill" : "same-pill";
  document.getElementById("lblSame").style.display = d.diffTop1 ? "none" : "inline-block";

  renderList(document.getElementById("listA"), it.list_A_top5, d.setB, "A");
  renderList(document.getElementById("listB"), it.list_B_top5, d.setA, "B");

  document.getElementById("panelA").className = "panel" + (curChoice === "A" ? " selected-A" : "");
  document.getElementById("panelB").className = "panel" + (curChoice === "B" ? " selected-B" : "");
  document.getElementById("btnVoteA").className = "vote-btn vote-a" + (curChoice === "A" ? " active" : "");
  document.getElementById("btnVoteT").className = "vote-btn vote-tie" + (curChoice === "TIE" ? " active" : "");
  document.getElementById("btnVoteB").className = "vote-btn vote-b" + (curChoice === "B" ? " active" : "");

  let doneAll = 0, doneVis = 0, cA = 0, cB = 0, cT = 0;
  for (let i = 0; i < ITEMS.length; i++) {{
    const v = (choices[ITEMS[i].bundle_id] || {{}})[raterField] || "";
    if (v) {{
      doneAll++;
      if (vis.includes(i)) doneVis++;
      if (v === "A") cA++; else if (v === "B") cB++; else if (v === "TIE") cT++;
    }}
  }}
  document.getElementById("progBar").style.width = `${{(doneVis / vis.length * 100).toFixed(1)}}%`;
  document.getElementById("lblStats").textContent = `当前筛选已评 ${{doneVis}}/${{vis.length}} · 总已评 ${{doneAll}}/${{ITEMS.length}}（A: ${{cA}} · 平局: ${{cT}} · B: ${{cB}}）`;

  const strip = document.getElementById("jumpStrip");
  strip.innerHTML = vis.map(i => {{
    const v = (choices[ITEMS[i].bundle_id] || {{}})[raterField] || "";
    const cls = i === idx ? "dot cur" : (v ? "dot rated" : "dot");
    return `<button class="${{cls}}" data-i="${{i}}" title="${{ITEMS[i].bundle_id}}">${{i + 1}}</button>`;
  }}).join("");
  strip.querySelectorAll("button").forEach(b => b.onclick = () => {{ idx = Number(b.dataset.i); render(); }});
}}

function stepVisible(delta) {{
  const vis = visibleIndices();
  const p = vis.indexOf(idx);
  const nextP = p + delta;
  if (nextP >= 0 && nextP < vis.length) {{ idx = vis[nextP]; render(); }}
}}

function vote(val) {{
  const bid = ITEMS[idx].bundle_id;
  if (!choices[bid]) choices[bid] = {{ rater1_choice: "", rater2_choice: "" }};
  choices[bid][raterField] = val;
  saveLocal();
  render();
  const vis = visibleIndices();
  const p = vis.indexOf(idx);
  if (p >= 0 && p < vis.length - 1) {{
    setTimeout(() => {{ idx = vis[p + 1]; render(); }}, 140);
  }}
}}

function jumpUnrated() {{
  const vis = visibleIndices();
  const curP = Math.max(0, vis.indexOf(idx));
  for (let step = 1; step <= vis.length; step++) {{
    const j = vis[(curP + step) % vis.length];
    if (!((choices[ITEMS[j].bundle_id] || {{}})[raterField])) {{
      idx = j; render(); return;
    }}
  }}
  alert("当前筛选视图下全部题目已打分完成！可点右上角「导出盲审结果 JSON」保存。");
}}

document.getElementById("btnVoteA").onclick = () => vote("A");
document.getElementById("btnVoteT").onclick = () => vote("TIE");
document.getElementById("btnVoteB").onclick = () => vote("B");
document.getElementById("btnPrev").onclick = () => stepVisible(-1);
document.getElementById("btnNext").onclick = () => stepVisible(1);
document.getElementById("btnNextUnrated").onclick = jumpUnrated;
document.getElementById("raterSelect").onchange = (e) => {{ raterField = e.target.value; render(); }};
document.getElementById("filterSelect").onchange = (e) => {{
  filterMode = e.target.value;
  const vis = visibleIndices();
  const firstUnrated = vis.find(i => !((choices[ITEMS[i].bundle_id] || {{}})[raterField]));
  idx = firstUnrated !== undefined ? firstUnrated : vis[0];
  render();
}};

document.getElementById("btnExport").onclick = () => {{
  const out = ITEMS.map(it => ({{
    bundle_id: it.bundle_id,
    query: it.query,
    image_ref: it.image_ref,
    list_A_top5: it.list_A_top5,
    list_B_top5: it.list_B_top5,
    rater1_choice: (choices[it.bundle_id] || {{}}).rater1_choice || "",
    rater2_choice: (choices[it.bundle_id] || {{}}).rater2_choice || "",
  }}));
  const blob = new Blob([JSON.stringify(out, null, 2) + "\\n"], {{ type: "application/json;charset=utf-8" }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "blind_review_rated.json";
  a.click();
  URL.revokeObjectURL(url);
}};

document.getElementById("btnImport").onclick = () => document.getElementById("fileImport").click();
document.getElementById("fileImport").onchange = (e) => {{
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {{
    try {{
      const rows = JSON.parse(reader.result);
      for (const r of rows) {{
        if (r.bundle_id && choices[r.bundle_id]) {{
          if (r.rater1_choice) choices[r.bundle_id].rater1_choice = r.rater1_choice;
          if (r.rater2_choice) choices[r.bundle_id].rater2_choice = r.rater2_choice;
        }}
      }}
      saveLocal();
      render();
      alert("已导入历史打分进度！");
    }} catch (err) {{ alert("JSON 解析失败: " + err); }}
  }};
  reader.readAsText(file, "utf-8");
}};

window.addEventListener("keydown", (e) => {{
  if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === "a") vote("A");
  else if (k === "t") vote("TIE");
  else if (k === "b") vote("B");
  else if (e.key === "ArrowLeft") stepVisible(-1);
  else if (e.key === "ArrowRight") stepVisible(1);
  else if (k === "u") jumpUnrated();
}});

loadSaved();
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--sealed-key", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, default=ROOT / "data/images")
    parser.add_argument("--title", type=str, default="TaobaoMIPR 80 题双盲人工评测打分台")
    parser.add_argument("--max-side", type=int, default=480)
    parser.add_argument("--out-html", type=Path, required=True)
    args = parser.parse_args()

    sheet = json.loads(args.sheet.read_text(encoding="utf-8"))
    sealed_key = json.loads(args.sealed_key.read_text(encoding="utf-8"))
    html = build_blind_review_html(
        sheet, sealed_key, images_dir=args.images_dir, title=args.title, max_side=args.max_side
    )
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    args.out_html.write_text(html, encoding="utf-8")
    print(f"Generated offline blind review UI ({len(sheet)} bundles, {args.out_html.stat().st_size / 1024:.1f} KB) -> {args.out_html}")


if __name__ == "__main__":
    main()
