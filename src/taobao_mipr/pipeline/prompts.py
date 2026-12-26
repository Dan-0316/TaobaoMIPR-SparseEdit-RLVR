"""Single source of truth for multimodal prompts, image resolution, and visual probes.

Used identically by Stage 1 A-lite training, Stage 2 sparse-action SFT/DPO/Dr.GRPO,
and local open-source vLLM inference.
"""

from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path
from typing import Mapping

from PIL import Image, ImageFilter

from taobao_mipr.domain.schemas import (
    CandidateMapping,
    ImageCondition,
    ProductRecord,
    QueryRecord,
    RankedItem,
)

DEFAULT_MAX_IMAGE_SIDE = 768

STAGE1_SYSTEM_PROMPT = (
    "你是电商多模态导购视觉约束判别专家。用户上传一张商品或场景照片，并提出真实购物需求。"
    "请仔细查看图片中的主体、材质、尺寸或接口特征，判断候选商品里哪些是真正解决问题的最佳方案(best=L1)，"
    "哪些违反关键约束(n1=N1)，哪些只是表面像图里主体却解决不了问题的陷阱(n2=N2)。"
    "只输出严格标签，不要输出任何额外解释："
    "<best>序号列表</best><n1>序号列表</n1><n2>序号列表</n2>（某类为空时留空标签，如<n1></n1>）。"
)

STAGE2_SYSTEM_PROMPT_ACTION_ONLY = (
    "你是电商多模态导购稀疏改榜专家。用户上传一张照片并提出真实购物需求，下方给出召回前20件商品"
    "（已映射为局部短序号，并标注原始召回名次 base_rank）。"
    "请严格依据图片与需求，在以下三种等长单字符模式中选一种执行稀疏改榜：\n"
    "- K：原榜已经足够好，保持不动（不得带 promote/demote）。\n"
    "- L：锁死原第1名（base_rank=1）不动，只优化第2~20名（严禁引用原第1名对应序号，最多 promote 5 个、demote 3 个）。\n"
    "- E：原第1名踩坑（如表面相似本体 N2、违反约束 N1 或无关 N3），必须替换第1名（最多 promote 5 个、demote 3 个）。\n"
    "只输出严格标签，不要输出解释或原始商品ID：\n"
    "<mode>K</mode> 或 <mode>L</mode><promote>7,3</promote><demote>12</demote> 或 <mode>E</mode><promote>9,4</promote><demote>1</demote>"
)

STAGE2_SYSTEM_PROMPT_THINK = (
    "你是电商多模态导购稀疏改榜专家。请先在 <think>...</think> 内用不超过64 token 简写"
    "“图中主体→用户真需求→需避开陷阱”，然后立即输出严格改榜标签（必须先 <think> 再 <mode>，严禁反序或泄露原始商品ID）：\n"
    "- K：保持原榜不动；\n"
    "- L：锁死原第1名（base_rank=1）不动，只改第2~20名（严禁引用原第1名对应序号，promote<=5, demote<=3）；\n"
    "- E：必须替换原第1名（promote<=5, demote<=3）。\n"
    "格式示例：<think>图中为水管卡箍，需拧紧工具，排除卡箍本体</think>\n"
    "<mode>E</mode><promote>9</promote><demote>1</demote>"
)


def resolve_query_image_path(images_dir: Path, image_url: str) -> Path | None:
    """Resolve official MIPR layout (`images_dir/query_images/<name>`) or flat (`images_dir/<name>`)."""
    for candidate in (images_dir / "query_images" / image_url, images_dir / image_url):
        if candidate.is_file():
            return candidate
    return None


def resolve_product_image_path(images_dir: Path, pict_url: str) -> Path | None:
    """Resolve optional B2 candidate product image under `images_dir`."""
    if not pict_url:
        return None
    for candidate in (
        images_dir / "product_images" / pict_url,
        images_dir / "item_images" / pict_url,
        images_dir / pict_url,
    ):
        if candidate.is_file():
            return candidate
    return None


def detect_image_mime(img_path: Path, raw_bytes: bytes) -> str:
    """Detect real MIME type from magic bytes first (falls back to file extension)."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    guessed, _ = mimetypes.guess_type(img_path.name)
    if guessed and guessed.startswith("image/"):
        return guessed
    raise ValueError(f"Unrecognized or corrupted image file: {img_path}")


def resize_image_max_side(img: Image.Image, max_side: int | None = DEFAULT_MAX_IMAGE_SIDE) -> Image.Image:
    """Aspect-preserving downscale capping the longest side at `max_side` (train/eval parity)."""
    if max_side is None or max_side <= 0:
        return img
    w, h = img.size
    longest = max(w, h)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def load_query_image_pil(
    images_dir: Path,
    image_url: str,
    *,
    condition: ImageCondition = "normal",
    mismatch_image_url: str | None = None,
    max_side: int | None = DEFAULT_MAX_IMAGE_SIDE,
) -> Image.Image:
    """Load query image as RGB PIL Image under the requested visual-audit condition."""
    if condition == "blank":
        return Image.new("RGB", (224, 224), color=(128, 128, 128))
    target_url = mismatch_image_url if condition == "mismatch" else image_url
    if not target_url:
        raise ValueError(f"Missing target image url for condition={condition}")
    img_path = resolve_query_image_path(images_dir, target_url)
    if img_path is None:
        raise FileNotFoundError(
            f"Missing query image {target_url!r} under {images_dir} (checked query_images/ and root)"
        )
    with Image.open(img_path) as im:
        rgb = resize_image_max_side(im.convert("RGB"), max_side=max_side)
    if condition == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=24))
    return rgb


def encode_pil_data_url(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def encode_file_data_url(img_path: Path, *, max_side: int | None = DEFAULT_MAX_IMAGE_SIDE) -> str:
    """Encode every image through the same RGB/resize path used by training."""
    raw = img_path.read_bytes()
    if not raw:
        raise ValueError(f"Empty image file: {img_path}")
    detect_image_mime(img_path, raw)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = resize_image_max_side(im.convert("RGB"), max_side=max_side)
    return encode_pil_data_url(rgb, fmt="JPEG")


def build_alite_user_text(
    query: QueryRecord,
    pack_items: list[tuple[int, ProductRecord]],
) -> str:
    """Format a compact 2..4-item Stage 1 A-lite contrastive pack without exposing raw dids."""
    lines = [
        f"用户需求：{query.query}",
        f"请结合查询图片，辨别以下 {len(pack_items)} 个候选商品中的最佳方案(best)、约束冲突(n1)与表面相似陷阱(n2)：",
        "",
    ]
    for idx, prod in pack_items:
        lines.append(f"{idx}. 类目={prod.treecate_full_path} | 标题={prod.title}")
    return "\n".join(lines)


def build_sparse_rerank_user_text(
    query: QueryRecord,
    entry_head: list[RankedItem],
    mapping: CandidateMapping,
    corpus: Mapping[str, ProductRecord],
    *,
    allow_think: bool = False,
) -> str:
    """Single source of truth for Stage 2 Top-20 sparse rerank prompt (no raw dids)."""
    score_by_did = {item.did: item.score for item in entry_head}
    lines = [
        f"用户需求：{query.query}",
        f"当前原排第1名（base_rank=1）对应局部序号：{mapping.top1_display_idx}",
        "提示：使用 L 模式时严禁引用该序号；使用 E 模式时必须替换原第1名。",
        (
            "输出要求：先写 <think>...</think>（≤64 token），再输出 <mode>K|L|E</mode> 及可选 <promote>/<demote>。"
            if allow_think
            else "输出要求：直接输出 <mode>K|L|E</mode> 及可选 <promote>/<demote>，不要输出 <think>。"
        ),
        "",
        f"候选商品列表（共 {mapping.top_k} 件，局部序号 1..{mapping.top_k}）：",
    ]
    for idx in range(1, mapping.top_k + 1):
        did = mapping.display_to_did[idx]
        base_rank = mapping.did_to_base_rank[did]
        score = score_by_did[did]
        prod = corpus.get(did)
        title = prod.title if prod else "<unknown>"
        cate = prod.treecate_full_path if prod else "<unknown>"
        lines.append(
            f"{idx}. base_rank={base_rank} | base_score={score:.4f} | 类目={cate} | 标题={title}"
        )
    return "\n".join(lines)


def build_stage2_messages(
    query: QueryRecord,
    entry_head: list[RankedItem],
    mapping: CandidateMapping,
    corpus: Mapping[str, ProductRecord],
    *,
    allow_think: bool = False,
    images_dir: Path | None = None,
    require_image: bool = True,
    image_condition: ImageCondition = "normal",
    mismatch_image_url: str | None = None,
    candidate_images_top_k: int = 0,
    max_image_side: int | None = DEFAULT_MAX_IMAGE_SIDE,
    for_openai_api: bool = True,
) -> list[dict]:
    """Build multimodal chat messages for Stage 2 training (HF) or local vLLM inference.

    - B1 default (`candidate_images_top_k=0`): high-res query image + text titles/categories.
    - B2 optional (`candidate_images_top_k=6`): adds individual Top-K candidate thumbnails (never Contact Sheet).
    """
    system_prompt = STAGE2_SYSTEM_PROMPT_THINK if allow_think else STAGE2_SYSTEM_PROMPT_ACTION_ONLY
    user_text = build_sparse_rerank_user_text(
        query, entry_head, mapping, corpus, allow_think=allow_think
    )
    user_content: list[dict] = []

    if images_dir is not None:
        if for_openai_api:
            if image_condition == "normal":
                img_path = resolve_query_image_path(images_dir, query.image_url)
                if img_path is None:
                    if require_image:
                        raise FileNotFoundError(
                            f"Missing query image {query.image_url!r} under {images_dir}"
                        )
                else:
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_file_data_url(img_path, max_side=max_image_side)},
                        }
                    )
            else:
                pil_img = load_query_image_pil(
                    images_dir,
                    query.image_url,
                    condition=image_condition,
                    mismatch_image_url=mismatch_image_url,
                    max_side=max_image_side,
                )
                fmt = "PNG" if image_condition == "blank" else "JPEG"
                user_content.append(
                    {"type": "image_url", "image_url": {"url": encode_pil_data_url(pil_img, fmt=fmt)}}
                )
        else:
            img_path = resolve_query_image_path(images_dir, query.image_url)
            if img_path is None and require_image:
                raise FileNotFoundError(
                    f"Missing query image {query.image_url!r} under {images_dir}"
                )
            user_content.append(
                {"type": "image", "image": str(img_path) if img_path else query.image_url}
            )
    else:
        if not for_openai_api:
            user_content.append({"type": "image", "image": query.image_url})

    if candidate_images_top_k > 0 and images_dir is not None:
        for item in entry_head[:candidate_images_top_k]:
            prod = corpus.get(item.did)
            if prod is None or not prod.pict_url:
                continue
            p_path = resolve_product_image_path(images_dir, prod.pict_url)
            if p_path is None:
                if require_image:
                    raise FileNotFoundError(
                        f"Missing B2 candidate image {prod.pict_url!r} for did={item.did}"
                    )
                continue
            idx = mapping.did_to_display[item.did]
            user_content.append({"type": "text", "text": f"[候选商品图 序号={idx}]"})
            if for_openai_api:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_file_data_url(p_path, max_side=max_image_side)},
                    }
                )
            else:
                user_content.append({"type": "image", "image": str(p_path)})

    user_content.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
