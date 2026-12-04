"""Image understanding without the cloud.

Every image becomes one searchable text description built from:

* **OCR** - text in the picture (receipts, slides, whiteboards, signs) via
  RapidOCR (ONNX, models ship inside the pip wheel - no download).
* **Caption** - a sidecar ``photo.jpg.txt`` / ``photo.txt`` or the EXIF
  ImageDescription, if present.
* **Colours** - the dominant colours, named ("orange", "teal"...), so
  "the blue poster" works with no AI model at all.
* **Metadata** - EXIF date and camera, size, orientation, folder and file name.

If ``fastembed`` is installed, CLIP embeddings additionally enable true
text-to-image search ("a dog on a beach") - see :mod:`omnidesk.core.clip`.
"""
from __future__ import annotations

import colorsys
from functools import lru_cache
from pathlib import Path

from PIL import ExifTags, Image, ImageOps

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

_EXIF = {v: k for k, v in ExifTags.TAGS.items()}


def color_name(rgb: tuple[int, int, int]) -> str:
    r, g, b = (c / 255 for c in rgb)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if l > 0.9:
        return "white"
    if l < 0.12:
        return "black"
    if s < 0.18:
        return "gray"
    deg = h * 360
    if l < 0.35 and 15 <= deg < 50:
        return "brown"
    for limit, name in ((15, "red"), (40, "orange"), (68, "yellow"), (160, "green"), (195, "teal"),
                        (255, "blue"), (290, "purple"), (335, "pink"), (361, "red")):
        if deg < limit:
            return name
    return "red"  # pragma: no cover


def dominant_colors(img: Image.Image, k: int = 5, min_share: float = 0.08) -> list[tuple[str, float]]:
    """Named dominant colours with their share of the picture, largest first."""
    small = img.convert("RGB").resize((96, 96))
    q = small.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()[: k * 3]
    counts = sorted(q.getcolors(), reverse=True)
    total = sum(c for c, _ in counts)
    shares: dict[str, float] = {}
    for c, idx in counts:
        name = color_name(tuple(pal[idx * 3: idx * 3 + 3]))
        shares[name] = shares.get(name, 0.0) + c / total
    return [(n, round(s, 3)) for n, s in sorted(shares.items(), key=lambda x: -x[1]) if s >= min_share]


def exif_info(img: Image.Image) -> dict:
    out = {}
    try:
        ex = img.getexif()
    except Exception:
        return out
    for key, name in (("DateTime", "date"), ("Model", "camera"), ("ImageDescription", "description"),
                      ("Make", "make")):
        v = ex.get(_EXIF.get(key, -1))
        if v:
            out[name] = str(v).strip()
    return out


def sidecar_caption(path: Path) -> str:
    for c in (path.with_name(path.name + ".txt"), path.with_suffix(".txt")):
        if c.exists() and c != path:
            return c.read_text(encoding="utf-8", errors="ignore").strip()
    return ""


@lru_cache(maxsize=1)
def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR()


def ocr_available() -> bool:
    return _ocr_engine() is not None


def run_ocr(path: Path, min_conf: float = 0.5) -> str:
    """Text found in the image, in reading order ('' if OCR is not installed)."""
    eng = _ocr_engine()
    if eng is None:
        return ""
    result, _ = eng(str(path))
    if not result:
        return ""
    lines = []
    for box, text, conf in result:
        if float(conf) >= min_conf:
            y = min(p[1] for p in box)
            x = min(p[0] for p in box)
            lines.append((round(y / 12), x, text))
    lines.sort()
    rows: list[list[str]] = []
    last = None
    for row, _, text in lines:
        if row != last:
            rows.append([])
            last = row
        rows[-1].append(text)
    return "\n".join(" ".join(r) for r in rows)


def describe(path: Path, use_ocr: bool = True) -> tuple[str, dict]:
    """Build the searchable description of one image and its metadata."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    meta: dict = {"width": w, "height": h, "orientation": "landscape" if w > h else "portrait" if h > w else "square"}
    meta.update(exif_info(img))
    colors = dominant_colors(img)
    meta["colors"] = colors
    caption = sidecar_caption(path) or meta.get("description", "")
    ocr = run_ocr(path) if use_ocr else ""
    meta["caption"] = caption
    meta["ocr"] = ocr
    parts = [f"Image: {path.stem.replace('_', ' ').replace('-', ' ')}"]
    if caption:
        parts.append(f"Caption: {caption}")
    if ocr:
        parts.append(f"Text in image: {ocr}")
    if colors and colors[0][1] >= 0.3:
        parts.append(f"Dominant colour: {colors[0][0]}.")
    parts.append("Colours: " + ", ".join(n for n, _ in colors))
    parts.append(f"A {meta['orientation']} picture, {w}x{h}, in folder {path.parent.name}.")
    if meta.get("date"):
        parts.append(f"Taken {meta['date']}" + (f" with {meta['camera']}" if meta.get("camera") else "") + ".")
    return "\n".join(parts), meta


def make_thumbnail(path: Path, out: Path, size: int = 320) -> None:
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((size, size))
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, "PNG")
