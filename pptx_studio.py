"""
Presentation Studio for MY AI (100% local rendering + optional key-free NASA/Wikimedia media).
Provides topic-matched themes, public-domain/local photo resolution with aspect-ratio
cropping and offline Pillow illustration fallbacks, multi-layout widescreen slides,
and follow-up image replacement.
"""

import concurrent.futures
import hashlib
import io
import json
import os
import re
import threading
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

MEDIA_CACHE_DIR = os.path.expanduser("~/Library/Application Support/MYAI/pptx_media_cache")
_HTTP_UA = "MYAI-LocalPresentationEngine/1.0 (local macOS app)"

THEMES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "cosmic": {
        "hero_bg": (10, 15, 34),
        "bg": (13, 20, 44),
        "card_bg": (22, 33, 66),
        "card_alt": (28, 41, 80),
        "accent": (56, 189, 248),
        "accent2": (245, 185, 66),
        "title": (248, 250, 252),
        "text": (226, 232, 240),
        "muted": (148, 163, 184),
        "border": (51, 74, 128),
        "table_header": (30, 58, 118),
        "table_row_even": (20, 31, 62),
        "table_row_odd": (26, 39, 76),
        "hero_text": (248, 250, 252),
        "hero_sub": (186, 230, 253),
        "is_dark": 1,
    },
    "executive": {
        "hero_bg": (11, 19, 43),
        "bg": (248, 250, 252),
        "card_bg": (255, 255, 255),
        "card_alt": (241, 245, 249),
        "accent": (14, 165, 233),
        "accent2": (79, 70, 229),
        "title": (15, 23, 42),
        "text": (30, 41, 59),
        "muted": (100, 116, 139),
        "border": (203, 213, 225),
        "table_header": (15, 23, 42),
        "table_row_even": (255, 255, 255),
        "table_row_odd": (241, 245, 249),
        "hero_text": (248, 250, 252),
        "hero_sub": (186, 230, 253),
        "is_dark": 0,
    },
    "nature": {
        "hero_bg": (14, 42, 34),
        "bg": (247, 250, 245),
        "card_bg": (255, 255, 255),
        "card_alt": (236, 245, 236),
        "accent": (16, 185, 129),
        "accent2": (217, 119, 6),
        "title": (20, 42, 34),
        "text": (39, 62, 52),
        "muted": (92, 114, 104),
        "border": (196, 217, 203),
        "table_header": (14, 65, 48),
        "table_row_even": (255, 255, 255),
        "table_row_odd": (239, 247, 241),
        "hero_text": (247, 254, 249),
        "hero_sub": (167, 243, 208),
        "is_dark": 0,
    },
    "medical": {
        "hero_bg": (12, 52, 68),
        "bg": (246, 251, 253),
        "card_bg": (255, 255, 255),
        "card_alt": (234, 246, 250),
        "accent": (13, 148, 136),
        "accent2": (244, 63, 94),
        "title": (15, 41, 56),
        "text": (38, 63, 79),
        "muted": (95, 120, 134),
        "border": (196, 222, 230),
        "table_header": (15, 76, 92),
        "table_row_even": (255, 255, 255),
        "table_row_odd": (237, 247, 250),
        "hero_text": (245, 253, 255),
        "hero_sub": (153, 246, 228),
        "is_dark": 0,
    },
    "editorial": {
        "hero_bg": (34, 24, 24),
        "bg": (252, 249, 244),
        "card_bg": (255, 254, 251),
        "card_alt": (245, 238, 228),
        "accent": (185, 28, 28),
        "accent2": (202, 138, 4),
        "title": (34, 24, 24),
        "text": (58, 46, 42),
        "muted": (120, 105, 98),
        "border": (222, 210, 194),
        "table_header": (55, 36, 34),
        "table_row_even": (255, 254, 251),
        "table_row_odd": (246, 240, 231),
        "hero_text": (254, 250, 243),
        "hero_sub": (253, 224, 171),
        "is_dark": 0,
    },
}

_SPACE_KEYWORDS = (
    "solar system", "solar systems", "planet", "planets", "mercury", "venus", "earth",
    "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "sun", "moon", "lunar",
    "asteroid", "comet", "kuiper", "galaxy", "nebula", "cosmos", "space", "astronomy",
    "astrophysics", "orbit", "telescope", "nasa", "exoplanet", "spacecraft",
)


def pick_theme(topic: str = "", theme_hint: str = "") -> str:
    hint = (theme_hint or "").strip().lower()
    if hint in THEMES:
        return hint
    low = (topic or "").lower()
    if any(k in low for k in _SPACE_KEYWORDS):
        return "cosmic"
    if any(k in low for k in ("climate", "forest", "ecology", "sustainability", "solar energy", "renewable", "wildlife", "biology", "earth science", "ocean")):
        return "nature"
    if any(k in low for k in ("health", "medical", "hospital", "clinical", "biotech", "pharma", "medicine", "anatomy", "disease")):
        return "medical"
    if any(k in low for k in ("history", "art", "culture", "literature", "civilization", "museum", "philosophy", "architecture")):
        return "editorial"
    return "executive"


def _theme_cfg(theme_name: str = "") -> Dict[str, Any]:
    return THEMES.get((theme_name or "").lower(), THEMES["executive"])


def _clean_bullet_text(txt: str) -> str:
    return re.sub(r"^\s*[\-\*\u2022\d\.\)]+\s*", "", str(txt or "").strip())


def _is_space_query(q: str) -> bool:
    low = (q or "").lower()
    return any(k in low for k in _SPACE_KEYWORDS)


def _http_get_json(url: str, timeout: float = 6.0) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return None


def _http_download_bytes(url: str, timeout: float = 8.0) -> Optional[bytes]:
    if not url or not url.startswith(("http://", "https://")):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": _HTTP_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            data = resp.read(12 * 1024 * 1024)
            return data if len(data) >= 4096 else None
    except Exception:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                data = resp.read(12 * 1024 * 1024)
                return data if len(data) >= 4096 else None
        except Exception:
            return None


def _search_nasa_images(query: str) -> List[str]:
    encoded = urllib.parse.quote_plus(query.strip() or "solar system")
    url = f"https://images-api.nasa.gov/search?q={encoded}&media_type=image&page_size=8"
    data = _http_get_json(url, timeout=6.0)
    if not isinstance(data, dict):
        return []
    items = (data.get("collection") or {}).get("items") or []
    urls: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        for link in item.get("links") or []:
            if not isinstance(link, dict):
                continue
            href = str(link.get("href") or "")
            if not href:
                continue
            low = href.lower()
            if link.get("render") == "image" or low.endswith((".jpg", ".jpeg", ".png")):
                # Prefer medium or orig over tiny thumbs
                urls.append(href.replace("http://", "https://", 1))
                break
    return urls


def _search_wikimedia_images(query: str) -> List[str]:
    clean_q = re.sub(r"[^A-Za-z0-9\s\-]+", " ", query or "").strip() or "solar system"
    params = urllib.parse.urlencode({
        "action": "query",
        "generator": "search",
        "gsrsearch": f"{clean_q} filetype:bitmap",
        "gsrnamespace": "6",
        "gsrlimit": "8",
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": "1280",
        "format": "json",
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    data = _http_get_json(url, timeout=6.0)
    if not isinstance(data, dict):
        return []
    pages = ((data.get("query") or {}).get("pages") or {}).values()
    ranked: List[Tuple[int, str]] = []
    for pg in pages:
        if not isinstance(pg, dict):
            continue
        title_low = str(pg.get("title") or "").lower()
        if any(bad in title_low for bad in (".svg", "icon", "logo", "flag of", "map of", "diagram_blank", "button")):
            continue
        infos = pg.get("imageinfo") or []
        if not infos or not isinstance(infos[0], dict):
            continue
        info = infos[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in ("image/jpeg", "image/png", "image/webp"):
            continue
        w = int(info.get("width") or 0)
        h = int(info.get("height") or 0)
        if w < 450 or h < 300:
            continue
        pick_url = str(info.get("thumburl") or info.get("url") or "")
        if not pick_url:
            continue
        score = 1
        if w >= 900 and h >= 500:
            score += 2
        if "nasa" in title_low or "esa" in title_low or "hubble" in title_low:
            score += 1
        ranked.append((score, pick_url))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return [u for _, u in ranked]


def generate_fallback_visual(label: str, theme_name: str = "executive", width: int = 1200, height: int = 900) -> str:
    """Renders a crisp orbital/geometric visual fallback with Pillow so slides never break offline."""
    os.makedirs(MEDIA_CACHE_DIR, exist_ok=True)
    key = hashlib.sha256(f"{theme_name}|{label}|{width}x{height}".encode("utf-8")).hexdigest()[:16]
    out_path = os.path.join(MEDIA_CACHE_DIR, f"fallback_{key}.jpg")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 4096:
        return out_path

    cfg = _theme_cfg(theme_name)
    base_rgb = cfg["hero_bg"]
    accent_rgb = cfg["accent"]
    accent2_rgb = cfg["accent2"]

    img = Image.new("RGB", (width, height), base_rgb)
    draw = ImageDraw.Draw(img)

    # Subtle vertical gradient
    for y in range(0, height, 4):
        t = y / max(height, 1)
        r = int(base_rgb[0] * (1 - 0.35 * t) + accent_rgb[0] * (0.14 * t))
        g = int(base_rgb[1] * (1 - 0.35 * t) + accent_rgb[1] * (0.14 * t))
        b = int(base_rgb[2] * (1 - 0.25 * t) + accent_rgb[2] * (0.18 * t))
        draw.rectangle([0, y, width, y + 4], fill=(min(255, r), min(255, g), min(255, b)))

    # Crisp geometric orbits / spheres motif
    cx, cy = int(width * 0.52), int(height * 0.48)
    for rad, col in ((320, accent_rgb), (230, accent2_rgb), (150, accent_rgb)):
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col, width=3)
    draw.ellipse([cx - 68, cy - 68, cx + 68, cy + 68], fill=accent2_rgb)
    draw.ellipse([cx + 195, cy - 120, cx + 245, cy - 70], fill=accent_rgb)
    draw.ellipse([cx - 260, cy + 120, cx - 220, cy + 160], fill=(226, 232, 240))

    # Minimal starfield dots on cosmic theme
    if theme_name == "cosmic":
        seed = int(hashlib.md5((label or "space").encode("utf-8")).hexdigest()[:8], 16)
        for i in range(65):
            sx = ((seed * (i + 17) * 73) % (width - 40)) + 20
            sy = ((seed * (i + 31) * 137) % (height - 40)) + 20
            sr = 1 if i % 4 else 2
            draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(248, 250, 252))

    # Label badge near bottom
    clean_lbl = re.sub(r"\s+", " ", (label or "Presentation Visual").strip())[:48]
    font_path = "/System/Library/Fonts/HelveticaNeue.ttc"
    try:
        font = ImageFont.truetype(font_path, 34) if os.path.exists(font_path) else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([48, height - 110, width - 48, height - 40], fill=(15, 23, 42))
    draw.text((74, height - 92), clean_lbl, fill=(248, 250, 252), font=font)

    img.save(out_path, format="JPEG", quality=92)
    return out_path


def _find_local_image(query: str) -> Optional[str]:
    try:
        import computer_tools
        hits = computer_tools.find_laptop_files(
            query=query,
            extensions=["jpg", "jpeg", "png", "webp"],
            limit=3,
            max_walk_sec=0.8,
        )
        for h in hits:
            if os.path.isfile(h) and os.path.getsize(h) > 4096:
                return h
    except Exception:
        pass
    return None


def fetch_slide_image(
    query: str,
    theme_name: str = "executive",
    explicit_path: Optional[str] = None,
    prefer_online: bool = True,
    used_urls: Optional[set] = None,
    used_lock: Optional[threading.Lock] = None,
) -> Tuple[str, str]:
    """
    Resolves an image path and returns (local_image_path, attribution_or_source).
    Checks explicit_path -> local cache / local laptop photos -> NASA / Wikimedia -> Pillow fallback.
    """
    if explicit_path:
        exp = os.path.abspath(os.path.expanduser(explicit_path))
        if os.path.isfile(exp) and os.path.getsize(exp) > 1024:
            return exp, "local"

    clean_q = re.sub(r"\s+", " ", (query or "").strip())
    if not clean_q:
        return generate_fallback_visual("Visual Overview", theme_name=theme_name), "generated"

    # Check if user explicitly asks for a local photo when offline
    if not prefer_online:
        loc = _find_local_image(clean_q)
        if loc:
            return loc, "local"
        return generate_fallback_visual(clean_q, theme_name=theme_name), "generated"

    os.makedirs(MEDIA_CACHE_DIR, exist_ok=True)
    # Deterministic cache lookup keyed by query
    q_hash = hashlib.sha256(clean_q.lower().encode("utf-8")).hexdigest()[:16]
    cached_jpg = os.path.join(MEDIA_CACHE_DIR, f"web_{q_hash}.jpg")
    if os.path.isfile(cached_jpg) and os.path.getsize(cached_jpg) > 8192:
        return cached_jpg, "cache"

    candidates: List[Tuple[str, str]] = []
    if _is_space_query(clean_q) or theme_name == "cosmic":
        for u in _search_nasa_images(clean_q):
            candidates.append((u, "NASA Image Library"))
        for u in _search_wikimedia_images(clean_q):
            candidates.append((u, "Wikimedia Commons"))
    else:
        for u in _search_wikimedia_images(clean_q):
            candidates.append((u, "Wikimedia Commons"))

    for url, src_name in candidates:
        if used_urls is not None:
            if used_lock:
                with used_lock:
                    if url in used_urls:
                        continue
            elif url in used_urls:
                continue

        raw_bytes = _http_download_bytes(url, timeout=8.0)
        if not raw_bytes:
            continue
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im = ImageOps.exif_transpose(im)
                if im.width < 320 or im.height < 220:
                    continue
                rgb = im.convert("RGB")
                rgb.save(cached_jpg, format="JPEG", quality=92)
            if used_urls is not None:
                if used_lock:
                    with used_lock:
                        used_urls.add(url)
                else:
                    used_urls.add(url)
            return cached_jpg, src_name
        except Exception:
            continue

    loc = _find_local_image(clean_q)
    if loc:
        return loc, "local"
    return generate_fallback_visual(clean_q, theme_name=theme_name), "generated"


def prepare_image_for_box(
    image_path: str,
    width_in: float,
    height_in: float,
    dpi: int = 160,
) -> str:
    """Center-crops and resizes an image cleanly to match target aspect ratio (no stretching)."""
    target_w = max(320, int(round(width_in * dpi)))
    target_h = max(240, int(round(height_in * dpi)))
    os.makedirs(MEDIA_CACHE_DIR, exist_ok=True)
    key = hashlib.sha256(f"{image_path}|{target_w}x{target_h}".encode("utf-8")).hexdigest()[:16]
    cropped_path = os.path.join(MEDIA_CACHE_DIR, f"fit_{key}.jpg")
    if os.path.isfile(cropped_path) and os.path.getsize(cropped_path) > 4096:
        return cropped_path

    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        fitted = ImageOps.fit(im, (target_w, target_h), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
        fitted.save(cropped_path, format="JPEG", quality=92)
    return cropped_path


def prefetch_slide_images(
    slides_spec: List[Dict[str, Any]],
    topic: str = "",
    theme_name: str = "executive",
    include_images: bool = True,
    max_workers: int = 4,
) -> Dict[int, Tuple[str, str]]:
    """Concurrently resolves and caches images for every slide needing a visual."""
    results: Dict[int, Tuple[str, str]] = {}
    if not include_images:
        return results

    used_urls: set = set()
    used_lock = threading.Lock()
    jobs: List[Tuple[int, str, Optional[str]]] = []

    for idx, sspec in enumerate(slides_spec):
        if not isinstance(sspec, dict):
            continue
        layout = str(sspec.get("layout") or "").lower()
        explicit_path = sspec.get("image_path")
        img_q = str(sspec.get("image_query") or "").strip()
        if layout in ("table", "two_column", "stats") and not img_q and not explicit_path:
            continue
        if not img_q and not explicit_path:
            title_t = str(sspec.get("title") or "").strip()
            img_q = f"{title_t} {topic}".strip() if topic and topic.lower() not in title_t.lower() else title_t
        if img_q or explicit_path:
            jobs.append((idx, img_q, explicit_path))

    if not jobs:
        return results

    def _run_job(job: Tuple[int, str, Optional[str]]) -> Tuple[int, str, str]:
        i, q, exp = job
        path, src = fetch_slide_image(
            query=q,
            theme_name=theme_name,
            explicit_path=exp,
            prefer_online=True,
            used_urls=used_urls,
            used_lock=used_lock,
        )
        return i, path, src

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {pool.submit(_run_job, j): j[0] for j in jobs}
        for fut in concurrent.futures.as_completed(future_map):
            try:
                i, p, src = fut.result()
                results[i] = (p, src)
            except Exception:
                pass
    return results


def _set_bg(slide: Any, rgb: Tuple[int, int, int]) -> None:
    from pptx.dml.color import RGBColor
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(*rgb)


def _add_rect(slide: Any, left_in: float, top_in: float, w_in: float, h_in: float, fill_rgb: Tuple[int, int, int], border_rgb: Optional[Tuple[int, int, int]] = None) -> Any:
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches, Pt
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(*fill_rgb)
    if border_rgb is not None:
        shp.line.color.rgb = RGBColor(*border_rgb)
        shp.line.width = Pt(1.0)
    else:
        shp.line.fill.background()
    return shp


def _add_round_card(slide: Any, left_in: float, top_in: float, w_in: float, h_in: float, fill_rgb: Tuple[int, int, int], border_rgb: Tuple[int, int, int]) -> Any:
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches, Pt
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
    try:
        shp.adjustments[0] = 0.04
    except Exception:
        pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = RGBColor(*fill_rgb)
    shp.line.color.rgb = RGBColor(*border_rgb)
    shp.line.width = Pt(1.2)
    return shp


def _add_picture_framed(
    slide: Any,
    img_path: str,
    left_in: float,
    top_in: float,
    w_in: float,
    h_in: float,
    cfg: Dict[str, Any],
    caption: str = "",
) -> None:
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    _add_round_card(slide, left_in - 0.08, top_in - 0.08, w_in + 0.16, h_in + 0.16, cfg["card_bg"], cfg["border"])
    cropped = prepare_image_for_box(img_path, w_in, h_in)
    slide.shapes.add_picture(cropped, Inches(left_in), Inches(top_in), width=Inches(w_in), height=Inches(h_in))
    if caption:
        cap_box = slide.shapes.add_textbox(Inches(left_in), Inches(top_in + h_in + 0.12), Inches(w_in), Inches(0.32))
        tf = cap_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.text = caption[:80]
        p.font.name = "Helvetica Neue"
        p.font.size = Pt(10.5)
        p.font.color.rgb = RGBColor(*cfg["muted"])


def _add_title_box(slide: Any, prs: Any, title_text: str, left_in: float, top_in: float, w_in: float, h_in: float, cfg: Dict[str, Any], dark_surface: bool = False, font_pt: int = 28) -> None:
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    # Populate placeholder title if present on slide layout, else add textbox
    if slide.shapes.title:
        t_shp = slide.shapes.title
        t_shp.left = Inches(left_in)
        t_shp.top = Inches(top_in)
        t_shp.width = Inches(w_in)
        t_shp.height = Inches(h_in)
    else:
        t_shp = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
    tf = t_shp.text_frame
    tf.word_wrap = True
    tf.text = str(title_text or "")
    color = cfg["hero_text"] if dark_surface else cfg["title"]
    for p in tf.paragraphs:
        p.font.name = "Helvetica Neue"
        p.font.size = Pt(font_pt)
        p.font.bold = True
        p.font.color.rgb = RGBColor(*color)


def _add_bullets_box(
    slide: Any,
    bullets: List[str],
    left_in: float,
    top_in: float,
    w_in: float,
    h_in: float,
    cfg: Dict[str, Any],
    dark_surface: bool = False,
    font_pt: int = 17,
) -> None:
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    # Reuse body placeholder if available so structure/edit tools find bullets cleanly
    if len(slide.placeholders) > 1:
        b_shp = slide.placeholders[1]
        b_shp.left = Inches(left_in)
        b_shp.top = Inches(top_in)
        b_shp.width = Inches(w_in)
        b_shp.height = Inches(h_in)
        tf = b_shp.text_frame
        tf.clear()
    else:
        b_shp = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in))
        tf = b_shp.text_frame
    tf.word_wrap = True
    clean_list = [_clean_bullet_text(b) for b in (bullets or []) if _clean_bullet_text(b)]
    text_rgb = cfg["hero_text"] if dark_surface else cfg["text"]
    for i, b in enumerate(clean_list[:6]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {b}"
        p.space_after = Pt(12)
        p.font.name = "Helvetica Neue"
        p.font.size = Pt(font_pt)
        p.font.color.rgb = RGBColor(*text_rgb)


def _add_footer(slide: Any, prs: Any, deck_title: str, slide_num: int, total_slides: int, cfg: Dict[str, Any], dark_surface: bool = False) -> None:
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    muted = cfg["hero_sub"] if dark_surface else cfg["muted"]
    left_box = slide.shapes.add_textbox(Inches(0.75), Inches(6.95), Inches(8.5), Inches(0.32))
    p1 = left_box.text_frame.paragraphs[0]
    p1.text = (deck_title or "Presentation")[:70]
    p1.font.name = "Helvetica Neue"
    p1.font.size = Pt(10.5)
    p1.font.color.rgb = RGBColor(*muted)

    right_box = slide.shapes.add_textbox(Inches(10.8), Inches(6.95), Inches(1.8), Inches(0.32))
    p2 = right_box.text_frame.paragraphs[0]
    p2.alignment = PP_ALIGN.RIGHT
    p2.text = f"{slide_num} / {total_slides}"
    p2.font.name = "Helvetica Neue"
    p2.font.size = Pt(10.5)
    p2.font.bold = True
    p2.font.color.rgb = RGBColor(*muted)


def _add_table(slide: Any, tbl_spec: Dict[str, Any], left_in: float, top_in: float, w_in: float, h_in: float, cfg: Dict[str, Any]) -> None:
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    headers = [str(x) for x in (tbl_spec.get("headers") or [])]
    rows_data = [[str(c) for c in r] for r in (tbl_spec.get("rows") or []) if isinstance(r, (list, tuple))]
    all_rows = ([headers] if headers else []) + rows_data[:8]
    if not all_rows:
        return
    ncols = max(1, max(len(r) for r in all_rows))
    shape_tbl = slide.shapes.add_table(len(all_rows), ncols, Inches(left_in), Inches(top_in), Inches(w_in), Inches(h_in)).table
    for r_i, row_vals in enumerate(all_rows):
        is_hdr = r_i == 0 and bool(headers)
        row_fill = cfg["table_header"] if is_hdr else (cfg["table_row_even"] if r_i % 2 == 1 else cfg["table_row_odd"])
        for c_i in range(ncols):
            cell = shape_tbl.cell(r_i, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(*row_fill)
            cell.text = row_vals[c_i] if c_i < len(row_vals) else ""
            for p in cell.text_frame.paragraphs:
                p.font.name = "Helvetica Neue"
                p.font.size = Pt(14 if is_hdr else 13)
                p.font.bold = is_hdr or (c_i == 0)
                if is_hdr:
                    p.font.color.rgb = RGBColor(248, 250, 252)
                else:
                    p.font.color.rgb = RGBColor(*cfg["text"])


def _synthesize_stats(sspec: Dict[str, Any]) -> List[Dict[str, str]]:
    raw_stats = sspec.get("stats") or []
    out: List[Dict[str, str]] = []
    for item in raw_stats:
        if isinstance(item, dict) and (item.get("value") or item.get("label")):
            out.append({"value": str(item.get("value") or "—")[:24], "label": str(item.get("label") or "")[:48]})
    if len(out) >= 2:
        return out[:3]
    for b in sspec.get("bullets") or []:
        clean = _clean_bullet_text(str(b))
        if ":" in clean:
            k, v = clean.split(":", 1)
            out.append({"value": v.strip()[:22], "label": k.strip()[:42]})
        else:
            words = clean.split()
            out.append({"value": " ".join(words[:2])[:22], "label": clean[:44]})
        if len(out) == 3:
            break
    while len(out) < 3:
        out.append({"value": f"0{len(out)+1}", "label": "Key Highlight"})
    return out[:3]


def render_rich_slide(
    prs: Any,
    sspec: Dict[str, Any],
    slide_num: int,
    total_slides: int,
    deck_title: str,
    theme_name: str,
    media_info: Optional[Tuple[str, str]] = None,
) -> None:
    """Renders a single slide using one of 7 presentation layouts."""
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt

    cfg = _theme_cfg(theme_name)
    is_dark_theme = bool(cfg.get("is_dark"))
    layout = str(sspec.get("layout") or "").lower().strip()
    if not layout:
        if slide_num == 1:
            layout = "cover"
        elif slide_num == total_slides and total_slides >= 4:
            layout = "closing"
        elif sspec.get("table"):
            layout = "table"
        elif sspec.get("stats"):
            layout = "stats"
        elif sspec.get("left_bullets") and sspec.get("right_bullets"):
            layout = "two_column"
        elif media_info:
            layout = "image_right" if slide_num % 2 == 0 else "image_left"
        else:
            layout = "image_right" if (slide_num % 2 == 0) else "image_left"

    title_txt = str(sspec.get("title") or deck_title or f"Slide {slide_num}")
    bullets = [str(b) for b in (sspec.get("bullets") or []) if str(b).strip()]
    subtitle = str(sspec.get("subtitle") or "")
    if not subtitle and layout == "cover" and bullets:
        subtitle = " • ".join(_clean_bullet_text(b) for b in bullets[:2])

    img_path = media_info[0] if media_info else None
    img_src = media_info[1] if media_info else ""
    img_cap = str(sspec.get("caption") or (f"Source: {img_src}" if img_src and img_src != "generated" else ""))

    if layout == "cover":
        # Title layout preserves slide.shapes.title for structure/edit compatibility
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        _set_bg(slide, cfg["hero_bg"])
        _add_rect(slide, 0.0, 0.0, 0.28, 7.5, cfg["accent"])
        _add_rect(slide, 0.85, 1.55, 1.1, 0.08, cfg["accent2"])

        title_w = 6.2 if img_path else 11.4
        _add_title_box(slide, prs, title_txt, 0.85, 1.85, title_w, 2.2, cfg, dark_surface=True, font_pt=40)

        if len(slide.placeholders) > 1:
            sub_shp = slide.placeholders[1]
            sub_shp.left = Inches(0.85)
            sub_shp.top = Inches(4.25)
            sub_shp.width = Inches(title_w)
            sub_shp.height = Inches(1.4)
            tf = sub_shp.text_frame
            tf.clear()
            tf.word_wrap = True
            if subtitle:
                p = tf.paragraphs[0]
                p.text = subtitle
                p.font.name = "Helvetica Neue"
                p.font.size = Pt(20)
                p.font.color.rgb = RGBColor(*cfg["hero_sub"])

        if img_path:
            _add_picture_framed(slide, img_path, 7.45, 1.15, 5.15, 5.15, cfg, caption=img_cap)

        badge = slide.shapes.add_textbox(Inches(0.85), Inches(6.65), Inches(6.0), Inches(0.4))
        pb = badge.text_frame.paragraphs[0]
        pb.text = f"{total_slides}-Slide Visual Presentation"
        pb.font.name = "Helvetica Neue"
        pb.font.size = Pt(12)
        pb.font.bold = True
        pb.font.color.rgb = RGBColor(*cfg["accent2"])

    elif layout == "closing":
        slide = prs.slides.add_slide(prs.slide_layouts[1] if len(prs.slide_layouts) > 1 else prs.slide_layouts[0])
        _set_bg(slide, cfg["hero_bg"])
        _add_rect(slide, 0.0, 0.0, 13.333, 0.14, cfg["accent2"])
        text_w = 6.5 if img_path else 11.5
        _add_title_box(slide, prs, title_txt, 0.85, 0.65, text_w, 1.0, cfg, dark_surface=True, font_pt=32)
        _add_rect(slide, 0.85, 1.65, 1.2, 0.06, cfg["accent"])
        _add_bullets_box(slide, bullets, 0.85, 1.95, text_w, 4.5, cfg, dark_surface=True, font_pt=18)
        if img_path:
            _add_picture_framed(slide, img_path, 7.75, 1.4, 4.8, 4.7, cfg, caption=img_cap)
        _add_footer(slide, prs, deck_title, slide_num, total_slides, cfg, dark_surface=True)

    elif layout in ("image_right", "image_left") and img_path:
        slide = prs.slides.add_slide(prs.slide_layouts[1] if len(prs.slide_layouts) > 1 else prs.slide_layouts[0])
        _set_bg(slide, cfg["bg"])
        _add_rect(slide, 0.0, 0.0, 13.333, 0.14, cfg["accent"])
        _add_title_box(slide, prs, title_txt, 0.85, 0.42, 11.6, 0.9, cfg, dark_surface=is_dark_theme, font_pt=28)
        _add_rect(slide, 0.85, 1.32, 1.0, 0.05, cfg["accent2"])

        if layout == "image_right":
            _add_round_card(slide, 0.80, 1.58, 6.25, 4.95, cfg["card_bg"], cfg["border"])
            _add_bullets_box(slide, bullets, 1.05, 1.82, 5.75, 4.45, cfg, dark_surface=is_dark_theme, font_pt=17)
            _add_picture_framed(slide, img_path, 7.42, 1.62, 5.12, 4.72, cfg, caption=img_cap)
        else:
            _add_picture_framed(slide, img_path, 0.82, 1.62, 5.12, 4.72, cfg, caption=img_cap)
            _add_round_card(slide, 6.28, 1.58, 6.25, 4.95, cfg["card_bg"], cfg["border"])
            _add_bullets_box(slide, bullets, 6.53, 1.82, 5.75, 4.45, cfg, dark_surface=is_dark_theme, font_pt=17)

        _add_footer(slide, prs, deck_title, slide_num, total_slides, cfg, dark_surface=is_dark_theme)

    elif layout == "stats":
        slide = prs.slides.add_slide(prs.slide_layouts[1] if len(prs.slide_layouts) > 1 else prs.slide_layouts[0])
        _set_bg(slide, cfg["bg"])
        _add_rect(slide, 0.0, 0.0, 13.333, 0.14, cfg["accent"])
        _add_title_box(slide, prs, title_txt, 0.85, 0.42, 11.6, 0.9, cfg, dark_surface=is_dark_theme, font_pt=28)
        _add_rect(slide, 0.85, 1.32, 1.0, 0.05, cfg["accent2"])

        cards = _synthesize_stats(sspec)
        card_w = 3.68
        gap = 0.28
        for c_idx, card in enumerate(cards):
            cx = 0.85 + c_idx * (card_w + gap)
            _add_round_card(slide, cx, 1.65, card_w, 2.05, cfg["card_bg"], cfg["border"])
            _add_rect(slide, cx + 0.24, 1.9, 0.65, 0.06, cfg["accent2"] if c_idx == 1 else cfg["accent"])
            v_box = slide.shapes.add_textbox(Inches(cx + 0.24), Inches(2.08), Inches(card_w - 0.48), Inches(0.8))
            pv = v_box.text_frame.paragraphs[0]
            pv.text = card["value"]
            pv.font.name = "Helvetica Neue"
            pv.font.size = Pt(28)
            pv.font.bold = True
            pv.font.color.rgb = RGBColor(*cfg["accent"])

            l_box = slide.shapes.add_textbox(Inches(cx + 0.24), Inches(2.92), Inches(card_w - 0.48), Inches(0.65))
            l_tf = l_box.text_frame
            l_tf.word_wrap = True
            pl = l_tf.paragraphs[0]
            pl.text = card["label"]
            pl.font.name = "Helvetica Neue"
            pl.font.size = Pt(14)
            pl.font.color.rgb = RGBColor(*cfg["text"])

        if bullets:
            _add_round_card(slide, 0.85, 3.98, 11.63, 2.65, cfg["card_alt"], cfg["border"])
            _add_bullets_box(slide, bullets[:3], 1.12, 4.18, 11.1, 2.3, cfg, dark_surface=is_dark_theme, font_pt=16)

        _add_footer(slide, prs, deck_title, slide_num, total_slides, cfg, dark_surface=is_dark_theme)

    elif layout == "two_column":
        slide = prs.slides.add_slide(prs.slide_layouts[1] if len(prs.slide_layouts) > 1 else prs.slide_layouts[0])
        _set_bg(slide, cfg["bg"])
        _add_rect(slide, 0.0, 0.0, 13.333, 0.14, cfg["accent"])
        _add_title_box(slide, prs, title_txt, 0.85, 0.42, 11.6, 0.9, cfg, dark_surface=is_dark_theme, font_pt=28)
        _add_rect(slide, 0.85, 1.32, 1.0, 0.05, cfg["accent2"])

        left_t = str(sspec.get("left_title") or "Part 1")
        right_t = str(sspec.get("right_title") or "Part 2")
        left_b = [str(x) for x in (sspec.get("left_bullets") or []) if str(x).strip()]
        right_b = [str(x) for x in (sspec.get("right_bullets") or []) if str(x).strip()]
        if not left_b and not right_b:
            mid = max(1, len(bullets) // 2)
            left_b = bullets[:mid]
            right_b = bullets[mid:] or bullets[:1]

        _add_round_card(slide, 0.85, 1.62, 5.65, 5.0, cfg["card_bg"], cfg["border"])
        _add_rect(slide, 0.85, 1.62, 5.65, 0.1, cfg["accent"])
        lt_box = slide.shapes.add_textbox(Inches(1.12), Inches(1.86), Inches(5.1), Inches(0.55))
        plt = lt_box.text_frame.paragraphs[0]
        plt.text = left_t
        plt.font.name = "Helvetica Neue"
        plt.font.size = Pt(20)
        plt.font.bold = True
        plt.font.color.rgb = RGBColor(*cfg["accent"])

        l_txt = slide.shapes.add_textbox(Inches(1.12), Inches(2.5), Inches(5.1), Inches(3.85))
        l_tf = l_txt.text_frame
        l_tf.word_wrap = True
        for i, b in enumerate(left_b[:5]):
            p = l_tf.paragraphs[0] if i == 0 else l_tf.add_paragraph()
            p.text = f"•  {_clean_bullet_text(b)}"
            p.space_after = Pt(11)
            p.font.name = "Helvetica Neue"
            p.font.size = Pt(16)
            p.font.color.rgb = RGBColor(*cfg["text"])

        _add_round_card(slide, 6.83, 1.62, 5.65, 5.0, cfg["card_bg"], cfg["border"])
        _add_rect(slide, 6.83, 1.62, 5.65, 0.1, cfg["accent2"])
        rt_box = slide.shapes.add_textbox(Inches(7.1), Inches(1.86), Inches(5.1), Inches(0.55))
        prt = rt_box.text_frame.paragraphs[0]
        prt.text = right_t
        prt.font.name = "Helvetica Neue"
        prt.font.size = Pt(20)
        prt.font.bold = True
        prt.font.color.rgb = RGBColor(*cfg["accent2"])

        # Put right column into body placeholder so edit/read captures both columns cleanly
        _add_bullets_box(slide, right_b[:5], 7.1, 2.5, 5.1, 3.85, cfg, dark_surface=is_dark_theme, font_pt=16)
        _add_footer(slide, prs, deck_title, slide_num, total_slides, cfg, dark_surface=is_dark_theme)

    elif layout == "table" and isinstance(sspec.get("table"), dict):
        slide = prs.slides.add_slide(prs.slide_layouts[1] if len(prs.slide_layouts) > 1 else prs.slide_layouts[0])
        _set_bg(slide, cfg["bg"])
        _add_rect(slide, 0.0, 0.0, 13.333, 0.14, cfg["accent"])
        _add_title_box(slide, prs, title_txt, 0.85, 0.42, 11.6, 0.9, cfg, dark_surface=is_dark_theme, font_pt=28)
        _add_rect(slide, 0.85, 1.32, 1.0, 0.05, cfg["accent2"])

        tbl_h = 4.0 if bullets else 4.95
        _add_table(slide, sspec["table"], 0.85, 1.62, 11.63, tbl_h, cfg)
        if bullets:
            _add_bullets_box(slide, bullets[:2], 0.85, 5.78, 11.63, 1.0, cfg, dark_surface=is_dark_theme, font_pt=14)
        _add_footer(slide, prs, deck_title, slide_num, total_slides, cfg, dark_surface=is_dark_theme)

    else:
        slide = prs.slides.add_slide(prs.slide_layouts[1] if len(prs.slide_layouts) > 1 else prs.slide_layouts[0])
        _set_bg(slide, cfg["bg"])
        _add_rect(slide, 0.0, 0.0, 13.333, 0.14, cfg["accent"])
        _add_title_box(slide, prs, title_txt, 0.85, 0.42, 11.6, 0.9, cfg, dark_surface=is_dark_theme, font_pt=28)
        _add_rect(slide, 0.85, 1.32, 1.0, 0.05, cfg["accent2"])
        _add_round_card(slide, 0.85, 1.62, 11.63, 4.95, cfg["card_bg"], cfg["border"])
        _add_bullets_box(slide, bullets, 1.15, 1.88, 11.0, 4.4, cfg, dark_surface=is_dark_theme, font_pt=18)
        _add_footer(slide, prs, deck_title, slide_num, total_slides, cfg, dark_surface=is_dark_theme)

    if sspec.get("notes"):
        try:
            slide.notes_slide.notes_text_frame.text = str(sspec["notes"])
        except Exception:
            pass


def build_rich_presentation(
    prs: Any,
    slides_spec: List[Dict[str, Any]],
    deck_title: str = "",
    theme_name: str = "",
    include_images: bool = True,
    topic_hint: str = "",
) -> int:
    """Renders a complete multi-layout presentation onto `prs` with concurrent photo fetching."""
    resolved_theme = pick_theme(f"{topic_hint} {deck_title}", theme_name)
    norm_slides: List[Dict[str, Any]] = []
    for raw in slides_spec:
        if isinstance(raw, dict):
            norm_slides.append(raw)
        elif isinstance(raw, str) and raw.strip():
            norm_slides.append({"title": raw.strip(), "bullets": []})
    if not norm_slides:
        norm_slides = [{"title": deck_title or "Presentation", "bullets": ["Key Overview"]}]

    media_map = prefetch_slide_images(
        norm_slides,
        topic=topic_hint or deck_title,
        theme_name=resolved_theme,
        include_images=include_images,
    )
    total = len(norm_slides)
    for idx, sspec in enumerate(norm_slides):
        render_rich_slide(
            prs,
            sspec,
            slide_num=idx + 1,
            total_slides=total,
            deck_title=deck_title or str(norm_slides[0].get("title") or "Presentation"),
            theme_name=resolved_theme,
            media_info=media_map.get(idx),
        )
    return total


def apply_slide_image(
    prs: Any,
    slide: Any,
    image_path: str,
    caption: str = "",
    theme_name: str = "executive",
) -> str:
    """Replaces existing picture on `slide` or adds a right-framed photo cleanly."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    from pptx.util import Inches

    pic_shapes = [s for s in slide.shapes if s.shape_type == MSO_SHAPE_TYPE.PICTURE]
    if pic_shapes:
        old_pic = pic_shapes[0]
        left_in = old_pic.left / Inches(1)
        top_in = old_pic.top / Inches(1)
        w_in = old_pic.width / Inches(1)
        h_in = old_pic.height / Inches(1)
        sp = old_pic._element
        sp.getparent().remove(sp)
        cropped = prepare_image_for_box(image_path, w_in, h_in)
        slide.shapes.add_picture(cropped, Inches(left_in), Inches(top_in), width=Inches(w_in), height=Inches(h_in))
        return "Replaced slide photo cleanly."

    # Shrink existing non-title text frames to the left half if they overlap right half
    for shp in slide.shapes:
        if shp == slide.shapes.title:
            continue
        if shp.has_text_frame and (shp.left / Inches(1)) < 6.8 and (shp.width / Inches(1)) > 6.5:
            shp.width = Inches(5.85)
    cfg = _theme_cfg(theme_name)
    _add_picture_framed(slide, image_path, 7.42, 1.62, 5.12, 4.72, cfg, caption=caption)
    return "Added framed photo to right side of slide."
