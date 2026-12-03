"""
Image Enhancement & Auto-Orientation Pipeline (Pillow + OpenCV + Scikit-image).

Prepares ANY pump performance curve image (low-res catalog screenshots, faded B&W
scans, shadowed smartphone photos, or rotated 90° datasheets) before extraction:
  1. EXIF orientation normalization (Pillow ImageOps.exif_transpose).
  2. Automatic 90°/270° rotated datasheet detection using multi-orientation OCR margin scoring.
  3. Intelligent Lanczos upscaling (Pillow) for low-resolution scans (< 1000 px wide) so
     1px gridlines, 3px curves, and small OCR digits separate cleanly.
  4. Luminance-preserving CLAHE local contrast enhancement (OpenCV LAB space) +
     Pillow UnsharpMask edge crisping.
  5. Optional Sauvola local adaptive thresholding (scikit-image) for shadowed phone photos.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import os
import re
from typing import Dict, Tuple

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytesseract
from skimage.filters import threshold_sauvola


def decode_with_pillow(image_bytes: bytes) -> np.ndarray:
    """Load image bytes via Pillow with EXIF transpose and white alpha-compositing -> BGR ndarray."""
    pil_img = Image.open(io.BytesIO(image_bytes))
    pil_img = ImageOps.exif_transpose(pil_img)
    if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
        rgba = pil_img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil_img = Image.alpha_composite(bg, rgba).convert("RGB")
    else:
        pil_img = pil_img.convert("RGB")
    rgb = np.array(pil_img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Falha ao codificar imagem PNG.")
    return buf.tobytes()


def rotate_bgr(bgr: np.ndarray, angle_cw: int) -> np.ndarray:
    a = angle_cw % 360
    if a == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if a == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if a == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _quick_plot_margins(gray: np.ndarray) -> Tuple[int, int, int, int]:
    """Fast approximate outer plot rectangle for orientation margin cropping."""
    h, w = gray.shape[:2]
    dark = (gray < 195).astype(np.uint8)
    rs = np.where(dark.mean(axis=1) > 0.38)[0]
    cs = np.where(dark.mean(axis=0) > 0.38)[0]
    yT = int(rs[0]) if len(rs) >= 2 else int(h * 0.12)
    yB = int(rs[-1]) if len(rs) >= 2 else int(h * 0.85)
    xL = int(cs[0]) if len(cs) >= 2 else int(w * 0.12)
    xR = int(cs[-1]) if len(cs) >= 2 else int(w * 0.88)
    return xL, yT, xR, yB


def _score_orientation_uprightness(gray: np.ndarray) -> float:
    """
    Score how strongly a candidate image orientation is upright by inspecting
    the actual top, bottom (X ticks + flow units), and left (Y ticks) margins
    OUTSIDE the plot grid rectangle.
    """
    h, w = gray.shape[:2]
    xL, yT, xR, yB = _quick_plot_margins(gray)

    def read_strip(crop: np.ndarray, psm: int = 11, wl: str = "") -> list:
        if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 20:
            return []
        sc = 2.0 if min(crop.shape[:2]) < 120 else 1.2
        up = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
        _, bw = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cfg = f"--oem 3 --psm {psm}" + (f" -c tessedit_char_whitelist={wl}" if wl else "")
        data = pytesseract.image_to_data(bw, config=cfg, output_type=pytesseract.Output.DICT)
        toks = []
        for i in range(len(data["text"])):
            txt = (data["text"][i] or "").strip()
            conf = float(data["conf"][i]) if str(data["conf"][i]).lstrip("-").isdigit() else -1.0
            if txt and conf >= 35:
                toks.append((txt, conf, data["left"][i] / sc, data["top"][i] / sc, data["width"][i] / sc, data["height"][i] / sc))
        return toks

    # Top title band, bottom X-axis band, left Y-axis band
    top_toks = read_strip(gray[0 : max(12, yT), :], psm=6)
    bot_toks = read_strip(gray[min(h - 12, yB) : h, :], psm=11)
    left_toks = read_strip(gray[max(0, yT - 10) : min(h, yB + 10), 0 : max(12, xL)], psm=11)

    score = 0.0
    # 1. Bottom X-axis numeric ticks (strongest proof of upright chart!)
    bot_nums = []
    for txt, conf, x, y, bw_i, bh_i in bot_toks:
        clean = txt.replace(",", ".")
        if re.fullmatch(r"\d+(?:\.\d+)?", clean):
            bot_nums.append((x, float(clean)))
            score += 4.0 * (conf / 100.0)
        elif any(k in txt.lower() for k in ("vaz", "flow", "capac", "m3/h", "m³/h", "gpm", "l/s", "l/h", "gal/min")):
            score += 14.0
    # Check if bottom ticks increase left-to-right!
    bot_nums.sort(key=lambda t: t[0])
    if len(bot_nums) >= 3:
        inc = sum(1 for k in range(len(bot_nums) - 1) if bot_nums[k + 1][1] >= bot_nums[k][1])
        if inc >= len(bot_nums) * 0.65:
            score += 16.0

    # 2. Left Y-axis numeric ticks (increasing bottom-to-top!)
    left_nums = []
    for txt, conf, x, y, bw_i, bh_i in left_toks:
        clean = txt.replace(",", ".")
        if re.fullmatch(r"\d+(?:\.\d+)?", clean):
            left_nums.append((y, float(clean)))
            score += 3.5 * (conf / 100.0)
    left_nums.sort(key=lambda t: t[0])  # top to bottom -> values should decrease!
    if len(left_nums) >= 3:
        dec = sum(1 for k in range(len(left_nums) - 1) if left_nums[k][1] >= left_nums[k + 1][1])
        if dec >= len(left_nums) * 0.65:
            score += 14.0

    # 3. Top title/header keywords
    for txt, conf, x, y, bw_i, bh_i in top_toks:
        low = txt.lower()
        if any(k in low for k in ("curva", "curve", "performance", "pump", "bomba", "figura", "60hz", "50hz", "rpm", "gpm")):
            score += 10.0

    return score


def auto_orient_chart(bgr: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Detect if a datasheet is rotated 90° clockwise (needs 270° CW / 90° CCW) or
    90° counter-clockwise (needs 90° CW). Returns (oriented_bgr, applied_cw_angle).
    """
    gray0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s0 = _score_orientation_uprightness(gray0)
    # Fast-path: if 0° already has clear upright X+Y ticks and labels, skip checking rotations!
    if s0 >= 38.0:
        return bgr, 0

    gray270 = cv2.rotate(gray0, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray90 = cv2.rotate(gray0, cv2.ROTATE_90_CLOCKWISE)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f270 = ex.submit(_score_orientation_uprightness, gray270)
        f90 = ex.submit(_score_orientation_uprightness, gray90)
        s270, s90 = f270.result(), f90.result()

    if s270 > max(s0 * 1.6, s90 * 1.15) and s270 >= 32.0:
        return rotate_bgr(bgr, 270), 270
    if s90 > max(s0 * 1.6, s270 * 1.15) and s90 >= 32.0:
        return rotate_bgr(bgr, 90), 90
    return bgr, 0


def enhance_pump_image(
    bgr: np.ndarray,
    enhance_mode: str = "auto",
    target_min_width: int = 1050,
) -> Dict[str, object]:
    """
    Enhance pump curve image using Pillow (Lanczos upscale + UnsharpMask + Contrast)
    + OpenCV (LAB CLAHE + gentle denoising) + Scikit-image (Sauvola adaptive binary mask).

    Returns dict:
      - work_bgr: enhanced BGR image at working resolution
      - scale: upscale multiplier applied (divide extracted coords by scale to map back to native!)
      - sauvola_dark: boolean dark-ink mask from skimage threshold_sauvola (for uneven lighting)
      - is_low_res: bool
    """
    h, w = bgr.shape[:2]
    is_low_res = w < 720 or h < 420

    # 1. Smart Lanczos upscaling via Pillow ONLY for low-res scans/screenshots (w < 720 -> ~960px crisp!)
    scale = 1.0
    if w < 720:
        scale = min(2.6, max(1.0, 960.0 / float(max(1, w))))
        if scale < 1.15:
            scale = 1.0

    pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if scale > 1.0:
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        pil_rgb = pil_rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 2. Gentle Pillow UnsharpMask + Contrast polish (crispens thin curves & blurred OCR digits)
    if enhance_mode in ("auto", "mono", "bw_grid", "sauvola") or is_low_res:
        pil_rgb = pil_rgb.filter(ImageFilter.UnsharpMask(radius=1.1, percent=125 if is_low_res else 80, threshold=3))
        if is_low_res or enhance_mode in ("mono", "bw_grid"):
            pil_rgb = ImageEnhance.Contrast(pil_rgb).enhance(1.12)

    work_bgr = cv2.cvtColor(np.array(pil_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    # 3. OpenCV LAB-space CLAHE (enhances faded curves/scans while preserving exact chromatic RGB hues!)
    if enhance_mode in ("auto", "sauvola", "mono", "bw_grid"):
        lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        # Only apply strong CLAHE if image is low-contrast or shadowed (std or p95-p5 check)
        p5, p95 = float(np.percentile(l_ch, 5)), float(np.percentile(l_ch, 95))
        if enhance_mode == "sauvola" or (p95 - p5) < 175 or p95 < 235:
            clahe = cv2.createCLAHE(clipLimit=2.2 if enhance_mode == "sauvola" else 1.6, tileGridSize=(8, 8))
            l_ch = clahe.apply(l_ch)
            work_bgr = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # 4. Scikit-image Sauvola local adaptive thresholding (shadow/vignette resilient dark mask!)
    work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    win = max(25, (min(work_gray.shape[:2]) // 24) | 1)
    win = min(win, 51)
    sauv_th = threshold_sauvola(work_gray, window_size=win, k=0.20)
    sauvola_dark = (work_gray < sauv_th) & (work_gray < 215)

    return {
        "work_bgr": work_bgr,
        "work_gray": work_gray,
        "scale": scale,
        "sauvola_dark": sauvola_dark,
        "is_low_res": is_low_res,
    }
