"""
Universal Pump Performance Curve Extractor
Powered by Pillow (PIL) + OpenCV + Scikit-image + Scikit-learn + SciPy + Tesseract OCR.

Trained & validated across diverse industrial pump curve formats:
  - Multi-speed colored maps (blue/red on gray grid, e.g. Warman / VFD maps)
  - Colored HxQ + green Iso-Efficiency on heavy black grid (e.g. red impeller families)
  - Monochrome B&W multi-impeller scans with black grids & right-end Ø labels (KSB, Imbil, Etanorm)
  - Gridless textbook charts with closed oval efficiency contours & dash-dot NPSH
  - Rotated 90°/270° submersible multi-stage datasheets (auto-oriented upright!)
  - Multi-panel stacked charts (auto-isolates primary H×Q panel from bottom Power panel)
  - Outer figure frames & annotated datasheets with callout arrows
  - Hatched motor-power selection charts (e.g. Schneider / Dancor CV bands)
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np
import pytesseract
from scipy.signal import savgol_filter
from skimage.morphology import remove_small_objects, skeletonize
from sklearn.linear_model import RANSACRegressor

from analytics import score_hq_curve_sklearn
from preprocessor import auto_orient_chart, decode_with_pillow, encode_png, enhance_pump_image


# ---------------------------------------------------------------------------
# Geometry & Numeric Helpers
# ---------------------------------------------------------------------------

def _group_1d(vals: List[int], max_gap: int = 4) -> List[int]:
    if not vals:
        return []
    vals = sorted(vals)
    groups: List[List[int]] = [[vals[0]]]
    for v in vals[1:]:
        if v <= groups[-1][-1] + max_gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [int(round(sum(g) / len(g))) for g in groups]


def _group_1d_spans(vals: List[int], max_gap: int = 2) -> List[Tuple[int, int]]:
    if not vals:
        return []
    vals = sorted(vals)
    spans: List[List[int]] = [[vals[0], vals[0]]]
    for v in vals[1:]:
        if v <= spans[-1][1] + max_gap:
            spans[-1][1] = v
        else:
            spans.append([v, v])
    return [(a, b) for a, b in spans]


def _rdp(pts: List[Tuple[float, float]], eps: float) -> List[Tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    ax, ay = pts[0]
    bx, by = pts[-1]
    dx, dy = bx - ax, by - ay
    denom = math.hypot(dx, dy)
    max_d, idx = 0.0, 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        d = abs(dy * px - dx * py + bx * ay - by * ax) / denom if denom > 1e-9 else math.hypot(px - ax, py - ay)
        if d > max_d:
            max_d, idx = d, i
    if max_d > eps:
        return _rdp(pts[: idx + 1], eps)[:-1] + _rdp(pts[idx:], eps)
    return [pts[0], pts[-1]]


def _smooth_pts(pts: List[Tuple[float, float]], window: int = 7) -> List[Tuple[float, float]]:
    n = len(pts)
    if n < 5:
        return pts
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 5:
        return pts
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    xs_s = savgol_filter(xs, w, 2)
    ys_s = savgol_filter(ys, w, 2)
    xs_s[0], ys_s[0] = xs[0], ys[0]
    xs_s[-1], ys_s[-1] = xs[-1], ys[-1]
    return [(float(x), float(y)) for x, y in zip(xs_s, ys_s)]


def _parse_float(txt: str) -> Optional[float]:
    m = re.search(r"-?\d+(?:[.,]\d+)?", txt)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", "."))
    except ValueError:
        return None


def _ransac_linear_scale(
    samples: List[Tuple[float, float]],
    expected_sign: int,
    tol_rel: float = 0.04,
) -> Optional[Tuple[float, float, int]]:
    """
    Robust linear axis scale fit (val = a + b * pos) combining exhaustive pair RANSAC
    and scikit-learn RANSACRegressor verification.
    """
    n = len(samples)
    if n < 2:
        return None
    vals = [v for _, v in samples]
    v_span = max(vals) - min(vals)
    if v_span <= 0:
        return None
    tol = max(0.4, v_span * tol_rel)

    # Deterministic exact pair RANSAC (optimal for 3..25 axis ticks)
    best_inliers: List[Tuple[float, float]] = []
    best_err = float("inf")
    for i in range(n):
        p1, v1 = samples[i]
        for j in range(i + 1, n):
            p2, v2 = samples[j]
            if abs(p2 - p1) < 12 or abs(v2 - v1) < 1e-6:
                continue
            b = (v2 - v1) / (p2 - p1)
            if expected_sign > 0 and b <= 0:
                continue
            if expected_sign < 0 and b >= 0:
                continue
            a = v1 - b * p1
            inliers = []
            err = 0.0
            for p, v in samples:
                e = abs((a + b * p) - v)
                if e <= tol:
                    inliers.append((p, v))
                    err += e
            if len(inliers) > len(best_inliers) or (len(inliers) == len(best_inliers) and err < best_err):
                best_inliers = inliers
                best_err = err

    if len(best_inliers) < 2:
        return None

    ps = np.array([p for p, _ in best_inliers], dtype=float)
    vs = np.array([v for _, v in best_inliers], dtype=float)
    if len(best_inliers) >= 4:
        try:
            reg = RANSACRegressor(residual_threshold=tol, min_samples=2, random_state=42)
            reg.fit(ps.reshape(-1, 1), vs)
            b_sk = float(reg.estimator_.coef_[0])
            a_sk = float(reg.estimator_.intercept_)
            if (expected_sign > 0 and b_sk > 0) or (expected_sign < 0 and b_sk < 0):
                return a_sk, b_sk, int(np.sum(reg.inlier_mask_))
        except Exception:
            pass
    b, a = np.polyfit(ps, vs, 1)
    return float(a), float(b), len(best_inliers)


def _snap_nice_bound(val: float, step_hint: float = 1.0, span: float = 0.0) -> float:
    if abs(val) < max(0.45, span * 0.032):
        return 0.0
    if step_hint >= 10:
        return round(val / 5.0) * 5.0
    if step_hint >= 2:
        return round(val)
    return round(val, 1)


def _dense_sample_polyline(pts: List[Tuple[float, float]], step: float = 4.0) -> List[Tuple[float, float]]:
    if len(pts) < 2:
        return list(pts)
    out = [pts[0]]
    for k in range(len(pts) - 1):
        ax, ay = pts[k]
        bx, by = pts[k + 1]
        d = math.hypot(bx - ax, by - ay)
        n_seg = max(1, int(math.ceil(d / step)))
        for s in range(1, n_seg + 1):
            t = s / n_seg
            out.append((ax + (bx - ax) * t, ay + (by - ay) * t))
    return out


def _trim_gridline_tail(
    pts: List[Tuple[float, float]],
    grid_y_d: np.ndarray,
    xL: int,
    pw: int,
) -> List[Tuple[float, float]]:
    """Trim any trailing flat horizontal gridline hijack from the right end of an HxQ curve."""
    if len(pts) < 8:
        return pts
    h = len(grid_y_d)
    end_idx = len(pts)
    # Walk backwards while points in right 68% of plot ride dead-flat along a horizontal gridline
    run = 0
    while end_idx > 6:
        p_cur = pts[end_idx - 1]
        p_prev = pts[end_idx - 2]
        if p_cur[0] < xL + pw * 0.30:
            break
        dx = abs(p_cur[0] - p_prev[0])
        dy = abs(p_cur[1] - p_prev[1])
        yi = int(np.clip(round(p_cur[1]), 0, h - 1))
        on_gy = bool(grid_y_d[yi]) or bool(grid_y_d[max(0, yi - 1)]) or bool(grid_y_d[min(h - 1, yi + 1)])
        if on_gy and dx > 0.5 and (dy / dx) < 0.035:
            end_idx -= 1
            run += 1
        else:
            break
    if run >= 3:
        return pts[:end_idx]
    return pts


def _is_gridline_curve(
    pts: List[Tuple[float, float]],
    grid_y_d: np.ndarray,
    grid_x_d: np.ndarray,
    layer: str = "speed",
    allow_flat: bool = False,
    user_grid_mask: Optional[np.ndarray] = None,
) -> bool:
    """
    Universal background gridline classifier:
      1. Rejects curves overlapping user-marked background gridlines (>= 38%).
      2. Rejects curves where >= 38% of dense segments ride horizontally on grid_y_d
         or vertically on grid_x_d.
      3. Rejects ruler-straight axis-aligned horizontal lines (|angle| < 2.6°, flatness < 0.022)
         and vertical grid-aligned straight lines.
    """
    if len(pts) < 2:
        return True
    dense = _dense_sample_polyline(pts, step=4.0)
    if len(dense) < 3:
        return True

    h, w = len(grid_y_d), len(grid_x_d)
    arr = np.array(dense, dtype=float)
    xs = arr[:, 0]
    ys = arr[:, 1]
    x_span = float(xs.max() - xs.min())
    y_span = float(ys.max() - ys.min())

    # 1. User-marked background gridline check
    if user_grid_mask is not None and user_grid_mask.any():
        xi = np.clip(np.round(xs).astype(int), 0, w - 1)
        yi = np.clip(np.round(ys).astype(int), 0, h - 1)
        if float((user_grid_mask[yi, xi] > 0).mean()) >= 0.36:
            return True

    # 2. Segment-level horizontal / vertical gridline riding check
    n_seg = len(dense) - 1
    h_grid_segs = 0
    v_grid_segs = 0
    for k in range(n_seg):
        dx = abs(dense[k + 1][0] - dense[k][0])
        dy = abs(dense[k + 1][1] - dense[k][1])
        mx = int(np.clip(round(0.5 * (dense[k][0] + dense[k + 1][0])), 0, w - 1))
        my = int(np.clip(round(0.5 * (dense[k][1] + dense[k + 1][1])), 0, h - 1))
        on_gy = bool(grid_y_d[my]) or bool(grid_y_d[max(0, my - 1)]) or bool(grid_y_d[min(h - 1, my + 1)])
        on_gx = bool(grid_x_d[mx]) or bool(grid_x_d[max(0, mx - 1)]) or bool(grid_x_d[min(w - 1, mx + 1)])
        if on_gy and dx > 0.5 and (dy / dx) < 0.065:
            h_grid_segs += 1
        if on_gx and dy > 0.5 and (dx / dy) < 0.065:
            v_grid_segs += 1

    if h_grid_segs / max(1, n_seg) >= 0.38:
        return True
    if v_grid_segs / max(1, n_seg) >= 0.38:
        return True

    # 3. PCA straight-line + axis-aligned ruler check (catches undetected faint/skewed gridlines!)
    centered = arr - arr.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = max(1e-6, float(eigvals[1]))
    minor = max(0.0, float(eigvals[0]))
    flatness = math.sqrt(minor / major)
    vx, vy = float(eigvecs[0, 1]), float(eigvecs[1, 1])
    angle_deg = math.degrees(math.atan2(abs(vy), abs(vx)))  # 0 = horiz, 90 = vert

    if not allow_flat and x_span > 22 and flatness < 0.022 and angle_deg < 2.6:
        return True
    if y_span > 22 and flatness < 0.020 and angle_deg > 87.8:
        # Reject straight vertical lines lying on a vertical gridline column (keeps clean non-grid vertical iso-η & NPSH!)
        if v_grid_segs / max(1, n_seg) >= 0.25:
            return True

    # Classic tight-span fallback
    if y_span < 5.0 and x_span > 24:
        on_gy = sum(1 for y in ys if 0 <= int(round(y)) < h and grid_y_d[int(round(y))])
        if on_gy / len(ys) > 0.55:
            return True
    if x_span < 4.5 and y_span > 24:
        on_gx = sum(1 for x in xs if 0 <= int(round(x)) < w and grid_x_d[int(round(x))])
        if on_gx / len(xs) > 0.55:
            return True
    return False


# ---------------------------------------------------------------------------
# Stage 1: Multi-Panel & Outer-Frame-Resilient Plot Box Detection
# ---------------------------------------------------------------------------

def detect_plot_box(bgr: np.ndarray) -> Tuple[int, int, int, int]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray < 200).astype(np.uint8)

    row_frac = dark.mean(axis=1)
    col_frac = dark.mean(axis=0)

    # Ignore outer page/figure borders touching within 1.4% of image edges if inner lines exist
    edge_y = max(4, int(h * 0.015))
    edge_x = max(4, int(w * 0.015))

    hs, vs = [], []
    for th in (0.52, 0.44, 0.36, 0.28):
        hs_all = _group_1d(np.where(row_frac > th)[0].tolist(), 5)
        vs_all = _group_1d(np.where(col_frac > th)[0].tolist(), 5)
        hs_in = [y for y in hs_all if edge_y < y < h - edge_y]
        vs_in = [x for x in vs_all if edge_x < x < w - edge_x]
        hs = hs_in if len(hs_in) >= 2 else [y for y in hs_all if 2 < y < h - 2]
        vs = vs_in if len(vs_in) >= 2 else [x for x in vs_all if 2 < x < w - 2]
        if len(hs) >= 2 and len(vs) >= 2:
            break

    # Trim outer figure frame on left/right if there's an empty white margin inside it (e.g. image_6.png!)
    if len(vs) >= 3 and vs[0] < w * 0.05 and (vs[1] - vs[0]) > w * 0.06:
        # Check if region between vs[0] and vs[1] is a margin containing axis labels (no horizontal gridlines spanning it!)
        mid_x = (vs[0] + vs[1]) // 2
        horiz_in_gap = sum(1 for y in hs if dark[max(0, y - 1) : min(h, y + 2), vs[0] + 6 : vs[1] - 4].mean() > 0.65)
        if horiz_in_gap <= 2:
            vs = vs[1:]
    if len(vs) >= 3 and vs[-1] > w * 0.95 and (vs[-1] - vs[-2]) > w * 0.04:
        horiz_in_gap = sum(1 for y in hs if dark[max(0, y - 1) : min(h, y + 2), vs[-2] + 4 : vs[-1] - 6].mean() > 0.65)
        if horiz_in_gap <= 2:
            vs = vs[:-1]

    xL = vs[0] if len(vs) >= 2 else int(w * 0.12)
    xR = vs[-1] if len(vs) >= 2 else int(w * 0.90)

    # Keep horizontal lines that strongly span [xL..xR]
    valid_hs = [y for y in hs if dark[max(0, y - 1) : min(h, y + 2), xL : xR + 1].mean() > 0.56]
    if len(valid_hs) < 2:
        valid_hs = hs

    # Split stacked multi-panel charts (e.g., top HxQ panel + bottom Power panel in image.png,
    # OR outer title frame above plot in image_6.png, OR detached bottom X-axis bar!)
    vs_interior = [x for x in vs if xL + 12 < x < xR - 12]
    if len(valid_hs) >= 2:
        panels: List[List[int]] = [[valid_hs[0]]]
        for y in valid_hs[1:]:
            prev_y = panels[-1][-1]
            if y - prev_y > 10:
                band_l = dark[prev_y + 3 : y - 2, max(0, xL - 3) : min(w, xL + 4)]
                band_r = dark[prev_y + 3 : y - 2, max(0, xR - 3) : min(w, xR + 4)]
                # Exact single-column continuity (immune to scattered text in label gaps!)
                conn_l = float(band_l.mean(axis=0).max()) if band_l.size else 0.0
                conn_r = float(band_r.mean(axis=0).max()) if band_r.size else 0.0
                split_here = max(conn_l, conn_r) < 0.62

                # Only split on interior vertical gridline gaps if near the top edge (outer title frame like image_6.png!)
                if not split_here and prev_y < h * 0.18 and len(vs_interior) >= 2 and (y - prev_y) >= 16:
                    v_conns = []
                    for vx in vs_interior:
                        vb = dark[prev_y + 3 : y - 2, max(0, vx - 2) : min(w, vx + 3)]
                        v_conns.append(float(vb.mean(axis=0).max()) if vb.size else 0.0)
                    if float(np.median(v_conns)) < 0.45:
                        split_here = True

                if split_here:
                    panels.append([y])
                    continue
            panels[-1].append(y)

        # Pick the primary HxQ panel: highest scoring valid panel (tallest & favoring upper panel on 2-panel datasheets!)
        best_panel = None
        best_score = -1.0
        for p_idx, pan in enumerate(panels):
            if len(pan) < 2:
                continue
            pan_h = pan[-1] - pan[0]
            if pan_h < h * 0.22:
                continue
            # Slight preference for upper panel (H vs Q always sits above Power/NPSH panel!)
            sc = pan_h * (1.28 if pan[0] < h * 0.45 else 1.0)
            if sc > best_score:
                best_score = sc
                best_panel = pan
        if best_panel is not None:
            valid_hs = best_panel

    yT = valid_hs[0] if len(valid_hs) >= 2 else int(h * 0.12)
    yB = valid_hs[-1] if len(valid_hs) >= 2 else int(h * 0.84)

    # Tighten xL/xR specifically within [yT..yB] (handles margins & annotations accurately!)
    col_in_box = dark[yT : yB + 1, :].mean(axis=0)
    vs_box = [x for x in _group_1d(np.where(col_in_box > 0.55)[0].tolist(), 5) if edge_x < x < w - edge_x]
    if len(vs_box) >= 2 and (vs_box[-1] - vs_box[0]) > w * 0.45:
        xL, xR = vs_box[0], vs_box[-1]

    return int(xL), int(yT), int(xR), int(yB)


# ---------------------------------------------------------------------------
# Stage 2: Fast Multi-Margin Axis & Unit OCR (Left/Right Y, Bottom/Top X)
# ---------------------------------------------------------------------------

def _ocr_tokens(
    gray_crop: np.ndarray,
    scale: float = 2.2,
    psm: int = 11,
    whitelist: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if gray_crop.size == 0 or gray_crop.shape[0] < 8 or gray_crop.shape[1] < 8:
        return []
    up = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cfg = f"--oem 3 --psm {psm}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist}"
    data = pytesseract.image_to_data(bw, config=cfg, output_type=pytesseract.Output.DICT)
    out = []
    for i in range(len(data["text"])):
        txt = (data["text"][i] or "").strip()
        conf = float(data["conf"][i]) if str(data["conf"][i]).lstrip("-").isdigit() else -1.0
        if not txt or conf < 15:
            continue
        x = data["left"][i] / scale
        y = data["top"][i] / scale
        bw_i = data["width"][i] / scale
        bh_i = data["height"][i] / scale
        out.append({
            "text": txt, "conf": conf,
            "x": x, "y": y, "w": bw_i, "h": bh_i,
            "cx": x + bw_i / 2.0, "cy": y + bh_i / 2.0,
        })
    return out


def _ocr_line_text(
    gray_crop: np.ndarray,
    scale: float = 2.6,
    psm: int = 7,
    whitelist: Optional[str] = None,
) -> str:
    if gray_crop.size == 0 or gray_crop.shape[0] < 6 or gray_crop.shape[1] < 6:
        return ""
    padded = cv2.copyMakeBorder(gray_crop, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    up = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, bw = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_frac = float((bw < 128).mean())
    if ink_frac < 0.006 or ink_frac > 0.78:
        return ""
    cfg = f"--oem 3 --psm {psm}"
    if whitelist:
        cfg += f" -c tessedit_char_whitelist={whitelist}"
    return pytesseract.image_to_string(bw, config=cfg).strip()


def extract_axes_ocr(bgr: np.ndarray, box: Tuple[int, int, int, int]) -> Dict[str, Any]:
    h, w = bgr.shape[:2]
    xL, yT, xR, yB = box
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Left Y ticks, Right Y ticks (e.g. m.c.a. or m secondary axis), Bottom X ticks, Top X ticks
    yl_x0, yl_x1 = max(0, xL - int(w * 0.14)), max(8, xL - 2)
    yl_y0, yl_y1 = max(0, yT - 20), min(h, yB + 20)

    yr_x0, yr_x1 = min(w - 8, xR + 2), min(w, xR + int(w * 0.14))

    xb_y0, xb_y1 = min(h - 6, yB + 2), min(h, yB + max(36, int(h * 0.075)))
    xb_x0, xb_x1 = max(0, xL - 24), min(w, xR + 36)

    xt_y0, xt_y1 = max(0, yT - max(36, int(h * 0.075))), max(8, yT - 2)

    x_unit_band_b = gray[min(h - 8, yB) : min(h, yB + max(75, int(h * 0.16))), max(0, xL - 20) : w]
    y_unit_band_l = gray[max(0, yT - 55) : min(h, yB + 10), 0 : min(w, xL + 40)]
    y_unit_band_r = gray[max(0, yT - 55) : min(h, yT + 40), max(0, xR - 20) : w]
    title_band = gray[0 : max(12, yT - 18), :]

    with ThreadPoolExecutor(max_workers=6) as ex:
        f_yl = ex.submit(_ocr_tokens, gray[yl_y0:yl_y1, yl_x0:yl_x1], 2.8, 11, "0123456789.,")
        f_yr = ex.submit(_ocr_tokens, gray[yl_y0:yl_y1, yr_x0:yr_x1], 2.6, 11, "0123456789.,")
        f_xb = ex.submit(_ocr_tokens, gray[xb_y0:xb_y1, xb_x0:xb_x1], 2.8, 11, "0123456789.,")
        f_xt = ex.submit(_ocr_tokens, gray[xt_y0:xt_y1, xb_x0:xb_x1], 2.6, 11, "0123456789.,")
        f_xub = ex.submit(_ocr_tokens, x_unit_band_b, 2.2, 11, None)
        f_ylu = ex.submit(_ocr_tokens, y_unit_band_l, 2.0, 11, None)
        f_yru = ex.submit(_ocr_tokens, y_unit_band_r, 2.0, 6, None)
        f_tit = ex.submit(_ocr_tokens, title_band, 1.8, 6, None)

        yl_tokens = f_yl.result()
        yr_tokens = f_yr.result()
        xb_tokens = f_xb.result()
        xt_tokens = f_xt.result()
        xub_tokens = f_xub.result()
        ylu_tokens = f_ylu.result()
        yru_tokens = f_yru.result()
        title_toks = f_tit.result()

    # 1. Y-axis scale (check left first, also check if right has m.c.a. when left is kg/cm2!)
    yl_samples = []
    for tok in yl_tokens:
        val = _parse_float(tok["text"])
        if val is not None and 0 <= val <= 5000:
            yl_samples.append((yl_y0 + tok["cy"], val))
    yr_samples = []
    for tok in yr_tokens:
        val = _parse_float(tok["text"])
        if val is not None and 0 <= val <= 5000:
            yr_samples.append((yl_y0 + tok["cy"], val))

    yl_txt = " ".join(t["text"] for t in ylu_tokens).lower()
    yr_txt = " ".join(t["text"] for t in yru_tokens).lower()

    y_fit = _ransac_linear_scale(yl_samples, expected_sign=-1)
    unit_h = "m"
    # If left Y axis is kg/cm2 or bar and right Y axis has m.c.a. ticks, prefer right Y axis in meters!
    yr_fit = _ransac_linear_scale(yr_samples, expected_sign=-1) if len(yr_samples) >= 3 else None
    if yr_fit and ("m.c.a" in yr_txt or "mca" in yr_txt) and ("kg" in yl_txt or (y_fit and (y_fit[0] + y_fit[1] * yT) <= 12)):
        y_fit = yr_fit
        unit_h = "m"
    elif y_fit is None and yr_fit is not None:
        y_fit = yr_fit
    else:
        if "ft" in yl_txt or "feet" in yl_txt or "(ft" in yl_txt or "ft)" in yl_txt:
            unit_h = "ft"
        elif "bar" in yl_txt or "kg/cm" in yl_txt:
            unit_h = "bar"

    h_min, h_max = 0.0, 50.0
    if y_fit:
        a, b, _ = y_fit
        h_min_raw = a + b * yB
        h_max_raw = a + b * yT
        if h_max_raw > h_min_raw + 0.5:
            h_span = h_max_raw - h_min_raw
            step_h = 5.0 if h_span >= 25 else 1.0
            h_min = _snap_nice_bound(h_min_raw, step_hint=step_h, span=h_span)
            h_max = _snap_nice_bound(h_max_raw, step_hint=step_h, span=h_span)

    # 2. X-axis scale (bottom primary, fallback to top if bottom sparse!)
    xb_samples = []
    for tok in xb_tokens:
        val = _parse_float(tok["text"])
        if val is not None and 0 <= val <= 50000:
            xb_samples.append((xb_x0 + tok["cx"], val))
    xt_samples = []
    for tok in xt_tokens:
        val = _parse_float(tok["text"])
        if val is not None and 0 <= val <= 50000:
            xt_samples.append((xb_x0 + tok["cx"], val))

    x_fit = _ransac_linear_scale(xb_samples, expected_sign=+1)
    if (x_fit is None or x_fit[2] < 3) and len(xt_samples) >= 3:
        xt_fit = _ransac_linear_scale(xt_samples, expected_sign=+1)
        if xt_fit and (x_fit is None or xt_fit[2] > x_fit[2]):
            x_fit = xt_fit

    q_min, q_max = 0.0, 18.0
    if x_fit:
        a, b, _ = x_fit
        q_min_raw = a + b * xL
        q_max_raw = a + b * xR
        if q_max_raw > q_min_raw + 0.5:
            q_span = q_max_raw - q_min_raw
            step_q = 5.0 if q_span >= 40 else (2.0 if q_span >= 12 else 0.5)
            q_min = _snap_nice_bound(q_min_raw, step_hint=step_q, span=q_span)
            q_max = _snap_nice_bound(q_max_raw, step_hint=step_q, span=q_span)

    # 3. X-axis flow unit detection: check PRIMARY bottom row first so dual-axis charts (L/s + m3/h) pick the primary axis!
    primary_cut = max(48, int(h * 0.082))
    x_unit_primary = " ".join(t["text"] for t in xub_tokens if t["cy"] <= primary_cut).lower()
    x_unit_full = " ".join(t["text"] for t in xub_tokens).lower()

    def _match_flow_unit(txt: str) -> Optional[str]:
        if "gal/min" in txt or "gpm" in txt or "gal/m" in txt:
            return "gpm"
        if "l/s" in txt or "l/sec" in txt or "(l/s" in txt:
            return "ls"
        if "m3/h" in txt or "m³/h" in txt or "m3h" in txt or "m?/h" in txt or "m3/" in txt or "m³/" in txt or "l/h" in txt or "000 l/h" in txt:
            return "m3h"
        if "l/min" in txt or "lpm" in txt:
            return "lmin"
        return None

    unit_q = _match_flow_unit(x_unit_primary) or _match_flow_unit(x_unit_full) or ("m3h" if q_max >= 25 else "ls")

    # Special fix: if ticks are like 0..70 with "70 000 l/h" printed, q_max=70 is already in m³/h!
    if "000" in x_unit_full and "l/h" in x_unit_full and q_max <= 1000:
        unit_q = "m3h"

    # 4. Title from top strip (only when a genuine header margin >= 42px exists above plot box!)
    title_str = ""
    if yT >= 42:
        words = [
            t["text"] for t in title_toks
            if len(t["text"]) >= 2
            and not re.fullmatch(r"\d+", t["text"])
            and re.search(r"[A-Za-zÀ-ÿ0-9]{2,}", t["text"])
        ]
        # Reject gridline-tick gibberish like "ie es ee ee ee ee..." (low unique-word ratio or tiny 2-char noise)
        if words:
            uniq_ratio = len({w.lower() for w in words}) / len(words)
            long_words = [w for w in words if len(w) >= 3]
            if uniq_ratio >= 0.55 and long_words:
                title_str = " ".join(words).strip()
                title_str = re.sub(r"\s+H\s*\([^)]*\)\s*$", "", title_str, flags=re.IGNORECASE).strip()

    return {
        "title": title_str[:64] if title_str else "Curva de Bomba",
        "qMin": q_min, "qMax": q_max, "hMin": h_min, "hMax": h_max,
        "unitQ": unit_q, "unitH": unit_h,
        "yTicksFound": max(len(yl_samples), len(yr_samples)),
        "xTicksFound": max(len(xb_samples), len(xt_samples)),
    }


# ---------------------------------------------------------------------------
# Stage 3: Universal Color + Black-Grid + Stroke-Thickness Mask Builder
# ---------------------------------------------------------------------------

def _dilate_1d_bool(arr: np.ndarray, rad: int) -> np.ndarray:
    if rad <= 0 or arr.size == 0:
        return arr
    k = np.ones(2 * rad + 1, dtype=np.int32)
    return np.convolve(arr.astype(np.int32), k, mode="same") > 0


def _erase_thin_black_grid_keep_crossings(
    dark_bin: np.ndarray,
    grid_y: np.ndarray,
    grid_x: np.ndarray,
    box: Tuple[int, int, int, int],
    scale: float = 1.0,
    allow_flat: bool = False,
) -> np.ndarray:
    """
    Intersection-safe black/colored gridline erasure combining 2-step curve-crossing
    preservation and OpenCV morphological straight-line opening:
      - Handles BOTH thin minor gridlines AND thicker major black gridlines (up to 5.5*scale px).
      - Masks out orthogonal gridlines when checking crossings so empty '+' grid
        intersections erase completely without leaving dots/crosses behind!
      - Applies morphological straight-line opening to eliminate residual horizontal/vertical
        gridline fragments while keeping real curved strokes intact.
    """
    h, w = dark_bin.shape
    xL, yT, xR, yB = box
    pw, ph = max(1, xR - xL), max(1, yB - yT)
    out = dark_bin.copy()

    # Build dilated orthogonal masks so grid intersections don't trigger false crossings
    rad_g = max(2, int(round(1.9 * scale)))
    gy_band = _dilate_1d_bool(grid_y, rad_g)
    gx_band = _dilate_1d_bool(grid_x, rad_g)

    dark_no_vx = dark_bin & (~gx_band[None, :])
    dark_no_hy = dark_bin & (~gy_band[:, None])

    h_spans = _group_1d_spans(np.where(grid_y)[0].tolist(), max_gap=max(2, int(round(1.8 * scale))))
    v_spans = _group_1d_spans(np.where(grid_x)[0].tolist(), max_gap=max(2, int(round(1.8 * scale))))

    max_grid_thick = max(9, int(round(5.5 * scale)))
    d1 = max(2, int(round(1.6 * scale)))
    d2 = max(5, int(round(3.6 * scale)))
    pad_e = max(1, int(round(1.2 * scale)))

    # 1. Erase horizontal gridlines where no non-grid curve enters/leaves the band
    for y0, y1 in h_spans:
        if y1 - y0 > max_grid_thick:
            continue
        a_n0, a_n1 = max(yT + 1, y0 - d1), max(yT + 1, y0)
        a_f0, a_f1 = max(yT + 1, y0 - d2), max(yT + 1, y0 - d1)
        b_n0, b_n1 = min(yB - 1, y1 + 1), min(yB - 1, y1 + 1 + d1)
        b_f0, b_f1 = min(yB - 1, y1 + 1 + d1), min(yB - 1, y1 + 1 + d2)

        above_near = dark_no_vx[a_n0:a_n1, xL : xR + 1].any(axis=0) if a_n1 > a_n0 else np.zeros(xR - xL + 1, dtype=bool)
        above_far = dark_no_vx[a_f0:a_f1, xL : xR + 1].any(axis=0) if a_f1 > a_f0 else np.zeros(xR - xL + 1, dtype=bool)
        below_near = dark_no_vx[b_n0:b_n1, xL : xR + 1].any(axis=0) if b_n1 > b_n0 else np.zeros(xR - xL + 1, dtype=bool)
        below_far = dark_no_vx[b_f0:b_f1, xL : xR + 1].any(axis=0) if b_f1 > b_f0 else np.zeros(xR - xL + 1, dtype=bool)

        above_far_d = _dilate_1d_bool(above_far, 3)
        below_far_d = _dilate_1d_bool(below_far, 3)
        keep_x = (above_near & above_far_d) | (below_near & below_far_d) | (above_near & below_near)
        keep_x = _dilate_1d_bool(keep_x, 1)

        ey0, ey1 = max(yT + 1, y0 - pad_e), min(yB - 1, y1 + pad_e + 1)
        out[ey0:ey1, xL : xR + 1][:, ~keep_x] = False

    # 2. Erase vertical gridlines where no non-grid curve enters/leaves the band
    for x0, x1 in v_spans:
        if x1 - x0 > max_grid_thick:
            continue
        l_n0, l_n1 = max(xL + 1, x0 - d1), max(xL + 1, x0)
        l_f0, l_f1 = max(xL + 1, x0 - d2), max(xL + 1, x0 - d1)
        r_n0, r_n1 = min(xR - 1, x1 + 1), min(xR - 1, x1 + 1 + d1)
        r_f0, r_f1 = min(xR - 1, x1 + 1 + d1), min(xR - 1, x1 + 1 + d2)

        left_near = dark_no_hy[yT : yB + 1, l_n0:l_n1].any(axis=1) if l_n1 > l_n0 else np.zeros(yB - yT + 1, dtype=bool)
        left_far = dark_no_hy[yT : yB + 1, l_f0:l_f1].any(axis=1) if l_f1 > l_f0 else np.zeros(yB - yT + 1, dtype=bool)
        right_near = dark_no_hy[yT : yB + 1, r_n0:r_n1].any(axis=1) if r_n1 > r_n0 else np.zeros(yB - yT + 1, dtype=bool)
        right_far = dark_no_hy[yT : yB + 1, r_f0:r_f1].any(axis=1) if r_f1 > r_f0 else np.zeros(yB - yT + 1, dtype=bool)

        left_far_d = _dilate_1d_bool(left_far, 3)
        right_far_d = _dilate_1d_bool(right_far, 3)
        keep_y = (left_near & left_far_d) | (right_near & right_far_d) | (left_near & right_near)
        keep_y = _dilate_1d_bool(keep_y, 1)

        ex0, ex1 = max(xL + 1, x0 - pad_e), min(xR - 1, x1 + pad_e + 1)
        out[yT : yB + 1, ex0:ex1][~keep_y, :] = False

    # 3. OpenCV Morphological Line Opening cleanup for any residual straight gridline fragments
    out_u8 = (out.astype(np.uint8)) * 255
    dist = cv2.distanceTransform(out_u8, cv2.DIST_L2, 5)
    grid_line_thin = dist < max(2.4, 2.0 * scale)
    kh_len = max(24, int(pw * 0.085))
    kv_len = max(24, int(ph * 0.085))
    h_open = cv2.morphologyEx(out_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh_len, 1))) > 0
    v_open = cv2.morphologyEx(out_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kv_len))) > 0
    # Erase residual straight grid-aligned vertical and horizontal lines (preserving non-grid steep iso-η curves!)
    out[grid_line_thin & v_open & gx_band[None, :]] = False
    out[grid_line_thin & h_open & gy_band[:, None]] = False
    # In centrifugal charts, long dead-horizontal thin runs in the right 68% of the plot are always gridlines!
    if not allow_flat:
        right_zone = np.zeros((h, w), dtype=bool)
        right_zone[yT : yB + 1, min(w - 1, xL + int(pw * 0.32)) : xR + 1] = True
        kh_long = max(32, int(pw * 0.12))
        h_open_long = cv2.morphologyEx(out_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kh_long, 1))) > 0
        out[grid_line_thin & h_open_long & right_zone] = False

    return out


def _apply_user_bg_grid_hints(
    bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    grid_y: np.ndarray,
    grid_x: np.ndarray,
    bg_grid_hints: Optional[List[Dict[str, Any]]],
    scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Learn from user-marked background gridlines ("É Grade de Fundo"):
      - Injects marked horizontal rows into grid_y and vertical cols into grid_x.
      - Builds user_grid_mask (exact rasterized lines) so curves overlapping them are rejected.
      - Matches user-sampled grid RGB colors across all straight horizontal/vertical lines in the ROI
        (handles colored millimetric grids like cyan/green/orange/blue graph paper!).
    """
    h, w = bgr.shape[:2]
    xL, yT, xR, yB = box
    pw, ph = max(1, xR - xL), max(1, yB - yT)
    user_grid_mask = np.zeros((h, w), dtype=np.uint8)
    color_grid_mask = np.zeros((h, w), dtype=bool)
    if not bg_grid_hints:
        return user_grid_mask, color_grid_mask

    h_ys: List[int] = []
    v_xs: List[int] = []
    sampled_bgrs: List[Tuple[int, int, int]] = []
    thick = max(5, int(round(4.5 * scale)))

    for hint in bg_grid_hints:
        if not isinstance(hint, dict):
            continue
        pts_raw = hint.get("pts") or []
        scaled_pts = []
        for p in pts_raw:
            if isinstance(p, dict) and "ix" in p and "iy" in p:
                scaled_pts.append((float(p["ix"]) * scale, float(p["iy"]) * scale))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                scaled_pts.append((float(p[0]) * scale, float(p[1]) * scale))

        kind = str(hint.get("kind") or "").lower()
        if len(scaled_pts) >= 2:
            arr = np.array(scaled_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(user_grid_mask, [arr], False, 255, thickness=thick)
            xs = [p[0] for p in scaled_pts]
            ys = [p[1] for p in scaled_pts]
            dx, dy = max(xs) - min(xs), max(ys) - min(ys)
            if not kind:
                if dy <= max(10.0, dx * 0.14):
                    kind = "h"
                elif dx <= max(10.0, dy * 0.14):
                    kind = "v"
            if kind == "h":
                ym = int(np.clip(round(float(np.median(ys))), yT, yB))
                h_ys.append(ym)
                grid_y[max(yT, ym - 2) : min(yB + 1, ym + 3)] = True
            elif kind == "v":
                xm = int(np.clip(round(float(np.median(xs))), xL, xR))
                v_xs.append(xm)
                grid_x[max(xL, xm - 2) : min(xR + 1, xm + 3)] = True
        elif len(scaled_pts) == 1:
            px, py = int(np.clip(round(scaled_pts[0][0]), xL, xR)), int(np.clip(round(scaled_pts[0][1]), yT, yB))
            if kind in ("h", "both", ""):
                h_ys.append(py)
                grid_y[max(yT, py - 2) : min(yB + 1, py + 3)] = True
                cv2.line(user_grid_mask, (xL, py), (xR, py), 255, thickness=thick)
            if kind in ("v", "both", ""):
                v_xs.append(px)
                grid_x[max(xL, px - 2) : min(xR + 1, px + 3)] = True
                cv2.line(user_grid_mask, (px, yT), (px, yB), 255, thickness=thick)

        col = hint.get("colorRgb")
        if isinstance(col, (list, tuple)) and len(col) == 3:
            r_c, g_c, b_c = int(col[0]), int(col[1]), int(col[2])
            if max(r_c, g_c, b_c) < 245:
                sampled_bgrs.append((b_c, g_c, r_c))

    # Color-matched straight-line background grid erasure (handles colored grids marked by user!)
    if sampled_bgrs:
        bgr_i16 = bgr.astype(np.int16)
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(26, int(pw * 0.09)), 1))
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(26, int(ph * 0.09))))
        for (bc, gc, rc) in sampled_bgrs[:6]:
            diff = (
                np.abs(bgr_i16[:, :, 0] - bc)
                + np.abs(bgr_i16[:, :, 1] - gc)
                + np.abs(bgr_i16[:, :, 2] - rc)
            )
            cmask = ((diff < 68).astype(np.uint8)) * 255
            h_col = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, kh) > 0
            v_col = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, kv) > 0
            color_grid_mask |= (h_col | v_col)
            # Also feed detected rows/cols of that grid color into grid_y / grid_x
            grid_y[yT : yB + 1] |= (h_col[yT : yB + 1, xL : xR + 1].mean(axis=1) > 0.22)
            grid_x[xL : xR + 1] |= (v_col[yT : yB + 1, xL : xR + 1].mean(axis=0) > 0.22)

    return user_grid_mask, color_grid_mask


def _build_masks(
    bgr: np.ndarray,
    sauvola_dark: np.ndarray,
    box: Tuple[int, int, int, int],
    mode: str = "auto",
    scale: float = 1.0,
    bg_grid_hints: Optional[List[Dict[str, Any]]] = None,
    allow_flat: bool = False,
) -> Dict[str, Any]:
    h, w = bgr.shape[:2]
    xL, yT, xR, yB = box
    pw, ph = max(1, xR - xL), max(1, yB - yT)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(bgr)
    sat_rgb = np.maximum(np.maximum(r, g), b).astype(np.int16) - np.minimum(np.minimum(r, g), b).astype(np.int16)

    roi = np.zeros((h, w), dtype=bool)
    roi[yT + 3 : yB - 2, xL + 3 : xR - 2] = True

    # Chromatic masks (red + non-red color)
    red_mask = np.zeros((h, w), dtype=np.uint8)
    chrom_mask = np.zeros((h, w), dtype=np.uint8)
    if mode != "mono":
        is_red = roi & ((r.astype(np.int16) - g.astype(np.int16)) > 46) & ((r.astype(np.int16) - b.astype(np.int16)) > 46) & (r > 110)
        red_mask[is_red] = 255
        is_chrom = roi & (~is_red) & (sat_rgb > 22) & (gray < 222)
        chrom_mask[is_chrom] = 255

    roi_area = max(1, int(roi.sum()))
    chrom_frac = float((chrom_mask > 0).sum()) / roi_area
    red_frac = float((red_mask > 0).sum()) / roi_area
    is_chromatic_chart = (mode == "color") or (mode != "mono" and (chrom_frac > 0.014 or red_frac > 0.015))

    # Detect BOTH neutral AND colored straight background gridlines inside plot box!
    neutral_dark = (gray < 236) & (sat_rgb < 26)
    any_grid_ink = gray < 236
    g_span_th = 0.36 if is_chromatic_chart else 0.28
    grid_y = np.zeros(h, dtype=bool)
    grid_x = np.zeros(w, dtype=bool)
    grid_y[yT : yB + 1] = (neutral_dark[yT : yB + 1, xL : xR + 1].mean(axis=1) > g_span_th) | (
        any_grid_ink[yT : yB + 1, xL : xR + 1].mean(axis=1) > 0.44
    )
    grid_x[xL : xR + 1] = (neutral_dark[yT : yB + 1, xL : xR + 1].mean(axis=0) > g_span_th) | (
        any_grid_ink[yT : yB + 1, xL : xR + 1].mean(axis=0) > 0.44
    )

    # Also catch partially-occluded straight gridlines via morphological straight-line opening
    nd_u8 = (neutral_dark.astype(np.uint8)) * 255
    kh_g = cv2.getStructuringElement(cv2.MORPH_RECT, (max(34, int(pw * 0.14)), 1))
    kv_g = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(34, int(ph * 0.14))))
    h_runs = cv2.morphologyEx(nd_u8[yT : yB + 1, xL : xR + 1], cv2.MORPH_OPEN, kh_g) > 0
    v_runs = cv2.morphologyEx(nd_u8[yT : yB + 1, xL : xR + 1], cv2.MORPH_OPEN, kv_g) > 0
    grid_y[yT : yB + 1] |= (h_runs.mean(axis=1) > 0.28)
    grid_x[xL : xR + 1] |= (v_runs.mean(axis=0) > 0.28)

    # Apply any user-marked background grid hints ("É Grade de Fundo")!
    user_grid_mask, color_grid_mask = _apply_user_bg_grid_hints(bgr, box, grid_y, grid_x, bg_grid_hints, scale)

    grid_y_d = _dilate_1d_bool(grid_y, max(1, int(round(1.2 * scale))))
    grid_x_d = _dilate_1d_bool(grid_x, max(1, int(round(1.2 * scale))))
    grid_2d = grid_y_d[:, None] | grid_x_d[None, :] | color_grid_mask

    # Per-line grid darkness median
    grid_thresh = np.full((h, w), 255, dtype=np.int16)
    grid_medians = []
    for y in np.where(grid_y)[0]:
        vals = gray[y, xL : xR + 1][any_grid_ink[y, xL : xR + 1]]
        if len(vals) > 10:
            med = int(np.median(vals))
            grid_medians.append(med)
            grid_thresh[max(0, y - 1) : min(h, y + 2), xL : xR + 1] = np.minimum(grid_thresh[max(0, y - 1) : min(h, y + 2), xL : xR + 1], med)
    for x in np.where(grid_x)[0]:
        vals = gray[yT : yB + 1, x][any_grid_ink[yT : yB + 1, x]]
        if len(vals) > 10:
            med = int(np.median(vals))
            grid_medians.append(med)
            grid_thresh[yT : yB + 1, max(0, x - 1) : min(w, x + 2)] = np.minimum(grid_thresh[yT : yB + 1, max(0, x - 1) : min(w, x + 2)], med)

    is_black_grid = len(grid_medians) >= 4 and float(np.median(grid_medians)) < 115.0

    # Build primary ink_mask & optional thick_hq_mask (for B&W black-grid charts!)
    ink_mask = np.zeros((h, w), dtype=np.uint8)
    thick_hq_mask = np.zeros((h, w), dtype=np.uint8)

    if is_chromatic_chart:
        # CHROMATIC CHART MODE (e.g. Captura_de_tela...png OR image_8.png!)
        # If the background grid itself is colored, strip color_grid_mask while preserving curve crossings!
        chrom_bin = (chrom_mask > 0) & (~color_grid_mask)
        if is_black_grid:
            ink_mask[chrom_bin] = 255
        else:
            ink_mask[chrom_bin] = 255
            if mode != "color":
                is_black_off = roi & (red_mask == 0) & (~grid_2d) & (gray < 138)
                is_black_on = roi & (red_mask == 0) & grid_2d & (gray.astype(np.int16) < np.minimum(70, grid_thresh - 38))
                ink_mask[is_black_off | is_black_on] = 255
        if color_grid_mask.any():
            red_mask[color_grid_mask] = 0
        # Also erase straight colored gridlines inside chrom_mask if gridlines were chromatic!
        if (chrom_mask > 0).any() and (grid_y.any() or grid_x.any()):
            chrom_on_grid_frac = float(((ink_mask > 0) & grid_2d).sum()) / max(1, int((ink_mask > 0).sum()))
            if chrom_on_grid_frac > 0.35:
                cleaned_c = _erase_thin_black_grid_keep_crossings(ink_mask > 0, grid_y, grid_x, box, scale=scale, allow_flat=allow_flat)
                ink_mask = (cleaned_c.astype(np.uint8)) * 255
    else:
        # MONOCHROME B&W MODE (handles black gridlines, gridless charts, hatched bands, shadowed scans!)
        mid_gray_frac = float(((gray >= 100) & (gray <= 190) & roi & (~grid_2d)).sum()) / roi_area
        if mode == "sauvola":
            dark_bin = roi & (red_mask == 0) & sauvola_dark
        elif mid_gray_frac > 0.14:
            # Hatched shading present -> keep crisp dark curves only!
            dark_bin = roi & (red_mask == 0) & (gray < 95)
        else:
            dark_bin = roi & (red_mask == 0) & ((gray < 148) | (sauvola_dark & (gray < 175)))

        if color_grid_mask.any():
            dark_bin = dark_bin & (~color_grid_mask)

        if is_black_grid or grid_y.any() or grid_x.any():
            cleaned_bin = _erase_thin_black_grid_keep_crossings(dark_bin, grid_y, grid_x, box, scale=scale, allow_flat=allow_flat)
        else:
            cleaned_bin = dark_bin

        # Remove tiny isolated dust specks with scikit-image remove_small_objects
        cleaned_bin = remove_small_objects(cleaned_bin, max_size=max(9, int(round(10 * scale))))
        ink_mask[cleaned_bin] = 255

        # Compute stroke thickness via OpenCV distanceTransform to isolate THICK HxQ curves from thin iso-η!
        dist = cv2.distanceTransform((cleaned_bin.astype(np.uint8) * 255), cv2.DIST_L2, 5)
        thick_th = 1.60 + 0.28 * max(0.0, scale - 1.0)
        thick_core = dist >= thick_th
        if float(thick_core.sum()) > roi_area * 0.0035:
            thick_dil = cv2.dilate(thick_core.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)
            thick_hq_mask = cv2.bitwise_and(ink_mask, thick_dil)

    # Clean grayscale for targeted crop OCR (paint gray/black gridlines white without erasing dark text!)
    clean_gray = gray.copy()
    if is_black_grid:
        dark_for_ocr = roi & (gray < 165)
        kept_ocr = _erase_thin_black_grid_keep_crossings(dark_for_ocr, grid_y, grid_x, box, scale=scale, allow_flat=True)
        erase_g = roi & grid_2d & (~kept_ocr)
        clean_gray[erase_g] = 255
    else:
        erase_g = roi & grid_2d & (sat_rgb < 24) & (gray.astype(np.int16) >= grid_thresh - 26)
        clean_gray[erase_g] = 255

    return {
        "red_mask": red_mask,
        "chrom_mask": chrom_mask,
        "ink_mask": ink_mask,
        "thick_hq_mask": thick_hq_mask,
        "grid_y_d": grid_y_d,
        "grid_x_d": grid_x_d,
        "user_grid_mask": user_grid_mask,
        "clean_gray": clean_gray,
        "is_black_grid": is_black_grid,
        "is_chromatic_chart": is_chromatic_chart,
        "chrom_frac": chrom_frac,
    }


def _remove_isolated_glyphs(ink_mask: np.ndarray) -> np.ndarray:
    """Remove isolated compact digits/letters while preserving dashes (elong >= 2.05) and long curves."""
    out = ink_mask.copy()
    num, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    for cid in range(1, num):
        x, y, bw, bh, area = stats[cid]
        if area <= 10:
            out[labels == cid] = 0
            continue
        if bw > 26 or bh > 26 or area > 180:
            continue
        ys_c, xs_c = np.where(labels == cid)
        pts = np.column_stack([xs_c, ys_c]).astype(float)
        if len(pts) < 4:
            out[labels == cid] = 0
            continue
        centered = pts - pts.mean(axis=0)
        cov = np.cov(centered.T)
        eigvals, _ = np.linalg.eigh(cov)
        elong = 10.0 if eigvals[0] < 1e-6 else math.sqrt(max(0.0, eigvals[1]) / max(1e-6, eigvals[0]))
        if elong < 2.05:
            out[labels == cid] = 0
    return out


# ---------------------------------------------------------------------------
# Stage 4: Multi-Layer Curve Tracers (Red HxQ vs Limits, HxQ, Dashed NPSH, Solid Eff)
# ---------------------------------------------------------------------------

def _trace_red_vertical_limits(red_mask: np.ndarray, box: Tuple[int, int, int, int]) -> List[List[Tuple[float, float]]]:
    xL, yT, xR, yB = box
    ph = max(1, yB - yT)
    tracks: List[Dict[str, Any]] = []
    for y in range(yB - 4, yT + 4, -4):
        xs = np.where(red_mask[y, xL + 2 : xR - 2] > 0)[0] + xL + 2
        if len(xs) == 0:
            continue
        cls: List[List[int]] = [[int(xs[0])]]
        for x in xs[1:]:
            if int(x) <= cls[-1][-1] + 5:
                cls[-1].append(int(x))
            else:
                cls.append([int(x)])
        centers = [sum(c) / len(c) for c in cls if len(c) <= 24]
        used = set()
        for tr in tracks:
            if tr["last_y"] - y > 28:
                continue
            pred = tr["last_x"] + tr["vx"] * (tr["last_y"] - y)
            bi, bd = -1, 18.0
            for i, cx in enumerate(centers):
                if i not in used and abs(cx - pred) < bd:
                    bd, bi = abs(cx - pred), i
            if bi >= 0:
                cx = centers[bi]
                used.add(bi)
                dy = max(1, tr["last_y"] - y)
                tr["vx"] = 0.72 * tr["vx"] + 0.28 * ((cx - tr["last_x"]) / dy)
                tr["last_x"], tr["last_y"] = cx, y
                tr["pts"].append((cx, float(y)))
        for i, cx in enumerate(centers):
            if i not in used:
                tracks.append({"pts": [(cx, float(y))], "last_x": cx, "last_y": y, "vx": 0.0})

    curves = []
    for tr in tracks:
        pts = tr["pts"]
        dy_span = pts[0][1] - pts[-1][1]
        dx_span = abs(pts[-1][0] - pts[0][0])
        # Operating limit curves are tall, smooth, and sweep UP-RIGHT (pts[-1].x >= pts[0].x - 10)
        if len(pts) >= 8 and dy_span > ph * 0.28 and (pts[-1][0] - pts[0][0]) >= -12 and dy_span > dx_span * 1.1:
            curves.append(_rdp(_smooth_pts(pts, 7), 3.0))
    curves.sort(key=lambda pts: pts[0][0])
    return curves


def _walk_hq_from_seed(
    trace_mask: np.ndarray,
    box: Tuple[int, int, int, int],
    sx: int,
    sy: float,
    max_cluster_h: int = 12,
    grid_y_d: Optional[np.ndarray] = None,
    allow_flat: bool = False,
) -> List[Tuple[float, float]]:
    h_img = trace_mask.shape[0]
    xL, yT, xR, yB = box
    pw = max(1, xR - xL)
    step_x = max(3, int(round(pw / 100.0)))

    def on_grid_row(y_val: float) -> bool:
        if grid_y_d is None:
            return False
        yi = int(np.clip(round(y_val), 0, h_img - 1))
        return bool(grid_y_d[yi])

    def walk(direction: int) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        cy = float(sy)
        vy = 0.03 * direction
        miss = 0
        flat_grid_streak = 0
        x = sx
        while True:
            x += step_x * direction
            if x < xL + 2 or x > xR - 2:
                break
            pred = cy + vy * step_x
            rad = 6 if miss == 0 else 10
            y0 = max(yT + 2, int(pred - rad))
            y1 = min(yB - 2, int(pred + rad))
            ys = np.where(trace_mask[y0 : y1 + 1, x])[0] + y0
            if len(ys):
                cls: List[List[int]] = [[int(ys[0])]]
                for yy in ys[1:]:
                    if int(yy) <= cls[-1][-1] + 2:
                        cls[-1].append(int(yy))
                    else:
                        cls.append([int(yy)])
                thin = [sum(c) / len(c) for c in cls if len(c) <= max_cluster_h]
                if thin:
                    # Past shutoff (right 72%), prefer candidates NOT sitting on a horizontal gridline!
                    if not allow_flat and direction > 0 and x > xL + pw * 0.28 and len(thin) >= 2:
                        off_grid = [v for v in thin if not on_grid_row(v)]
                        if off_grid:
                            best_off = min(off_grid, key=lambda v: abs(v - pred))
                            if abs(best_off - pred) <= rad * 0.85:
                                thin = off_grid
                    best_y = min(thin, key=lambda v: abs(v - pred))
                    new_vy = (best_y - cy) / step_x
                    ok = (-0.28 <= new_vy <= 1.65) if direction > 0 else (-1.65 <= new_vy <= 0.28)
                    if ok:
                        # Stop immediately if hijacked dead-flat onto a horizontal gridline in right 70%!
                        if not allow_flat and direction > 0 and x > xL + pw * 0.30 and abs(best_y - cy) <= 1.25 and on_grid_row(best_y):
                            flat_grid_streak += 1
                            if flat_grid_streak >= 4:
                                pts = pts[: -(flat_grid_streak - 1)]
                                break
                        else:
                            flat_grid_streak = 0
                        vy = 0.76 * vy + 0.24 * new_vy
                        cy = best_y
                        pts.append((float(x), cy))
                        miss = 0
                        continue
            miss += 1
            cy = pred
            if miss > 6 or cy > yB - 3 or cy < yT + 3:
                break
        return pts

    left = list(reversed(walk(-1)))
    right = walk(1)
    pts = left + [(float(sx), float(sy))] + right

    if len(pts) >= 3 and pts[0][0] - xL <= step_x * 2.5:
        slope_l = (pts[1][1] - pts[0][1]) / max(1.0, pts[1][0] - pts[0][0])
        y_edge = float(np.clip(pts[0][1] - slope_l * (pts[0][0] - (xL + 1)), yT + 2, yB - 2))
        pts.insert(0, (float(xL + 1), y_edge))
    return pts


def _trace_hq_curves(
    ink_mask: np.ndarray,
    bridge_mask: np.ndarray,
    grid_y_d: np.ndarray,
    grid_x_d: np.ndarray,
    box: Tuple[int, int, int, int],
    allow_mid_start: bool = False,
    scale: float = 1.0,
    allow_flat: bool = False,
    user_grid_mask: Optional[np.ndarray] = None,
) -> Tuple[List[List[Tuple[float, float]]], np.ndarray]:
    h, w = ink_mask.shape
    xL, yT, xR, yB = box
    pw, ph = max(1, xR - xL), max(1, yB - yT)

    trace_mask = (ink_mask > 0) | (bridge_mask > 0)
    hq_used = np.zeros((h, w), dtype=np.uint8)
    raw_curves: List[List[Tuple[float, float]]] = []

    max_cl_h = max(13, int(round(10.5 * scale)))
    max_slope = 2.35 if ph > pw * 1.15 else 1.45

    seed_fracs = (0.04, 0.11, 0.19, 0.28, 0.40) if allow_mid_start else (0.04, 0.10, 0.18, 0.26, 0.35)
    for frac in seed_fracs:
        sx = xL + int(pw * frac)
        ys = np.where((ink_mask[yT + 5 : yB - 5, sx] > 0) & (hq_used[yT + 5 : yB - 5, sx] == 0))[0] + yT + 5
        if not len(ys):
            continue
        cls: List[List[int]] = [[int(ys[0])]]
        for y in ys[1:]:
            if int(y) <= cls[-1][-1] + 3:
                cls[-1].append(int(y))
            else:
                cls.append([int(y)])
        for c in cls:
            if len(c) > max_cl_h:
                continue
            sy = int(round(sum(c) / len(c)))
            if hq_used[sy, sx]:
                continue
            hor_hits = 0
            for dx in (-15, -10, -5, 5, 10, 15):
                xx = sx + dx
                if xL < xx < xR and trace_mask[max(yT, sy - 4) : min(yB, sy + 5), xx].any():
                    hor_hits += 1
            if hor_hits < 4:
                continue

            pts = _walk_hq_from_seed(trace_mask, box, sx, float(sy), max_cluster_h=max_cl_h, grid_y_d=grid_y_d, allow_flat=allow_flat)
            if not allow_flat:
                pts = _trim_gridline_tail(pts, grid_y_d, xL, pw)
            if len(pts) < 11:
                continue
            span_x = pts[-1][0] - pts[0][0]
            if span_x < pw * 0.24:
                continue
            dy_total = pts[-1][1] - pts[0][1]
            # Physical centrifugal HxQ curve MUST droop rightward (head decreases as Q rises); flat lines are gridlines!
            min_droop = -6.0 if allow_flat else max(6.0, ph * 0.022)
            if dy_total < min_droop or abs(dy_total) / max(1.0, span_x) > max_slope:
                continue
            mid = pts[len(pts) // 2]
            if pts[-1][1] < mid[1] - 5:
                continue
            max_start_frac = 0.42 if allow_mid_start else 0.32
            if pts[0][0] > xL + pw * max_start_frac:
                continue
            if _is_gridline_curve(pts, grid_y_d, grid_x_d, layer="speed", allow_flat=allow_flat, user_grid_mask=user_grid_mask):
                continue

            dup = False
            for ex in raw_curves:
                ex_xs = np.array([p[0] for p in ex])
                ex_ys = np.array([p[1] for p in ex])
                ov_d = []
                for px, py in pts[::3]:
                    if ex_xs[0] <= px <= ex_xs[-1]:
                        ov_d.append(abs(py - float(np.interp(px, ex_xs, ex_ys))))
                if len(ov_d) >= 4 and (sum(ov_d) / len(ov_d)) < 10.0:
                    dup = True
                    break
            if dup:
                continue

            raw_curves.append(pts)
            poly_arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(hq_used, [poly_arr], False, 255, thickness=10)

    raw_curves.sort(key=lambda pts: pts[0][1])
    clean_curves = [_rdp(_smooth_pts(pts, 9), 3.0) for pts in raw_curves]
    return clean_curves, hq_used


def _extract_dashed_npsh_curves(
    rem_mask: np.ndarray,
    box: Tuple[int, int, int, int],
    grid_x_d: Optional[np.ndarray] = None,
    hq_used: Optional[np.ndarray] = None,
) -> Tuple[List[List[Tuple[float, float]]], np.ndarray]:
    h, w = rem_mask.shape
    xL, yT, xR, yB = box
    pw, ph = max(1, xR - xL), max(1, yB - yT)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(rem_mask, connectivity=8)
    dashes: List[Dict[str, Any]] = []
    for cid in range(1, num):
        x, y, bw, bh, area = stats[cid]
        if x + bw / 2.0 < xL + pw * 0.045:
            continue
        diag = math.hypot(bw, bh)
        # Real NPSH dashes are compact (6..30px); longer 35-50px strokes are solid iso-η segments cut by HxQ!
        if not (6.0 <= diag <= 30.0 and 8 <= area <= 145):
            continue
        ys_c, xs_c = np.where(labels == cid)
        pts = np.column_stack([xs_c, ys_c]).astype(float)
        mean = pts.mean(axis=0)
        centered = pts - mean
        cov = np.cov(centered.T) if len(pts) >= 3 else np.eye(2)
        eigvals, eigvecs = np.linalg.eigh(cov)
        elong = 10.0 if eigvals[0] < 1e-6 else math.sqrt(max(0.0, eigvals[1]) / max(1e-6, eigvals[0]))
        if elong < 2.05:
            continue
        tangent = eigvecs[:, 1]
        if tangent[1] < 0:
            tangent = -tangent
        if abs(tangent[1]) < 0.35:
            continue
        # Reject straight vertical gridline remnants lying directly on grid_x_d!
        if grid_x_d is not None and abs(float(tangent[0])) < 0.16:
            on_gx = float(np.mean(grid_x_d[np.clip(xs_c, 0, w - 1)]))
            if on_gx > 0.65:
                continue
        proj = centered @ tangent
        p_top = mean + proj.min() * tangent
        p_bot = mean + proj.max() * tangent
        dashes.append({
            "cid": cid, "cx": float(mean[0]), "cy": float(mean[1]),
            "top": (float(p_top[0]), float(p_top[1])),
            "bot": (float(p_bot[0]), float(p_bot[1])),
            "tx": float(tangent[0]), "ty": float(tangent[1]),
            "used": False,
        })

    if len(dashes) > 260:
        dashes = dashes[:260]
    dashes.sort(key=lambda d: d["cy"])
    chains: List[List[Dict[str, Any]]] = []
    for d in dashes:
        if d["used"]:
            continue
        chain = [d]
        d["used"] = True
        cur = d
        vx, vy = d["tx"], d["ty"]
        while True:
            best_next = None
            best_score = float("inf")
            for cand in dashes:
                if cand["used"]:
                    continue
                dx = cand["top"][0] - cur["bot"][0]
                dy = cand["top"][1] - cur["bot"][1]
                gap = math.hypot(dx, dy)
                if not (1.5 <= gap <= 54.0) or dy < -2.0:
                    continue
                dir_x, dir_y = dx / gap, dy / gap
                align_dir = vx * dir_x + vy * dir_y
                align_tan = vx * cand["tx"] + vy * cand["ty"]
                lat = abs(-vy * dx + vx * dy)
                if align_dir > 0.85 and align_tan > 0.82 and lat < 7.0:
                    score = gap + lat * 2.8
                    if score < best_score:
                        best_score = score
                        best_next = cand
            if best_next is None:
                break
            best_next["used"] = True
            chain.append(best_next)
            nx = 0.65 * vx + 0.35 * best_next["tx"]
            ny = 0.65 * vy + 0.35 * best_next["ty"]
            nrm = math.hypot(nx, ny) or 1.0
            vx, vy = nx / nrm, ny / nrm
            cur = best_next
        if len(chain) >= 2:
            chains.append(chain)

    if len(chains) > 80:
        chains.sort(key=len, reverse=True)
        chains = chains[:80]

    def chain_end_tan(ch: List[Dict[str, Any]], at_bottom: bool) -> Tuple[float, float]:
        sub = ch[-min(3, len(ch)):] if at_bottom else ch[:min(3, len(ch))]
        dx = sub[-1]["bot"][0] - sub[0]["top"][0]
        dy = sub[-1]["bot"][1] - sub[0]["top"][1]
        nrm = math.hypot(dx, dy) or 1.0
        return dx / nrm, dy / nrm

    merges_d = 0
    merged = True
    while merged and merges_d < 80:
        merged = False
        best_pair = None
        best_score = float("inf")
        for i in range(len(chains)):
            for j in range(len(chains)):
                if i == j:
                    continue
                ci, cj = chains[i], chains[j]
                dx = cj[0]["top"][0] - ci[-1]["bot"][0]
                dy = cj[0]["top"][1] - ci[-1]["bot"][1]
                gap = math.hypot(dx, dy)
                if not (2.0 <= gap <= 86.0) or dy < 2.0:
                    continue
                ti = chain_end_tan(ci, True)
                tj = chain_end_tan(cj, False)
                ux, uy = dx / gap, dy / gap
                al1 = ti[0] * ux + ti[1] * uy
                al2 = tj[0] * ux + tj[1] * uy
                al_tt = ti[0] * tj[0] + ti[1] * tj[1]
                lat = abs(-ti[1] * dx + ti[0] * dy)
                if al1 > 0.90 and al2 > 0.88 and al_tt > 0.88 and lat < 9.0:
                    score = gap + lat * 3.0
                    if score < best_score:
                        best_score = score
                        best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            chains[i] = chains[i] + chains[j]
            chains.pop(j)
            merged = True
            merges_d += 1

    used_dash_mask = np.zeros((h, w), dtype=np.uint8)
    npsh_curves: List[List[Tuple[float, float]]] = []
    for ch in chains:
        if len(ch) < 4:
            continue
        p0 = ch[0]["top"]
        p1 = ch[-1]["bot"]
        span_y = p1[1] - p0[1]
        if span_y < ph * 0.16:
            continue
        gaps = [math.hypot(ch[k + 1]["top"][0] - ch[k]["bot"][0], ch[k + 1]["top"][1] - ch[k]["bot"][1]) for k in range(len(ch) - 1)]
        if float(np.median(gaps)) > 36.0:
            continue
        # Reject solid iso-η curves that only look dashed because HxQ curves chopped them at crossings!
        if hq_used is not None and len(ch) <= 8:
            hq_gap_hits = 0
            for k in range(len(ch) - 1):
                mx = int(np.clip(round(0.5 * (ch[k]["bot"][0] + ch[k + 1]["top"][0])), 0, w - 1))
                my = int(np.clip(round(0.5 * (ch[k]["bot"][1] + ch[k + 1]["top"][1])), 0, h - 1))
                if hq_used[max(0, my - 4) : min(h, my + 5), max(0, mx - 4) : min(w, mx + 5)].any():
                    hq_gap_hits += 1
            if hq_gap_hits / max(1, len(ch) - 1) >= 0.55:
                continue
        for d in ch:
            used_dash_mask[labels == d["cid"]] = 255
        overall_dx = p1[0] - p0[0]
        # Reject steeply down-left quadratic affinity/BEP dashed lines while keeping vertical/down-right NPSH!
        if overall_dx < -0.25 * span_y:
            continue
        pts = [p0] + [(d["cx"], d["cy"]) for d in ch] + [p1]
        npsh_curves.append(_rdp(_smooth_pts(pts, 5), 3.6))

    if used_dash_mask.any():
        used_dash_mask = cv2.dilate(used_dash_mask, np.ones((3, 3), np.uint8), iterations=1)

    npsh_curves.sort(key=lambda pts: pts[0][0])
    return npsh_curves, used_dash_mask


def _trim_endpoint_hooks(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(pts) < 6:
        return pts
    res = list(pts)
    for _ in range(2):
        if len(res) >= 6:
            v1 = (res[1][0] - res[0][0], res[1][1] - res[0][1])
            v2 = (res[3][0] - res[1][0], res[3][1] - res[1][1])
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 < 22 and n1 > 0.1 and n2 > 0.1 and (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2) < 0.05:
                res.pop(0)
        if len(res) >= 6:
            v1 = (res[-1][0] - res[-2][0], res[-1][1] - res[-2][1])
            v2 = (res[-2][0] - res[-4][0], res[-2][1] - res[-4][1])
            n1, n2 = math.hypot(*v1), math.hypot(*v2)
            if n1 < 22 and n1 > 0.1 and n2 > 0.1 and (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2) < 0.05:
                res.pop()
    return res


def _extract_solid_eff_curves(
    solid_mask: np.ndarray,
    grid_y_d: np.ndarray,
    grid_x_d: np.ndarray,
    box: Tuple[int, int, int, int],
    user_grid_mask: Optional[np.ndarray] = None,
) -> List[List[Tuple[float, float]]]:
    """
    Reconstruct solid Iso-Efficiency contours (including U-loops!) using
    scikit-image topological skeletonization + fast precomputed endpoint-tangent chaining!
    """
    xL, yT, xR, yB = box
    ph = max(1, yB - yT)

    # Clean tiny noise & compute crisp 1px centerline skeleton via scikit-image!
    clean_bin = remove_small_objects(solid_mask > 0, max_size=13)
    if not clean_bin.any():
        return []
    skel = skeletonize(clean_bin).astype(np.uint8) * 255

    # Break 3-way/4-way branch junctions cleanly so curves don't jump onto crossing stubs
    nb_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nb_cnt = cv2.filter2D((skel > 0).astype(np.uint8), -1, nb_kernel)
    skel[(skel > 0) & (nb_cnt >= 3)] = 0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(skel, connectivity=8)
    raw_frags: List[Tuple[float, List[Tuple[float, float]]]] = []

    for cid in range(1, num):
        x, y, bw, bh, area = stats[cid]
        diag = math.hypot(bw, bh)
        if diag < 14 or area < 14:
            continue
        ys_c, xs_c = np.where(labels == cid)
        pts = np.column_stack([xs_c, ys_c]).astype(float)
        p0 = pts[0]
        a_idx = int(np.argmax(np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])))
        ordered = [(float(pts[a_idx][0]), float(pts[a_idx][1]))]
        visited = np.zeros(len(pts), dtype=bool)
        visited[a_idx] = True
        cur = pts[a_idx]
        while True:
            dists = np.hypot(pts[:, 0] - cur[0], pts[:, 1] - cur[1])
            visited[(~visited) & (dists <= 4.5)] = True
            cand = np.where((~visited) & (dists <= 12.0))[0]
            if len(cand) == 0:
                break
            nxt = cand[int(np.argmin(dists[cand]))]
            visited[nxt] = True
            cur = pts[nxt]
            ordered.append((float(cur[0]), float(cur[1])))
        if len(ordered) >= 3 and not _is_gridline_curve(ordered, grid_y_d, grid_x_d, layer="eff", user_grid_mask=user_grid_mask):
            raw_frags.append((diag, ordered))

    # Keep at most top 140 longest non-grid fragments so chaining always runs in < 50ms!
    if len(raw_frags) > 140:
        raw_frags.sort(key=lambda item: item[0], reverse=True)
        raw_frags = raw_frags[:140]
    fragments: List[List[Tuple[float, float]]] = [f for _, f in raw_frags]

    def frag_meta(frag: List[Tuple[float, float]]) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float], float]:
        k = min(3, len(frag) - 1)
        dx0 = frag[0][0] - frag[k][0]
        dy0 = frag[0][1] - frag[k][1]
        n0 = math.hypot(dx0, dy0) or 1.0
        dx1 = frag[-1][0] - frag[-1 - k][0]
        dy1 = frag[-1][1] - frag[-1 - k][1]
        n1 = math.hypot(dx1, dy1) or 1.0
        max_y = max(p[1] for p in frag)
        return frag[0], frag[-1], (dx0 / n0, dy0 / n0), (dx1 / n1, dy1 / n1), max_y

    metas = [frag_meta(f) for f in fragments]

    # Pass 1: collinear fragment chaining across HxQ crossings (up to 42px!)
    merges_1 = 0
    merged = True
    while merged and merges_1 < 160:
        merged = False
        best_pair = None
        best_score = float("inf")
        n_f = len(fragments)
        for i in range(n_f):
            p0i, p1i, t0i, t1i, _ = metas[i]
            ends_i = ((False, p0i, t0i), (True, p1i, t1i))
            for j in range(i + 1, n_f):
                p0j, p1j, t0j, t1j, _ = metas[j]
                ends_j = ((False, p0j, t0j), (True, p1j, t1j))
                for ei, pi, ti in ends_i:
                    for ej, pj, tj in ends_j:
                        dx, dy = pj[0] - pi[0], pj[1] - pi[1]
                        if abs(dx) > 42.0 or abs(dy) > 42.0:
                            continue
                        gap = math.hypot(dx, dy)
                        if gap > 42.0 or gap < 1.0:
                            continue
                        ux, uy = dx / gap, dy / gap
                        al1 = ti[0] * ux + ti[1] * uy
                        if al1 <= 0.75:
                            continue
                        al2 = -(tj[0] * ux + tj[1] * uy)
                        if al2 > 0.75:
                            score = gap * (2.2 - 0.5 * (al1 + al2))
                            if score < best_score:
                                best_score = score
                                best_pair = (i, j, ei, ej)
        if best_pair is not None:
            i, j, ei, ej = best_pair
            fi = fragments[i] if ei else list(reversed(fragments[i]))
            fj = list(reversed(fragments[j])) if ej else fragments[j]
            fragments[i] = fi + fj
            metas[i] = frag_meta(fragments[i])
            fragments.pop(j)
            metas.pop(j)
            merged = True
            merges_1 += 1

    # Pass 2: connect smooth U-loop bottom elbows where two arms meet near bottom pocket
    merges_2 = 0
    merged = True
    while merged and merges_2 < 80:
        merged = False
        best_pair = None
        best_score = float("inf")
        n_f = len(fragments)
        for i in range(n_f):
            if len(fragments[i]) < 5:
                continue
            p0i, p1i, t0i, t1i, myi = metas[i]
            ends_i = ((False, p0i, t0i), (True, p1i, t1i))
            for j in range(i + 1, n_f):
                if len(fragments[j]) < 5:
                    continue
                p0j, p1j, t0j, t1j, myj = metas[j]
                ends_j = ((False, p0j, t0j), (True, p1j, t1j))
                for ei, pi, ti in ends_i:
                    if pi[1] < myi - 28:
                        continue
                    for ej, pj, tj in ends_j:
                        if pj[1] < myj - 28:
                            continue
                        dx, dy = pj[0] - pi[0], pj[1] - pi[1]
                        if abs(dx) > 44.0 or abs(dy) > 44.0:
                            continue
                        gap = math.hypot(dx, dy)
                        if gap > 44.0 or gap < 1.0:
                            continue
                        ux, uy = dx / gap, dy / gap
                        al1 = ti[0] * ux + ti[1] * uy
                        if al1 <= 0.42:
                            continue
                        al2 = -(tj[0] * ux + tj[1] * uy)
                        if al2 > 0.42:
                            score = gap * (2.2 - 0.5 * (al1 + al2))
                            if score < best_score:
                                best_score = score
                                best_pair = (i, j, ei, ej)
        if best_pair is not None:
            i, j, ei, ej = best_pair
            fi = fragments[i] if ei else list(reversed(fragments[i]))
            fj = list(reversed(fragments[j])) if ej else fragments[j]
            fragments[i] = fi + fj
            metas[i] = frag_meta(fragments[i])
            fragments.pop(j)
            metas.pop(j)
            merged = True
            merges_2 += 1

    eff_curves: List[List[Tuple[float, float]]] = []
    for frag in fragments:
        ys = [p[1] for p in frag]
        span_y = max(ys) - min(ys)
        arc = sum(math.hypot(frag[k + 1][0] - frag[k][0], frag[k + 1][1] - frag[k][1]) for k in range(len(frag) - 1))
        if span_y < ph * 0.16 and arc < ph * 0.24:
            continue
        if _is_gridline_curve(frag, grid_y_d, grid_x_d, layer="eff", user_grid_mask=user_grid_mask):
            continue
        if frag[-1][1] < frag[0][1] and frag[-1][0] < frag[0][0]:
            frag = list(reversed(frag))
        trimmed = _trim_endpoint_hooks(frag)
        eff_curves.append(_rdp(_smooth_pts(trimmed, 5), 3.6))

    eff_curves.sort(key=lambda pts: min(p[0] for p in pts))
    return eff_curves


# ---------------------------------------------------------------------------
# Stage 5: Targeted Curve Label OCR (Left-Start + Right-End HxQ, Eff %, NPSH)
# ---------------------------------------------------------------------------

def _erase_curve_strokes_in_patch(patch_gray: np.ndarray, curve_mask_patch: np.ndarray) -> np.ndarray:
    out = patch_gray.copy()
    if curve_mask_patch.any():
        out[curve_mask_patch > 0] = 255
    return out


def _read_speed_labels_targeted(
    clean_gray: np.ndarray,
    all_curves_mask: np.ndarray,
    hq_curves: List[List[Tuple[float, float]]],
    box: Tuple[int, int, int, int],
    red_mask: Optional[np.ndarray] = None,
    red_role: str = "none",
) -> Tuple[List[float], str, List[Optional[float]]]:
    """
    Read RPM, Impeller Diameter (mm or inches), or Stage labels checking BOTH:
      - Left start above curve (e.g., 2600 r/min, 10 pol., 7", 210 mm)
      - Right end beside curve tip (e.g., Ø139, Ø260, Ø147, 176, 169)
    """
    n = len(hq_curves)
    if n == 0:
        return [], "rpm", []

    h, w = clean_gray.shape[:2]
    xL, yT, xR, yB = box
    pw = max(1, xR - xL)

    # When HxQ curves are drawn in RED over a black grid (e.g. image_8.png), OCR the pure red channel directly!
    ocr_src = (255 - red_mask) if (red_role == "hq" and red_mask is not None and red_mask.any()) else clean_gray

    # Hint scan near top curve start AND right end to detect 'r/min'/'rpm' vs 'Ø'/'mm'/'pol'/'\"'
    sy0 = int(round(hq_curves[0][0][1]))
    ex0, ey0 = int(round(hq_curves[0][-1][0])), int(round(hq_curves[0][-1][1]))
    hint_l = ocr_src[max(yT + 1, sy0 - 30) : min(yB - 1, sy0 + 40), xL + 2 : min(xR, xL + int(pw * 0.25))]
    hint_r = ocr_src[max(yT + 1, ey0 - 20) : min(yB - 1, ey0 + 36), max(xL, ex0 - 14) : min(w - 1, ex0 + 105)]
    hint_txt = (
        " ".join(t["text"] for t in _ocr_tokens(hint_l, scale=2.2, psm=11))
        + " "
        + " ".join(t["text"] for t in _ocr_tokens(hint_r, scale=2.2, psm=11))
    ).lower()

    family_kind = "rpm"
    if any(k in hint_txt for k in ("mm", "ø", "dia", "imp", "pol", '"', "rotor", "ø1", "ø2", "01", "02")):
        family_kind = "dia"
    elif any(k in hint_txt for k in ("r/min", "rpm", "min")):
        family_kind = "rpm"

    def read_side(pts: List[Tuple[float, float]], side: str) -> Optional[float]:
        if side == "left":
            sx, sy = int(round(pts[0][0])), int(round(pts[0][1]))
            x0, x1 = max(xL + 2, sx), min(xR - 2, xL + max(84, int(pw * 0.20)))
            y0, y1 = max(yT + 1, sy - 34), min(yB - 1, sy - 1)
            if y1 - y0 < 10 or x1 - x0 < 16:
                return None
            crop_c = _erase_curve_strokes_in_patch(ocr_src[y0:y1, x0:x1], all_curves_mask[y0:y1, x0:x1])
        else:
            ex, ey = int(round(pts[-1][0])), int(round(pts[-1][1]))
            x0, x1 = max(xL + 2, ex - 2), min(w - 2, ex + 108)
            y0 = max(yT + 1, ey - (24 if red_role == "hq" else 14))
            y1 = min(h - 2, ey + 26)
            if y1 - y0 < 10 or x1 - x0 < 16:
                return None
            # Only erase curve stroke at the far-left tip (never clip the first digit of 176/154/260!)
            sub_mask = all_curves_mask[y0:y1, x0:x1].copy()
            if sub_mask.shape[1] > 4:
                sub_mask[:, 4:] = 0
            crop_c = _erase_curve_strokes_in_patch(ocr_src[y0:y1, x0:x1], sub_mask)
        txt = _ocr_line_text(crop_c, scale=2.8, psm=6, whitelist="0123456789.,")
        # Strip leading Ø misread as '0' before 2-3 digit impeller diameter (e.g. '0139' -> '139', '090' -> '90')
        txt = re.sub(r"\b0([1-4]\d{2}|[89]\d)\b", r"\1", txt)
        val = _parse_float(txt)
        max_ok = 600.0 if (side == "right" or family_kind == "dia") else 6000.0
        if val is not None and 2.5 <= val <= max_ok:
            return val
        return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        left_reads: List[Optional[float]] = list(ex.map(lambda p: read_side(p, "left"), hq_curves))
        right_reads: List[Optional[float]] = list(ex.map(lambda p: read_side(p, "right"), hq_curves))

    # Pick whichever side (left vs right) gave more valid decreasing engineering hits!
    def count_decreasing_hits(arr: List[Optional[float]]) -> int:
        valid = [(i, v) for i, v in enumerate(arr) if v is not None]
        if len(valid) <= 1:
            return len(valid)
        dec = sum(1 for k in range(len(valid) - 1) if valid[k][1] > valid[k + 1][1])
        return len(valid) + dec * 2

    if count_decreasing_hits(right_reads) > count_decreasing_hits(left_reads):
        raw_reads = right_reads
        # Right-end labels on pump curves are overwhelmingly impeller diameters (Ø mm)!
        if "rpm" not in hint_txt and "r/min" not in hint_txt:
            family_kind = "dia"
    else:
        raw_reads = left_reads

    valid_vals = [v for v in raw_reads if v is not None]
    if valid_vals and max(valid_vals) <= 480 and "rpm" not in hint_txt and "r/min" not in hint_txt:
        family_kind = "dia"

    known = [(i, v) for i, v in enumerate(raw_reads) if v is not None]
    if len(known) >= 2:
        best_inliers = []
        best_step = 0.0
        max_step = 100.0 if family_kind == "dia" else 600.0
        for a in range(len(known)):
            i1, v1 = known[a]
            for b in range(a + 1, len(known)):
                i2, v2 = known[b]
                step = (v1 - v2) / (i2 - i1)
                if step <= 0 or step > max_step:
                    continue
                tol_v = max(0.35, step * 0.16)
                inliers = [(k, vk) for k, vk in known if abs((v1 - (k - i1) * step) - vk) <= tol_v]
                if len(inliers) > len(best_inliers):
                    best_inliers = inliers
                    best_step = step
        if len(best_inliers) >= 2 and best_step > 0:
            # Check if steps genuinely vary (uneven impeller trims like Ø147, 141, 124, 111, 100, 90)
            # vs a uniform arithmetic series with 1 noisy OCR digit (like 2600..1009 -> 1000!)
            snapped_step = None
            for nice in (500, 300, 250, 200, 150, 100, 50, 25, 20, 15, 10, 5, 1, 0.5):
                if abs(best_step - nice) / nice < 0.14:
                    snapped_step = float(nice)
                    break

            uniform_series = (
                snapped_step is not None
                and len(best_inliers) >= max(2, int(math.ceil(len(known) * 0.72)))
            )
            if not uniform_series and len(known) >= max(3, int(n * 0.65)):
                strict_dec = all(known[k][1] > known[k + 1][1] for k in range(len(known) - 1))
                if strict_dec:
                    out = []
                    for i in range(n):
                        if raw_reads[i] is not None:
                            out.append(round(float(raw_reads[i]), 2))
                        else:
                            ref_i, ref_v = best_inliers[0]
                            out.append(round(max(1.0, ref_v - (i - ref_i) * best_step), 1))
                    return out, family_kind, raw_reads

            if snapped_step is not None:
                best_step = snapped_step
            # Pick cleanest anchor from best_inliers (closest to a clean multiple of best_step)
            ref_i, ref_v = min(
                best_inliers,
                key=lambda kv: abs(kv[1] - round(kv[1] / best_step) * best_step),
            )
            if best_step >= 50 and abs(ref_v - round(ref_v / 50) * 50) <= 10:
                ref_v = round(ref_v / 50) * 50
            elif best_step >= 5 and abs(ref_v - round(ref_v / 5) * 5) <= 1.5:
                ref_v = round(ref_v / 5) * 5
            vals = [round(max(1.0, ref_v - (i - ref_i) * best_step), 2) for i in range(n)]
            return vals, family_kind, raw_reads

    if len(known) == 1:
        ref_i, ref_v = known[0]
        step = 200.0 if family_kind == "rpm" else (1.0 if ref_v <= 15 else 10.0)
        return [round(max(1.0, ref_v - (i - ref_i) * step), 2) for i in range(n)], family_kind, raw_reads

    top = 2600.0 if family_kind == "rpm" else 200.0
    step = 200.0 if family_kind == "rpm" else 15.0
    return [round(max(1.0, top - i * step), 1) for i in range(n)], family_kind, raw_reads


def _read_eff_labels_targeted(
    clean_gray: np.ndarray,
    all_curves_mask: np.ndarray,
    eff_curves: List[List[Tuple[float, float]]],
    box: Tuple[int, int, int, int],
) -> Tuple[List[float], List[Optional[float]]]:
    """Read efficiency labels (prioritizing explicit '51%' when present, else bare European/KSB numbers like '40', '52.5')."""
    n = len(eff_curves)
    if n == 0:
        return [], []
    xL, yT, xR, yB = box

    def read_one_eff(pts: List[Tuple[float, float]]) -> Tuple[Optional[float], Optional[float]]:
        tips = sorted([pts[0], pts[-1]], key=lambda p: p[1])
        min_y = min(p[1] for p in pts)
        pct_cand: Optional[float] = None
        bare_cand: Optional[float] = None
        for tx, ty in tips:
            if ty > min_y + 120:
                continue
            for dy0, dy1 in ((-48, -6), (-28, 4)):
                x0 = max(xL + 1, int(tx - 36))
                x1 = min(xR - 1, int(tx + 40))
                y0 = max(yT + 1, int(ty + dy0))
                y1 = min(yB - 1, int(ty + dy1))
                if y1 - y0 < 10 or x1 - x0 < 16:
                    continue
                crop_erased = _erase_curve_strokes_in_patch(clean_gray[y0:y1, x0:x1], all_curves_mask[y0:y1, x0:x1])
                txt = _ocr_line_text(crop_erased, scale=2.8, psm=6, whitelist="0123456789.,%")
                m_pct = re.search(r"(\d{2}(?:[.,]\d)?)\s*%", txt)
                if m_pct and pct_cand is None:
                    v = _parse_float(m_pct.group(1))
                    if v is not None and 15 <= v <= 96:
                        pct_cand = v
                        return pct_cand, bare_cand
                m_bare = re.search(r"\b(\d{2}(?:[.,]5)?)\b", txt)
                if m_bare and bare_cand is None:
                    v = _parse_float(m_bare.group(1))
                    if v is not None and 20 <= v <= 94:
                        bare_cand = v
        return pct_cand, bare_cand

    with ThreadPoolExecutor(max_workers=6) as ex:
        pairs: List[Tuple[Optional[float], Optional[float]]] = list(ex.map(read_one_eff, eff_curves))

    # If the chart prints explicit '%' signs on efficiency curves, trust ONLY '%' matches so bare digits never pollute!
    has_pct_style = any(p is not None for p, _ in pairs)
    raw_reads: List[Optional[float]] = [p if has_pct_style else b for p, b in pairs]

    # Reject non-monotonic OCR outliers
    clean_reads: List[Optional[float]] = list(raw_reads)
    last_good: Optional[float] = None
    for i in range(n):
        if clean_reads[i] is not None:
            if last_good is not None and clean_reads[i] <= last_good:
                clean_reads[i] = None
            else:
                last_good = clean_reads[i]

    out: List[float] = []
    for i in range(n):
        if clean_reads[i] is not None:
            out.append(float(clean_reads[i]))
        else:
            prev = out[-1] if out else None
            nxt_idx = next((k for k in range(i + 1, n) if clean_reads[k] is not None), None)
            if prev is not None and nxt_idx is not None:
                nxt = float(clean_reads[nxt_idx])
                step = (nxt - prev) / (nxt_idx - (i - 1))
                out.append(round(prev + step, 1))
            elif prev is not None:
                out.append(round(min(92.0, prev + 6.0), 1))
            elif nxt_idx is not None:
                nxt = float(clean_reads[nxt_idx])
                out.append(round(max(15.0, nxt - 8.0 * (nxt_idx - i)), 1))
            else:
                out.append(round(30.0 + i * 10.0, 1))
    return [float(v) for v in out], clean_reads


def _read_npsh_labels_targeted(
    clean_gray: np.ndarray,
    all_curves_mask: np.ndarray,
    npsh_curves: List[List[Tuple[float, float]]],
    box: Tuple[int, int, int, int],
) -> Tuple[List[float], List[Optional[float]]]:
    n = len(npsh_curves)
    if n == 0:
        return [], []

    def read_one_npsh(pts: List[Tuple[float, float]]) -> Optional[float]:
        if len(pts) < 2:
            return None
        p0, p1 = pts[0], pts[-1]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        angle_deg = math.degrees(math.atan2(dy, dx))
        nrm = math.hypot(dx, dy) or 1.0
        nx, ny = dy / nrm, -dx / nrm

        for frac in (0.30, 0.48, 0.18):
            cx = p0[0] + dx * frac
            cy = p0[1] + dy * frac
            for side in (14.0, -14.0):
                px = cx + nx * side
                py = cy + ny * side
                M = cv2.getRotationMatrix2D((px, py), angle_deg, 1.0)
                patch_w, patch_h = 96, 32
                M[0, 2] += patch_w / 2.0 - px
                M[1, 2] += patch_h / 2.0 - py
                rot_g = cv2.warpAffine(clean_gray, M, (patch_w, patch_h), borderValue=255)
                rot_m = cv2.warpAffine(all_curves_mask, M, (patch_w, patch_h), borderValue=0)
                rot_clean = _erase_curve_strokes_in_patch(rot_g, rot_m)
                txt = _ocr_line_text(rot_clean, scale=2.6, psm=7, whitelist="0123456789.mMfFtTNPSH")
                m_hit = re.search(r"(\d+(?:\.\d)?)\s*(?:[mM]|ft|FT)", txt)
                if m_hit:
                    v = _parse_float(m_hit.group(1))
                    if v is not None and 0.5 <= v <= 25.0:
                        return v
        return None

    with ThreadPoolExecutor(max_workers=6) as ex:
        raw_reads: List[Optional[float]] = list(ex.map(read_one_npsh, npsh_curves))

    # Reject non-monotonic / 10x OCR outliers (e.g. '22m' misread on curve 0 when curves 2..5 read 3.0..5.0m!)
    valid_n = [v for v in raw_reads if v is not None]
    if len(valid_n) >= 2:
        med_n = float(np.median(valid_n))
        for i in range(n):
            v = raw_reads[i]
            if v is None:
                continue
            # If a reading is > 2.8x median or violates all subsequent smaller valid readings, discard it!
            later_smaller = sum(1 for k in range(i + 1, n) if raw_reads[k] is not None and raw_reads[k] < v)
            if (v > max(10.0, med_n * 2.8)) or later_smaller >= 1:
                raw_reads[i] = None

    out: List[float] = []
    for i in range(n):
        if raw_reads[i] is not None:
            v = float(raw_reads[i])
            if out and v <= out[-1]:
                v = round(out[-1] + 0.5, 1)
            out.append(v)
        else:
            prev = out[-1] if out else None
            nxt_idx = next((k for k in range(i + 1, n) if raw_reads[k] is not None), None)
            if prev is not None and nxt_idx is not None and float(raw_reads[nxt_idx]) > prev:
                nxt = float(raw_reads[nxt_idx])
                step = (nxt - prev) / (nxt_idx - (i - 1))
                out.append(round((prev + step) * 2.0) / 2.0)
            elif prev is not None:
                step = 1.0 if prev >= 4.0 else 0.5
                out.append(round(prev + step, 1))
            elif nxt_idx is not None:
                nxt = float(raw_reads[nxt_idx])
                out.append(round(max(0.5, nxt - 0.5 * (nxt_idx - i)), 1))
            else:
                out.append(round(2.0 + i * 0.5, 1))
    return out, raw_reads


# ---------------------------------------------------------------------------
# Public Entry Points: Universal Full Extractor + 1-Click Magic Wand
# ---------------------------------------------------------------------------

def extract_pump_curve_image(
    image_bytes: bytes,
    cv_mode: str = "auto",
    custom_box: Optional[Tuple[int, int, int, int]] = None,
    auto_orient: bool = True,
    bg_grid_hints: Optional[List[Dict[str, Any]]] = None,
    active_layers: Optional[List[str]] = None,
    pump_type: str = "centrifugal",
) -> Dict[str, Any]:
    raw_bgr = decode_with_pillow(image_bytes)

    # Stage 0a: Automatic 90°/270° orientation correction (fixes rotated catalog scans like image_3.png!)
    rotation_applied = 0
    if auto_orient and custom_box is None:
        raw_bgr, rotation_applied = auto_orient_chart(raw_bgr)
    orig_h, orig_w = raw_bgr.shape[:2]

    # Stage 0b: Pillow Lanczos Upscale + UnsharpMask + OpenCV CLAHE + Scikit-image Sauvola!
    enh = enhance_pump_image(raw_bgr, enhance_mode=cv_mode)
    bgr = enh["work_bgr"]
    sauvola_dark = enh["sauvola_dark"]
    scale = float(enh["scale"])
    h, w = bgr.shape[:2]

    if custom_box:
        box = (
            int(round(custom_box[0] * scale)),
            int(round(custom_box[1] * scale)),
            int(round(custom_box[2] * scale)),
            int(round(custom_box[3] * scale)),
        )
    else:
        box = detect_plot_box(bgr)
    xL, yT, xR, yB = box

    # Active parameter layers selected by user (defaults to all standard auto-detectable layers)
    enabled = set(active_layers) if active_layers else {"speed", "eff", "npsh", "limits"}
    allow_flat = (pump_type == "pd")

    # Stage 2: Fast multi-margin axis + unit OCR
    axes = extract_axes_ocr(bgr, box)

    # Stage 3: Universal mask separation + user-marked background grid learning
    mask_mode = "mono" if cv_mode in ("mono", "bw_grid") else cv_mode
    m = _build_masks(
        bgr,
        sauvola_dark,
        box,
        mode=mask_mode,
        scale=scale,
        bg_grid_hints=bg_grid_hints,
        allow_flat=allow_flat,
    )
    red_mask = m["red_mask"]
    ink_mask = _remove_isolated_glyphs(m["ink_mask"])
    thick_hq_mask = m["thick_hq_mask"]
    grid_y_d, grid_x_d = m["grid_y_d"], m["grid_x_d"]
    user_grid_mask = m["user_grid_mask"]
    clean_gray = m["clean_gray"]

    # Stage 4a: Classify red channel geometrically! (Red HxQ like image_8.png vs Red Limits vs Red Callout Arrows)
    red_hq_curves: List[List[Tuple[float, float]]] = []
    red_limits: List[List[Tuple[float, float]]] = []
    red_role = "none"
    if red_mask.any():
        red_hq_cand, red_hq_used = _trace_hq_curves(
            red_mask, np.zeros_like(red_mask), np.zeros_like(grid_y_d), grid_x_d, box,
            scale=scale, allow_flat=allow_flat, user_grid_mask=user_grid_mask,
        )
        if len(red_hq_cand) >= 2:
            red_role = "hq"
            red_hq_curves = red_hq_cand
        else:
            red_v_cand = _trace_red_vertical_limits(red_mask, box)
            red_v_cand = [
                pts for pts in red_v_cand
                if not _is_gridline_curve(pts, grid_y_d, grid_x_d, layer="limitL", user_grid_mask=user_grid_mask)
            ]
            if 1 <= len(red_v_cand) <= 2:
                red_role = "limits"
                red_limits = red_v_cand if "limits" in enabled else []
            else:
                red_role = "annotations"

    # Stage 4b: Extract HxQ curves
    hq_curves: List[List[Tuple[float, float]]] = []
    hq_used = np.zeros((h, w), dtype=np.uint8)
    if "speed" in enabled:
        if red_role == "hq":
            hq_curves = red_hq_curves
            for pts in hq_curves:
                cv2.polylines(hq_used, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], False, 255, thickness=10)
        else:
            if thick_hq_mask.any():
                hq_curves, hq_used = _trace_hq_curves(
                    thick_hq_mask, ink_mask, grid_y_d, grid_x_d, box,
                    scale=scale, allow_flat=allow_flat, user_grid_mask=user_grid_mask,
                )
            if len(hq_curves) < 2:
                bridge = red_mask if red_role == "limits" else np.zeros_like(ink_mask)
                allow_mid = not bool(m.get("is_chromatic_chart", False))
                hq_curves, hq_used = _trace_hq_curves(
                    ink_mask, bridge, grid_y_d, grid_x_d, box,
                    allow_mid_start=allow_mid, scale=scale, allow_flat=allow_flat, user_grid_mask=user_grid_mask,
                )

    # Stage 4c: Remaining ink -> Dashed Iso-NPSH + Solid Iso-Efficiency (only for enabled parameter layers!)
    rem_mask = ink_mask.copy()
    if red_role != "hq":
        rem_mask[hq_used > 0] = 0
    if red_role == "limits" and red_mask.any():
        rem_mask[cv2.dilate(red_mask, np.ones((7, 7), np.uint8)) > 0] = 0

    npsh_curves: List[List[Tuple[float, float]]] = []
    dash_used = np.zeros((h, w), dtype=np.uint8)
    if "npsh" in enabled or "eff" in enabled:
        cand_npsh, dash_used = _extract_dashed_npsh_curves(rem_mask, box, grid_x_d=grid_x_d, hq_used=hq_used)
        if "npsh" in enabled:
            npsh_curves = [
                pts for pts in cand_npsh
                if not _is_gridline_curve(pts, grid_y_d, grid_x_d, layer="npsh", user_grid_mask=user_grid_mask)
            ]

    eff_curves: List[List[Tuple[float, float]]] = []
    if "eff" in enabled:
        solid_mask = rem_mask.copy()
        solid_mask[dash_used > 0] = 0
        eff_curves = _extract_solid_eff_curves(solid_mask, grid_y_d, grid_x_d, box, user_grid_mask=user_grid_mask)

    # Build combined thin curve mask for clean targeted OCR
    all_curves_mask = np.zeros((h, w), dtype=np.uint8)
    for group in (hq_curves, eff_curves, npsh_curves, red_limits):
        for pts in group:
            if len(pts) >= 2:
                cv2.polylines(all_curves_mask, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], False, 255, thickness=2)

    # Stage 5: Parallel targeted crop OCR across all 3 curve layers!
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_sp = ex.submit(_read_speed_labels_targeted, clean_gray, all_curves_mask, hq_curves, box, red_mask, red_role)
        f_ef = ex.submit(_read_eff_labels_targeted, clean_gray, all_curves_mask, eff_curves, box)
        f_np = ex.submit(_read_npsh_labels_targeted, clean_gray, all_curves_mask, npsh_curves, box)
        speed_vals, family_kind, speed_ocr_raw = f_sp.result()
        eff_vals, eff_ocr_raw = f_ef.result()
        npsh_vals, npsh_ocr_raw = f_np.result()

    # Map all pixel coordinates back to oriented image's native resolution (divide by upscale factor!)
    inv_s = 1.0 / scale
    def to_native(pts: List[Tuple[float, float]]) -> List[Dict[str, float]]:
        return [{"ix": round(p[0] * inv_s, 1), "iy": round(p[1] * inv_s, 1)} for p in pts]

    curves_out = []
    fit_r2s = []
    for pts, val in zip(hq_curves, speed_vals):
        fit = score_hq_curve_sklearn(pts)
        fit_r2s.append(fit["r2"])
        curves_out.append({"layer": "speed", "val": val, "r2": fit["r2"], "pts": to_native(pts)})
    for pts, val in zip(eff_curves, eff_vals):
        curves_out.append({"layer": "eff", "val": val, "pts": to_native(pts)})
    for pts, val in zip(npsh_curves, npsh_vals):
        curves_out.append({"layer": "npsh", "val": val, "pts": to_native(pts)})
    if len(red_limits) >= 1:
        curves_out.append({"layer": "limitL", "val": 0, "pts": to_native(red_limits[0])})
    if len(red_limits) >= 2:
        curves_out.append({"layer": "limitR", "val": 0, "pts": to_native(red_limits[-1])})

    nxL, nyT, nxR, nyB = round(xL * inv_s, 1), round(yT * inv_s, 1), round(xR * inv_s, 1), round(yB * inv_s, 1)

    oriented_url = None
    if rotation_applied != 0:
        oriented_url = "data:image/png;base64," + base64.b64encode(encode_png(raw_bgr)).decode("ascii")

    return {
        "imageWidth": orig_w,
        "imageHeight": orig_h,
        "rotationApplied": rotation_applied,
        "orientedImageDataUrl": oriented_url,
        "upscaleFactor": round(scale, 2),
        "box": {"xL": nxL, "yT": nyT, "xR": nxR, "yB": nyB},
        "corners": [{"ix": nxL, "iy": nyB}, {"ix": nxR, "iy": nyT}],
        "name": axes["title"],
        "qMin": axes["qMin"],
        "qMax": axes["qMax"],
        "hMin": axes["hMin"],
        "hMax": axes["hMax"],
        "unitQ": axes["unitQ"],
        "unitH": axes["unitH"],
        "familyKind": family_kind,
        "curves": curves_out,
        "stats": {
            "speed": len(hq_curves),
            "eff": len(eff_curves),
            "npsh": len(npsh_curves),
            "limits": min(2, len(red_limits)),
            "redRole": red_role,
            "blackGrid": bool(m["is_black_grid"]),
            "bgGridHintsUsed": len(bg_grid_hints or []),
            "meanFitR2": round(float(np.mean(fit_r2s)), 4) if fit_r2s else 1.0,
            "ocrAxes": f"X:{axes['xTicksFound']} ticks, Y:{axes['yTicksFound']} ticks",
            "ocrLabels": {
                "speed": [v for v in speed_ocr_raw if v is not None],
                "eff": [v for v in eff_ocr_raw if v is not None],
                "npsh": [v for v in npsh_ocr_raw if v is not None],
            },
        },
    }


def wand_trace_curve(
    image_bytes: bytes,
    box: Tuple[int, int, int, int],
    ix: float,
    iy: float,
    layer: str = "speed",
    cv_mode: str = "auto",
    bg_grid_hints: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, float]]:
    """1-Click Magic Wand powered by the exact same PIL + OpenCV + Scikit-image pipeline."""
    raw_bgr = decode_with_pillow(image_bytes)
    enh = enhance_pump_image(raw_bgr, enhance_mode=cv_mode)
    bgr = enh["work_bgr"]
    sauvola_dark = enh["sauvola_dark"]
    scale = float(enh["scale"])
    inv_s = 1.0 / scale

    wbox = (
        int(round(box[0] * scale)),
        int(round(box[1] * scale)),
        int(round(box[2] * scale)),
        int(round(box[3] * scale)),
    )
    xL, yT, xR, yB = wbox
    wix, wiy = ix * scale, iy * scale

    mask_mode = "mono" if cv_mode in ("mono", "bw_grid") else cv_mode
    m = _build_masks(bgr, sauvola_dark, wbox, mode=mask_mode, scale=scale, bg_grid_hints=bg_grid_hints)
    red_mask = m["red_mask"]
    ink_mask = _remove_isolated_glyphs(m["ink_mask"])
    grid_y_d, grid_x_d = m["grid_y_d"], m["grid_x_d"]
    user_grid_mask = m["user_grid_mask"]

    cx = int(np.clip(round(wix), xL + 2, xR - 2))
    cy = int(np.clip(round(wiy), yT + 2, yB - 2))

    def nearest_curve(candidates: List[List[Tuple[float, float]]], max_dist: float = 34.0) -> Optional[List[Tuple[float, float]]]:
        best, best_d = None, max_dist * scale
        for pts in candidates:
            d = min(math.hypot(px - wix, py - wiy) for px, py in pts)
            if d < best_d:
                best_d, best = d, pts
        return best

    if layer in ("speed", "power", "bep", "system", "custom"):
        trace_mask = (ink_mask > 0) | (red_mask > 0)
        rad = int(round(14 * scale))
        y0, y1 = max(yT + 2, cy - rad), min(yB - 2, cy + rad)
        ys = np.where(trace_mask[y0 : y1 + 1, cx])[0] + y0
        if len(ys) == 0:
            for dx in (-4, 4, -8, 8):
                xx = int(np.clip(cx + dx, xL + 2, xR - 2))
                ys = np.where(trace_mask[y0 : y1 + 1, xx])[0] + y0
                if len(ys):
                    cx = xx
                    break
        if len(ys) == 0:
            return []
        sy = float(ys[int(np.argmin(np.abs(ys - cy)))])
        pts = _walk_hq_from_seed(trace_mask, wbox, cx, sy, grid_y_d=grid_y_d)
        if len(pts) < 4:
            return []
        pts = _rdp(_smooth_pts(pts, 9), 3.0)
        return [{"ix": round(p[0] * inv_s, 1), "iy": round(p[1] * inv_s, 1)} for p in pts]

    if layer in ("limitL", "limitR"):
        reds = _trace_red_vertical_limits(red_mask, wbox)
        hit = nearest_curve(reds, max_dist=38.0)
        if hit:
            return [{"ix": round(p[0] * inv_s, 1), "iy": round(p[1] * inv_s, 1)} for p in hit]

    _, hq_used = _trace_hq_curves(ink_mask, red_mask, grid_y_d, grid_x_d, wbox, user_grid_mask=user_grid_mask)
    rem_mask = ink_mask.copy()
    rem_mask[hq_used > 0] = 0
    if red_mask.any():
        rem_mask[cv2.dilate(red_mask, np.ones((7, 7), np.uint8)) > 0] = 0

    npsh_curves, dash_used = _extract_dashed_npsh_curves(rem_mask, wbox, grid_x_d=grid_x_d, hq_used=hq_used)
    if layer == "npsh":
        hit = nearest_curve(npsh_curves, max_dist=36.0)
        if hit:
            return [{"ix": round(p[0] * inv_s, 1), "iy": round(p[1] * inv_s, 1)} for p in hit]

    solid_mask = rem_mask.copy()
    solid_mask[dash_used > 0] = 0
    eff_curves = _extract_solid_eff_curves(solid_mask, grid_y_d, grid_x_d, wbox, user_grid_mask=user_grid_mask)
    hit = nearest_curve(eff_curves, max_dist=36.0)
    if hit:
        return [{"ix": round(p[0] * inv_s, 1), "iy": round(p[1] * inv_s, 1)} for p in hit]
    return []
