"""
Hydraulic Analytics, ML Curve Quality Scoring & Report Engine:
  - NumPy & Pandas: tabular hydraulic calculations & dataset exports
  - DuckDB: fast in-memory SQL aggregation over extracted curve tables
  - Scikit-learn: Polynomial Ridge regression (H(Q) smooth fit + R² quality scoring)
  - Matplotlib & Seaborn: 300 DPI engineering datasheet PNG export
  - Plotly: interactive standalone HTML engineering report export
  - Firecrawl (optional API): web datasheet Markdown & curve image extraction
"""

from __future__ import annotations

import gc
import io
import json
import math
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

G = 9.80665


def score_hq_curve_sklearn(pts: List[Tuple[float, float]]) -> Dict[str, float]:
    """
    Fit a regularized physical cubic pump curve H(Q) = a0 + a1*Q + a2*Q^2 + a3*Q^3
    using scikit-learn PolynomialFeatures + Ridge and return R² quality score.
    """
    if len(pts) < 3:
        return {"r2": 1.0, "h0": float(pts[0][1]) if pts else 0.0}
    arr = np.array(pts, dtype=float)
    xs = arr[:, 0]
    ys = arr[:, 1]
    x_span = float(xs.max() - xs.min())
    y_span = float(ys.max() - ys.min())
    if x_span < 1e-6 or y_span < 1e-6:
        return {"r2": 1.0, "h0": float(ys[0])}
    xn = ((xs - xs.min()) / x_span).reshape(-1, 1)
    deg = min(3, max(1, len(pts) - 1))
    model = make_pipeline(PolynomialFeatures(deg), Ridge(alpha=1e-4))
    model.fit(xn, ys)
    pred = model.predict(xn)
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 1.0
    h0 = float(model.predict(np.array([[0.0]]))[0])
    return {"r2": round(max(0.0, min(1.0, r2)), 4), "h0": round(h0, 2)}


def build_hydraulic_summary_duckdb(map_obj: Dict[str, Any], sg: float = 1.0) -> Dict[str, Any]:
    """
    Convert extracted pump speed/impeller curves into a Pandas DataFrame and run
    a DuckDB SQL aggregation summarizing head/flow/power envelopes per curve.
    """
    import duckdb
    import pandas as pd

    rows = []
    for sc in map_obj.get("speedCurves") or []:
        val = float(sc.get("val") or 0)
        pts = sc.get("pts") or []
        fit = score_hq_curve_sklearn([(float(p[0]), float(p[1])) for p in pts]) if len(pts) >= 3 else {"r2": 1.0}
        for p in pts:
            q_ls = float(p[0])
            h_m = float(p[1])
            p_hyd_kw = (sg * 1000.0 * G * (q_ls / 1000.0) * h_m) / 1000.0
            rows.append({
                "curve_val": val,
                "q_ls": q_ls,
                "q_m3h": q_ls * 3.6,
                "h_m": h_m,
                "p_bar": (h_m * sg * G) / 100.0,
                "p_hyd_kw": p_hyd_kw,
                "fit_r2": fit["r2"],
            })

    if not rows:
        return {"rows": [], "summary": []}

    df = pd.DataFrame(rows)
    con = duckdb.connect(database=":memory:")
    con.register("pump_points", df)
    agg_df = con.execute("""
        SELECT
            curve_val,
            COUNT(*) AS n_pts,
            ROUND(MIN(q_ls), 2) AS q_min_ls,
            ROUND(MAX(q_ls), 2) AS q_max_ls,
            ROUND(MAX(q_m3h), 1) AS q_max_m3h,
            ROUND(MAX(h_m), 2) AS h_shutoff_m,
            ROUND(MIN(h_m), 2) AS h_end_m,
            ROUND(MAX(p_hyd_kw), 2) AS p_hyd_max_kw,
            ROUND(AVG(fit_r2), 4) AS fit_r2
        FROM pump_points
        GROUP BY curve_val
        ORDER BY curve_val DESC
    """).df()
    con.close()

    return {
        "rowCount": int(len(df)),
        "meanR2": round(float(agg_df["fit_r2"].mean()), 4) if len(agg_df) else 1.0,
        "summary": agg_df.to_dict(orient="records"),
    }


def render_datasheet_matplotlib_png(
    map_obj: Dict[str, Any],
    pt: Optional[Dict[str, float]] = None,
    system: Optional[Dict[str, float]] = None,
    sg: float = 1.0,
) -> bytes:
    """Render a crisp 300 DPI engineering pump performance datasheet PNG with Matplotlib + Seaborn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.5, 6.8), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    q_min = float(map_obj.get("qMin") or 0.0)
    q_max = float(map_obj.get("qMax") or 18.0)
    h_min = float(map_obj.get("hMin") or 0.0)
    h_max = float(map_obj.get("hMax") or 50.0)
    fam_unit = str(map_obj.get("familyUnit") or "r/min")
    unit_q = str(map_obj.get("defaultUnitQ") or "ls")
    q_factor = 3.6 if unit_q == "m3h" else (60.0 if unit_q == "lmin" else (15.850323 if unit_q == "gpm" else 1.0))
    q_label = {"ls": "L/s", "m3h": "m³/h", "lmin": "L/min", "gpm": "GPM"}.get(unit_q, "L/s")

    # HxQ family curves
    for idx, sc in enumerate(map_obj.get("speedCurves") or []):
        pts = sorted(sc.get("pts") or [], key=lambda p: p[0])
        if len(pts) < 2:
            continue
        xs = [p[0] * q_factor for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#1d4ed8", linewidth=2.2, label="Curvas H×Q" if idx == 0 else None, zorder=3)
        ax.text(xs[-1] + (q_max - q_min) * q_factor * 0.012, ys[-1], f"{sc.get('val')}", color="#1e3a8a", fontsize=8.5, fontweight="bold", va="center")

    # Iso-efficiency contours
    for idx, ec in enumerate(map_obj.get("effCurves") or []):
        pts = ec.get("pts") or []
        if len(pts) < 2:
            continue
        xs = [p[0] * q_factor for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#15803d", linewidth=1.6, alpha=0.92, label="Iso-Rendimento (η %)" if idx == 0 else None, zorder=4)
        top_p = max(pts, key=lambda p: p[1])
        ax.text(top_p[0] * q_factor, top_p[1] + (h_max - h_min) * 0.015, f"{ec.get('val')}%", color="#166534", fontsize=8, fontweight="bold", ha="center")

    # Iso-NPSH dashed contours
    for idx, nc in enumerate(map_obj.get("npshCurves") or []):
        pts = nc.get("pts") or []
        if len(pts) < 2:
            continue
        xs = [p[0] * q_factor for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#0284c7", linewidth=1.4, linestyle="--", alpha=0.88, label="Iso-NPSHr (m)" if idx == 0 else None, zorder=3)
        mid = pts[len(pts) // 2]
        ax.text(mid[0] * q_factor, mid[1], f"{nc.get('val')}m", color="#0369a1", fontsize=7.5, fontweight="bold")

    # Optional Iso-Power (kW / HP / CV) contours
    p_unit = str(map_obj.get("powerUnit") or "kW")
    for idx, pc in enumerate(map_obj.get("powerCurves") or []):
        pts = pc.get("pts") or []
        if len(pts) < 2:
            continue
        xs = [p[0] * q_factor for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#ea580c", linewidth=1.5, linestyle="-.", alpha=0.9, label=f"Iso-Potência ({p_unit})" if idx == 0 else None, zorder=4)
        ax.text(xs[-1], ys[-1], f"{pc.get('val')} {p_unit}", color="#c2410c", fontsize=7.5, fontweight="bold")

    # Optional Custom Parameter curves (e.g. Hs, Viscosidade, Corrente, Torque)
    custom_name = str(map_obj.get("customParamName") or "Parâmetro Extra")
    custom_unit = str(map_obj.get("customParamUnit") or "")
    for idx, cc in enumerate(map_obj.get("customCurves") or []):
        pts = cc.get("pts") or []
        if len(pts) < 2:
            continue
        xs = [p[0] * q_factor for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#9333ea", linewidth=1.5, linestyle=":", alpha=0.9, label=f"{custom_name}" if idx == 0 else None, zorder=4)
        ax.text(xs[-1], ys[-1], f"{cc.get('val')}{(' ' + custom_unit) if custom_unit else ''}", color="#7e22ce", fontsize=7.5, fontweight="bold")

    # Operating limits
    limits = map_obj.get("limits") or {}
    for side_idx, key in enumerate(("left", "right")):
        lpts = limits.get(key)
        if lpts and len(lpts) >= 2:
            ax.plot([p[0] * q_factor for p in lpts], [p[1] for p in lpts], color="#dc2626", linewidth=2.4, label="Limites Recomendados" if side_idx == 0 else None, zorder=5)

    # System curve parabola
    if system and float(system.get("qRef") or 0) > 0:
        h_stat = float(system.get("hStat") or 0)
        h_fric = float(system.get("hFric") or 0)
        q_ref = float(system.get("qRef") or 1.0)
        k_sys = h_fric / max(1e-6, q_ref * q_ref)
        qs = np.linspace(q_min, q_max, 120)
        hs = h_stat + k_sys * (qs ** 2)
        mask = hs <= h_max * 1.05
        ax.plot(qs[mask] * q_factor, hs[mask], color="#d97706", linewidth=2.0, linestyle=":", label="Curva do Sistema", zorder=5)

    # Operating point
    if pt and pt.get("q") is not None and pt.get("h") is not None:
        pq = float(pt["q"]) * q_factor
        ph = float(pt["h"])
        ax.scatter([pq], [ph], s=85, color="#dc2626", edgecolor="#ffffff", linewidth=1.8, zorder=7, label=f"Ponto de Operação ({pq:.2f} {q_label}, {ph:.1f} m)")
        ax.axvline(pq, color="#dc2626", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.axhline(ph, color="#dc2626", linestyle=":", linewidth=1.0, alpha=0.6)

    ax.set_xlim(q_min * q_factor, q_max * q_factor * 1.03)
    ax.set_ylim(h_min, h_max * 1.04)
    ax.set_xlabel(f"Vazão Q ({q_label})", fontweight="bold")
    ax.set_ylabel("Altura Manométrica H (m)", fontweight="bold")
    ax.set_title(f"{map_obj.get('name', 'Curva de Bomba')}  —  Família: {fam_unit}  |  SG = {sg:.2f}", fontsize=13, fontweight="bold", pad=14)
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="-", linewidth=0.7, color="#cbd5e1")
    ax.grid(True, which="minor", linestyle=":", linewidth=0.45, color="#e2e8f0")
    ax.legend(loc="best", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    gc.collect()
    return buf.getvalue()


def render_datasheet_plotly_html(
    map_obj: Dict[str, Any],
    pt: Optional[Dict[str, float]] = None,
    system: Optional[Dict[str, float]] = None,
    sg: float = 1.0,
) -> str:
    """Build a standalone interactive Plotly HTML engineering report."""
    import plotly.graph_objects as go

    q_min = float(map_obj.get("qMin") or 0.0)
    q_max = float(map_obj.get("qMax") or 18.0)
    h_min = float(map_obj.get("hMin") or 0.0)
    h_max = float(map_obj.get("hMax") or 50.0)
    unit_q = str(map_obj.get("defaultUnitQ") or "ls")
    q_factor = 3.6 if unit_q == "m3h" else (60.0 if unit_q == "lmin" else (15.850323 if unit_q == "gpm" else 1.0))
    q_label = {"ls": "L/s", "m3h": "m³/h", "lmin": "L/min", "gpm": "GPM"}.get(unit_q, "L/s")
    fam_unit = str(map_obj.get("familyUnit") or "r/min")

    fig = go.Figure()
    for sc in map_obj.get("speedCurves") or []:
        pts = sorted(sc.get("pts") or [], key=lambda p: p[0])
        if len(pts) < 2:
            continue
        fig.add_trace(go.Scatter(
            x=[round(p[0] * q_factor, 2) for p in pts],
            y=[round(p[1], 2) for p in pts],
            mode="lines+markers",
            name=f"{sc.get('val')} {fam_unit}",
            line=dict(color="#2563eb", width=2.4),
            marker=dict(size=4),
            legendgroup="speed",
        ))

    for ec in map_obj.get("effCurves") or []:
        pts = ec.get("pts") or []
        if len(pts) < 2:
            continue
        fig.add_trace(go.Scatter(
            x=[round(p[0] * q_factor, 2) for p in pts],
            y=[round(p[1], 2) for p in pts],
            mode="lines",
            name=f"η {ec.get('val')}%",
            line=dict(color="#16a34a", width=1.8),
            legendgroup="eff",
        ))

    for nc in map_obj.get("npshCurves") or []:
        pts = nc.get("pts") or []
        if len(pts) < 2:
            continue
        fig.add_trace(go.Scatter(
            x=[round(p[0] * q_factor, 2) for p in pts],
            y=[round(p[1], 2) for p in pts],
            mode="lines",
            name=f"NPSHr {nc.get('val')} m",
            line=dict(color="#0284c7", width=1.6, dash="dash"),
            legendgroup="npsh",
        ))

    p_unit = str(map_obj.get("powerUnit") or "kW")
    for pc in map_obj.get("powerCurves") or []:
        pts = pc.get("pts") or []
        if len(pts) < 2:
            continue
        fig.add_trace(go.Scatter(
            x=[round(p[0] * q_factor, 2) for p in pts],
            y=[round(p[1], 2) for p in pts],
            mode="lines",
            name=f"P {pc.get('val')} {p_unit}",
            line=dict(color="#ea580c", width=1.7, dash="dashdot"),
            legendgroup="power",
        ))

    custom_name = str(map_obj.get("customParamName") or "Extra")
    custom_unit = str(map_obj.get("customParamUnit") or "")
    for cc in map_obj.get("customCurves") or []:
        pts = cc.get("pts") or []
        if len(pts) < 2:
            continue
        fig.add_trace(go.Scatter(
            x=[round(p[0] * q_factor, 2) for p in pts],
            y=[round(p[1], 2) for p in pts],
            mode="lines",
            name=f"{custom_name} {cc.get('val')} {custom_unit}".strip(),
            line=dict(color="#9333ea", width=1.7, dash="dot"),
            legendgroup="custom",
        ))

    limits = map_obj.get("limits") or {}
    for key, lbl in (("left", "Limite Mín."), ("right", "Limite Máx.")):
        lpts = limits.get(key)
        if lpts and len(lpts) >= 2:
            fig.add_trace(go.Scatter(
                x=[round(p[0] * q_factor, 2) for p in lpts],
                y=[round(p[1], 2) for p in lpts],
                mode="lines",
                name=lbl,
                line=dict(color="#dc2626", width=2.4),
            ))

    if system and float(system.get("qRef") or 0) > 0:
        h_stat = float(system.get("hStat") or 0)
        h_fric = float(system.get("hFric") or 0)
        q_ref = float(system.get("qRef") or 1.0)
        k_sys = h_fric / max(1e-6, q_ref * q_ref)
        qs = np.linspace(q_min, q_max, 100)
        hs = h_stat + k_sys * (qs ** 2)
        mask = hs <= h_max * 1.08
        fig.add_trace(go.Scatter(
            x=np.round(qs[mask] * q_factor, 2),
            y=np.round(hs[mask], 2),
            mode="lines",
            name="Curva do Sistema",
            line=dict(color="#d97706", width=2.2, dash="dot"),
        ))

    if pt and pt.get("q") is not None and pt.get("h") is not None:
        fig.add_trace(go.Scatter(
            x=[round(float(pt["q"]) * q_factor, 2)],
            y=[round(float(pt["h"]), 2)],
            mode="markers",
            name="Ponto de Operação",
            marker=dict(size=12, color="#dc2626", line=dict(width=2, color="#ffffff")),
        ))

    fig.update_layout(
        title=f"{map_obj.get('name', 'Curva de Bomba')} (SG={sg:.2f})",
        xaxis_title=f"Vazão Q ({q_label})",
        yaxis_title="Altura Manométrica H (m)",
        template="plotly_white",
        hovermode="closest",
        xaxis=dict(range=[q_min * q_factor, q_max * q_factor * 1.03]),
        yaxis=dict(range=[h_min, h_max * 1.05]),
        height=680,
    )
    return fig.to_html(full_html=True, include_plotlyjs="cdn")


def scrape_pump_catalog_firecrawl(url: str, api_key: str) -> Dict[str, Any]:
    """
    Optional Firecrawl integration: scrape a pump catalog / datasheet URL into clean Markdown
    and extract candidate pump curve image URLs directly via Firecrawl REST API.
    """
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v1/scrape",
        data=json.dumps({"url": url, "formats": ["markdown", "links"]}).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise ValueError(f"Firecrawl HTTP {e.code}: {body[:220]}") from e
    except Exception as e:
        raise ValueError(f"Erro ao conectar ao Firecrawl: {e}") from e

    data = payload.get("data") or {}
    md = str(data.get("markdown") or "")
    img_urls = re.findall(r"!\[[^\]]*\]\((https?://[^)\s]+)\)", md)
    return {
        "title": (data.get("metadata") or {}).get("title") or url,
        "markdown": md[:6000],
        "imageUrls": list(dict.fromkeys(img_urls))[:20],
    }
