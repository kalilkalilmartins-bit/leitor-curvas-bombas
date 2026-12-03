"""
FastAPI Backend for Leitor Automático de Curvas de Bombas.

Integrated Scientific Python Stack:
  - OpenCV + Pillow (PIL) + Scikit-image: enhancement, orientation, skeletonization, curve extraction
  - SciPy + NumPy + Pandas + DuckDB + Scikit-learn: Savitzky-Golay, RANSAC, Ridge R², SQL analytics
  - SQLAlchemy (SQLite): persistent database of digitized pump performance curves
  - Matplotlib + Seaborn + Plotly: 300 DPI PNG & interactive HTML engineering datasheet reports
  - Firecrawl (optional API): web catalog Markdown & curve image discovery
  - Gemini Vision (optional API): server-side proxy with zero browser CSP restrictions
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from analytics import (
    build_hydraulic_summary_duckdb,
    render_datasheet_matplotlib_png,
    render_datasheet_plotly_html,
    scrape_pump_catalog_firecrawl,
)
from database import delete_map, init_db, list_saved_maps, upsert_map
from extractor import extract_pump_curve_image, wand_trace_curve
from preprocessor import decode_with_pillow, encode_png, rotate_bgr

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

init_db()
app = FastAPI(title="Leitor Automático de Curvas de Bombas", version="3.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.api_route("/", methods=["GET", "HEAD"])
async def index():
    idx_path = STATIC_DIR / "index.html"
    if not idx_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html não encontrado.")
    return FileResponse(
        idx_path,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.api_route("/api/health", methods=["GET", "HEAD"])
async def health():
    return {
        "status": "ok",
        "stack": [
            "OpenCV", "Pillow (PIL)", "Scikit-image", "Tesseract OCR",
            "NumPy", "SciPy", "Pandas", "DuckDB", "Scikit-learn",
            "SQLAlchemy", "Matplotlib", "Seaborn", "Plotly",
        ],
    }


@app.post("/api/extract")
async def api_extract(
    file: UploadFile = File(...),
    cv_mode: str = Form("auto"),
    corners_json: str = Form(""),
    auto_orient: str = Form("true"),
    bg_grid_hints_json: str = Form(""),
    active_layers_json: str = Form(""),
    pump_type: str = Form("centrifugal"),
):
    raw = await file.read()
    if not raw or len(raw) < 64:
        raise HTTPException(status_code=400, detail="Imagem vazia ou inválida.")
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Imagem maior que 20 MB.")

    custom_box: Optional[tuple[int, int, int, int]] = None
    if corners_json.strip():
        try:
            c = json.loads(corners_json)
            if isinstance(c, list) and len(c) == 2:
                xL = int(round(min(c[0]["ix"], c[1]["ix"])))
                xR = int(round(max(c[0]["ix"], c[1]["ix"])))
                yT = int(round(min(c[0]["iy"], c[1]["iy"])))
                yB = int(round(max(c[0]["iy"], c[1]["iy"])))
                if xR - xL >= 40 and yB - yT >= 40:
                    custom_box = (xL, yT, xR, yB)
        except Exception:
            custom_box = None

    bg_grid_hints = None
    if bg_grid_hints_json.strip():
        try:
            parsed_hints = json.loads(bg_grid_hints_json)
            if isinstance(parsed_hints, list):
                bg_grid_hints = parsed_hints
        except Exception:
            bg_grid_hints = None

    active_layers = None
    if active_layers_json.strip():
        try:
            parsed_layers = json.loads(active_layers_json)
            if isinstance(parsed_layers, list) and parsed_layers:
                active_layers = [str(x) for x in parsed_layers]
        except Exception:
            active_layers = None

    do_orient = auto_orient.lower() not in ("false", "0", "no")
    t0 = time.perf_counter()
    try:
        res = await asyncio.to_thread(
            extract_pump_curve_image,
            raw,
            cv_mode,
            custom_box,
            do_orient,
            bg_grid_hints,
            active_layers,
            pump_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Falha na extração PIL/OpenCV/Skimage/OCR: {exc}") from exc

    import gc
    gc.collect()
    res["elapsedMs"] = int(round((time.perf_counter() - t0) * 1000))
    return JSONResponse(res)


@app.post("/api/rotate")
async def api_rotate(
    file: UploadFile = File(...),
    angle: int = Form(270),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Imagem inválida.")
    try:
        def _rot():
            bgr = decode_with_pillow(raw)
            return encode_png(rotate_bgr(bgr, angle))
        png_bytes = await asyncio.to_thread(_rot)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Falha ao girar imagem: {exc}") from exc
    return Response(content=png_bytes, media_type="image/png")


@app.post("/api/wand")
async def api_wand(
    file: UploadFile = File(...),
    xL: int = Form(...),
    yT: int = Form(...),
    xR: int = Form(...),
    yB: int = Form(...),
    ix: float = Form(...),
    iy: float = Form(...),
    layer: str = Form("speed"),
    cv_mode: str = Form("auto"),
    bg_grid_hints_json: str = Form(""),
):
    raw = await file.read()
    if not raw or len(raw) < 64:
        raise HTTPException(status_code=400, detail="Imagem inválida.")
    bg_grid_hints = None
    if bg_grid_hints_json.strip():
        try:
            parsed_hints = json.loads(bg_grid_hints_json)
            if isinstance(parsed_hints, list):
                bg_grid_hints = parsed_hints
        except Exception:
            bg_grid_hints = None
    try:
        pts = await asyncio.to_thread(wand_trace_curve, raw, (xL, yT, xR, yB), ix, iy, layer, cv_mode, bg_grid_hints)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Falha na Varinha Mágica: {exc}") from exc
    return JSONResponse({"pts": pts})


# --- SQLAlchemy Persistent Pump Curve Library ---

@app.get("/api/maps")
async def api_list_maps():
    maps = await asyncio.to_thread(list_saved_maps)
    return JSONResponse({"maps": maps})


@app.post("/api/maps")
async def api_save_map(payload: Dict[str, Any] = Body(...)):
    if not payload or not payload.get("speedCurves"):
        raise HTTPException(status_code=400, detail="Mapa inválido (requer speedCurves).")
    saved = await asyncio.to_thread(upsert_map, payload)
    return JSONResponse({"map": saved})


@app.delete("/api/maps/{map_id}")
async def api_delete_map(map_id: str):
    ok = await asyncio.to_thread(delete_map, map_id)
    return JSONResponse({"deleted": ok})


# --- Pandas + DuckDB + Scikit-learn Analytics & Matplotlib / Seaborn / Plotly Reports ---

@app.post("/api/analytics/summary")
async def api_analytics_summary(payload: Dict[str, Any] = Body(...)):
    map_obj = payload.get("map") or payload
    sg = float(payload.get("sg") or 1.0)
    res = await asyncio.to_thread(build_hydraulic_summary_duckdb, map_obj, sg)
    return JSONResponse(res)


@app.post("/api/report/png")
async def api_report_png(payload: Dict[str, Any] = Body(...)):
    map_obj = payload.get("map") or {}
    pt = payload.get("pt")
    system = payload.get("system")
    sg = float(payload.get("sg") or 1.0)
    png_bytes = await asyncio.to_thread(render_datasheet_matplotlib_png, map_obj, pt, system, sg)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="folha_tecnica_bomba.png"'},
    )


@app.post("/api/report/plotly")
async def api_report_plotly(payload: Dict[str, Any] = Body(...)):
    map_obj = payload.get("map") or {}
    pt = payload.get("pt")
    system = payload.get("system")
    sg = float(payload.get("sg") or 1.0)
    html_str = await asyncio.to_thread(render_datasheet_plotly_html, map_obj, pt, system, sg)
    return HTMLResponse(
        content=html_str,
        headers={"Content-Disposition": 'attachment; filename="relatorio_interativo_plotly.html"'},
    )


# --- Optional Firecrawl Web Datasheet Scraper ---

@app.post("/api/firecrawl")
async def api_firecrawl(payload: Dict[str, Any] = Body(...)):
    url = str(payload.get("url") or "").strip()
    api_key = str(payload.get("apiKey") or "").strip()
    if not url or not api_key:
        raise HTTPException(status_code=400, detail="Informe a URL do catálogo e sua chave API do Firecrawl.")
    try:
        res = await asyncio.to_thread(scrape_pump_catalog_firecrawl, url, api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(res)


# --- Optional Gemini Vision Server-Side Proxy ---

def _call_gemini_sync(api_key: str, model: str, prompt: str, img_bytes: bytes, mime: str) -> str:
    safe_model = "".join(ch for ch in model if ch.isalnum() or ch in "-._")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{safe_model}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": mime or "image/jpeg",
                            "data": base64.b64encode(img_bytes).decode("ascii"),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        try:
            msg = json.loads(err_body).get("error", {}).get("message", err_body[:240])
        except Exception:
            msg = err_body[:240] or f"HTTP {e.code}"
        raise HTTPException(status_code=e.code, detail=msg) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Erro de conexão ao Gemini API: {e}") from e

    try:
        return body["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        raise HTTPException(status_code=502, detail="Resposta inesperada do Gemini API.") from e


@app.post("/api/gemini")
async def api_gemini(
    file: UploadFile = File(...),
    api_key: str = Form(...),
    model: str = Form("gemini-2.5-flash"),
    prompt: str = Form(...),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Imagem obrigatória.")
    if not api_key.strip():
        raise HTTPException(status_code=400, detail="Chave API obrigatória.")
    text = await asyncio.to_thread(
        _call_gemini_sync, api_key.strip(), model.strip(), prompt, raw, file.content_type or "image/png"
    )
    return JSONResponse({"text": text})


@app.get("/api/download-project")
async def api_download_project():
    """Package clean project source files into a deploy-ready ZIP archive for GitHub / Render / Docker."""
    import io
    import zipfile

    allowlist = [
        ".dockerignore",
        ".gitignore",
        "Dockerfile",
        "README.md",
        "render.yaml",
        "requirements.txt",
        "server.py",
        "extractor.py",
        "preprocessor.py",
        "analytics.py",
        "database.py",
        "static/index.html",
        "static/tailwindcss.min.js",
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in allowlist:
            fpath = BASE_DIR / rel
            if fpath.is_file():
                zf.write(fpath, rel)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="leitor-curvas-bombas.zip"'},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8501"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
