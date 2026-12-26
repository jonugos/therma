"""FastAPI backend serving THERMA v1.0.0 multi-scale Global, North American, Pan-European, and Daily Clinical intelligence."""

import json
import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from therma.config import DATA_CACHE_DIR, DATA_GEO_DIR, ROOT_DIR, WEB_DIR

logger = logging.getLogger(__name__)

app = FastAPI(title="THERMA v1.0.0 Global Heat-Mortality Early-Warning API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

if DATA_GEO_DIR.exists():
    app.mount("/geo", StaticFiles(directory=str(DATA_GEO_DIR)), name="geo")


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Cache artifact not yet generated: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def serve_index():
    idx = WEB_DIR / "index.html"
    if not idx.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(str(idx))


@app.get("/api/health")
def health():
    return {"status": "ok", "model": "THERMA", "version": "1.0.0"}


@app.get("/api/global/summary")
def global_summary():
    return _load_json(DATA_CACHE_DIR / "global_multiscale_validation.json")


@app.get("/api/clinical/audit")
def clinical_audit():
    return _load_json(DATA_CACHE_DIR / "audit_report.json")


@app.get("/api/clinical/nwp")
def clinical_nwp():
    return _load_json(DATA_CACHE_DIR / "nwp_hindcast_validation.json")
