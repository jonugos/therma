"""Geospatial helper for THERMA: urban anchor partitioning and prebuilt CAOP 2025 geometry verification."""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from therma.config import DATA_GEO_DIR

LISBOA_ULS_ANCHORS = {
    "ULS Santa Maria": (-9.160, 38.748),
    "ULS São José": (-9.136, 38.717),
    "ULS Lisboa Ocidental": (-9.217, 38.707),
}
PORTO_ULS_ANCHORS = {
    "ULS Santo António": (-8.625, 41.150),
    "ULS São João": (-8.596, 41.178),
}


def ensure_national_geometries() -> Dict[str, Path]:
    """Verify prebuilt CAOP 2025 TopoJSONs and ensure >= 75y and >= 65y vulnerability fields are present."""
    DATA_GEO_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "uls_41": DATA_GEO_DIR / "pt_uls_41.topojson",
        "districts_20": DATA_GEO_DIR / "pt_districts_20.topojson",
        "municipalities_308": DATA_GEO_DIR / "pt_municipalities_308.topojson",
        "metadata": DATA_GEO_DIR / "national_metadata.json",
    }
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing prebuilt CAOP 2025 geometry files in {DATA_GEO_DIR}: {missing}")

    meta: Dict[str, Any] = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    needs_save = False
    muns_by_uls: Dict[str, list] = {}
    muns_by_dist: Dict[str, list] = {}

    for m in meta.get("municipalities_308", []):
        if "elderly_75_pct" not in m or "pop_75_plus" not in m:
            pop = float(m.get("pop", 15000))
            e65 = float(m.get("elderly_pct", 23.0))
            aging = float(m.get("aging_idx", 225.0))
            share_75 = float(np.clip(0.485 * ((max(aging, 50.0) / 225.0) ** 0.18), 0.38, 0.60))
            e75 = round(e65 * share_75, 1)
            m["elderly_75_pct"] = e75
            m["pop_65_plus"] = int(round(pop * e65 / 100.0))
            m["pop_75_plus"] = int(round(pop * e75 / 100.0))
            needs_save = True
        muns_by_uls.setdefault(m["uls"], []).append(m)
        muns_by_dist.setdefault(m["district"], []).append(m)

    mun_by_name = {m["name"]: m for m in meta.get("municipalities_308", [])}
    for u in meta.get("uls_41", []):
        if "elderly_75_pct" not in u or "pop_75_plus" not in u:
            mlist = muns_by_uls.get(u["id"]) or [mun_by_name[mn] for mn in u.get("municipalities", []) if mn in mun_by_name]
            if mlist:
                w_sum = sum(max(1.0, float(m["pop"])) for m in mlist)
                e75_u = round(sum(float(m["elderly_75_pct"]) * max(1.0, float(m["pop"])) for m in mlist) / w_sum, 1)
            else:
                e75_u = round(float(u.get("elderly_pct", 23.0)) * 0.485, 1)
            u["elderly_75_pct"] = e75_u
            u["pop_75_plus"] = int(round(float(u.get("pop", 50000)) * e75_u / 100.0))
            needs_save = True

    for d in meta.get("districts_20", []):
        if "elderly_75_pct" not in d or "pop_75_plus" not in d:
            mlist = muns_by_dist.get(d["id"], [])
            if mlist:
                w_sum = sum(max(1.0, float(m["pop"])) for m in mlist)
                e65_d = round(sum(float(m["elderly_pct"]) * max(1.0, float(m["pop"])) for m in mlist) / w_sum, 1)
                e75_d = round(sum(float(m["elderly_75_pct"]) * max(1.0, float(m["pop"])) for m in mlist) / w_sum, 1)
            else:
                e65_d, e75_d = 23.0, 11.2
            d["elderly_pct"] = e65_d
            d["elderly_75_pct"] = e75_d
            d["pop_65_plus"] = int(round(float(d.get("pop", 50000)) * e65_d / 100.0))
            d["pop_75_plus"] = int(round(float(d.get("pop", 50000)) * e75_d / 100.0))
            needs_save = True

    if needs_save:
        paths["metadata"].write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths
