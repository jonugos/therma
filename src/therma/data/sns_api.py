"""Portal da Transparencia do SNS connector: full 24/7 Hospital ED (CSH) daily volume, urgent acuity & wait time (2016 - present)."""

import logging
import sqlite3
from typing import Any, Dict

import pandas as pd
import requests

from therma.data.db import set_meta, utc_now_iso

logger = logging.getLogger(__name__)

SNS_BASE = "https://transparencia.sns.gov.pt/api/explore/v2.1/catalog/datasets"


def _normalize_sns_region(raw: str) -> str:
    low = str(raw).strip().lower()
    if "alentejo" in low:
        return "Alentejo"
    if "algarve" in low:
        return "Algarve"
    if "norte" in low:
        return "Norte"
    if "centro" in low:
        return "Centro"
    if "lisboa" in low or "lvt" in low or "tejo" in low:
        return "LVT"
    return "Nacional"


def sync_sns_ed_national(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Sync 24/7 Hospital ED (CSH) daily episode volume, high/urgent triage acuity (100 - green/blue %), wait time & CSP."""
    ed_ep_map: Dict[tuple, float] = {}
    ed_gb_map: Dict[tuple, float] = {}
    ed_wait_map: Dict[tuple, float] = {}
    ed_resp_map: Dict[tuple, float] = {}

    raw_csh = requests.get(f"{SNS_BASE}/atividade-sindrome-gripal-csh/exports/json", timeout=90).json()
    for item in raw_csh:
        dt = str(item.get("periodo", ""))[:10]
        val = item.get("valor")
        if not dt or val is None:
            continue
        reg = _normalize_sns_region(item.get("ars", ""))
        ind = str(item.get("indicador", "")).lower()
        v = float(val)
        if "respirat" in ind:
            ed_resp_map[(reg, dt)] = round(v, 3)
        elif "verde" in ind or "azul" in ind:
            ed_gb_map[(reg, dt)] = round(v, 2)
        elif "tempo médio de espera" in ind or "tempo medio de espera" in ind:
            ed_wait_map[(reg, dt)] = round(v, 1)
        elif "episódios de urgência" in ind or "episodios de urgencia" in ind:
            ed_ep_map[(reg, dt)] = round(v, 1)

    # Also capture primary care consultation volume for outer date continuity
    csp_map: Dict[tuple, tuple] = {}
    try:
        raw_csp = requests.get(f"{SNS_BASE}/atendimentos-nos-csp-gripe/exports/json", timeout=45).json()
        recs = []
        for r in raw_csp:
            dt = str(r.get("dia", ""))[:10]
            if not dt or dt < "2016-11-01":
                continue
            reg = _normalize_sns_region(r.get("regiao", ""))
            recs.append(
                {
                    "region": reg,
                    "date": dt,
                    "csp_total": float(r.get("no_consultas_nos_csp") or 0.0),
                    "csp_flu": float(r.get("no_consultas_gripe_nos_csp") or 0.0),
                }
            )
        if recs:
            df = pd.DataFrame(recs)
            nat = df.groupby("date", as_index=False)[["csp_total", "csp_flu"]].sum()
            nat["region"] = "Nacional"
            df_all = pd.concat([df.groupby(["region", "date"], as_index=False).sum(), nat], ignore_index=True)
            for row in df_all.itertuples(index=False):
                csp_map[(row.region, row.date)] = (float(row.csp_total), float(row.csp_flu))
    except Exception as exc:
        logger.warning("CSP sync skipped: %s", exc)

    all_keys = sorted(
        set(ed_ep_map.keys())
        | set(ed_gb_map.keys())
        | set(ed_wait_map.keys())
        | set(ed_resp_map.keys())
        | set(csp_map.keys())
    )
    out_rows = []
    for reg, dt in all_keys:
        k = (reg, dt)
        csp_tot, csp_flu = csp_map.get(k, (None, None))
        gb = ed_gb_map.get(k)
        urg = round(max(0.0, min(100.0, 100.0 - gb)), 2) if gb is not None else None
        out_rows.append(
            (
                reg,
                dt,
                csp_tot,
                csp_flu,
                ed_ep_map.get(k),
                gb,
                urg,
                ed_wait_map.get(k),
                ed_resp_map.get(k),
            )
        )

    conn.executemany(
        """
        INSERT OR REPLACE INTO sns_ed_regional_daily(
            region, date, csp_total, csp_flu, ed_episodes, ed_green_blue_pct, ed_urgent_pct, ed_wait_min, ed_resp_pct
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        out_rows,
    )
    conn.commit()
    set_meta(conn, "sns_ed_last_sync", utc_now_iso())
    logger.info(
        "Synced SNS 24/7 Hospital ED (CSH): %d regional rows (%d episodes, %d urgent acuity, %d wait).",
        len(out_rows),
        len(ed_ep_map),
        len(ed_gb_map),
        len(ed_wait_map),
    )
    return {
        "status": "ok",
        "total_rows": len(out_rows),
        "ed_episodes_rows": len(ed_ep_map),
        "ed_acuity_rows": len(ed_gb_map),
        "ed_wait_rows": len(ed_wait_map),
    }
