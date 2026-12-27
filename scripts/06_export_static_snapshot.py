"""Export lightweight static dashboard snapshot into dist_pages/ for zero-cost GitHub Pages deployment."""

import json
import shutil

from therma.config import DATA_CACHE_DIR, DATA_GEO_DIR, ROOT_DIR


def main() -> None:
    dist = ROOT_DIR / "dist_pages"
    (dist / "geo").mkdir(parents=True, exist_ok=True)
    (dist / "static_api").mkdir(parents=True, exist_ok=True)

    shutil.copy2(ROOT_DIR / "web" / "index.html", dist / "index.html")
    for gf in ["world_countries.geojson", "us_states.geojson", "europe_nuts1.geojson", "europe_nuts2.geojson"]:
        src = DATA_GEO_DIR / gf
        if src.exists():
            shutil.copy2(src, dist / "geo" / gf)

    g_path = DATA_CACHE_DIR / "global_multiscale_validation.json"
    if g_path.exists():
        g = json.loads(g_path.read_text(encoding="utf-8"))
        compact = {k: v for k, v in g.items() if k != "empirical_mmt_and_rr_curves"}
        if "tier2c_europe_nuts3" in compact:
            compact["tier2c_europe_nuts3"] = {
                "cohort": compact["tier2c_europe_nuts3"].get("cohort"),
                "n_units": compact["tier2c_europe_nuts3"].get("n_units"),
                "summary": compact["tier2c_europe_nuts3"].get("summary"),
            }
        (dist / "static_api" / "global_summary.json").write_text(json.dumps(compact), encoding="utf-8")

    print("Exported static THERMA v1.0.0 dashboard snapshot to", dist)


if __name__ == "__main__":
    main()
