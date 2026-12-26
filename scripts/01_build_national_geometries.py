"""Step 1: Verify and enrich CAOP 2025 national geometries (41 ULS/SRS, 20 Districts/RA, 308 Municipalities)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from therma.geo.builder import ensure_national_geometries


def main() -> None:
    paths = ensure_national_geometries()
    for k, p in paths.items():
        print(f"  {k}: {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
