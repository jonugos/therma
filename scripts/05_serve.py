"""Launch the THERMA v1.0.0 multi-scale interactive WebGL dashboard."""

import argparse
import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve THERMA Global Heat-Mortality Early-Warning Platform")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    args = ap.parse_args()
    uvicorn.run("therma.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
