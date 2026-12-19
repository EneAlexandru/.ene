"""`python -m eneview [paths...]`: open the viewer on folders and `.ene` files."""

from __future__ import annotations

import argparse

from . import __version__


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="eneview", description="A local viewer / explorer for .ene files (served to the browser).")
    ap.add_argument("paths", nargs="*", help="folders (scanned recursively) and .ene files to add to the workspace")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    ap.add_argument("--fresh", action="store_true", help="start from the given paths only; neither read nor write the remembered workspace")
    ap.add_argument("--version", action="version", version=f"eneview {__version__}")
    a = ap.parse_args(argv)
    from .server import serve
    serve(a.paths, host=a.host, port=a.port, open_browser=not a.no_open, fresh=a.fresh)


if __name__ == "__main__":
    main()
