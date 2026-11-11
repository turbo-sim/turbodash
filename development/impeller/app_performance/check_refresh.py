"""Run real browser regressions on an ephemeral local app, without user tabs.

Uses an isolated headless Edge profile and shuts down its local server on exit.
Run from the checkout with .venv/Scripts/python.exe.
"""

import argparse
import json
from pathlib import Path
import runpy
import sys
import threading

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["editing", "walls", "stl"])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from werkzeug.serving import WSGIRequestHandler, make_server
    from turbodash.apps.app_impeller.app import create_app

    class QuietHandler(WSGIRequestHandler):
        def log_request(self, *args, **kwargs):
            pass

    app = create_app()
    server = make_server(
        "127.0.0.1", 0, app.server, threaded=True, request_handler=QuietHandler
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    checks = {
        "editing": (
            ROOT / "development/impeller/check_app.py",
            ROOT / "development/impeller/output/app/validation.json",
        ),
        "walls": (
            ROOT / "development/impeller/check_workbench.py",
            ROOT / "development/impeller/output/app_workbench_checks/validation.json",
        ),
        "stl": (
            ROOT / "development/impeller/check_stl_download.py",
            ROOT / "development/impeller/output/app_stl_checks/validation.json",
        ),
    }
    try:
        for name, (script, record) in checks.items():
            if args.only and args.only != name:
                continue
            sys.argv = [str(script), "--url", url]
            runpy.run_path(str(script), run_name="__main__")
            result = json.loads(record.read_text(encoding="utf-8"))
            (args.output_dir / f"validation_{name}.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
    finally:
        server.shutdown()
        thread.join(timeout=10)


if __name__ == "__main__":
    main()
