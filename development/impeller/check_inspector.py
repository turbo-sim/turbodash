"""Compatibility entry point for the current Three.js geometry workbench audit."""
from pathlib import Path
import runpy
import sys


def main():
    audit = runpy.run_path(str(Path(__file__).with_name("check_threejs_workbench.py")))
    audit["main"](sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8052/")


if __name__ == "__main__":
    main()
