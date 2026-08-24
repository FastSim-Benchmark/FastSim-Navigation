"""Console entry point for the bundled native planner executable."""

from __future__ import annotations

import os
from importlib.resources import as_file, files


def main() -> None:
    executable = files("fastsim_navigation").joinpath("_fastsim-se2-plan")
    with as_file(executable) as executable_path:
        os.execv(str(executable_path), ["fastsim-se2-plan", *os.sys.argv[1:]])
