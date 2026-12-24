import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run "python -m <module> <args>" in an empty directory shared by the module."""
    workdir = tmp_path_factory.mktemp("run")

    def run(module, *args, cwd=workdir):
        environment = {**os.environ, "PYTHONPATH": str(ROOT)}
        command = [sys.executable, "-m", module, *map(str, args)]
        return subprocess.run(
            command, cwd=cwd, env=environment, capture_output=True, text=True, check=False
        )

    run.workdir = workdir
    return run
