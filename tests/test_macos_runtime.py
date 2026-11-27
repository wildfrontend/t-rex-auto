from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS installer")
def test_runtime_check_rejects_python_without_pip(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    installer = scripts / "install-macos-runtime.sh"
    shutil.copy2(REPO / "scripts/macos/install-macos-runtime.sh", installer)
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(tmp_path / ".venv")],
        check=True,
    )

    result = subprocess.run(["bash", str(installer), "--check"], capture_output=True, text=True)

    assert result.returncode != 0
    assert "No module named 'pip'" in result.stderr
    assert not (tmp_path / ".venv/bin/pip").exists()


@pytest.mark.parametrize("state", ["missing", "incomplete", "ready", "repair-fails"])
def test_dashboard_repairs_runtime_before_launch(tmp_path: Path, state: str) -> None:
    # Use the launcher shipped by the packager, with no network or real dashboard.
    package_script = (REPO / "scripts/macos/package-macos.sh").read_text()
    launcher_text = package_script.split("<<'LAUNCHER'\n", 1)[1].split("\nLAUNCHER", 1)[0]
    launcher = tmp_path / "start-dashboard.command"
    launcher.write_text(launcher_text)
    scripts = tmp_path / "app/scripts"
    scripts.mkdir(parents=True)
    python = tmp_path / "app/.venv/bin/python"
    python.parent.mkdir(parents=True)
    shim = tmp_path / "python-shim"
    shim.write_text(
        '#!/bin/bash\nset -eu\n'
        'test -f "$TEST_ROOT/ready"\n'
        'printf "%s\\n" "$@" > "$TEST_ROOT/launched"\n'
    )
    shim.chmod(0o755)
    if state != "missing":
        shutil.copy2(shim, python)
    if state == "ready":
        (tmp_path / "ready").touch()
    installer = scripts / "install-macos-runtime.sh"
    installer.write_text(
        '#!/bin/bash\nset -eu\n'
        'if [[ "${1:-}" == "--check" ]]; then\n'
        '  test -f "$TEST_ROOT/ready"\n'
        '  exit $?\n'
        'fi\n'
        'touch "$TEST_ROOT/repaired"\n'
        'if [[ "$TEST_STATE" == "repair-fails" ]]; then exit 23; fi\n'
        'cp "$TEST_ROOT/python-shim" "$TEST_ROOT/app/.venv/bin/python"\n'
        'touch "$TEST_ROOT/ready"\n'
    )
    installer.chmod(0o755)

    result = subprocess.run(
        ["bash", str(launcher)],
        env={**os.environ, "TEST_ROOT": str(tmp_path), "TEST_STATE": state},
        capture_output=True,
        text=True,
    )

    assert (tmp_path / "repaired").exists() == (state != "ready")
    if state == "repair-fails":
        assert result.returncode == 23
        assert not (tmp_path / "launched").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert "dashboard\n--port\n8780\n" in (tmp_path / "launched").read_text()
