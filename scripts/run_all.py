from __future__ import annotations

import os
import subprocess
import sys
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VENV_DIR = ROOT / ".venv"
OUTPUT_DIR = ROOT / "outputs"
LOG_PATH = OUTPUT_DIR / "verification.log"


def append_log(message: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        _written = log_file.write(message + "\n")


def venv_python() -> Path:
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    executable = "python.exe" if os.name == "nt" else "python"
    return VENV_DIR / scripts_dir / executable


def ensure_venv() -> Path:
    python_path = venv_python()
    if python_path.exists():
        message = (
            f"[run_all] reusing project-local virtual environment at {python_path}"
        )
        print(message)
        append_log(message)
        return python_path

    message = f"[run_all] creating project-local virtual environment at {VENV_DIR}"
    print(message)
    append_log(message)
    builder = venv.EnvBuilder(with_pip=True)
    builder.create(VENV_DIR)
    if not python_path.exists():
        raise FileNotFoundError(f"Expected virtualenv interpreter at {python_path}")
    return python_path


def install_project(python_path: Path) -> None:
    run_step("install", [str(python_path), "-m", "pip", "install", "-e", "."])


def run_step(name: str, command: list[str]) -> None:
    header = f"[run_all] {name}: {' '.join(command)}"
    print(header)
    append_log(header)
    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        )
        if completed.stdout:
            print(completed.stdout, end="")
            _written = log_file.write(completed.stdout)
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
            _written = log_file.write(completed.stderr)


def main() -> int:
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    python_path = ensure_venv()
    install_project(python_path)
    run_step(
        "unit-tests",
        [str(python_path), "-m", "unittest", "discover", "-s", "tests", "-v"],
    )
    run_step(
        "training",
        [
            str(python_path),
            "-m",
            "omo_rl.cli",
            "train",
            "--episodes",
            "300",
            "--eval-tasks",
            "80",
            "--seed",
            "7",
            "--aggregate-seeds",
            "7",
            "19",
            "31",
            "43",
            "55",
            "--output-dir",
            "outputs",
        ],
    )
    run_step(
        "demo",
        [
            str(python_path),
            "-m",
            "omo_rl.cli",
            "demo",
            "--episodes",
            "300",
            "--seed",
            "7",
        ],
    )
    run_step(
        "report",
        [str(python_path), str(ROOT / "scripts" / "build_final_report.py")],
    )
    footer = "[run_all] complete"
    print(footer)
    append_log(footer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
