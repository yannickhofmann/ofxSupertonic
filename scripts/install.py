#!/usr/bin/env python3
"""
ofxSupertonic cross-platform installer wrapper.

Runs the correct ONNX Runtime library installer and Supertonic model downloader
for the current platform:

- Windows: install_onnxruntime_windows.ps1 + download_supertonic_models_windows.ps1
- Linux/macOS: setup_libraries.sh + download_models.sh

Place this file in the same directory as those scripts, typically:

    ofxSupertonic/scripts/install.py

Usage:

    python install.py
    python install.py --models-dir "../example_tts/bin/data/models"
    python install.py --skip-models
    python install.py --skip-libs
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional


WINDOWS_LIBRARY_SCRIPT = "install_onnxruntime_windows.ps1"
WINDOWS_MODELS_SCRIPT = "download_supertonic_models_windows.ps1"
UNIX_LIBRARY_SCRIPT = "setup_libraries.sh"
UNIX_MODELS_SCRIPT = "download_models.sh"


class InstallError(RuntimeError):
    pass


def echo(message: str) -> None:
    print(message, flush=True)


def run_command(command: list[str], cwd: Path, dry_run: bool = False) -> None:
    echo("\n> " + " ".join(quote_arg(part) for part in command))
    if dry_run:
        return

    try:
        subprocess.run(command, cwd=str(cwd), check=True)
    except FileNotFoundError as exc:
        raise InstallError(f"Command not found: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        raise InstallError(f"Command failed with exit code {exc.returncode}: {command[0]}") from exc


def quote_arg(value: str) -> str:
    if any(ch.isspace() for ch in value):
        return f'"{value}"'
    return value


def require_file(path: Path) -> None:
    if not path.exists():
        raise InstallError(f"Required script not found: {path}")
    if not path.is_file():
        raise InstallError(f"Expected file but found something else: {path}")


def find_powershell() -> str:
    for name in ("pwsh", "powershell"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise InstallError("Neither 'pwsh' nor 'powershell' was found in PATH.")


def normalize_platform() -> str:
    system = platform.system().lower()
    if system == "windows":
        return "windows"
    if system == "linux":
        return "linux"
    if system == "darwin":
        return "macos"
    raise InstallError(f"Unsupported operating system: {platform.system()}")


def make_executable(path: Path) -> None:
    if os.name == "nt":
        return
    current_mode = path.stat().st_mode
    path.chmod(current_mode | 0o111)


def run_windows_installers(
    scripts_dir: Path,
    models_dir: Optional[str],
    skip_libs: bool,
    skip_models: bool,
    dry_run: bool,
) -> None:
    powershell = find_powershell()

    library_script = scripts_dir / WINDOWS_LIBRARY_SCRIPT
    models_script = scripts_dir / WINDOWS_MODELS_SCRIPT

    if not skip_libs:
        require_file(library_script)
        run_command(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(library_script),
            ],
            cwd=scripts_dir,
            dry_run=dry_run,
        )

    if not skip_models:
        require_file(models_script)
        command = [
            powershell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(models_script),
        ]
        if models_dir:
            command.append(models_dir)
        run_command(command, cwd=scripts_dir, dry_run=dry_run)


def run_unix_installers(
    scripts_dir: Path,
    models_dir: Optional[str],
    skip_libs: bool,
    skip_models: bool,
    dry_run: bool,
) -> None:
    bash = shutil.which("bash")
    if not bash:
        raise InstallError("bash was not found in PATH.")

    library_script = scripts_dir / UNIX_LIBRARY_SCRIPT
    models_script = scripts_dir / UNIX_MODELS_SCRIPT

    if not skip_libs:
        require_file(library_script)
        make_executable(library_script)
        run_command([bash, str(library_script)], cwd=scripts_dir, dry_run=dry_run)

    if not skip_models:
        require_file(models_script)
        make_executable(models_script)
        command = [bash, str(models_script)]
        if models_dir:
            command.append(models_dir)
        run_command(command, cwd=scripts_dir, dry_run=dry_run)


def parse_args(argv: Iterable[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install ONNX Runtime libraries and Supertonic model files for ofxSupertonic."
    )
    parser.add_argument(
        "--scripts-dir",
        default=None,
        help="Directory containing setup_libraries.sh/download_models.sh and the Windows .ps1 scripts. Defaults to the directory of this install.py.",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Optional target directory for model files. Forwarded to the model download script.",
    )
    parser.add_argument(
        "--skip-libs",
        action="store_true",
        help="Skip ONNX Runtime library installation.",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip Supertonic model download.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without executing them.",
    )
    return parser.parse_args(list(argv))


def main(argv: Iterable[str]) -> int:
    args = parse_args(argv)

    if args.skip_libs and args.skip_models:
        raise InstallError("Nothing to do: both --skip-libs and --skip-models were set.")

    scripts_dir = Path(args.scripts_dir).expanduser().resolve() if args.scripts_dir else Path(__file__).resolve().parent
    platform_name = normalize_platform()
    machine = platform.machine() or "unknown"

    echo("ofxSupertonic installer")
    echo(f"Platform   : {platform_name} / {machine}")
    echo(f"Scripts dir: {scripts_dir}")
    if args.models_dir:
        echo(f"Models dir : {args.models_dir}")

    if platform_name == "windows":
        run_windows_installers(
            scripts_dir=scripts_dir,
            models_dir=args.models_dir,
            skip_libs=args.skip_libs,
            skip_models=args.skip_models,
            dry_run=args.dry_run,
        )
    else:
        run_unix_installers(
            scripts_dir=scripts_dir,
            models_dir=args.models_dir,
            skip_libs=args.skip_libs,
            skip_models=args.skip_models,
            dry_run=args.dry_run,
        )

    echo("\nDone.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except InstallError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
