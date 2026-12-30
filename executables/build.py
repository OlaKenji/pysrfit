"""Build a standalone PySRFit archive on the target operating system."""
from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tomllib


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def smoke_test(executable: Path, work: Path) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["MPLCONFIGDIR"] = str(work / "matplotlib")
    with subprocess.Popen(
        [str(executable)], cwd=work, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace",
    ) as process:
        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                output, _ = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                output, _ = process.communicate()
            if "Traceback" not in output:
                return
        raise RuntimeError(f"PySRFit failed the startup check.\n{output}")


def main() -> None:
    system = platform.system()
    architecture = platform.machine().lower()
    targets = {
        ("Darwin", "arm64"): "macos-arm64",
        ("Windows", "amd64"): "windows-x64",
        ("Linux", "x86_64"): "linux-x64",
    }
    target = targets.get((system, architecture))
    if target is None:
        raise SystemExit(f"No standalone build configured for {system} {architecture}")

    work = ROOT / "build" / "standalone"
    bundle_dir = work / "bundle"
    options = [
        "--name", "PySRFit", "--onedir", "--noconfirm", "--windowed",
        "--copy-metadata", "pysrfit",
        "--add-data", f"{ROOT / 'LICENSE'}:.",
        "--collect-binaries", "awkward_cpp",
        "--collect-submodules", "cramjam",
        "--collect-submodules", "mudpy",
        "--hidden-import", "pyhdf._hdfext",
        "--distpath", str(bundle_dir),
        "--workpath", str(work / "work"),
        "--specpath", str(work),
    ]
    if system == "Darwin":
        options.extend(["--osx-bundle-identifier", "io.github.olakenji.pysrfit",
                        "--target-arch", "arm64"])
    subprocess.run([sys.executable, "-m", "PyInstaller", *options, str(ROOT / "run.py")],
                   cwd=ROOT, check=True)

    bundle = bundle_dir / "PySRFit"
    executable = bundle / ("PySRFit.exe" if system == "Windows" else "PySRFit")
    if system == "Darwin":
        bundle = bundle_dir / "PySRFit.app"
        executable = bundle / "Contents" / "MacOS" / "PySRFit"
    smoke_test(executable, work)

    DIST.mkdir(exist_ok=True)
    with (ROOT / "pyproject.toml").open("rb") as project_file:
        version = tomllib.load(project_file)["project"]["version"]
    archive = DIST / f"PySRFit-{version}-{target}"
    if system == "Darwin":
        image_dir = work / "image"
        image_dir.mkdir(exist_ok=True)
        subprocess.run(["ditto", str(bundle), str(image_dir / bundle.name)], check=True)
        link = image_dir / "Applications"
        if not link.is_symlink():
            link.symlink_to("/Applications", target_is_directory=True)
        output = f"{archive}.dmg"
        subprocess.run(["hdiutil", "create", "-ov", "-volname", "PySRFit",
                        "-srcfolder", str(image_dir), "-format", "UDZO", output], check=True)
    else:
        output = shutil.make_archive(
            str(archive), "zip" if system == "Windows" else "gztar",
            root_dir=bundle_dir, base_dir=bundle.name)
    print(output)


if __name__ == "__main__":
    main()
