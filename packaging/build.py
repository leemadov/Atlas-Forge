"""Cross-build the portable Windows CPU package from the checked-in source tree."""

from pathlib import Path
import hashlib
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist"
PACKAGE = OUT / "Atlas Forge"
RUNTIME = PACKAGE / "runtime"
LIB = RUNTIME / "Lib" / "site-packages"
PY_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
PY_SHA = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"


def build():
    if PACKAGE.exists():
        raise SystemExit(
            "Move the existing dist/Atlas Forge directory before rebuilding."
        )
    OUT.mkdir(exist_ok=True)
    embed = OUT / "python.zip"
    if not embed.exists():
        urllib.request.urlretrieve(PY_URL, embed)
    if hashlib.sha256(embed.read_bytes()).hexdigest() != PY_SHA:
        raise SystemExit("Python download failed SHA-256 verification")
    with zipfile.ZipFile(embed) as archive:
        archive.extractall(RUNTIME)
    (RUNTIME / "python312._pth").write_text(
        "python312.zip\n.\nLib/site-packages\n../app\nimport site\n", encoding="ascii"
    )
    lock = ROOT / "packaging/windows.lock"
    packages = lock.read_text().splitlines()
    install = [
        "uv",
        "pip",
        "install",
        "--system-certs",
        "--target",
        str(LIB),
        "--python-platform",
        "x86_64-pc-windows-msvc",
        "--python-version",
        "3.12",
        "--only-binary=:all:",
        "--no-deps",
    ]
    subprocess.run(
        [*install, *[p for p in packages if not p.startswith("torch==")]], check=True
    )
    subprocess.run(
        [
            *install,
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            next(p for p in packages if p.startswith("torch==")),
        ],
        check=True,
    )
    for dll in (LIB / "shiboken6").glob("msvcp140*.dll"):
        shutil.copyfile(dll, RUNTIME / dll.name)
    app = PACKAGE / "app"
    shutil.copytree(ROOT / "assets", app / "assets")
    for file in ROOT.glob("*.py"):
        shutil.copyfile(file, app / file.name)
    shutil.copyfile(ROOT / "packaging/start.py", app / "start.py")
    shutil.copytree(ROOT / "licenses", PACKAGE / "licenses")
    for name in (
        "README.md",
        "LICENSE",
        "NOTICE.md",
        "SECURITY.md",
        "packaging/diagnostics.bat",
        "packaging/windows.lock",
    ):
        shutil.copyfile(ROOT / name, PACKAGE / Path(name).name)
    subprocess.run(
        [
            "zig",
            "cc",
            "-target",
            "x86_64-windows-gnu",
            "-Os",
            "-Wl,--subsystem,windows",
            "launcher.c",
            "launcher.rc",
            "-luser32",
            "-o",
            str(PACKAGE / "Atlas Forge.exe"),
        ],
        cwd=ROOT / "packaging",
        check=True,
    )
    for f in PACKAGE.rglob("*"):
        if f.is_file() and (f.name == ".lock" or f.suffix in {".whl", ".pdb"}):
            f.unlink()
    name = OUT / "Atlas-Forge-0.3.1-Windows-x64-CPU.zip"
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(PACKAGE.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                z.write(path, path.relative_to(OUT))
    with name.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    name.with_suffix(".zip.sha256").write_text(f"{digest}  {name.name}\n")
    print(name, digest)


if __name__ == "__main__":
    build()
