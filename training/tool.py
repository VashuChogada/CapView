"""Builds modeltool.exe with a given set of weights, and runs it."""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

import weights

ROOT = weights.ROOT
BUILD = ROOT / "build" / "training"
LIBS = ["d3d11.lib", "dxgi.lib", "user32.lib"]


def compiler():
    """Environment with Visual Studio's compiler in it."""
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.exists():
        raise SystemExit("Install Visual Studio with the 'Desktop development with C++' workload first.")
    vs = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                        capture_output=True, text=True).stdout.strip()
    bat = Path(vs) / "VC/Auxiliary/Build/vcvars64.bat"
    out = subprocess.run(f'cmd /s /c ""{bat}" >nul 2>&1 && set"', capture_output=True, text=True).stdout
    env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    path = next((v for k, v in env.items() if k.upper() == "PATH"), "")
    cl = shutil.which("cl", path=path)
    if not cl:
        raise SystemExit("Couldn't find the C++ compiler. Is the C++ workload installed?")
    return cl, env


def compile_cpp(folder, name, sources, flags=(), libs=()):
    cl, env = compiler()
    r = subprocess.run([cl, "/nologo", "/O2", "/MT", "/EHsc", "/utf-8", "/DUNICODE", "/D_UNICODE", *flags,
                        *map(str, sources), f"/Fe:{name}", "/link", *libs],
                       cwd=folder, env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"Couldn't compile {name}:\n{r.stdout[-3000:]}")


def shaders():
    """The compiled shaders (build/fx_*.h), made by build.bat when missing or out of date."""
    sources = [*(ROOT / "src").glob("*.hlsl"), ROOT / "build.bat"]
    made = list((ROOT / "build").glob("fx_*.h"))
    if not made or min(f.stat().st_mtime for f in made) < max(f.stat().st_mtime for f in sources):
        print("compiling shaders (a minute or two, only once)...", flush=True)
        r = subprocess.run(["cmd", "/c", str(ROOT / "build.bat"), "shaders"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("build.bat shaders failed:\n" + r.stdout[-3000:])


def build(model=None, data=None, strides=None):
    """modeltool.exe with these weights in place of the working copy's. Built once per set."""
    texts = {}
    for m in weights.MODELS:
        texts[m] = weights.to_text(m, *((data, strides) if m == model else weights.read(m)))
    shaders()
    parts = [t.encode() for t in texts.values()] + [
        f.read_bytes() for f in [Path(__file__).parent / "modeltool.cpp", *sorted((ROOT / "src").glob("*.h")),
                                 *sorted((ROOT / "src").glob("*.hlsl")), ROOT / "src/framegen.cpp", ROOT / "src/neural.cpp"]
        if f.name not in ("framegen_weights.h", "neural_weights.h")]
    folder = BUILD / hashlib.sha256(b"\0".join(parts)).hexdigest()[:16]
    exe = folder / "modeltool.exe"
    if exe.exists():
        return exe
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for f in [*(ROOT / "src").glob("*.h"), ROOT / "src/framegen.cpp", ROOT / "src/neural.cpp",
              Path(__file__).parent / "modeltool.cpp"]:
        shutil.copy(f, folder)
    for m, text in texts.items():
        (folder / Path(weights.MODELS[m][0]).name).write_text(text, encoding="utf-8")
    compile_cpp(folder, "modeltool.exe", ["modeltool.cpp", "framegen.cpp", "neural.cpp"],
                ["/std:c++17", f"/I{ROOT / 'build'}"], LIBS)
    return exe


def to_bgra(rgb):
    return np.dstack([rgb[..., ::-1], np.full((*rgb.shape[:2], 1), 255, np.uint8)])


def run(exe, *args, frames=()):
    """Sends rgb pictures through modeltool and returns what it wrote."""
    data = b"".join(to_bgra(f).tobytes() for f in frames)
    r = subprocess.run([str(exe), *map(str, args)], input=data, capture_output=True)
    if r.returncode:
        raise SystemExit(r.stderr.decode(errors="replace").strip() or "modeltool crashed")
    return r.stdout


def pictures(raw, w, h):
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 4)[..., 2::-1]
