"""Trains the small network that picks between the two frames in smooth motion.

    python training/train_smooth.py                       on made-up scenes
    python training/train_smooth.py --recordings DIR      on your own recordings too (needs ffmpeg)
    python training/train_smooth.py --continue            improve the current one

It hides every other frame of a video from the app and learns what would have
come closest to it. The app's shaders do the rest, so this needs a graphics card.
The result goes into src/framegen_weights.h; test it with score.py.
"""
import argparse
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import scenes
import tool
import weights
from score import length, pick_recordings

FOLDER = tool.BUILD / "smooth"
CELLS = 270 * 480
FEATURE_BYTES, TARGET_BYTES = CELLS * 16 * 2, CELLS * 3 * 4


def gather(exe, name, every, feed):
    """Sends a video through the app and keeps what the network sees. feed(pipe) writes the frames."""
    files = [FOLDER / f"{name}.{kind}" for kind in ("features", "targets")]
    app = subprocess.Popen([str(exe), "gather", "gpu", str(every), *map(str, files)], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        feed(app.stdin)
    except BrokenPipeError:
        pass  # it says why below
    out, err = app.communicate()
    if app.returncode:
        raise SystemExit(err.decode(errors="replace"))
    return files, int(out)


def made_up(exe, kind, seed):
    def feed(pipe):
        for frame in scenes.video(kind, seed, 14):
            pipe.write(tool.to_bgra(frame).tobytes())
    return gather(exe, f"{kind}_{seed}", 1, feed)


def recorded(exe, i, file, start, seconds):
    def feed(pipe):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(seconds), "-i", str(file),
                        "-vf", "scale=1920:1080", "-pix_fmt", "bgra", "-f", "rawvideo", "-"], stdout=pipe)
    return gather(exe, f"recording_{i}_{start}", 12, feed)


def join(parts, kind):
    """One big file, as the trainer wants it."""
    with open(FOLDER / f"all.{kind}", "wb") as out:
        for files, _ in parts:
            f = files[0 if kind == "features" else 1]
            with open(f, "rb") as part:
                shutil.copyfileobj(part, out, 1 << 24)
            f.unlink()


def raw(layers):
    return b"".join(a.astype(np.float32).tobytes() for layer in layers for a in layer)


def from_raw(data, strides):
    values, layers, at = np.frombuffer(data, np.float32), [], 0
    for i in range(len(strides)):
        shape = (9, 16 if i == 0 else 8, 8 if i < len(strides) - 1 else 1)
        n = int(np.prod(shape))
        layers.append((values[at:at + n].reshape(shape), values[at + n:at + n + shape[2]]))
        at += n + shape[2]
    assert at == len(values)
    return layers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recordings", metavar="DIR", help="folder with 60 fps recordings, from CapView or anything else")
    p.add_argument("--minutes", type=float, default=2, help="of training, after the samples are made")
    p.add_argument("--scenes", type=int, default=4, help="made-up videos per kind of scene")
    p.add_argument("--strides", default="1,2,1", help="how far apart each layer looks; also sets how many there are")
    p.add_argument("--continue", dest="resume", action="store_true", help="start from the current weights")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep", action="store_true", help="keep the samples, and use them again next time")
    a = p.parse_args()

    current, strides = weights.read("smooth")
    if not a.resume:
        strides = [int(s) for s in a.strides.split(",")]
    exe = tool.build()
    FOLDER.mkdir(parents=True, exist_ok=True)
    samples = FOLDER / "all.features"
    if not (a.keep and samples.exists()):
        kinds = scenes.GAMES + scenes.MENUS
        jobs = [(made_up, exe, k, a.seed * 1000 + i) for i in range(a.scenes) for k in kinds]
        if a.recordings:
            for i, f in enumerate(pick_recordings(a.recordings, 100, a.seed)):
                jobs += [(recorded, exe, i, f, s, 6) for s in range(0, max(1, int(length(f)) - 5), 6)]
        print(f"making samples from {len(jobs)} clips...", flush=True)
        with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as pool:
            parts = list(pool.map(lambda j: j[0](*j[1:]), jobs))
        for kind in ("features", "targets"):
            join(parts, kind)
    count = samples.stat().st_size // FEATURE_BYTES
    if not count or (FOLDER / "all.targets").stat().st_size != count * TARGET_BYTES:
        raise SystemExit("The samples don't fit together. Run it again without --keep.")
    print(f"{count} pictures to learn from", flush=True)

    shutil.copy(tool.Path(__file__).parent / "train_smooth.cpp", FOLDER)
    tool.compile_cpp(FOLDER, "train_smooth.exe", ["train_smooth.cpp"], ["/std:c++20", "/fp:fast", "/arch:AVX2"])
    args = [str(FOLDER / "train_smooth.exe"), "trained.bin", ",".join(map(str, strides)), str(a.minutes), str(a.seed)]
    if a.resume:
        (FOLDER / "start.bin").write_bytes(raw(weights.smooth_layers(current)))
        args.append("start.bin")
    if subprocess.run(args, cwd=FOLDER).returncode:
        raise SystemExit("Training stopped with an error.")
    weights.save("smooth", weights.smooth_data(from_raw((FOLDER / "trained.bin").read_bytes(), strides)), strides)
    if not a.keep:
        for kind in ("features", "targets"):
            (FOLDER / f"all.{kind}").unlink()


if __name__ == "__main__":
    main()
