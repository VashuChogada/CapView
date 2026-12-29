"""Is a new model better than the current one?

    python training/score.py                    your working copy against main
    python training/score.py --model smooth     only one of the two
    python training/score.py --recordings DIR   also on your own recordings (needs ffmpeg)
    python training/score.py --pr 12            the weights of pull request 12

Both models run through the app's real shaders on the same made-up pictures.
It ends with an error if the new model is clearly worse at anything.
"""
import argparse
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

import pictures
import scenes
import tool
import weights

# measure: (what it means, is more better, a clear loss in one row)
MEASURES = {
    "picture": ("dB, higher is better", True, .10),
    "texture": ("% of the fine texture kept, higher is better", True, 3.0),
    "broken": ("% of the picture that looks wrong, lower is better", False, .15),
    "torn": ("torn edges, lower is better", False, .40),
}
ROWS = {"scaling": ("picture", "texture"), "smooth": ("broken", "torn")}
NAMES = {"scaling": "AI scaling", "smooth": "Smooth motion"}
TEST_SEEDS = 900_000_000  # training stays below this


# ---------------------------------------------------------------- AI scaling

def texture(a):
    a = pictures.luma(a)
    return a - gaussian_filter(a, 2)


def score_scaling(made, truth):
    error = np.mean((pictures.luma(made) - pictures.luma(truth)) ** 2)
    m, t = texture(made), texture(truth)
    fine = np.abs(t) < 24  # texture, not outlines
    return {"picture": 10 * np.log10(65025 / max(error, 1e-3)),
            "texture": 100 * min(1, m[fine].std() / max(t[fine].std(), .5))}


def scaling_pictures(seed, count, pool):
    """[(row, small damaged picture, the truth at twice the size)]"""
    def one(job):
        kind, i = job
        s = seed + i + 1000 * pictures.KINDS.index(kind)
        clean = pictures.picture(s, 1024, kind)
        return kind, np.asarray(pictures.damage(clean, np.random.default_rng(s))), np.asarray(clean)
    return list(pool.map(one, [(k, i) for k in pictures.KINDS for i in range(count)]))


def scaling_recordings(files, every, pool):
    """Real game pictures: shrunk to half, damaged again, and compared with the original."""
    def one(job):
        file, i, frame = job
        im = Image.fromarray(frame).crop((448, 28, 1472, 1052))
        return "your recordings", np.asarray(pictures.jpeg(im.resize((512, 512), Image.BOX))), np.asarray(im)
    return list(pool.map(one, [(f, i, fr) for f in files for i, fr in enumerate(decode(f, 4, every=every))]))


def run_scaling(exes, device, items, pool):
    small = [s for _, s, _ in items]
    out = [tool.pictures(tool.run(e, "scale", device, 512, 512, frames=small), 1024, 1024) for e in exes]
    jobs = [(row, k, o[i], truth) for i, (row, _, truth) in enumerate(items) for k, o in enumerate(out)]
    return [(row, k, s, None) for (row, k, _, _), s in zip(jobs, pool.map(lambda j: score_scaling(j[2], j[3]), jobs))], out


# ---------------------------------------------------------------- smooth motion

def half(a):
    a = a.astype(np.float32)
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def score_smooth(made, truth):
    m, t = half(made), half(truth)
    # Broken: pieces that don't look like the truth, even when moved a little.
    h, w, near, size = 536, 960, 4, 8
    best = np.full((h // size, w // size), 1e9, np.float32)
    wide = np.pad(t, ((near, near), (near, near), (0, 0)), constant_values=1e4)
    for dy in range(-near, near + 1):
        for dx in range(-near, near + 1):
            d = np.abs(m[:h] - wide[near + dy:near + dy + h, near + dx:near + dx + w]).mean(-1)
            best = np.minimum(best, d.reshape(h // size, size, w // size, size).mean((1, 3)))
    # Torn: edges where the truth has none close by.
    def edges(a):
        a = a.mean(-1)
        return np.maximum(np.abs(np.diff(a, axis=0, append=a[-1:])), np.abs(np.diff(a, axis=1, append=a[:, -1:])))
    torn = np.clip(edges(m) - maximum_filter(edges(t), 7) - 6, 0, None)
    return {"broken": 100 * float(np.clip((best - 6) / 18, 0, 1).mean()), "torn": 100 * float(torn.mean())}


def compare_clip(exes, device, job):
    row, make = job
    shown, skip, truths = make()
    h, w = shown[0].shape[:2]
    result, worst = [], (0, None)
    made = [tool.pictures(tool.run(e, "smooth", device, w, h, skip, frames=shown), w, h) for e in exes]
    for i, truth in enumerate(truths):
        s = [score_smooth(m[i], truth) for m in made]
        result += [(row, k, v, None) for k, v in enumerate(s)]
        gap = float(np.abs(made[0][i].astype(np.int16) - made[-1][i]).mean())
        if gap > worst[0]:
            worst = (gap, (row, made[0][i].copy(), made[-1][i].copy(), truth))
    return result, worst


def recorded_clip(file, start):
    f = decode(file, 13, start=start)
    if len(f) < 13:
        return None
    return f[::2], 3, f[7::2]


# ---------------------------------------------------------------- recordings

def length(file):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(file)],
                       capture_output=True, text=True)
    return float(r.stdout.strip() or 0)


def decode(file, count, start=0.0, every=None):
    """Frames from a recording, one after the other or 'every' so many seconds."""
    if every:
        found = [decode(file, 1, start=every * (i + .5)) for i in range(count)]
        return [f[0] for f in found if f]
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(file), "-frames:v", str(count),
                        "-vf", "scale=1920:1080", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True)
    n = len(r.stdout) // (1920 * 1080 * 3)
    return list(np.frombuffer(r.stdout[:n * 1920 * 1080 * 3], np.uint8).reshape(n, 1080, 1920, 3))


def pick_recordings(folder, most, seed):
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in (".mkv", ".mp4", ".avi"))
    if not files:
        raise SystemExit(f"No recordings in {folder}")
    return random.Random(seed).sample(files, min(most, len(files)))


# ---------------------------------------------------------------- the verdict

def table(model, results):
    """Returns (markdown, verdict)."""
    measures = ROWS[model]
    rows = list(dict.fromkeys(r[0] for r in results))
    mean = lambda row, k, m: float(np.mean([s[m] for r, which, s, _ in results if which == k and (row is None or r == row)]))
    out = [f"### {NAMES[model]}", ""]
    out += [f"- **{m}**: {MEASURES[m][0]}" for m in measures] + [""]
    out += ["| | " + " | ".join(f"{m} now | {m} new" for m in measures) + " | |", "|---|" + "---:|" * (2 * len(measures)) + "---|"]
    losses = []
    for row in rows + [None]:
        cells, worse = [], []
        for m in measures:
            old, new = mean(row, 0, m), mean(row, 1, m)
            _, up, loss = MEASURES[m]
            better_by = (new - old) if up else (old - new)
            limit = max(loss, .03 * abs(old)) if not up else loss
            if row is not None and better_by < -limit:
                worse.append(m)
            cells += [f"{old:.2f}", f"{new:.2f}"]
        name = row or "**average**"
        out.append(f"| {name} | " + " | ".join(cells) + " | " + ("**worse**" if worse else "") + " |")
        losses += [f"{row} ({m})" for m in worse]
    if model == "scaling":  # 1 = just enough to call it a real difference
        gain = (mean(None, 1, "picture") - mean(None, 0, "picture")) / .02
    else:
        gain = np.mean([1 - mean(None, 1, m) / max(mean(None, 0, m), 1e-6) for m in measures]) / .01
    if losses:
        verdict, text = "worse", "Clearly worse at: " + ", ".join(losses) + "."
    elif gain <= -1:
        verdict, text = "worse", "A little worse on average."
    elif gain >= 1:
        verdict, text = "better", "Better on these pictures, and not clearly worse at anything."
    else:
        verdict, text = "same", "No real difference on these pictures."
    return "\n".join(out + ["", f"**{text}**", ""]), verdict


def save_picture(folder, name, old, new, truth):
    """now | new | the truth, around the spot where the two differ most."""
    gap = gaussian_filter(np.abs(old.astype(np.float32) - new).mean(-1), 40)
    h, w = gap.shape
    ch, cw = min(h, 540), min(w, 640)
    y, x = np.unravel_index(np.argmax(gap), gap.shape)
    y, x = int(np.clip(y - ch // 2, 0, h - ch)), int(np.clip(x - cw // 2, 0, w - cw))
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{name.replace(' ', '-')}.png"
    Image.fromarray(np.hstack([p[y:y + ch, x:x + cw] for p in (old, new, truth)])).save(file)


def speed(exes):
    frames = [scenes.Scene("run", 5).at(t) for t in (0, 1)]
    runs = [[[float(v) for v in tool.run(e, "time", 1920, 1080, frames=frames).split()] for e in exes] for _ in range(3)]
    return np.min(runs, 0)  # [old or new][scaling, smooth]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(weights.MODELS), help="only this one (default: whichever changed)")
    p.add_argument("--old", default="origin/main", help="git version or weight file to compare with")
    p.add_argument("--new", help="git version or weight file to test (default: your working copy)")
    p.add_argument("--pr", type=int, help="test the weights of this pull request, on pictures nobody has seen")
    p.add_argument("--recordings", metavar="DIR", help="also test on recordings in this folder")
    p.add_argument("--device", choices=("gpu", "warp"), default="gpu", help="warp = no graphics card needed, but slow")
    p.add_argument("--seed", type=int, help="other made-up pictures than usual")
    p.add_argument("--clips", type=int, default=2, help="clips per kind of scene")
    p.add_argument("--pictures", type=Path, metavar="DIR", default=tool.BUILD / "pictures", help="where to save comparisons")
    p.add_argument("--summary", type=Path, help="also write the result to this file")
    a = p.parse_args()

    if a.pr:  # only fetched and read as numbers; nothing of it runs
        subprocess.run(["git", "fetch", "-q", "origin", f"pull/{a.pr}/head"], cwd=weights.ROOT, check=True)
        a.new = subprocess.run(["git", "rev-parse", "FETCH_HEAD"], cwd=weights.ROOT, capture_output=True, text=True,
                               check=True).stdout.strip()
        if a.seed is None:
            a.seed = random.SystemRandom().randrange(1, 1000)
    base = TEST_SEEDS + (a.seed or 0) * 10_000

    report, verdicts = [], []
    try:
        pairs = {m: (weights.read(m, a.old), weights.read(m, a.new)) for m in weights.MODELS if a.model in (None, m)}
    except weights.BadWeights as e:
        report, verdicts, pairs = [f"**These weights can't be used:** {e}", ""], ["worse"], {}
    same = lambda x, y: x[1] == y[1] and len(x[0]) == len(y[0]) and all(np.array_equal(i, j) for i, j in zip(x[0], y[0]))
    changed = {m: v for m, v in pairs.items() if a.model or not same(*v)}
    if pairs and not changed:
        report = ["The weights are the same as before, so there is nothing to compare.", ""]

    for m, (old, new) in changed.items():
        exes = [tool.build(m, *w) for w in (old, new)]
        print(f"testing {NAMES[m]}...", flush=True)
        files = pick_recordings(a.recordings, 8, a.seed) if a.recordings else []
        with ThreadPoolExecutor(max(2, min(6, (os.cpu_count() or 4) // 2))) as pool:
            if m == "scaling":
                items = scaling_pictures(base, 6 * a.clips, pool)
                if files:
                    items += scaling_recordings(files, 5, pool)
                results, made = run_scaling(exes, a.device, items, pool)
                gaps = [np.abs(x.astype(np.int16) - y).mean() for x, y in zip(*made)]
                for row in dict.fromkeys(i[0] for i in items):
                    i = max((i for i in range(len(items)) if items[i][0] == row), key=gaps.__getitem__)
                    save_picture(a.pictures, f"{m} {row}", made[0][i], made[1][i], items[i][2])
            else:
                jobs = [(k, partial(scenes.clip, k, base + i)) for i in range(a.clips) for k in scenes.GAMES + scenes.MENUS]
                pick = random.Random(a.seed)
                for f in files:
                    seconds = length(f)
                    jobs += [("your recordings", partial(recorded_clip, f, pick.uniform(.5, max(.6, seconds - 1)))) for _ in range(3)]
                results, worst = [], {}
                for r, (gap, pic) in pool.map(partial(compare_clip, exes, a.device), jobs):
                    results += r
                    if pic and gap > worst.get(pic[0], (0,))[0]:
                        worst[pic[0]] = (gap, pic)
                for row, (_, pic) in worst.items():
                    save_picture(a.pictures, f"{m} {row}", *pic[1:])
        text, verdict = table(m, results)
        report.append(text)
        verdicts.append(verdict)
        if a.device == "gpu":
            ms = speed(exes)[:, list(weights.MODELS).index(m)]
            report.append(f"GPU time per 1080p picture: {ms[0]:.2f} ms now, {ms[1]:.2f} ms new.\n")
        elif len(old[0]) != len(new[0]):
            report.append(f"It has {len(new[0])} layers instead of {len(old[0])}, so its speed needs checking on a real graphics card.\n")

    text = "\n".join(report)
    print("\n" + text)
    if changed:
        print(f"Pictures (now | new | truth): {a.pictures}")
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    sys.exit(1 if "worse" in verdicts else 0)


if __name__ == "__main__":
    main()
