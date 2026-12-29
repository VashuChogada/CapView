"""Trains the AI scaling network on made-up pictures.

    python training/train_scaling.py                      a fresh network, about 2 hours
    python training/train_scaling.py --continue --minutes 20    improve the current one

It runs on the processor, so it needs no graphics card.

The network sees brightness and where each pixel sits in the JPEG blocks. It has
3x3 layers of 16 channels and predicts what to add to a plain 2x enlargement.
The result goes into src/neural_weights.h; test it with score.py.
"""
import argparse
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // 2)))
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import weights
from pictures import damage, luma, picture

CHANNELS, SLOPE = 16, .1  # the shader has room for 16 channels and leaks 0.1
PATCH = 40  # of the damaged picture
SAMPLES = weights.ROOT / "build" / "training"
GRID = np.cos(2 * np.pi * (np.arange(8) + .5) / 8).astype(np.float32)


# ---------------------------------------------------------------- samples

def samples(seed):
    """Patches of one picture: damaged, clean, and where they sit in the 8x8 JPEG grid."""
    clean = picture(seed)
    r = np.random.default_rng([seed, 1])
    big, X, Y, P = np.rint(luma(clean)).astype(np.uint8), [], [], []
    for _ in range(2):
        small = np.rint(luma(damage(clean, r))).astype(np.uint8)
        for _ in range(30):
            for _ in range(6):  # prefer patches with something in them
                x, y = r.integers(0, small.shape[0] - PATCH, 2)
                patch = small[y:y + PATCH, x:x + PATCH]
                if patch.std() > 9 or r.random() < .08:
                    break
            X.append(patch)
            Y.append(big[2 * y:2 * (y + PATCH), 2 * x:2 * (x + PATCH)])
            P.append((x & 7, y & 7))
    return np.array(X), np.array(Y), np.array(P, np.uint8)


def make_samples(count, first):
    file = SAMPLES / f"pictures_{count}_{first}.npz"
    if not file.exists():
        print(f"drawing {count} pictures...", flush=True)
        SAMPLES.mkdir(parents=True, exist_ok=True)
        with Pool(max(1, (os.cpu_count() or 4) // 2)) as pool:
            parts = pool.map(samples, range(first, first + count), chunksize=2)
        np.savez(file, **{k: np.concatenate([p[i] for p in parts]) for i, k in enumerate("XYP")})
    d = np.load(file)
    return d["X"], d["Y"], d["P"]


# ---------------------------------------------------------------- the network

def inputs(x, p):
    n, h, w = x.shape
    a = np.empty((n, h, w, 3), np.float32)
    a[..., 0] = x / 255. - .5
    a[..., 1] = GRID[(p[:, 0:1] + np.arange(w)) & 7][:, None, :]
    a[..., 2] = GRID[(p[:, 1:2] + np.arange(h)) & 7][:, :, None]
    return a


def enlarged(x, trim):
    """Plain 2x enlargement. Channels are the four quarters of a pixel."""
    x = x.astype(np.float32) / 255
    h, w = x.shape[1:]
    at = lambda dy, dx: x[:, trim + dy:h - trim + dy, trim + dx:w - trim + dx]
    return np.stack([.5625 * at(0, 0) + .1875 * (at(0, dx) + at(dy, 0)) + .0625 * at(dy, dx)
                     for dy in (-1, 1) for dx in (-1, 1)], -1)


def wanted(y, trim):
    t = trim * 2
    y = y[:, t:y.shape[1] - t, t:y.shape[2] - t].astype(np.float32) / 255
    return np.stack([y[:, i::2, j::2] for i in (0, 1) for j in (0, 1)], -1)


def forward(a, layers, keep=None):
    """Each 3x3 layer makes the picture one pixel smaller on every side."""
    for i, (w, b) in enumerate(layers):
        v = sliding_window_view(a, (3, 3), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3)
        size = v.shape[:3]
        taps = v.reshape(-1, 9 * a.shape[3])
        z = taps @ w.reshape(taps.shape[1], -1) + b
        if keep is not None:
            keep.append((taps, size, a.shape, z))
        a = (z if i == len(layers) - 1 else np.where(z > 0, z, SLOPE * z)).reshape(*size, -1)
    return a


def backward(g, keep, layers):
    grads = [None] * len(layers)
    g = g.reshape(-1, g.shape[-1])
    for i in reversed(range(len(layers))):
        taps, (n, h, k), shape, z = keep[i]
        if i < len(layers) - 1:
            g = np.where(z > 0, g, SLOPE * g)
        w = layers[i][0]
        grads[i] = (taps.T @ g).reshape(w.shape), g.sum(0)
        if i:
            q = (g @ w.reshape(taps.shape[1], -1).T).reshape(n, h, k, 3, 3, shape[3])
            back = np.zeros(shape, np.float32)
            for y in range(3):
                for x in range(3):
                    back[:, y:y + h, x:x + k] += q[:, :, :, y, x]
            g = back.reshape(-1, shape[3])
    return grads


def fresh(layers, r):
    dims = [3] + [CHANNELS] * (layers - 1) + [4]
    net = [(r.normal(0, np.sqrt(2 / (9 * a)), (9, a, b)).astype(np.float32), np.zeros(b, np.float32))
           for a, b in zip(dims, dims[1:])]
    net[-1] = net[-1][0] * .1, net[-1][1]
    return net


def quality(layers, X, Y, P):
    """dB on pictures it isn't trained on."""
    trim, e = len(layers), []
    for i in range(0, len(X), 250):
        s = np.s_[i:i + 250]
        o = enlarged(X[s], trim) + forward(inputs(X[s], P[s]), layers)
        e.append(((np.clip(o, 0, 1) - wanted(Y[s], trim)) ** 2).mean((1, 2, 3)))
    return 10 * np.log10(1 / np.concatenate(e).mean())


def flipped(x, y, p, r):
    """Mirrors, turns or inverts a batch, and moves the JPEG grid along."""
    p = p.copy()
    if r.random() < .5:
        x, y = x[:, :, ::-1], y[:, :, ::-1]
        p[:, 0] = -(p[:, 0].astype(int) + PATCH) % 8
    if r.random() < .5:
        x, y = x[:, ::-1], y[:, ::-1]
        p[:, 1] = -(p[:, 1].astype(int) + PATCH) % 8
    if r.random() < .5:
        x, y, p = x.transpose(0, 2, 1), y.transpose(0, 2, 1), p[:, ::-1]
    if r.random() < .3:
        x, y = 255 - x, 255 - y
    return x, y, p


def train(net, data, test, minutes, rate, batch, r, basics):
    X, Y, P = data
    trim = len(net)
    flat = [a for layer in net for a in layer]  # changed in place below
    m, v, avg = [np.zeros_like(a) for a in flat], [np.zeros_like(a) for a in flat], [a.copy() for a in flat]
    average = lambda: list(zip(avg[::2], avg[1::2]))
    start = report = time.time()
    step = 0
    while (done := (time.time() - start) / (minutes * 60)) < 1:
        k = r.integers(0, len(X), batch)
        x, y, p = flipped(X[k], Y[k], P[k], r)
        keep = []
        e = enlarged(x, trim) + forward(inputs(x, p), net, keep) - wanted(y, trim)
        if basics and done < .35:
            g = e * 30  # squared error learns the basics much faster
        else:  # small errors count too, and so do differences between neighbours, which keeps edges crisp
            g = e / np.sqrt(e * e + 1e-4)
            for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)):
                q = e[..., i] - e[..., j]
                q = .7 * q / np.sqrt(q * q + 1e-4)
                g[..., i] += q
                g[..., j] -= q
        grads = [a for layer in backward((g * 4 / e.size).astype(np.float32), keep, net) for a in layer]
        step += 1
        size = np.sqrt(sum(float((a * a).sum()) for a in grads))
        speed = rate * min(1, step / 200) * (.5 + .5 * np.cos(np.pi * done)) + 1e-5
        for a, g, m_, v_, s in zip(flat, grads, m, v, avg):  # Adam
            g = g * min(1, 1 / (size + 1e-9))
            m_ += .1 * (g - m_)
            v_ += .001 * (g * g - v_)
            a -= speed * (m_ / (1 - .9 ** step)) / (np.sqrt(v_ / (1 - .999 ** step)) + 1e-8)
            s += (1 if step <= 300 else max(.001, 1 / step)) * (a - s)
        if time.time() - report > max(20, minutes * 3):
            report = time.time()
            print(f"{(report - start) / 60:6.1f} min  step {step}  {quality(average(), *test):.3f} dB", flush=True)
    return average()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=float, default=120)
    p.add_argument("--layers", type=int, help="2 to 10; more is slower to run (default: as many as now)")
    p.add_argument("--continue", dest="resume", action="store_true", help="start from the current weights")
    p.add_argument("--pictures", type=int, default=1500, help="how many to draw and learn from")
    p.add_argument("--rate", type=float, help="learning rate (default 0.002, or 0.0003 with --continue)")
    p.add_argument("--batch", type=int, default=32, help="patches per step")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    r = np.random.default_rng(a.seed)
    current = weights.scaling_layers(weights.read("scaling")[0])
    if a.resume and a.layers not in (None, len(current)):
        p.error("--continue keeps the current number of layers")
    net = [(w.copy(), b.copy()) for w, b in current] if a.resume else fresh(a.layers or len(current), r)
    data, test = make_samples(a.pictures, a.seed * 100_000), make_samples(40, 50_000_000)
    print(f"before: {quality(net, *test):.3f} dB, the current model: {quality(current, *test):.3f} dB", flush=True)
    net = train(net, data, test, a.minutes, a.rate or (3e-4 if a.resume else 2e-3), a.batch, r, not a.resume)
    print(f"after: {quality(net, *test):.3f} dB")
    weights.save("scaling", weights.scaling_data(net))


if __name__ == "__main__":
    main()
