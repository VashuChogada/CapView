"""Made-up game-like pictures, and what a USB capture card does to them."""
import io
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORDS = ("SCORE LIVES LEVEL 1234567890 HP MP Press A Start Continue Options New Game Boss Coins x99 Lv.45 "
         "The hero returns Attack Magic Items Map Save").split()
SYMBOL_FONTS = ("symbol", "wing", "webd", "icon", "mdl2", "holo", "emoji", "marlett", "seguisym")
KINDS = ("mixed", "text", "texture", "pixel art")


@lru_cache(None)
def fonts():
    folder = Path(os.environ["WINDIR"]) / "Fonts" if "WINDIR" in os.environ else Path("/usr/share/fonts")
    found = sorted(f for f in folder.rglob("*.ttf") if not any(k in f.name.lower() for k in SYMBOL_FONTS))
    if not found:
        raise SystemExit(f"No fonts in {folder}")
    return found


def draw_text(r, d, xy, size, **how):
    try:
        font = ImageFont.truetype(str(fonts()[r.integers(len(fonts()))]), size)
        d.text(xy, " ".join(r.choice(WORDS, int(r.integers(1, 5)))), font=font, **how)
    except OSError:
        pass  # a font that can't be drawn


def noise(r, n, lo, hi, channels=3):
    """Clouds: random dots enlarged from 2^lo to 2^hi across, added up. About 0 to 1."""
    total, sum_ = 0.0, np.zeros((n, n, channels), np.float32)
    strength = 1.0
    for o in range(lo, hi):
        k = 2 ** o + 1
        dots = r.random((k, k, channels)).astype(np.float32)
        sum_ += strength * np.dstack([np.asarray(Image.fromarray(dots[..., c]).resize((n, n), Image.BICUBIC))
                                      for c in range(channels)])
        total += strength
        strength *= r.uniform(.45, .95)
    return sum_ / total


def color(r):
    if r.random() < .2:
        return (int(r.integers(0, 256)),) * 3
    return tuple(int(v) for v in r.integers(0, 256, 3))


def shape(r, d, n, scale=1.0):
    fill, edge = color(r), color(r)
    width = int(r.integers(0, 14) * scale) if r.random() < .7 else 0
    if r.random() < .4:
        edge = (int(r.integers(0, 30)),) * 3  # cartoon outlines
    x, y = (int(v) for v in r.integers(-100, n, 2))
    s = float(np.exp(r.uniform(np.log(14), np.log(700)))) * scale
    kind = r.integers(0, 6)
    if kind == 0:
        d.ellipse((x, y, x + s, y + s * r.uniform(.3, 1.6)), fill=fill, outline=edge, width=width)
    elif kind == 1:
        d.rectangle((x, y, x + s, y + s * r.uniform(.2, 1.6)), fill=fill, outline=edge, width=width)
    elif kind == 2:
        d.rounded_rectangle((x, y, x + s + 20, y + s * r.uniform(.3, 1.) + 20), s / 8, fill, edge, width)
    elif kind == 3:
        m = int(r.integers(3, 9))
        a, q = np.sort(r.uniform(0, 2 * np.pi, m)), s * r.uniform(.4, 1, m)
        points = [(x + q[i] * np.cos(a[i]), y + q[i] * np.sin(a[i])) for i in range(m)]
        d.polygon(points, fill=fill)
        if width:
            d.line(points + points[:1], fill=edge, width=width, joint="curve")
    elif kind == 4:  # hair, grass, cables
        lean = r.uniform(0, 2 * np.pi)
        for _ in range(int(r.integers(3, 30))):
            t, a, bend = np.linspace(0, 1, 12), lean + r.normal(0, .25), r.normal(0, s * .25)
            px = x + r.normal(0, s * .3) + t * s * np.cos(a) - bend * t * t * np.sin(a)
            py = y + r.normal(0, s * .3) + t * s * np.sin(a) + bend * t * t * np.cos(a)
            tone = tuple(int(np.clip(v + r.integers(-40, 41), 0, 255)) for v in fill)
            d.line(list(zip(px, py)), fill=tone, width=int(r.integers(1, 9)), joint="curve")
    else:
        draw_text(r, d, (x, y), int(np.exp(r.uniform(np.log(26), np.log(170)))), fill=fill,
                  stroke_width=int(r.integers(0, 7)), stroke_fill=edge)


def add_texture(r, im, n, most=3.5, least=.5):
    """Rock, cloth or leaves showing through random masks."""
    t = (noise(r, n, int(r.integers(3, 6)), int(r.integers(8, 12)), 1)[..., 0] - .5) * r.uniform(least, most)
    m = noise(r, n, 1, 4, 1)[..., 0]
    t *= np.clip((m - np.quantile(m, r.uniform(.3, .85))) * r.uniform(6, 200), 0, 1)
    a = np.asarray(im, np.float32)
    a = a * (1 + t[..., None] * .8) + t[..., None] * 25
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def add_pixel_art(r, im, n):
    k, q = int(r.choice([8, 12, 16])), int(r.integers(16, 50))
    tile = Image.fromarray(r.integers(0, 256, (q, q, 3), np.uint8)).quantize(int(r.integers(3, 14))).convert("RGB")
    im.paste(tile.resize((q * k, q * k), Image.NEAREST), tuple(int(v) for v in r.integers(0, n - 200, 2)))


def picture(seed, size=1024, kind="mixed"):
    """Drawn at twice the size, then averaged down, so edges are as clean as they get."""
    r, n = np.random.default_rng(seed), size * 2
    g = noise(r, n, 0, int(r.integers(2, 5)))
    base = (g - g.min()) / (np.ptp(g) + 1e-6) * np.array(color(r), np.float32) + np.array(color(r), np.float32) * .4
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(int(r.integers(8, 70)) if kind == "mixed" else 8):
        shape(r, d, n)
    for _ in range(5 if kind == "texture" else int(r.integers(1, 5)) if kind == "mixed" else 1):
        im = add_texture(r, im, n, least=1.5 if kind == "texture" else .5)
    d = ImageDraw.Draw(im)
    for _ in range(int(r.integers(2, 14)) if kind == "mixed" else 0):
        shape(r, d, n, .5)
    if kind == "text":
        for _ in range(45):
            light = r.random() < .6
            draw_text(r, d, tuple(int(v) for v in r.integers(-50, n - 100, 2)), int(r.integers(36, 110)),
                      fill=(250,) * 3 if light else color(r), stroke_width=int(r.integers(2, 7)),
                      stroke_fill=(10,) * 3 if light else color(r))
    for _ in range(9 if kind == "pixel art" else int(kind == "mixed" and r.random() < .3)):
        add_pixel_art(r, im, n)
    if kind == "mixed" and r.random() < .5:
        cut = int(n * .11)
        im = im.rotate(r.uniform(-12, 12), Image.BICUBIC).crop((cut, cut, n - cut, n - cut)).resize((n, n), Image.LANCZOS)
    return im.resize((size, size), Image.BOX)


def jpeg(im, quality=75):
    """What USB 2.0 capture cards send: JPEG with half the color detail."""
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality, subsampling="4:2:2")
    return Image.open(b).convert("RGB")


def damage(im, r):
    """A clean picture -> what the card hands over, at half the size."""
    n = im.width // 2
    small = im.resize((n, n), Image.BOX if r.random() < .6 else Image.BICUBIC)
    if r.random() < .45:  # the console itself rendered below 1080p
        k = int(n * r.uniform(.62, .95))
        small = im.resize((k, k), Image.BOX).resize((n, n), Image.BILINEAR if r.random() < .6 else Image.BICUBIC)
    if r.random() < .6:  # the card's own sharpening, with halos
        small = small.filter(ImageFilter.UnsharpMask(r.uniform(.6, 1.6), int(r.uniform(20, 110)), 0))
    if r.random() < .88:
        small = jpeg(small, 75 if r.random() < .65 else int(r.uniform(55, 93)))
    return small


def luma(a):
    return np.asarray(a, np.float32)[..., :3] @ np.array([.299, .587, .114], np.float32)
