"""Made-up moving scenes that know exactly what lies between two frames.

Scene(kind, seed).at(t) draws the picture at any time; t counts video frames.
"""
import numpy as np
from PIL import Image, ImageDraw

from pictures import color, draw_text, jpeg, noise, picture

W, H = 1920, 1080
GAMES = ("run", "turn", "pan", "fast", "fence", "sparks", "zoom")
MENUS = ("tiles", "list", "grid", "page", "sheet")
STILL = 8  # menus stand still for this many frames before they move

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


def mirrored(a):
    """Repeats without a seam."""
    a = np.asarray(a, np.float32)
    a = np.concatenate([a, a[:, ::-1]], 1)
    return np.concatenate([a, a[::-1]], 0)


def sample(tex, x, y):
    h, w = tex.shape[:2]
    x, y = x % w, y % h
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0, y0 = x0 % w, y0 % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    return (tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) + (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy


def window(x0, y0, x1, y1):
    """The part of the picture inside this box."""
    return np.s_[int(np.clip(y0, 0, H)):int(np.clip(y1, 0, H)), int(np.clip(x0, 0, W)):int(np.clip(x1, 0, W))]


def paint(c, at, mask, tex):
    c[at] = c[at] * (1 - mask[..., None]) + tex * mask[..., None]


def blob(c, tex, cx, cy, size, bumps):
    """A textured thing with an uneven edge."""
    at = window(cx - size * 1.4 - 1, cy - size * 1.4 - 1, cx + size * 1.4 + 2, cy + size * 1.4 + 2)
    dx, dy = xx[at] - cx, yy[at] - cy
    a = np.arctan2(dy, dx)
    edge = size * (1 + .25 * np.sin(3 * a + bumps) + .12 * np.sin(7 * a + bumps * 2))
    paint(c, at, np.clip(edge - np.hypot(dx, dy) + .5, 0, 1), sample(tex, dx + 900, dy + 900))


def limb(c, tex, x0, y0, x1, y1, r, offset):
    at = window(min(x0, x1) - r - 1, min(y0, y1) - r - 1, max(x0, x1) + r + 2, max(y0, y1) + r + 2)
    dx, dy, px, py = x1 - x0, y1 - y0, xx[at] - x0, yy[at] - y0
    n = np.hypot(dx, dy)
    u = np.clip((px * dx + py * dy) / (n * n), 0, 1)
    mask = np.clip(r - np.hypot(px - u * dx, py - u * dy) + .5, 0, 1)
    paint(c, at, mask, sample(tex, (px * dx + py * dy) / n + offset, (px * dy - py * dx) / n + offset) * .8 + 20)


class Scene:
    def __init__(self, kind, seed):
        self.kind = kind
        r = self.r = np.random.default_rng([seed, (GAMES + MENUS).index(kind)])
        self.pictures = [picture(int(r.integers(1 << 40))) for _ in range(2 if kind in GAMES else 3)]
        if kind in GAMES:
            self.back = mirrored(self.pictures[0])
            self.front = mirrored(self.pictures[1])
            self.rough = [mirrored(noise(r, 1024, 3, 9) * r.uniform(150, 255, 3)) for _ in range(2)]
            self.speed, self.way = r.uniform(.7, 1.3), r.choice([-1, 1])
            self.spot = r.uniform(-1, 1, (16, 3))
            self.hud = self.make_hud()
        else:
            self.make_menu()

    def at(self, t):
        """The clean picture, height x width x 3, 0 to 255."""
        c = self.menu(t) if self.kind in MENUS else self.game(t)
        return np.clip(c + .5, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------ games

    def make_hud(self):
        im = Image.new("RGBA", (W, H))
        d, r = ImageDraw.Draw(im), self.r
        for x, y in ((40, 30), (1500, 1000), (60, 990)):
            draw_text(r, d, (x, y), int(r.integers(28, 44)), fill=(255, 255, 255, 255), stroke_width=2,
                      stroke_fill=(0, 0, 0, 255))
        d.rectangle((40, 90, 340, 106), fill=color(r) + (255,), outline=(0, 0, 0, 255))
        d.ellipse((1690, 40, 1880, 230), fill=(20, 30, 40, 170), outline=(255, 255, 255, 255), width=3)
        a = np.asarray(im, np.float32)
        return a[..., :3], a[..., 3:] / 255

    def game(self, t):
        s, spot = self.speed * self.way, self.spot
        if self.kind in ("run", "turn"):
            c = self.world(t, (30 if self.kind == "run" else 75) * s)
            self.hero(c, t, 960 + 3 * t * s, .4 if self.kind == "run" else .7)
        elif self.kind == "pan":
            c = sample(self.back, xx + 300 + 18 * s * t, yy + 200 + 3 * t)
            blob(c, self.rough[0], 900 + 14 * s * t, 560 - 6 * t, 150, 1)
            blob(c, self.front, 1350 - 22 * s * t, 760, 90, 2)
        elif self.kind == "fast":
            c = sample(self.back, xx + 300 + 74 * s * t, yy + 300 - 10 * t)
            blob(c, self.rough[1], 960 + 5 * t, 600, 170, 3)
            blob(c, self.front, 960 + 60 * s * (t - 3), 380 + 30 * t, 70, 4)
        elif self.kind == "fence":  # thin bars in front of a moving background
            c = sample(self.back, xx + 300 + 26 * s * t, yy + 300)
            for i in range(17):
                x = 122 * i + 4 * s * t
                at = window(x - 7, 0, x + 8, H)
                paint(c, at, np.clip(5 - np.abs(xx[at] - x) + .5, 0, 1), np.array([40, 44, 50], np.float32))
            self.hero(c, t, 960, .5)
        elif self.kind == "sparks":  # small things flying apart
            c = sample(self.back, xx + 700, yy + 600)
            for k, (a, b, size) in enumerate(spot):
                far = 60 + 45 * k + 32 * self.speed * t
                blob(c, self.front if k % 2 else self.rough[0], 960 + np.cos(a * 3.1) * far * 1.4,
                     540 + np.sin(a * 3.1) * far, 20 + 8 * size, k + b)
        else:  # zoom
            k, a = 1 - .03 * s * t, .012 * t * self.way
            dx, dy = (xx - W / 2) * k, (yy - H / 2) * k
            c = sample(self.back, dx * np.cos(a) - dy * np.sin(a) + 1500, dx * np.sin(a) + dy * np.cos(a) + 1200)
            blob(c, self.front, 960, 700 + 2 * np.sin(t), 130, 5)
        return c * (1 - self.hud[1]) + self.hud[0] * self.hud[1]

    def world(self, t, v):
        """Far hills, a road that rushes by near the camera, posts."""
        c = np.empty((H, W, 3), np.float32)
        c[:600] = sample(self.back, xx[:600] + 400 + v * .5 * t, yy[:600] * 1.1 + 300)
        d = np.clip((yy[600:] - 560) / 520, .02, 1)
        c[600:] = sample(self.rough[0] * .7, (xx[600:] - 960) / (d * 1.6 + .25) + v * 1.1 * t + 3000, 260 / d)
        for i in range(7):
            x = (i * 420 - v * .9 * t) % 2940 - 300
            at = window(x - 26, 259, x + 27, 762)
            mask = np.clip(24 - np.abs(xx[at] - x) + .5, 0, 1) * np.clip(yy[at] - 260, 0, 1) * np.clip(760 - yy[at], 0, 1)
            paint(c, at, mask, sample(self.front, xx[at] - x + 200, yy[at]))
        return c

    def hero(self, c, t, x, pace, y=560):
        s, k = np.sin(t * pace), np.cos(t * pace)
        a, b = self.rough[1], self.front
        limb(c, a, x, y + 90, x - 60 * s, y + 250, 26, 300)  # legs
        limb(c, b, x, y + 90, x + 60 * s, y + 250, 26, 500)
        limb(c, b, x - 10, y - 70, x + 90 * s, y + 60 + 20 * k, 20, 700)  # far arm
        limb(c, a, x, y - 80, x, y + 80, 52, 100)  # body
        limb(c, b, x, y - 140, x + 1, y - 135, 40, 900)  # head
        limb(c, a, x + 10, y - 70, x - 100 * s, y + 55 - 20 * k, 20, 1100)  # near arm

    # ------------------------------------------------------------ menus

    def make_menu(self):
        r, kind = self.r, self.kind
        dark = r.random() < .65
        back = tuple(int(v) for v in (r.integers(10, 60, 3) if dark else r.integers(190, 245, 3)))
        ink = (235,) * 3 if dark else (40,) * 3
        self.up = kind in ("list", "grid")
        size = (W, H * 3) if self.up else (W * 3, H)
        im = Image.new("RGB", size, back)
        d = ImageDraw.Draw(im)
        side, gap, corner = int(r.integers(180, 460)), int(r.integers(8, 40)), int(r.integers(0, 30))
        top = int(r.integers(150, 560))

        def tile(x, y):
            p = self.pictures[r.integers(len(self.pictures))]
            n = int(min(side * r.uniform(.6, 2), p.width))
            i, j = (int(v) for v in r.integers(0, p.width - n + 1, 2))
            mask = Image.new("L", (side, side))
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, side - 1, side - 1), corner, fill=255)
            im.paste(p.crop((i, j, i + n, j + n)).resize((side, side), Image.BILINEAR), (x, y), mask)

        if kind == "list":
            for y in range(0, size[1], int(r.integers(50, 90))):
                draw_text(r, d, (int(r.integers(150, 300)), y), int(r.integers(22, 46)), fill=ink)
                draw_text(r, d, (int(r.integers(900, 1500)), y), int(r.integers(22, 46)), fill=ink)
        elif kind == "grid":
            for y in range(0, size[1], side + gap):
                for x in range(200, 1700, side + gap):
                    tile(x, y)
        else:
            for x in range(0, size[0], side + gap):
                tile(x, top)
            for x in range(40, size[0], int(r.integers(200, 500))):
                draw_text(r, d, (x, top - 70 if r.random() < .5 else top + side + 40), int(r.integers(20, 48)), fill=ink)
        self.canvas = np.asarray(im, np.float32)

        # What stays where it is: the highlight, titles, a bar.
        over = Image.new("RGBA", (W, H))
        d = ImageDraw.Draw(over)
        if kind in ("tiles", "list", "grid"):
            x, y, q = int(r.integers(100, 1300)), top - 12, side + 24
            d.rounded_rectangle((x, y, x + q, y + q), corner + 8, outline=color(r) + (255,), width=int(r.integers(4, 12)))
            for _ in range(4):
                draw_text(r, d, (int(r.integers(40, 1500)), int(r.choice([30, 60, 980, 1010]))),
                          int(r.integers(22, 50)), fill=ink + (255,))
        a = np.asarray(over, np.float32)
        self.over = a[..., :3], a[..., 3:] / 255
        self.slide = r.choice([r.uniform(6, 25), r.uniform(20, 60), r.uniform(50, 85)]) * r.choice([-1, 1])

    def menu(self, t):
        moved = self.slide * max(0.0, t - STILL)
        room = (self.canvas.shape[0] - H) if self.up else (self.canvas.shape[1] - W)
        if self.kind == "sheet":  # a panel comes up over the page
            c = self.canvas[:, :W] * (1 - .01 * min(t, 10))
            y = int(round(H - min(abs(moved) * 3, H * .85)))
            c[y:] = self.canvas[:H - y, W:2 * W] * .7 + 40
            return c
        q = int(round(np.clip(room / 2 + moved, 0, room)))
        c = self.canvas[q:q + H] if self.up else self.canvas[:, q:q + W]
        return c * (1 - self.over[1]) + self.over[0] * self.over[1]


def clip(kind, seed, scored=3):
    """(frames the app gets, how many pairs to skip, the true pictures in between)"""
    s = Scene(kind, seed)
    first = STILL if kind in MENUS else 0
    still = np.asarray(jpeg(Image.fromarray(s.at(0)))) if first else None
    count = first + 3 + scored
    shown = [still] * first + [np.asarray(jpeg(Image.fromarray(s.at(t)))) for t in range(first, count)]
    return shown, count - 1 - scored, [s.at(t + .5) for t in range(count - 1 - scored, count - 1)]


def video(kind, seed, frames):
    """The same with every in-between frame as well, for training."""
    s = Scene(kind, seed)
    for i in range(frames * 2 - 1):
        yield np.asarray(jpeg(Image.fromarray(s.at(i / 2))))
