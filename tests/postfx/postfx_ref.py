"""Reference implementation (numpy) of the camera bloom / glare post effect, Octane style.

The C++ CPU path and the GPU shaders implement exactly these steps; tests compare them.

Image arrays are (h, w, 4) float32, scene linear, row 0 = bottom (Blender order, irrelevant here).
Pixel centres are at integer coordinates.
"""
import math

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
BINOMIAL5 = np.array([1, 4, 6, 4, 1], np.float32) / 16.0
STREAK_TAPS = 3          # taps 0..3 per pass, step 4^pass (one-sided cascade)
PERP_TAPS = 4            # taps -4..4, spacing sigma/2


class Params:
    def __init__(self, **kw):
        self.cutoff = 0.0
        self.bloom_power = 5.0         # percent of the energy above cutoff spread as bloom
        self.glare_power = 0.0         # percent spread as glare
        self.glare_rays = 3            # number of lines through a light (each line = 2 spikes)
        self.glare_angle = 15.0        # degrees, 0 = vertical, +-90 = horizontal
        self.glare_blur = 0.001        # perpendicular softness, fraction of film size
        self.spectral_intensity = 0.0  # 0..1 colour separation along the spikes
        self.spectral_shift = 2.0      # 0..6 rotates which colour reaches furthest
        self.spread_start = 0.0005     # smallest bloom radius, fraction of film size
        self.spread_end = 0.25         # largest bloom radius / spike length, fraction of film size
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)


# ----------------------------------------------------------------------------- sampling helpers

def fetch(img, x, y, zero_outside):
    """img (h, w, c), x / y integer arrays -> (..., c)."""
    h, w = img.shape[:2]
    if zero_outside:
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        v = img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
        return np.where(inside[..., None], v, 0.0).astype(np.float32)
    return img[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]


def bilinear(img, px, py, zero_outside):
    x0 = np.floor(px)
    y0 = np.floor(py)
    fx = (px - x0).astype(np.float32)[..., None]
    fy = (py - y0).astype(np.float32)[..., None]
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    a = fetch(img, x0, y0, zero_outside)
    b = fetch(img, x0 + 1, y0, zero_outside)
    c = fetch(img, x0, y0 + 1, zero_outside)
    d = fetch(img, x0 + 1, y0 + 1, zero_outside)
    return ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy).astype(np.float32)


def grid(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return x.astype(np.float32), y.astype(np.float32)


# ----------------------------------------------------------------------------- steps

PFX_MAX = 65504.0


def source(img, cutoff):
    rgb = img[..., :3]
    with np.errstate(invalid="ignore"):
        rgb = np.where(rgb > 0.0, np.minimum(rgb, PFX_MAX), 0.0).astype(np.float32)
    lum = rgb @ LUMA
    scale = np.maximum(lum - cutoff, 0.0) / np.maximum(lum, 1e-6)
    s = np.zeros_like(img)
    s[..., :3] = rgb * scale[..., None]
    return s


def downsample(img):
    h, w = img.shape[:2]
    h2, w2 = (h + 1) // 2, (w + 1) // 2
    y, x = np.mgrid[0:h2, 0:w2]
    acc = 0
    for dy in (0, 1):
        for dx in (0, 1):
            acc = acc + fetch(img, 2 * x + dx, 2 * y + dy, False)
    return (acc * 0.25).astype(np.float32)


def blur5(img, axis):
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    acc = 0
    for i, wt in enumerate(BINOMIAL5):
        o = i - 2
        acc = acc + wt * (fetch(img, x + o, y, False) if axis == 0 else fetch(img, x, y + o, False))
    return acc.astype(np.float32)


def upsample_add(coarse, fine_blur, weight, size):
    h, w = size
    x, y = grid(h, w)
    up = bilinear(coarse, (x + 0.5) * 0.5 - 0.5, (y + 0.5) * 0.5 - 0.5, False)
    if fine_blur is None:
        return up
    return (up + weight * fine_blur).astype(np.float32)


def bloom_levels(w, h, film, p):
    r0 = max(p.spread_start * film, 0.5)
    r1 = max(p.spread_end * film, r0)
    kmax = max(int(math.floor(math.log2(max(min(w, h), 2)))) - 1, 0)
    k0 = min(max(int(math.floor(math.log2(r0) + 0.5)), 0), kmax)
    k1 = min(max(int(math.floor(math.log2(r1) + 0.5)), k0), kmax)
    return k0, k1


def bloom(s, film, p):
    h, w = s.shape[:2]
    k0, k1 = bloom_levels(w, h, film, p)
    weight = 1.0 / (k1 - k0 + 1)
    levels = [s]
    for _ in range(k1):
        levels.append(downsample(levels[-1]))
    blurred = {k: blur5(blur5(levels[k], 0), 1) for k in range(k0, k1 + 1)}
    acc = (weight * blurred[k1]).astype(np.float32)
    for k in range(k1 - 1, -1, -1):
        acc = upsample_add(acc, blurred.get(k), weight, levels[k].shape[:2])
    return acc


def spectral_lengths(length, p):
    phase = 2.0 * math.pi * p.spectral_shift / 6.0
    return [length * (1.0 + 0.5 * p.spectral_intensity * math.cos(phase + 2.0 * math.pi * c / 3.0))
            for c in range(3)]


def streak_passes(length_max):
    """Passes of the one-sided cascade: taps 0..3 at step 4^i cover offsets 0 .. 4^P - 1 exactly once
    (base-4 digits), so the kernel is exactly exp(-t / L) with no ripple. Long enough for ~6 L."""
    return min(max(int(math.ceil(math.log(max(6.0 * length_max, 1.0)) / math.log(4.0))), 1), 7)


def ray_dirs(p):
    out = []
    for l in range(p.glare_rays):
        t = math.radians(p.glare_angle) + l * math.pi / p.glare_rays
        out.append((math.sin(t), math.cos(t)))
    return out


def streak_pass(img, d, step, inv_len):
    """One pass of the one-sided cascade: taps j = 0..3 at j*step*d, weights exp(-j step / L_c),
    normalised per channel."""
    h, w = img.shape[:2]
    x, y = grid(h, w)
    acc = np.zeros_like(img)
    norm = np.zeros(3, np.float32)
    for j in range(STREAK_TAPS + 1):
        wt = np.exp(-j * step * np.asarray(inv_len, np.float32)).astype(np.float32)
        v = bilinear(img, x + j * step * d[0], y + j * step * d[1], True)
        acc[..., :3] += v[..., :3] * wt
        norm += wt
    acc[..., :3] /= norm
    return acc


def streak_norm(passes, inv_len):
    """Sum of the unnormalised one-sided kernel, per channel: prod_i sum_j exp(-j 4^i / L)."""
    n = np.ones(3, np.float32)
    for i in range(passes):
        n *= sum(np.exp(-j * float(4 ** i) * np.asarray(inv_len, np.float32)) for j in range(STREAK_TAPS + 1))
    return n.astype(np.float32)


def streak_line(s, d, passes, inv_len):
    """Two-sided exponential streak along d: (N (T+ + T-) - S) / (2 N - 1)."""
    tp = s
    tm = s
    for i in range(passes):
        tp = streak_pass(tp, d, float(4 ** i), inv_len)
        tm = streak_pass(tm, (-d[0], -d[1]), float(4 ** i), inv_len)
    n = streak_norm(passes, inv_len)
    out = np.zeros_like(s)
    out[..., :3] = (n * (tp[..., :3] + tm[..., :3]) - s[..., :3]) / (2.0 * n - 1.0)
    return out


def perp_blur(img, n, spacing):
    h, w = img.shape[:2]
    x, y = grid(h, w)
    acc = np.zeros_like(img)
    norm = 0.0
    for j in range(-PERP_TAPS, PERP_TAPS + 1):
        wt = math.exp(-0.5 * (j * 0.5) ** 2)
        acc += wt * bilinear(img, x + j * spacing * n[0], y + j * spacing * n[1], True)
        norm += wt
    return (acc / norm).astype(np.float32)


GLARE_LENGTH = 0.08      # spike decay length = GLARE_LENGTH * spread_end * film


def glare(s, film, p):
    length = max(GLARE_LENGTH * p.spread_end * film, 0.5)
    lens = spectral_lengths(length, p)
    inv_len = [1.0 / L for L in lens]
    passes = streak_passes(max(lens))
    sigma = p.glare_blur * film
    total = np.zeros_like(s)
    for d in ray_dirs(p):
        t = streak_line(s, d, passes, inv_len)
        if sigma > 0.3:
            t = perp_blur(t, (d[1], -d[0]), sigma * 0.5)
        total += t
    return (total / len(ray_dirs(p))).astype(np.float32)


def fractions(p):
    fb = min(max(p.bloom_power, 0.0) / 100.0, 1.0)
    fg = min(max(p.glare_power, 0.0) / 100.0, 1.0)
    if fb + fg > 1.0:
        k = 1.0 / (fb + fg)
        fb, fg = fb * k, fg * k
    return fb, fg


def apply(img, film, p):
    """Full effect. film = larger side of the camera frame in pixels of this image."""
    fb, fg = fractions(p)
    if fb <= 0 and fg <= 0:
        return img.copy()
    s = source(img, p.cutoff)
    out = img.copy()
    if fb > 0:
        out[..., :3] += fb * (bloom(s, film, p)[..., :3] - s[..., :3])
    if fg > 0:
        out[..., :3] += fg * (glare(s, film, p)[..., :3] - s[..., :3])
    out[..., :3] = np.maximum(out[..., :3], 0.0)
    return out


# ----------------------------------------------------------------------------- test image

def test_image(w=640, h=360):
    x, y = grid(h, w)
    img = np.zeros((h, w, 4), np.float32)
    img[..., 3] = 1.0
    base = 0.03 + 0.05 * (y / h)
    img[..., 0] = base * 0.9
    img[..., 1] = base
    img[..., 2] = base * 1.2
    # window (bright area)
    win = (x > 0.08 * w) & (x < 0.22 * w) & (y > 0.45 * h) & (y < 0.85 * h)
    img[win, :3] = (4.0, 4.0, 3.6)
    # grey card
    card = (x > 0.3 * w) & (x < 0.45 * w) & (y > 0.2 * h) & (y < 0.5 * h)
    img[card, :3] = 0.18
    # small lamps: (x, y, radius px, rgb)
    lamps = [(0.6, 0.7, 1.5, (400.0, 380.0, 330.0)), (0.75, 0.4, 2.5, (60.0, 25.0, 6.0)),
             (0.88, 0.75, 1.0, (50.0, 120.0, 400.0)), (0.55, 0.25, 4.0, (8.0, 8.0, 8.0))]
    for lx, ly, r, c in lamps:
        m = (x - lx * w) ** 2 + (y - ly * h) ** 2 <= r * r
        img[m, :3] = c
    return img
