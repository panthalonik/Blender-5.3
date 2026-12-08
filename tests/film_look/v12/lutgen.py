"""Film Look - LUT and OCIO config generation.

Pure Python + numpy + PyOpenColorIO (all bundled with Blender 5.x).
Usable both inside Blender (from the add-on) and as a standalone module.

View transform pipeline (scene linear Rec.709 in, sRGB display code values out):
  1. gamut compression        (OCIO built-in ACES gamut compressor, optional)
  2. exposure                 (MatrixTransform; "balanced"/"neutral" modes level mid grey; the common part
                              of the per-channel exposure, so greys stay neutral through the shoulder)
  3. log2 shaper              (AllocationTransform lg2)
  4. highlight preconditioner (shared 3D LUT: hue-preserving shoulder that reaches full white at the
                              white clip, + path to white, optional)
  5. film response curve      (per-film 1D LUT, measured DoRF curve per channel, with the per-channel
                              exposure offsets eased out towards white)
Live looks (contrast / saturation / fade / crossover) are applied by Blender before the view.
"""
import itertools
import json
import os
import shutil

import numpy as np

LG2_MIN = -15.0   # 2^-15 ~ 0.00003 (deep black)
LG2_MAX = 6.0     # 2^6 = 64 (far past the shoulder)
LUT_SIZE = 4096
CUBE_SIZE = 49
LUT_DIR = "film_look"
FAMILY = "Film Look"
VIEW_PREFIX = "Film / "   # no ":" "," or "|": OCIO uses them as separators in look strings
MARKER = "# Film Look add-on: generated config"
PRECOND_FILE = "film_highlights.cube"

MID_GREY = 0.18
MID_TARGET = 0.46   # where AgX / Standard put scene middle grey on an sRGB display
LUMA = np.array([0.2126, 0.7152, 0.0722])

MODES = ("balanced", "original", "neutral")
MODE_SUFFIX = {"balanced": "", "original": " (raw)", "neutral": " (neutral)"}

# ACES 1.3 reference gamut compressor parameters (limits C/M/Y, thresholds C/M/Y, power)
GAMUT_PARAMS = [1.147, 1.264, 1.312, 0.815, 0.803, 0.880, 1.2]

# Live look steps
CONTRAST = {-1: 0.88, 0: 1.0, 1: 1.12, 2: 1.25}
SATURATION = {-1: 0.85, 0: 1.0, 1: 1.15, 2: 1.3}
FADE = {0: 0.0, 1: 0.0035, 2: 0.0110}      # scene-linear black lift (about +4% / +9% on display)
CROSSOVER = {0: 0.0, 1: 0.04, 2: 0.08}      # R/B contrast split: cool shadows, warm highlights
WHITE_CLIP_DEFAULT = 3.0   # stops above display white where the shoulder reaches full white (0 = never)
WHITE_CLIP_MAX = 5.0       # the log2 domain ends at LG2_MAX = 6 stops

LOOK_RANGES = {"contrast": CONTRAST, "saturation": SATURATION, "fade": FADE, "crossover": CROSSOVER}


# ----------------------------------------------------------------------------- data

def load_catalog(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "film_curves.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["films"]


def film_channels(film, neutral=False):
    """Return 3 curves (R, G, B), each sampled on a uniform 0..1 grid."""
    c = film["curves"]
    if "M" in c:
        r = g = b = np.asarray(c["M"], float)
    else:
        r, g, b = (np.asarray(c[k], float) for k in "RGB")
    if neutral:
        avg = (r + g + b) / 3.0
        r = g = b = avg
    return r, g, b


def _curve(curve, x):
    grid = np.linspace(0.0, 1.0, len(curve))
    return np.interp(np.clip(np.asarray(x, float), 0.0, 1.0), grid, curve)


def _solve_exposure(curve, target=MID_TARGET):
    """Exposure (stops) so that scene middle grey lands on `target` for this curve."""
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _curve(curve, MID_GREY * 2.0 ** mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def channel_exposures(film, mode):
    """Per-channel exposure offsets (stops).
    original: raw curves exactly as measured (brightness and colour cast of the film)
    balanced: each channel exposed so middle grey hits MID_TARGET - keeps each channel's contrast
              shape (film character) but removes the cast and levels brightness
    neutral:  one averaged curve for all channels, brightness levelled"""
    r, g, b = film_channels(film, neutral=(mode == "neutral"))
    if mode == "original":
        return (0.0, 0.0, 0.0)
    if mode == "neutral":
        e = _solve_exposure(r)
        return (e, e, e)
    return tuple(_solve_exposure(c) for c in (r, g, b))


# ----------------------------------------------------------------------------- tone / highlights

def knee(strength):
    """Where the shoulder starts (linear, 1.0 = display white).
    0..1 as in v1.1 (1.0 down to 0.4), 1..2 is the strong range (down to 0.2), for an Octane-like
    highlight compression that starts already in the upper midtones."""
    s = min(max(float(strength), 0.0), 2.0)
    return 1.0 - 0.6 * s if s <= 1.0 else 0.4 - 0.2 * (s - 1.0)


def white_level(white_clip):
    """Linear value that maps to full white, or None (shoulder only approaches white)."""
    return 2.0 ** float(white_clip) if white_clip and white_clip > 0.0 else None


def shoulder(x, strength, white=None):
    """Soft shoulder: identity below the knee, rolls off smoothly towards 1.0 above it.

    white=None: Reinhard-style roll-off that reaches 1.0 only at infinity (v1.1 behaviour; in practice
    the brightest highlights stopped at ~0.97 and looked milky).
    white=W: extended Reinhard, normalised so that exactly x = W gives 1.0 and anything brighter is
    full white, like a camera / Octane's response that clips to white."""
    x = np.maximum(np.asarray(x, float), 0.0)
    if strength <= 0.0:
        return np.minimum(x, 1.0)
    k = knee(strength)
    w = 1.0 - k
    y = (np.maximum(x, k) - k) / w
    if white is None or white <= 1.0:
        # slope 1 at the knee, keeps gradation several stops above white
        f = y / (1.0 + y)
    else:
        lw = (white - k) / w
        y = np.minimum(y, lw)
        f = y * (1.0 + y / (lw * lw)) / (1.0 + y)   # slope 1 at the knee, f(lw) = 1
    return np.where(x > k, np.minimum(k + w * f, 1.0), x)


def precondition(rgb, strength, to_white, white=None):
    """Hue-preserving highlight handling on linear RGB (..., 3).

    The brightest channel goes through the shoulder and all channels are scaled by the same ratio,
    so a hot orange lamp stays orange instead of skewing to yellow. Then, as it nears the top of
    the range, the colour blends towards white of the same value ("path to white"), like film."""
    rgb = np.maximum(np.asarray(rgb, float), 0.0)
    n = rgb.max(axis=-1, keepdims=True)
    n2 = shoulder(n, strength, white)
    out = rgb * np.where(n > 1e-12, n2 / np.maximum(n, 1e-12), 0.0)
    k = knee(strength)
    t = np.clip((n2 - k) / max(1.0 - k, 1e-6), 0.0, 1.0)
    w = float(to_white) * t ** 3
    return out + w * (n2 - out)


def lg2_encode(x):
    return (np.log2(np.maximum(x, 2.0 ** LG2_MIN)) - LG2_MIN) / (LG2_MAX - LG2_MIN)


def lg2_decode(u):
    return np.power(2.0, LG2_MIN + np.asarray(u, float) * (LG2_MAX - LG2_MIN))


def balance_offsets(film, mode):
    """(common exposure, per-channel offsets) in stops.

    The film's per-channel exposures are split into one common exposure, applied before the
    highlight shoulder so that neutral greys stay neutral through it and reach clean white, and small
    per-channel offsets that are baked into the film LUT (see balance_curve)."""
    e = np.asarray(channel_exposures(film, mode), float)
    common = float(e.mean())
    return common, e - common


def balance_curve(lin, offset, strength):
    """Per-channel balance inside the 1D film LUT: exactly 2^offset in the shadows and midtones,
    easing (in log2, so it stays monotonic) to 1.0 at display white, so white maps to white."""
    lin = np.maximum(np.asarray(lin, float), 1e-12)
    if abs(offset) < 1e-9:
        return lin
    k = knee(strength) if strength > 0.0 else 0.7
    lo = max(min(k, 2.0 ** (-3.0 * abs(offset))), 0.05)    # wide enough to keep the slope positive
    u = np.clip(np.log2(lin / lo) / np.log2(1.0 / lo), 0.0, 1.0)
    u = u * u * (3.0 - 2.0 * u)
    return lin * 2.0 ** (offset * (1.0 - u))


def make_film_lut(film, mode="balanced", strength=0.0, size=LUT_SIZE):
    """1D LUT over the log2 domain: exposed linear (clipped at 1.0) -> display value per channel."""
    lin = lg2_decode(np.linspace(0.0, 1.0, size))
    _, offsets = balance_offsets(film, mode)
    curves = film_channels(film, mode == "neutral")
    return np.stack([_curve(c, balance_curve(lin, o, strength)) for c, o in zip(curves, offsets)], axis=1)


def make_precond_cube(strength, to_white, white_clip=WHITE_CLIP_DEFAULT, size=CUBE_SIZE):
    """3D LUT, log2-encoded in and out. Red varies fastest (.cube convention)."""
    u = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(u, u, u, indexing="ij")
    rgb = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    return lg2_encode(precondition(lg2_decode(rgb), strength, to_white, white_level(white_clip)))


def write_spi1d(path, lut):
    lines = ["Version 1", "From 0.0 1.0", f"Length {len(lut)}", "Components 3", "{"]
    lines += [f"{r:.7f} {g:.7f} {b:.7f}" for r, g, b in lut]
    lines.append("}")
    with open(path, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")


def write_cube(path, data, size):
    with open(path, "w", encoding="ascii") as f:
        f.write('TITLE "Film Look highlight preconditioner"\n')
        f.write(f"# input and output: log2 encoding, {LG2_MIN} to {LG2_MAX} stops (linear 1.0 = 0 stops)\n")
        f.write(f"LUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n")
        np.savetxt(f, data, fmt="%.6f")


# ----------------------------------------------------------------------------- looks

MAX_NAME = 63   # Blender stores view / look names in 64-byte buffers


def look_suffix(contrast, saturation, fade, crossover):
    """Short code shown in Blender's Look field, e.g. 'C+1 S0 F1 X2'
    (C = contrast, S = saturation, F = fade, X = crossover)."""
    def s(v):
        return f"+{v}" if v > 0 else str(v)
    return f"C{s(contrast)} S{s(saturation)} F{fade} X{crossover}"


def look_name(view, contrast, saturation, fade, crossover):
    if contrast == 0 and saturation == 0 and fade == 0 and crossover == 0:
        return "None"
    return f"{view} - {look_suffix(contrast, saturation, fade, crossover)}"


def look_transform(OCIO, contrast, saturation, fade, crossover):
    c = CONTRAST[contrast]
    d = CROSSOVER[crossover]
    s = SATURATION[saturation]
    o = FADE[fade]
    g = OCIO.GroupTransform()
    inv = 1.0 / MID_GREY
    g.appendTransform(OCIO.MatrixTransform(matrix=[inv, 0, 0, 0, 0, inv, 0, 0, 0, 0, inv, 0, 0, 0, 0, 1]))
    g.appendTransform(OCIO.ExponentTransform(value=[c * (1 + d), c, c * (1 - d), 1.0],
                                             negativeStyle=OCIO.NEGATIVE_CLAMP))
    m = s * np.eye(3) + (1.0 - s) * np.tile(LUMA, (3, 1))
    m = m * MID_GREY
    mat = [m[0, 0], m[0, 1], m[0, 2], 0, m[1, 0], m[1, 1], m[1, 2], 0, m[2, 0], m[2, 1], m[2, 2], 0, 0, 0, 0, 1]
    g.appendTransform(OCIO.MatrixTransform(matrix=[float(v) for v in mat], offset=[o, o, o, 0.0]))
    return g


def look_combinations():
    for combo in itertools.product(sorted(CONTRAST), sorted(SATURATION), sorted(FADE), sorted(CROSSOVER)):
        if any(combo):
            yield combo


# ----------------------------------------------------------------------------- config

def lut_filename(film, mode):
    return f"film_{film['id']}_{mode}.spi1d"


def view_name(film, mode):
    name = f"{VIEW_PREFIX}{film['name']}{MODE_SUFFIX[mode]}"
    longest_look = len(name) + 3 + len(look_suffix(-1, -1, 2, 2))
    assert longest_look <= MAX_NAME, f"name too long for Blender: {name}"
    return name


def _find_linear_rec709(cfg):
    for cand in ("Linear Rec.709", "lin_rec709_scene", "Linear", "Linear BT.709"):
        cs = cfg.getColorSpace(cand)
        if cs is not None:
            return cs.getName()
    raise RuntimeError("Could not find a 'Linear Rec.709' color space in the OCIO config.")


def _display_tail(cfg, OCIO, display):
    """Encoded display values -> display reference, as Blender's own view transforms do."""
    if cfg.getColorSpace("cie_xyz_d65_interchange") is not None:
        return OCIO.ColorSpaceTransform(src=display, dst="cie_xyz_d65_interchange")
    raise RuntimeError("Unsupported OCIO config layout in this Blender version (no cie_xyz_d65_interchange).")


def build_config(src_dir, dst_dir, films, highlight=0.5, to_white=0.6, gamut=True, looks=True,
                 exposure=0.0, display="sRGB", white_clip=WHITE_CLIP_DEFAULT):
    """Copy Blender's colormanagement folder from src_dir to dst_dir and add film views (+ looks).

    films: list of (film_dict, mode) with mode in MODES
    Returns list of added view names.
    """
    import PyOpenColorIO as OCIO

    src_cfg = os.path.join(src_dir, "config.ocio")
    if os.path.normcase(os.path.abspath(src_dir)) != os.path.normcase(os.path.abspath(dst_dir)):
        if os.path.isdir(dst_dir):
            shutil.rmtree(dst_dir)
        shutil.copytree(src_dir, dst_dir)
    lut_dir = os.path.join(dst_dir, LUT_DIR)
    os.makedirs(lut_dir, exist_ok=True)

    cfg = OCIO.Config.CreateFromFile(src_cfg)
    lin709 = _find_linear_rec709(cfg)
    ref = cfg.getColorSpace("reference")
    ref_name = ref.getName() if ref is not None else "reference"
    tail = _display_tail(cfg, OCIO, display)

    use_precond = highlight > 0.0
    if use_precond:
        write_cube(os.path.join(lut_dir, PRECOND_FILE), make_precond_cube(highlight, to_white, white_clip),
                   CUBE_SIZE)

    added = []
    written = set()
    for film, mode in films:
        fname = lut_filename(film, mode)
        if fname not in written:
            write_spi1d(os.path.join(lut_dir, fname),
                        make_film_lut(film, mode, highlight if use_precond else 0.0))
            written.add(fname)
        vname = view_name(film, mode)
        # one common exposure here, the per-channel part is in the film LUT (balance_curve)
        common, _ = balance_offsets(film, mode)
        er = eg = eb = 2.0 ** (common + exposure)

        grp = OCIO.GroupTransform()
        grp.appendTransform(OCIO.ColorSpaceTransform(src=ref_name, dst=lin709))
        if gamut:
            grp.appendTransform(OCIO.FixedFunctionTransform(style=OCIO.FIXED_FUNCTION_ACES_GAMUT_COMP_13,
                                                            params=GAMUT_PARAMS))
        grp.appendTransform(OCIO.MatrixTransform(matrix=[er, 0, 0, 0, 0, eg, 0, 0, 0, 0, eb, 0, 0, 0, 0, 1]))
        grp.appendTransform(OCIO.AllocationTransform(allocation=OCIO.ALLOCATION_LG2, vars=[LG2_MIN, LG2_MAX]))
        if use_precond:
            grp.appendTransform(OCIO.FileTransform(src=PRECOND_FILE, interpolation=OCIO.INTERP_TETRAHEDRAL))
        grp.appendTransform(OCIO.FileTransform(src=fname, interpolation=OCIO.INTERP_LINEAR))
        grp.appendTransform(tail)

        vt = OCIO.ViewTransform(OCIO.REFERENCE_SPACE_SCENE)
        vt.setName(vname)
        vt.setFamily(FAMILY)
        vt.setDescription(f"{film['name']} - measured film response curve (DoRF), mode {mode}, "
                          f"highlight compression {highlight:.2f}, path to white {to_white:.2f}, "
                          f"white clip {white_clip:.1f} stops, "
                          f"gamut compression {'on' if gamut else 'off'}")
        vt.setTransform(grp, OCIO.VIEWTRANSFORM_DIR_FROM_REFERENCE)
        cfg.addViewTransform(vt)
        cfg.addDisplayView(display, vname, vname, display, "", "", "")
        added.append(vname)

        if looks:
            for combo in look_combinations():
                lk = OCIO.Look(name=look_name(vname, *combo), processSpace=lin709,
                               transform=look_transform(OCIO, *combo),
                               description="Film Look live look")
                cfg.addLook(lk)

    av = cfg.getActiveViews()
    av = av.split(",") if isinstance(av, str) else list(av)
    active = [v.strip() for v in av if v.strip()]
    if active:
        new_active = active + [a for a in added if a not in active]
        try:
            cfg.setActiveViews(", ".join(new_active))
        except TypeError:
            cfg.clearActiveViews()
            for v in new_active:
                cfg.addActiveView(v)
    cfg.addSearchPath(LUT_DIR)
    cfg.setDescription((cfg.getDescription() or "") + " | Film Look views")
    cfg.validate()

    text = cfg.serialize()
    with open(os.path.join(dst_dir, "config.ocio"), "w", encoding="utf-8") as f:
        f.write(MARKER + "\n" + text)
    OCIO.Config.CreateFromFile(os.path.join(dst_dir, "config.ocio")).validate()
    return added
