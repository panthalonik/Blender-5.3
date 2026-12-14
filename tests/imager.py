"""Imager view transform (patch 0012).

Renders test scenes once, saves them linear (EXR) and through the Imager (PNG, Blender's CPU
color management path), and compares the PNG with a Python reference of the same math, with the
values read back from RNA. Also makes comparison sheets against AgX and ACES 2.0.

Run: blender -b --factory-startup --python-exit-code 1 -P imager.py -- OUTDIR"""
import bpy, math, os, sys, time
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUTDIR = os.path.abspath(argv[0] if argv else "out")
os.makedirs(OUTDIR, exist_ok=True)
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# ---------------------------------------------------------------- reference (prototype math)


LUMA = np.array([0.2126, 0.7152, 0.0722])

# --------------------------------------------------------------------- Oklab
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]])
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]])
M1i = np.linalg.inv(M1)
M2i = np.linalg.inv(M2)


def to_oklab(rgb):
    lms = np.cbrt(rgb @ M1.T)
    return lms @ M2.T


def from_oklab(lab):
    lms = lab @ M2i.T
    return (lms ** 3) @ M1i.T


# --------------------------------------------------------------------- gamut
def gamut_compress(rgb, thr=(0.815, 0.803, 0.880), lim=(1.147, 1.264, 1.312), pw=1.2):
    """ACES reference gamut compression (per channel distance from the achromatic axis)."""
    ach = rgb.max(-1, keepdims=True)
    safe = np.where(np.abs(ach) > 1e-8, np.abs(ach), 1.0)
    d = np.where(ach != 0, (ach - rgb) / safe, 0.0)
    thr = np.array(thr); lim = np.array(lim)
    s = (lim - thr) / np.power(np.power((1 - thr) / (lim - thr), -pw) - 1, 1 / pw)
    x = (d - thr) / s
    cd = np.where(d < thr, d, thr + s * x / np.power(1 + np.power(np.maximum(x, 0), pw), 1 / pw))
    return ach - cd * safe


# --------------------------------------------------------------------- tone scale
def tonescale_params(grey_out, white_stops, contrast, toe):
    """Daniele Siragusano tone scale: m = s1 (x / (x + s0))^p, y = m^2 / (m + t).
    grey 0.18 -> grey_out, 0.18 * 2^white_stops -> 1 (display white)."""
    p, t = contrast, toe
    w = 0.18 * 2.0 ** white_stops

    def inv_toe(y):  # m from y = m^2/(m+t)
        return 0.5 * (y + np.sqrt(y * y + 4 * y * t))

    mg, mw = inv_toe(grey_out), inv_toe(1.0)
    # (0.18/(0.18+s0))^p / (w/(w+s0))^p = mg/mw  -> solve s0 by bisection
    r = (mg / mw) ** (1 / p)
    lo, hi = 1e-6, 1e6
    for _ in range(200):
        s0 = np.sqrt(lo * hi)
        f = (0.18 / (0.18 + s0)) / (w / (w + s0))
        if f > r:
            lo = s0
        else:
            hi = s0
    s1 = mw / (w / (w + s0)) ** p
    return dict(s0=s0, s1=s1, p=p, t=t, w=w)


def tonescale(x, P):
    x = np.maximum(x, 0.0)
    m = P["s1"] * np.power(x / (x + P["s0"]), P["p"])
    y = m * m / (m + P["t"])
    return np.minimum(y, 1.0)


# --------------------------------------------------------------------- imager
DEFAULT = dict(
    exposure=0.0,       # stops, applied first (Blender's own exposure is separate)
    grey_out=0.18,      # display linear value of scene middle grey (0.18 -> sRGB 0.46)
    white_stops=6.5,    # stops above middle grey that reach display white (highlight compression)
    contrast=1.2,
    toe=0.01,           # black depth / flare
    saturation=1.0,
    path_start=0.6,     # tonescale output where colours start to fade to white
    path_strength=1.0,  # 0 keeps colour up to white, 1 full path to white
    hue_path=0.0,       # bright warm colours drift to yellow (film-like)
    blue_fix=0.0,       # bright blues drift slightly to cyan against the purple look (Abney)
    shadow_tint=(0.0, 0.0),   # Oklab a, b added in shadows
    highlight_tint=(0.0, 0.0),
    black_lift=0.0,     # display linear black level (matte look)
)


def to_gamut(L, a, b, iterations=12):
    """Oklab to linear Rec.709 in 0..1: colors outside the gamut lose chroma at constant
    lightness and hue (bisection on the chroma scale), instead of clipping per channel."""
    out = from_oklab(np.stack([L, a, b], -1))
    inside = np.all((out >= -1e-6) & (out <= 1.0 + 1e-6), axis=-1)
    if np.all(inside):
        return np.clip(out, 0.0, 1.0)
    lo = np.zeros(L.shape); hi = np.ones(L.shape)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        o = from_oklab(np.stack([L, a * mid, b * mid], -1))
        ok = np.all((o >= -1e-6) & (o <= 1.0 + 1e-6), axis=-1)
        lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
    s = np.where(inside, 1.0, lo)
    return np.clip(from_oklab(np.stack([L, a * s, b * s], -1)), 0.0, 1.0)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def imager(rgb, **kw):
    S = dict(DEFAULT); S.update(kw)
    P = tonescale_params(S["grey_out"], S["white_stops"], S["contrast"], S["toe"])
    rgb = rgb * 2.0 ** S["exposure"]
    rgb = gamut_compress(rgb)
    rgb = np.maximum(rgb, 0.0)

    # Tone scale on the max norm: keeps the ratios between channels (hue and purity).
    n = rgb.max(-1, keepdims=True)
    tn = tonescale(n, P)
    out = np.where(n > 1e-10, rgb * (tn / np.maximum(n, 1e-10)), 0.0)

    lab = to_oklab(np.maximum(out, 0.0))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    h = np.arctan2(b, a)

    # Path to white: progress along the shoulder, from path_start to white.
    prog = smoothstep(S["path_start"], 1.0, tn[..., 0])
    prog = prog * S["path_strength"]

    # Hue path. Oklab hue: red ~0.5 rad, orange ~1.0, yellow ~1.7, blue ~ -1.6 (4.6).
    if S["hue_path"]:
        warm = np.exp(-((h - 0.85) / 0.55) ** 2)          # reds and oranges
        h = h + S["hue_path"] * 0.35 * warm * prog
    if S["blue_fix"]:
        blue = np.exp(-((h + 1.75) / 0.45) ** 2)           # blues, purple-blues
        h = h - S["blue_fix"] * 0.25 * blue * prog          # towards sky blue (purple is at larger angles)

    C = C * S["saturation"] * (1.0 - prog)
    # Lightness goes with the fading chroma to that of a grey of the same tone scale value, so a
    # bright pure blue ends white rather than grey. Greys are unchanged (their L is already that).
    L = L + (np.cbrt(tn[..., 0]) - L) * prog

    a = C * np.cos(h); b = C * np.sin(h)
    # tints
    sh = (1 - smoothstep(0.0, 0.35, L))[..., None]
    hl = smoothstep(0.55, 1.0, L)[..., None]
    ab = np.stack([a, b], -1) + sh * np.array(S["shadow_tint"]) + hl * np.array(S["highlight_tint"])
    out = to_gamut(np.minimum(np.maximum(L, 0.0), 1.0), ab[..., 0], ab[..., 1])
    return S["black_lift"] + (1.0 - S["black_lift"]) * out


def srgb_decode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ---------------------------------------------------------------- scenes
OUT = os.path.join(OUTDIR, "hdr")
os.makedirs(OUT, exist_ok=True)
W, H, SPP = 480, 300, 32
import bpy, math, os, sys



def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = SPP
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.view_settings.view_transform = 'Standard'
    return sc


def mat(name, color, rough=0.5, sss=0.0, emit=None, strength=1.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    if sss:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
        b.inputs["Subsurface Scale"].default_value = 0.05
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = strength
    return m


def nishita(sc, elevation, rotation=0.0, strength=1.0):
    w = bpy.data.worlds.new("sky")
    sc.world = w
    nt = w.node_tree
    sky = nt.nodes.new("ShaderNodeTexSky")
    for t in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING"):
        try:
            sky.sky_type = t
            break
        except TypeError:
            continue
    sky.sun_elevation = math.radians(elevation)
    sky.sun_rotation = math.radians(rotation)
    bg = nt.nodes["Background"]
    bg.inputs["Strength"].default_value = strength
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])


def camera(loc, rot, lens=35):
    bpy.ops.object.camera_add(location=loc, rotation=[math.radians(a) for a in rot])
    bpy.context.object.data.lens = lens
    bpy.context.scene.camera = bpy.context.object


def sun(rot, energy, color=(1, 1, 1), angle=0.5):
    d = bpy.data.lights.new("sun", 'SUN')
    d.energy = energy
    d.color = color
    d.angle = math.radians(angle)
    o = bpy.data.objects.new("sun", d)
    o.rotation_euler = [math.radians(a) for a in rot]
    bpy.context.scene.collection.objects.link(o)


def terrain(size, strength, scale, color, rough=0.9, subdiv=7):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2 ** subdiv, y_subdivisions=2 ** subdiv, size=size)
    g = bpy.context.object
    tex = bpy.data.textures.new("n", 'CLOUDS')
    tex.noise_scale = scale
    tex.noise_depth = 6
    mod = g.modifiers.new("d", 'DISPLACE')
    mod.texture = tex
    mod.strength = strength
    bpy.ops.object.shade_smooth()
    g.data.materials.append(mat("ground", color, rough))
    return g




SCENES = []


# Film exposure (stops) that puts each scene near middle grey.
EXPOSURE = {"snow_low_sun": -5.0, "mountains_golden": -3.9, "interior_window": -1.05,
            "colors_neon": -4.1, "portrait_key": 0.5}


def render(name):
    sc = bpy.context.scene
    sc.cycles.film_exposure = 2.0 ** EXPOSURE[name]
    sc.render.filepath = os.path.join(OUT, name + ".exr")
    bpy.ops.render.render(write_still=True)
    SCENES.append(name)
    save_views(name)


RNA_TO_REF = {
    "brightness": "grey_out", "contrast": "contrast", "highlight_range": "white_stops",
    "black_depth": "toe", "black_lift": "black_lift", "saturation": "saturation",
    "fade_start": "path_start", "fade_to_white": "path_strength",
    "golden_highlights": "hue_path", "blue_correction": "blue_fix",
}
PRESETS = ["NATURAL", "GOLDEN_FILM", "VIVID", "SOFT_MATTE", "CINEMATIC", "NEUTRAL", "BLACK_WHITE"]
VIEWS = ["Standard", "AgX", "ACES 2.0"]
RESULTS = {}


def load_pixels(path):
    """Linear values: 16 bit PNG are loaded as float, converted from sRGB."""
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[..., :3].astype(np.float64)


def ref_params(imager):
    p = {v: getattr(imager, k) for k, v in RNA_TO_REF.items()}
    p["shadow_tint"] = (imager.shadow_tint, imager.shadow_warmth)
    p["highlight_tint"] = (imager.highlight_tint, imager.highlight_warmth)
    return p


def save_views(name):
    """Saves the render result through every view and preset, and checks the Imager."""
    sc = bpy.context.scene
    rr = bpy.data.images["Render Result"]
    fmt = sc.render.image_settings
    fmt.file_format = 'PNG'
    fmt.color_depth = '16'
    vs = sc.view_settings
    vs.look = 'None'
    vs.exposure = 0.0
    vs.gamma = 1.0
    linear = load_pixels(os.path.join(OUT, name + ".exr"))
    res = RESULTS.setdefault(name, {})
    for view in VIEWS:
        vs.view_transform = view
        path = os.path.join(OUTDIR, f"{name}_{view.replace(' ', '').replace('.', '')}.png")
        rr.save_render(path, scene=sc)
        res[view] = srgb_encode(load_pixels(path))
    std_diff = np.abs(res["Standard"] - srgb_encode(np.clip(linear, 0, 1))) * 255
    check(std_diff.max() <= 1.0, f"{name}: Standard is plain sRGB encoding (max {std_diff.max():.2f}/255)")
    vs.view_transform = 'Imager'
    for preset in PRESETS:
        vs.imager.preset = preset
        path = os.path.join(OUTDIR, f"{name}_imager_{preset.lower()}.png")
        t = time.time()
        rr.save_render(path, scene=sc)
        dt = time.time() - t
        out = srgb_encode(load_pixels(path))
        res[preset] = out
        # imager() applies the gamut compression itself, like the transform in Blender.
        ref = srgb_encode(imager(linear, **ref_params(vs.imager)))
        d = np.abs(out - ref) * 255
        # Perceptual difference (Oklab distance x 100, about 2 is just noticeable): the 3D LUT
        # is least exact where a channel leaves zero, which sRGB encoding magnifies.
        de = np.linalg.norm(to_oklab(srgb_decode(out)) - to_oklab(srgb_decode(ref)), axis=-1) * 100
        check(de.max() <= 2.0 and de.mean() <= 0.3 and d.mean() <= 0.5,
              f"{name} {preset}: matches the reference, dE max {de.max():.2f} mean {de.mean():.3f}, "
              f"code values max {d.max():.2f}/255 mean {d.mean():.3f}/255 ({dt:.2f} s)")
    bw = res["BLACK_WHITE"]
    check(np.abs(bw - bw.mean(axis=-1, keepdims=True)).max() * 255 <= 1.0,
          f"{name}: Black & White has no color")


def save_png(arr, name):
    h, w = arr.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.concatenate([arr[::-1], np.ones((h, w, 1))], axis=2).astype(np.float32).ravel())
    img.filepath_raw = os.path.join(OUTDIR, name + ".png")
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


# ---------------------------------------------------------------- RNA
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
vs = sc.view_settings
vs.view_transform = 'Imager'
check(vs.view_transform == 'Imager', "the Imager view can be chosen")
im = vs.imager
ok = True
for p in PRESETS:
    im.preset = p
    ok = ok and im.preset == p
check(ok, "the seven presets can be chosen")
im.preset = "NATURAL"
check(im.preset == "NATURAL" and abs(im.contrast - 1.3) < 1e-6 and abs(im.brightness - 0.16) < 1e-6,
      "defaults to Natural")
im.preset = "VIVID"
check(abs(im.contrast - 1.4) < 1e-6 and abs(im.saturation - 1.15) < 1e-6, "a preset sets its values")
im.contrast = 1.6
check(abs(im.contrast - 1.6) < 1e-6, "a value can be adjusted")
im.preset = "VIVID"
check(abs(im.contrast - 1.4) < 1e-6, "choosing the preset again resets it")
im.preset = "CINEMATIC"
im.saturation = 0.7
path = os.path.join(OUTDIR, "imager_settings.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
bpy.ops.wm.open_mainfile(filepath=path)
im = bpy.context.scene.view_settings.imager
check(bpy.context.scene.view_settings.view_transform == 'Imager' and im.preset == "CINEMATIC" and
      abs(im.saturation - 0.7) < 1e-6, "the settings are saved in the file")
os.remove(path)

# ---------------------------------------------------------------- renders
t0 = time.time()
# Snow under a low sun (the user's case).
sc = reset()
nishita(sc, 9, 180)
terrain(60, 0.35, 0.6, (0.85, 0.86, 0.88), 0.6)
camera((0, -14, 2.2), (82, 0, 0), 35)
render("snow_low_sun")

# 2. Mountains, golden hour with a white overcast-ish sky.
sc = reset()
nishita(sc, 14, 200)
terrain(400, 45, 40, (0.35, 0.27, 0.2), 0.95, 8)
camera((0, -230, 70), (78, 0, 0), 30)
render("mountains_golden")

# 3. Interior by a bright window: grey walls, green plants, skin, white cloth.
sc = reset()
nishita(sc, 35, 90, 1.0)
bpy.ops.mesh.primitive_cube_add(size=6, location=(0, 0, 3))
room = bpy.context.object
room.data.materials.append(mat("wall", (0.75, 0.74, 0.72), 0.8))
bpy.ops.object.modifier_add(type='SOLIDIFY')
bpy.ops.mesh.primitive_cube_add(size=1, location=(3, 0, 3.2), scale=(1.0, 2.0, 1.6))
win = bpy.context.object
boolm = room.modifiers.new("win", 'BOOLEAN')
boolm.object = win
boolm.operation = 'DIFFERENCE'
win.hide_render = True
for i, (x, y, c) in enumerate([(1.2, -0.8, (0.12, 0.3, 0.08)), (1.0, 0.9, (0.2, 0.35, 0.18)),
                                (0.2, 0.2, (0.16, 0.24, 0.1))]):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=0.45, location=(x, y, 0.45))
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(mat(f"plant{i}", c, 0.5))
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.4, location=(0.6, -0.1, 1.5), segments=64, ring_count=32)
bpy.ops.object.shade_smooth()
bpy.context.object.data.materials.append(mat("skin", (0.62, 0.42, 0.32), 0.45, sss=1.0))
bpy.ops.mesh.primitive_cube_add(size=0.7, location=(0.2, 1.4, 0.35))
bpy.context.object.data.materials.append(mat("cloth", (0.88, 0.88, 0.86), 0.9))
sun((50, 0, 90), 6.0, (1.0, 0.92, 0.82), 1.0)
camera((-2.4, -0.4, 1.5), (88, 0, -95), 30)
render("interior_window")

# 4. Saturated colours and neon under daylight: the hard case for hue skews.
sc = reset()
nishita(sc, 30, 160, 0.6)
bpy.ops.mesh.primitive_plane_add(size=30)
bpy.context.object.data.materials.append(mat("floor", (0.18, 0.18, 0.18), 0.6))
cols = [(0.8, 0.02, 0.02), (0.9, 0.35, 0.0), (0.85, 0.75, 0.0), (0.05, 0.6, 0.05),
        (0.0, 0.5, 0.7), (0.02, 0.05, 0.85), (0.5, 0.02, 0.7), (0.62, 0.42, 0.32)]
for i, c in enumerate(cols):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.42, location=(-3.15 + i * 0.9, 0, 0.42),
                                         segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(mat(f"c{i}", c, 0.35))
neon = [(1, 0.05, 0.02), (0.05, 0.2, 1), (0.1, 1, 0.15), (1, 0.05, 0.8)]
for i, e in enumerate(neon):
    bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=1.6, location=(-2.4 + i * 1.6, 1.6, 1.0),
                                        rotation=(0, math.radians(90), 0))
    bpy.context.object.data.materials.append(mat(f"n{i}", (0, 0, 0), 0.5, emit=e, strength=40))
sun((40, 0, 30), 4.0, (1.0, 0.95, 0.9))
camera((0, -6.5, 2.0), (78, 0, 0), 35)
render("colors_neon")

# 5. Portrait-ish: skin under a soft key, dark background.
sc = reset()
w = bpy.data.worlds.new("dark")
sc.world = w
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0, 0, 1.0), segments=96, ring_count=48)
bpy.ops.object.shade_smooth()
bpy.context.object.data.materials.append(mat("skin", (0.7, 0.48, 0.38), 0.4, sss=1.0))
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(1.4, 0.6, 0.6), segments=64, ring_count=32)
bpy.ops.object.shade_smooth()
bpy.context.object.data.materials.append(mat("darkskin", (0.25, 0.14, 0.09), 0.45, sss=1.0))
bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 4, 0), rotation=(math.radians(90), 0, 0))
bpy.context.object.data.materials.append(mat("bg", (0.25, 0.25, 0.26), 0.9))
d = bpy.data.lights.new("key", 'AREA')
d.energy = 900
d.size = 2.5
d.color = (1.0, 0.95, 0.9)
o = bpy.data.objects.new("key", d)
o.location = (-3, -3, 3.5)
o.rotation_euler = (math.radians(50), 0, math.radians(-45))
sc.collection.objects.link(o)
camera((0.3, -5.5, 1.2), (88, 0, 0), 50)
render("portrait_key")


print(f"renders and checks: {time.time() - t0:.1f} s")


# ---------------------------------------------------------------- sheets
def save_png(arr, name):
    h, w = arr.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.concatenate([arr[::-1], np.ones((h, w, 1))], axis=2).astype(np.float32).ravel())
    img.filepath_raw = os.path.join(OUTDIR, name + ".png")
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def sheet(cols, name):
    rows = []
    for s in SCENES:
        rows.append(np.concatenate([RESULTS[s][c][::-1][::2, ::2] for c in cols], axis=1))
    save_png(np.concatenate(rows, axis=0), name)
    print(name + ": " + ", ".join(cols))


sheet(["AgX", "ACES 2.0", "NATURAL", "GOLDEN_FILM", "VIVID"], "sheet_a")
sheet(["SOFT_MATTE", "CINEMATIC", "NEUTRAL", "BLACK_WHITE", "Standard"], "sheet_b")

with open(os.path.join(OUTDIR, "result.txt"), "w") as f:
    f.write("FAILURES:\n" + "\n".join(failures) if failures else "ALL PASSED\n")
print("FAILURES:", failures if failures else "none")
if failures:
    sys.exit(1)
