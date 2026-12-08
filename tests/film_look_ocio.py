"""Film Look add-on: v1.1 vs v1.2 (white clip, balanced white, strong compression, white point).

Installs each add-on version into its own throwaway user folder (synthetic film curves, so no film
data is published), lets the add-on write its OCIO config there, restarts Blender on that config and
saves exposure ramps through the views. Also checks the OCIO result against the add-on's numpy model.

Run: blender -b --factory-startup -P film_look_ocio.py -- OUTDIR
Output: OUTDIR/film_look_sheet.png (bands per view: grey, orange, blue, green, skin;
exposure -5 .. +6 stops left to right) and the log.
"""
import bpy, json, os, shutil, subprocess, sys, tempfile

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else tempfile.mkdtemp()
OPTS = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
HERE = os.path.dirname(os.path.abspath(__file__))

W, BAND = 660, 36
STOPS = (-5.0, 6.0)
COLORS = [("grey", (0.18, 0.18, 0.18)), ("orange", (0.18, 0.063, 0.009)),
          ("blue", (0.009, 0.027, 0.18)), ("green", (0.018, 0.18, 0.036)),
          ("skin", (0.18, 0.11, 0.077))]

VARIANTS = [
    # name, add-on dir, preferences
    ("v11_hl05", "v11", dict(highlight=0.5, to_white=0.6)),
    ("v12_hl05_wc3", "v12", dict(highlight=0.5, to_white=0.6, white_clip=3.0)),
    ("v12_hl15_wc3", "v12", dict(highlight=1.5, to_white=0.6, white_clip=3.0)),
]


def synth_catalog():
    import numpy as np
    x = np.linspace(0.0, 1.0, 1024)

    def film(g):
        y = x ** (1.0 / g)
        return (0.7 * y + 0.3 * y * y * (3 - 2 * y)).tolist()
    return {"source": "synthetic test curves", "films": [
        {"id": "synth-warm", "name": "Synth Warm", "category": "Color negative",
         "curves": {"R": film(2.0), "G": film(2.2), "B": film(2.6)}},
        {"id": "synth-mono", "name": "Synth Mono", "category": "Black and white",
         "curves": {"M": film(2.3)}},
    ]}


def env_for(root):
    e = dict(os.environ)
    e["BLENDER_USER_RESOURCES"] = os.path.join(root, "res")
    e["BLENDER_USER_CONFIG"] = os.path.join(root, "res", "config")
    e["BLENDER_USER_SCRIPTS"] = os.path.join(root, "scripts")
    e["BLENDER_USER_DATAFILES"] = os.path.join(root, "res", "datafiles")
    cfg = os.path.join(root, "res", "datafiles", "colormanagement", "config.ocio")
    if os.path.isfile(cfg):   # the runner's Blender does not pick the user datafiles copy up by itself
        e["OCIO"] = cfg
    return e


def child(stage, root, extra=()):
    cmd = [bpy.app.binary_path, "-b", "--python-exit-code", "1", "-P", os.path.abspath(__file__),
           "--", OUT, "stage=" + stage, "root=" + (root or "")] + list(extra)
    r = subprocess.run(cmd, env=env_for(root) if root else None, capture_output=True, text=True)
    lines = [l for l in (r.stdout + r.stderr).splitlines() if l.startswith("[fl]") or "Error" in l
             or "Traceback" in l or l.startswith("  ")]
    print(f"--- {stage} {os.path.basename(root or 'stock')} rc={r.returncode}")
    print("\n".join(lines[-80:]), flush=True)
    if r.returncode != 0:
        print((r.stdout + r.stderr)[-3000:])
        raise SystemExit(f"child {stage} failed")


# ----------------------------------------------------------------------------- child stages

def ramp_pixels():
    import numpy as np
    s = np.linspace(STOPS[0], STOPS[1], W)
    rows = []
    for _, c in COLORS:
        band = np.asarray(c)[None, :] * (2.0 ** s)[:, None]
        rows.append(np.repeat(band[None], BAND, axis=0))
    rgb = np.concatenate(rows[::-1], axis=0)       # Blender images start at the bottom
    return np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,))], axis=2).astype(np.float32)


def save_view(view, look, path):
    sc = bpy.context.scene
    vs = sc.view_settings
    vs.view_transform = view
    if look is not None:
        vs.look = look
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_depth = '8'
    img = bpy.data.images.get("ramp") or bpy.data.images.new("ramp", W, BAND * len(COLORS),
                                                              float_buffer=True)
    img.pixels.foreach_set(ramp_pixels().ravel())
    img.save_render(path, scene=sc)
    print(f"[fl] saved {os.path.basename(path)} view={vs.view_transform!r} look={vs.look!r}")


def stage_install():
    import addon_utils
    prefs_in = json.loads(OPTS["prefs"])
    mod = addon_utils.enable("film_look", default_set=True)
    assert mod is not None, "add-on did not enable"
    prefs = bpy.context.preferences.addons["film_look"].preferences
    mod.sync_films(prefs)
    for f in prefs.films:
        f.enabled = True
    prefs.mode_balanced = True
    prefs.mode_original = True
    for k, v in prefs_in.items():
        setattr(prefs, k, v)
    r = bpy.ops.film_look.install()
    print("[fl] install", r, "->", mod.user_cm_dir())
    print("[fl] installed", json.dumps(mod.read_installed()))


def model(lutgen, film, mode, prefs, rgb):
    """The add-on's own numpy description of the view (gamut compression left out: test colours are
    in gamut)."""
    import numpy as np
    if hasattr(lutgen, "balance_offsets"):
        e = np.full(3, lutgen.balance_offsets(film, mode)[0])
    else:
        e = np.array(lutgen.channel_exposures(film, mode))
    v = np.asarray(rgb, float) * 2.0 ** e
    hl = prefs.get("highlight", 0.5)
    if hl > 0:
        if hasattr(lutgen, "white_level"):
            v = lutgen.precondition(v, hl, prefs["to_white"], lutgen.white_level(prefs["white_clip"]))
            lut = lutgen.make_film_lut(film, mode, hl)
        else:
            v = lutgen.precondition(v, hl, prefs["to_white"])
            lut = lutgen.make_film_lut(film, neutral=(mode == "neutral"))
    u = lutgen.lg2_encode(v)
    grid = np.linspace(0.0, 1.0, len(lut))
    disp = np.array([np.interp(u[i], grid, lut[:, i]) for i in range(3)])
    return disp


def stage_render():
    import numpy as np
    import addon_utils
    name = OPTS["variant"]
    prefs_in = json.loads(OPTS["prefs"])
    mod = addon_utils.enable("film_look", default_set=True)
    lutgen = mod.lutgen
    sc = bpy.context.scene
    cm_dir = mod.user_cm_dir()
    print("[fl] loaded config is ours:", mod.is_ours(cm_dir))

    import PyOpenColorIO as OCIO
    cfg = OCIO.Config.CreateFromFile(os.path.join(cm_dir, "config.ocio"))
    films = {f["id"]: f for f in lutgen.load_catalog()}
    for fid, mode in (("synth-warm", "balanced"), ("synth-warm", "original"), ("synth-mono", "balanced")):
        film = films[fid]
        view = lutgen.view_name(film, mode)
        proc = cfg.getProcessor(OCIO.DisplayViewTransform(src=lutgen._find_linear_rec709(cfg), display="sRGB",
                                                          view=view)).getDefaultCPUProcessor()
        worst = 0.0
        rows = []
        for stops in (-4, -2, 0, 1, 2, 3, 4, 5, 6):
            for cname, c in COLORS[:2]:
                rgb = [ch / 0.18 * 0.18 * 2.0 ** stops for ch in c]
                ocio = np.array(proc.applyRGB(list(map(float, rgb))))
                ref = model(lutgen, film, mode, prefs_in, rgb)
                if cname == "grey":   # orange is touched by the gamut compressor, the model skips it
                    worst = max(worst, float(np.abs(ocio - ref).max()))
                    rows.append(f"{stops:+d}:{ocio.min():.3f}/{ocio.max():.3f}")
                elif stops in (0, 4, 6):
                    rows.append(f"orange{stops:+d}:" + "/".join(f"{v:.2f}" for v in ocio))
        print(f"[fl] {name} {view!r}: grey min/max per stop  " + "  ".join(rows))
        print(f"[fl] {name} {view!r}: max |OCIO - model| = {worst:.4f}")

    views = [lutgen.view_name(films["synth-warm"], m) for m in ("balanced", "original")]
    for v in views:
        save_view(v, "None", os.path.join(OUT, f"fl_{name}_{'raw' if 'raw' in v else 'bal'}.png"))
    # live look + white point (white balance) on the balanced view
    sc.view_settings.view_transform = views[0]
    sc.film_look.contrast = 1
    sc.film_look.saturation = 1
    print("[fl] look after sliders:", sc.view_settings.look)
    vs = sc.view_settings
    vs.use_white_balance = True
    vs.white_balance_temperature = 5000.0
    print("[fl] white point", tuple(round(x, 3) for x in vs.white_balance_whitepoint))
    save_view(views[0], None, os.path.join(OUT, f"fl_{name}_bal_look_wb.png"))


def stage_stock():
    for v in ("AgX", "Standard"):
        save_view(v, "None", os.path.join(OUT, f"fl_stock_{v}.png"))


def stage_sheet(order):
    import numpy as np
    blocks = []
    for f in order:
        img = bpy.data.images.load(os.path.join(OUT, f))
        w, h = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
        blocks.append(px)
        blocks.append(np.full((8, w, 4), (0.15, 0.15, 0.15, 1.0), np.float32))
    sheet = np.concatenate(blocks[-2::-1], axis=0)     # first file on top
    h, w = sheet.shape[:2]
    out = bpy.data.images.new("sheet", w, h)
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw = os.path.join(OUT, "film_look_sheet.png")
    out.file_format = 'PNG'
    out.save()
    print("[fl] sheet order (top to bottom):", ", ".join(order))


# ----------------------------------------------------------------------------- parent

def main():
    os.makedirs(OUT, exist_ok=True)
    cat = synth_catalog()
    child("stock", None)
    for name, ver, prefs in VARIANTS:
        root = tempfile.mkdtemp(prefix="fl_" + name + "_")
        dst = os.path.join(root, "scripts", "addons", "film_look")
        shutil.copytree(os.path.join(HERE, "film_look", ver), dst)
        with open(os.path.join(dst, "film_curves.json"), "w") as f:
            json.dump(cat, f)
        args = ["variant=" + name, "prefs=" + json.dumps(prefs)]
        child("install", root, args)
        child("render", root, args)
    order = ["fl_stock_AgX.png", "fl_stock_Standard.png"]
    for name, _, _ in VARIANTS:
        order += [f"fl_{name}_bal.png", f"fl_{name}_raw.png"]
    order.append(f"fl_{VARIANTS[1][0]}_bal_look_wb.png")
    child("sheet", None, ["order=" + ",".join(order)])


stage = OPTS.get("stage")
if stage == "install":
    stage_install()
elif stage == "render":
    stage_render()
elif stage == "stock":
    stage_stock()
elif stage == "sheet":
    stage_sheet(OPTS["order"].split(","))
else:
    main()
