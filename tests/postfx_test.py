"""Camera bloom / glare: GPU shaders (via Python gpu module, Mesa software OpenGL on the runner)
against the numpy reference, plus an image sheet.

Run: blender -b --factory-startup -P postfx_test.py -- OUTDIR ["width;height"]
"""
import bpy, json, os, shutil, subprocess, sys, tempfile, time, urllib.request

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "postfx"))
sys.path.insert(0, HERE)

CONFIGS = [
    ("off", dict(bloom_power=0.0)),
    ("bloom5", dict(bloom_power=5.0)),
    ("bloom25", dict(bloom_power=25.0, spread_end=0.4)),
    ("glare", dict(bloom_power=5.0, glare_power=10.0, glare_rays=3, glare_angle=15.0)),
    ("glare_spec", dict(bloom_power=5.0, glare_power=15.0, glare_rays=4, glare_angle=0.0,
                        spectral_intensity=1.0, spectral_shift=2.0, glare_blur=0.002)),
    ("cutoff", dict(bloom_power=20.0, glare_power=10.0, cutoff=1.0, glare_rays=2)),
]


def install_mesa():
    bindir = os.path.dirname(bpy.app.binary_path)
    if os.path.exists(os.path.join(bindir, "libgallium_wgl.dll")):
        return
    req = urllib.request.Request("https://api.github.com/repos/pal1000/mesa-dist-win/releases/latest",
                                 headers={"User-Agent": "blender-test"})
    rel = json.load(urllib.request.urlopen(req))
    asset = next(a for a in rel["assets"]
                 if "release-msvc" in a["name"] and a["name"].endswith(".7z"))
    print("Mesa", rel["tag_name"], asset["name"], flush=True)
    tmp = tempfile.mkdtemp()
    archive = os.path.join(tmp, asset["name"])
    urllib.request.urlretrieve(asset["browser_download_url"], archive)
    subprocess.run(["7z", "x", "-y", "-o" + os.path.join(tmp, "mesa"), archive], check=True,
                   stdout=subprocess.DEVNULL)
    x64 = os.path.join(tmp, "mesa", "x64")
    for name in ("opengl32.dll", "libgallium_wgl.dll", "libglapi.dll", "dxil.dll"):
        src = os.path.join(x64, name)
        if os.path.exists(src):
            shutil.copy(src, bindir)
            print("copied", name, flush=True)


def to_display(img):
    import numpy as np
    x = img[..., :3] / (1.0 + img[..., :3] / 2.0)
    x = np.clip(x, 0.0, 1.0)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.concatenate([x, np.ones(x.shape[:2] + (1,))], axis=2)


def save_sheet(path, tiles, cols=2):
    import numpy as np
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 4), np.float32)
    for i, t in enumerate(tiles):
        r, c = i // cols, i % cols
        sheet[(rows - 1 - r) * h:(rows - r) * h, c * w:(c + 1) * w] = t   # first tile on top
    im = bpy.data.images.new("sheet", cols * w, rows * h)
    im.pixels.foreach_set(sheet.ravel())
    im.filepath_raw = path
    im.file_format = 'PNG'
    im.save()


def worker(out, w, h):
    import numpy as np
    import postfx_ref as R
    import importlib
    G = importlib.import_module(os.environ.get("POSTFX_DRIVER", "postfx_gpu"))
    t = time.time()
    sh = G.Shaders()
    print(f"RESULT shaders compiled in {time.time() - t:.2f} s", flush=True)
    img = R.test_image(w, h)
    film = max(w, h)
    ref_tiles, gpu_tiles = [], []
    worst = 0.0
    for name, kw in CONFIGS:
        p = R.Params(**kw)
        t = time.time()
        ref = R.apply(img, film, p)
        t_ref = time.time() - t
        t = time.time()
        g = G.apply(sh, img, film, p)
        t_gpu = time.time() - t
        d = np.abs(g[..., :3] - ref[..., :3]) / (np.abs(ref[..., :3]) + 0.01)
        e_in, e_ref, e_gpu = img[..., :3].sum(), ref[..., :3].sum(), g[..., :3].sum()
        print(f"RESULT {name:10s} ref {t_ref:6.2f}s gpu {t_gpu:6.2f}s  rel diff max {d.max():.2e} "
              f"p99.9 {np.percentile(d, 99.9):.2e}  energy in {e_in:.0f} ref {e_ref:.0f} gpu {e_gpu:.0f}",
              flush=True)
        if name != "off":
            worst = max(worst, float(np.percentile(d, 99.9)))
        ref_tiles.append(to_display(ref))
        gpu_tiles.append(to_display(g))
    # NaN / Inf pixels (half float overflow in the viewport) must stay local
    bad = img.copy()
    bad[50, 100, :3] = np.inf
    bad[200, 300, 1] = np.nan
    p = R.Params(bloom_power=10.0, glare_power=10.0)
    g = G.apply(sh, bad, film, p)
    ref = R.apply(bad, film, p)
    nonfinite = int((~np.isfinite(g[..., :3])).any(axis=2).sum())
    good = np.isfinite(ref[..., :3]).all(axis=2) & np.isfinite(g[..., :3]).all(axis=2)
    d = np.abs(g[..., :3] - ref[..., :3])[good] / (np.abs(ref[..., :3])[good] + 0.01)
    print(f"RESULT nan_inf: non-finite pixels in output {nonfinite} (expected 2), "
          f"rel diff max {d.max():.2e}", flush=True)
    if nonfinite > 2:
        raise SystemExit("NaN / Inf spread")
    ref_tiles.append(to_display(np.nan_to_num(ref, posinf=0, neginf=0)))
    gpu_tiles.append(to_display(np.nan_to_num(g, posinf=0, neginf=0)))
    save_sheet(os.path.join(out, "postfx_ref.png"), ref_tiles)
    save_sheet(os.path.join(out, "postfx_gpu.png"), gpu_tiles)
    print(f"RESULT worst p99.9 relative difference GPU vs reference: {worst:.2e}", flush=True)
    if worst > 1e-3:
        raise SystemExit("GPU result differs from the reference")


if len(argv) >= 2 and argv[0] == "--worker":
    worker(argv[1], int(argv[2]), int(argv[3]))
else:
    out = os.path.abspath(argv[0] if argv else "out")
    os.makedirs(out, exist_ok=True)
    parts = (argv[1] if len(argv) > 1 else "640;360").split(";")
    try:
        install_mesa()
    except Exception as exc:
        print("Mesa install failed:", exc, flush=True)
    env = dict(os.environ, GALLIUM_DRIVER="llvmpipe")
    if len(parts) > 2:
        env["POSTFX_DRIVER"] = parts[2]
    r = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--gpu-backend", "opengl",
                        "-P", os.path.abspath(__file__), "--", "--worker", out, parts[0], parts[1]],
                       env=env, capture_output=True, text=True)
    text = r.stdout + r.stderr
    print("\n".join(l for l in text.splitlines() if "RESULT" in l or "rror" in l or "Traceback" in l
                    or l.startswith("  ")), flush=True)
    with open(os.path.join(out, "worker_log.txt"), "w") as f:
        f.write(text)
    if r.returncode != 0:
        raise SystemExit(f"worker failed ({r.returncode})")
