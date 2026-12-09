"""Camera bloom / glare in final renders (build with patch 0004): renders a small scene without and
with the effect, on the GPU path (Mesa software OpenGL) and the CPU path (BLENDER_POSTFX_CPU=1), and
compares both with the numpy reference applied to the render without the effect.

Run: blender -b --factory-startup -P postfx_render.py -- OUTDIR ["width;samples"]
"""
import bpy, json, math, os, shutil, subprocess, sys, tempfile, time, urllib.request

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "postfx"))

FX = dict(enabled=True, cutoff=0.0, bloom_power=8.0, glare_power=12.0, glare_rays=3,
          glare_angle=math.radians(15.0), glare_blur=0.001, spectral_intensity=0.6,
          spectral_shift=2.0, spread_start=0.0005, spread_end=0.25)


def install_mesa():
    bindir = os.path.dirname(bpy.app.binary_path)
    if os.path.exists(os.path.join(bindir, "libgallium_wgl.dll")):
        return
    req = urllib.request.Request("https://api.github.com/repos/pal1000/mesa-dist-win/releases/latest",
                                 headers={"User-Agent": "blender-test"})
    rel = json.load(urllib.request.urlopen(req))
    asset = next(a for a in rel["assets"] if "release-msvc" in a["name"] and a["name"].endswith(".7z"))
    tmp = tempfile.mkdtemp()
    archive = os.path.join(tmp, asset["name"])
    urllib.request.urlretrieve(asset["browser_download_url"], archive)
    subprocess.run(["7z", "x", "-y", "-o" + os.path.join(tmp, "mesa"), archive], check=True,
                   stdout=subprocess.DEVNULL)
    for name in ("opengl32.dll", "libgallium_wgl.dll", "libglapi.dll", "dxil.dll"):
        src = os.path.join(tmp, "mesa", "x64", name)
        if os.path.exists(src):
            shutil.copy(src, bindir)


def build_scene(width, samples, engine):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = engine
    sc.render.resolution_x = width
    sc.render.resolution_y = width * 9 // 16
    sc.render.resolution_percentage = 100
    sc.render.use_compositing = False
    sc.render.use_sequencer = False
    if engine == 'CYCLES':
        sc.cycles.device = 'CPU'
        sc.cycles.samples = samples
        sc.cycles.use_denoising = False
        sc.cycles.seed = 1
    else:
        sc.eevee.taa_render_samples = samples
    world = bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.02, 0.022, 0.03, 1)

    bpy.ops.object.camera_add(location=(0, -9, 2.2), rotation=(math.radians(84), 0, 0))
    sc.camera = bpy.context.object
    bpy.ops.mesh.primitive_plane_add(size=30)
    floor = bpy.data.materials.new("floor")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.3, 0.3, 0.3, 1)
    floor.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.25
    bpy.context.object.data.materials.append(floor)

    def emitter(loc, radius, color, strength):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=loc, segments=24, ring_count=12)
        m = bpy.data.materials.new("emit")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        e = nt.nodes.new("ShaderNodeEmission")
        e.inputs["Color"].default_value = color + (1,)
        e.inputs["Strength"].default_value = strength
        nt.links.new(e.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        bpy.context.object.data.materials.append(m)

    emitter((-2.5, 0, 2.6), 0.08, (1.0, 0.95, 0.85), 400.0)
    emitter((0.8, 2, 1.4), 0.12, (1.0, 0.45, 0.1), 80.0)
    emitter((2.8, 1, 3.2), 0.05, (0.3, 0.5, 1.0), 600.0)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.6, 0, 0.5))
    bpy.ops.object.light_add(type='AREA', location=(0, -3, 6))
    bpy.context.object.data.energy = 300
    return sc


def set_fx(cam, values):
    fx = cam.data.postfx
    for k, v in values.items():
        setattr(fx, k, v)


def render_exr(sc, path):
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t


def effects(sc):
    return [(e.name, e.node_group.name if e.node_group else None) for e in sc.compositor_effects]


def worker(out, width, samples, engine, tag):
    sc = build_scene(width, samples, engine)
    if hasattr(sc.render, "compositor_device"):
        sc.render.compositor_device = os.environ.get("POSTFX_COMPOSITOR_DEVICE", "CPU")
    cam = sc.camera
    assert hasattr(cam.data, "postfx"), "this build has no Camera.postfx"
    # A user effect first: ours must be added after it, right before the output.
    if os.environ.get("POSTFX_USER_EFFECT"):
        ng = bpy.data.node_groups.new("User Effect", 'CompositorNodeTree')
        ng.interface.new_socket("Image", in_out='INPUT', socket_type='NodeSocketColor')
        ng.interface.new_socket("Image", in_out='OUTPUT', socket_type='NodeSocketColor')
        gi, go = ng.nodes.new('NodeGroupInput'), ng.nodes.new('NodeGroupOutput')
        ng.links.new(gi.outputs[0], go.inputs[0])
        sc.compositor_effects.new("User Effect").node_group = ng
    set_fx(cam, dict(FX, enabled=False))
    print(f"RESULT {tag} effects off: {effects(sc)}", flush=True)
    t0 = render_exr(sc, os.path.join(out, f"{tag}_off.exr"))
    set_fx(cam, FX)
    print(f"RESULT {tag} effects on: {effects(sc)} compositing {sc.render.use_compositing} "
          f"device {getattr(sc.render, 'compositor_device', '?')}", flush=True)
    t1 = render_exr(sc, os.path.join(out, f"{tag}_on.exr"))
    set_fx(cam, dict(FX, enabled=False))
    set_fx(cam, dict(FX, enabled=True))
    print(f"RESULT {tag} effects after off/on: {effects(sc)}", flush=True)
    print(f"RESULT {tag} render off {t0:.1f}s on {t1:.1f}s", flush=True)


def load_exr(path):
    import numpy as np
    im = bpy.data.images.load(path)
    w, h = im.size
    px = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(px)
    return px.reshape(h, w, 4)


def compare(out, tags):
    import numpy as np
    import postfx_ref as R
    p = R.Params(**{k: (math.degrees(v) if k == "glare_angle" else v)
                    for k, v in FX.items() if k != "enabled"})
    tiles = []
    for tag in tags:
        off = load_exr(os.path.join(out, f"{tag}_off.exr"))
        on = load_exr(os.path.join(out, f"{tag}_on.exr"))
        h, w = off.shape[:2]
        ref = R.apply(off, max(w, h), p)
        d = np.abs(on[..., :3] - ref[..., :3]) / (np.abs(ref[..., :3]) + 0.01)
        print(f"RESULT {tag}: rel diff vs reference max {d.max():.2e} p99.9 {np.percentile(d, 99.9):.2e}; "
              f"energy off {off[..., :3].sum():.0f} on {on[..., :3].sum():.0f} ref {ref[..., :3].sum():.0f}",
              flush=True)
        for img in (off, on):
            x = img[..., :3] / (1.0 + img[..., :3] / 2.0)
            x = np.clip(x, 0, 1)
            x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
            tiles.append(np.concatenate([x, np.ones(x.shape[:2] + (1,))], axis=2))
    h, w = tiles[0].shape[:2]
    rows = len(tiles) // 2
    sheet = np.zeros((rows * h, 2 * w, 4), np.float32)
    for i, t in enumerate(tiles):
        r, c = i // 2, i % 2
        sheet[(rows - 1 - r) * h:(rows - r) * h, c * w:(c + 1) * w] = t
    im = bpy.data.images.new("sheet", 2 * w, rows * h)
    im.pixels.foreach_set(sheet.ravel())
    im.filepath_raw = os.path.join(out, "postfx_render_sheet.png")
    im.file_format = 'PNG'
    im.save()
    print("RESULT sheet rows (off | on):", ", ".join(tags), flush=True)


def run_child(out, args, env):
    r = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--gpu-backend", "opengl",
                        "-P", os.path.abspath(__file__), "--"] + args, env=env,
                       capture_output=True, text=True)
    text = r.stdout + r.stderr
    print("\n".join(l for l in text.splitlines() if "RESULT" in l or "bloom/glare" in l
                    or "rror" in l or "Traceback" in l or l.startswith("  File")), flush=True)
    with open(os.path.join(out, f"log_{args[-1]}.txt"), "w") as f:
        f.write(text)
    return r.returncode


if len(argv) >= 2 and argv[0] == "--worker":
    worker(argv[1], int(argv[2]), int(argv[3]), argv[4], argv[5])
elif len(argv) >= 2 and argv[0] == "--compare":
    compare(argv[1], argv[2].split(","))
else:
    out = os.path.abspath(argv[0] if argv else "out")
    os.makedirs(out, exist_ok=True)
    parts = (argv[1] if len(argv) > 1 else "480;16").split(";")
    width, samples = parts[0], parts[1]
    try:
        install_mesa()
    except Exception as exc:
        print("Mesa install failed:", exc, flush=True)
    base = dict(os.environ, GALLIUM_DRIVER="llvmpipe")
    gpu = dict(base, POSTFX_COMPOSITOR_DEVICE="GPU", POSTFX_USER_EFFECT="1")
    cpu = dict(base, POSTFX_COMPOSITOR_DEVICE="CPU")
    tags = []
    for engine, env, tag in (("CYCLES", gpu, "cycles_gpu"), ("CYCLES", cpu, "cycles_cpu"),
                             ("BLENDER_EEVEE", gpu, "eevee_gpu")):
        rc = run_child(out, ["--worker", out, width, samples, engine, tag], env)
        if rc == 0:
            tags.append(tag)
        else:
            print(f"RESULT {tag} failed rc={rc}", flush=True)
    run_child(out, ["--compare", out, ",".join(tags), "compare"], base)
