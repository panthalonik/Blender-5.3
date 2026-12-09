"""Physical lens camera (build with patch 0005): renders a test scene with the plain camera and with
every lens preset, and checks that the Depth and Mist passes keep their values with the physical lens.

Run: blender -b --factory-startup -P lens_render.py -- OUTDIR ["width;samples"]
Writes PNG renders, multilayer EXRs and RESULT lines (also in lens_results.json).
"""
import bpy, json, math, os, sys, time

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else os.path.abspath("lens_out")
opts = (argv[1] if len(argv) > 1 else "480;64").split(";")
WIDTH, SAMPLES = int(opts[0]), int(opts[1])
ONLY_PASSES = len(opts) > 2 and opts[2] == "passes"
REAL_LENSES = len(opts) > 2 and opts[2] == "real"
os.makedirs(OUT, exist_ok=True)
results = {}


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = SAMPLES
    sc.cycles.use_denoising = False
    sc.cycles.seed = 1
    sc.render.resolution_x = WIDTH
    sc.render.resolution_y = WIDTH * 2 // 3
    sc.render.resolution_percentage = 100
    sc.render.use_compositing = False
    sc.render.use_sequencer = False
    vl = sc.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_mist = True
    world = bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.25, 0.3, 0.4, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    world.mist_settings.start = 0.0
    world.mist_settings.depth = 20.0
    world.mist_settings.falloff = 'LINEAR'

    bpy.ops.object.camera_add(location=(0, -6, 1.2), rotation=(math.radians(85), 0, 0))
    sc.camera = bpy.context.object
    sc.camera.name = "Cam"
    sc.camera.data.name = "Cam"

    bpy.ops.mesh.primitive_plane_add(size=60)
    floor = bpy.data.materials.new("floor")
    floor.use_nodes = True
    nt = floor.node_tree
    checker = nt.nodes.new("ShaderNodeTexChecker")
    checker.inputs["Scale"].default_value = 60.0
    checker.inputs["Color1"].default_value = (0.8, 0.8, 0.8, 1)
    checker.inputs["Color2"].default_value = (0.05, 0.05, 0.05, 1)
    nt.links.new(checker.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    nt.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
    bpy.context.object.data.materials.append(floor)

    def material(color, strength=0.0):
        m = bpy.data.materials.new("m")
        m.use_nodes = True
        nt = m.node_tree
        if strength > 0.0:
            nt.nodes.remove(nt.nodes["Principled BSDF"])
            e = nt.nodes.new("ShaderNodeEmission")
            e.inputs["Color"].default_value = color + (1,)
            e.inputs["Strength"].default_value = strength
            nt.links.new(e.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        else:
            nt.nodes["Principled BSDF"].inputs["Base Color"].default_value = color + (1,)
        return m

    # Cubes from 2 m to 14 m in front of the camera; the one at 4 m is in focus.
    for i, y in enumerate((-4.0, -2.0, 0.0, 3.0, 8.0)):
        bpy.ops.mesh.primitive_cube_add(size=0.8, location=(-1.6 + i * 0.8, y, 0.4))
        bpy.context.object.data.materials.append(material((0.8, 0.3 + 0.1 * i, 0.2)))
    # Small lights near the camera and far away for bokeh, and a grid near the frame edges.
    for x in range(-5, 6):
        for z in (0.6, 1.2, 1.8):
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=(x * 0.9, 14.0, z * 2.0),
                                                 segments=12, ring_count=6)
            bpy.context.object.data.materials.append(material((1.0, 0.85, 0.6), 300.0))
    for x in range(-3, 4):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.006, location=(x * 0.16, -4.9, 1.05 + (x % 2) * 0.12),
                                             segments=12, ring_count=6)
        bpy.context.object.data.materials.append(material((0.6, 0.8, 1.0), 400.0))
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(50), 0, math.radians(30)))
    bpy.context.object.data.energy = 3.0
    return sc


def setup_camera(sc, use_dof, fstop=2.0, physical=False):
    cam = sc.camera.data
    cam.lens = 50.0
    cam.dof.use_dof = use_dof
    cam.dof.focus_distance = 4.0
    cam.dof.aperture_fstop = fstop
    cam.dof.aperture_blades = 0
    cam.dof.aperture_ratio = 1.0
    cam.cycles_lens.use_physical = physical


def apply_preset(sc, path):
    src = open(path).read().replace("bpy.context.camera", "bpy.data.cameras['Cam']")
    exec(compile(src, path, "exec"), {"bpy": bpy})
    cam = sc.camera.data
    cam.dof.focus_distance = 4.0


def read_passes(path):
    try:
        import OpenImageIO as oiio
        import numpy as np
    except ImportError:
        return None
    inp = oiio.ImageInput.open(path)
    if not inp:
        return None
    names, planes = [], []
    sub = 0
    while inp.seek_subimage(sub, 0):
        spec = inp.spec()
        data = np.asarray(inp.read_image(sub, 0, 0, spec.nchannels, "float"))
        data = data.reshape(spec.height, spec.width, spec.nchannels)
        for i, n in enumerate(spec.channelnames):
            names.append(n)
            planes.append(data[:, :, i])
        sub += 1
    inp.close()
    print(f"RESULT channels {names}", flush=True)

    def chan(suffix):
        for n, plane in zip(names, planes):
            if n.endswith(suffix):
                return plane
        return None
    def first(*suffixes):
        for suffix in suffixes:
            c = chan(suffix)
            if c is not None:
                return c
        return None
    return {"R": first("Combined.R", "R"), "G": first("Combined.G", "G"), "B": first("Combined.B", "B"),
            "Z": first("Depth.Z", "Depth.V", "Depth.X", "Depth"),
            "Mist": first("Mist.Z", "Mist.V", "Mist.X", "Mist")}


def render(sc, tag):
    s = sc.render.image_settings
    if hasattr(s, "media_type"):
        s.media_type = 'MULTI_LAYER_IMAGE'
    s.file_format = 'OPEN_EXR_MULTILAYER'
    s.color_depth = '32'
    exr = os.path.join(OUT, f"{tag}.exr")
    sc.render.filepath = exr
    sc.render.use_file_extension = False
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t
    rr = bpy.data.images["Render Result"]
    if hasattr(s, "media_type"):
        s.media_type = 'IMAGE'
    s.file_format = 'PNG'
    s.color_mode = 'RGB'
    s.color_depth = '8'
    rr.save_render(os.path.join(OUT, f"{tag}.png"), scene=sc)
    info = {"time": round(dt, 2)}
    p = read_passes(exr)
    if p is not None:
        import numpy as np
        h, w = p["R"].shape
        cy, cx = slice(h * 2 // 5, h * 3 // 5), slice(w * 2 // 5, w * 3 // 5)
        lum = 0.2126 * p["R"] + 0.7152 * p["G"] + 0.0722 * p["B"]
        info["center_lum"] = float(lum[cy, cx].mean())
        info["corner_lum"] = float(lum[: h // 8, : w // 8].mean())
        info["nan"] = int(np.isnan(lum).sum() + np.isinf(lum).sum())
        for k in ("Z", "Mist"):
            if p[k] is not None:
                v = p[k]
                info[k + "_center"] = float(np.median(v[cy, cx]))
                info[k + "_bottom"] = float(np.median(v[h * 3 // 4:, w // 3: w * 2 // 3]))
                info[k + "_zero_frac"] = float((v <= 0.0).mean())
    results[tag] = info
    print(f"RESULT {tag} {json.dumps(info)}", flush=True)


sc = build_scene()
assert hasattr(sc.camera.data, "cycles_lens"), "this build has no Camera.cycles_lens"

# Plain camera references.
setup_camera(sc, use_dof=False)
render(sc, "00_pinhole")
setup_camera(sc, use_dof=True, fstop=2.0)
render(sc, "01_thin_lens_f2")

# Physical lens without and with depth of field: Depth and Mist must match the plain camera.
setup_camera(sc, use_dof=False, physical=True)
sc.camera.data.cycles_lens.vignetting = 0.0
render(sc, "02_physical_no_dof")
setup_camera(sc, use_dof=True, fstop=2.0, physical=True)
sc.camera.data.cycles_lens.vignetting = 1.0
render(sc, "03_physical_f2")

if REAL_LENSES:
    # Every real lens of the list, with the sensor width of its data (the framing Lens Sim shows).
    items = [i.identifier for i in sc.camera.data.cycles_lens.bl_rna.properties["design"].enum_items]
    real = [i for i in items if i.startswith("LENS_")]
    print(f"RESULT real lenses {len(real)}", flush=True)
    from cycles import properties as cprops
    for ident in real:
        setup_camera(sc, use_dof=True, physical=True)
        cam = sc.camera.data
        cam.cycles_lens.design = ident
        cam.dof.focus_distance = 4.0
        entry = cprops.lens_db_entry(ident)
        cam.sensor_width = entry[5]
        tag = "r" + ident[5:] + "_" + entry[0].replace(" ", "_").replace(",", "").replace("/", "-")
        print(f"RESULT {tag} lens {cam.lens} fstop {cam.dof.aperture_fstop} sensor {cam.sensor_width}", flush=True)
        render(sc, tag)
    with open(os.path.join(OUT, "lens_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    sys.exit(0)

if ONLY_PASSES:
    with open(os.path.join(OUT, "lens_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    sys.exit(0)

# Every preset.
paths = bpy.utils.preset_paths("cycles/lens")
presets = sorted(f for p in paths for f in (os.path.join(p, n) for n in os.listdir(p)) if f.endswith(".py"))
print(f"RESULT presets {len(presets)} {[os.path.basename(p) for p in presets]}", flush=True)
for i, path in enumerate(presets):
    setup_camera(sc, use_dof=True)
    sc.camera.data.cycles_lens.cat_eye = 0.0
    sc.camera.data.cycles_lens.bokeh_rim = 0.0
    sc.camera.data.cycles_lens.dispersion = False
    apply_preset(sc, path)
    render(sc, f"{10 + i:02d}_{os.path.splitext(os.path.basename(path))[0]}")

with open(os.path.join(OUT, "lens_results.json"), "w") as f:
    json.dump(results, f, indent=1)
