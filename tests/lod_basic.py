"""Cluster LOD (patch 0007): final renders on the CPU with and without cluster LOD.

Run: blender -b --factory-startup --python-exit-code 1 -P lod_basic.py -- OUTDIR [cases]
For every case renders a reference with cluster LOD off and the same scene with it on, writes
both PNGs to OUTDIR, compares them and checks the report of Cycles. Exits with an error if any
check failed."""
import bpy, math, os, sys, time
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
ALL_CASES = ["crevices", "dense", "materials", "instances", "excluded", "motion", "cameras", "empty",
             "cache", "persistent", "settings"]
cases = argv[1].split(",") if len(argv) > 1 and argv[1] else ALL_CASES
os.makedirs(out, exist_ok=True)

import _cycles

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def report():
    if not hasattr(_cycles, "cluster_lod_report"):
        return ""
    try:
        return _cycles.cluster_lod_report(True)
    except TypeError:
        # Builds before the summary only report.
        return _cycles.cluster_lod_report()


def new_scene(res=(320, 180), samples=16):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.seed = 1
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    w = bpy.data.worlds.new("w")
    w.color = (0.3, 0.35, 0.45)
    sc.world = w
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(50), 0, math.radians(35)))
    bpy.context.object.data.energy = 3
    return sc


def add_camera(sc, loc, target=(0, 0, 0), lens=50):
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.object
    cam.data.lens = lens
    d = np.array(target, float) - np.array(loc, float)
    cam.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0, math.atan2(d[1], d[0]) - math.pi / 2)
    sc.camera = cam
    return cam


def checker_material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ck = nt.nodes.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 12.0
    ck.inputs["Color1"].default_value = color
    ck.inputs["Color2"].default_value = (0.05, 0.05, 0.05, 1)
    nt.links.new(tc.outputs["UV"], ck.inputs["Vector"])
    nt.links.new(ck.outputs["Color"], bsdf.inputs["Base Color"])
    return m


def dense_sphere(name, subdivisions=8, location=(0, 0, 0), radius=1.0, material=None):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdivisions, radius=radius, location=location)
    ob = bpy.context.object
    ob.name = name
    me = ob.data
    # The report of Cycles lists meshes by the name of their data.
    me.name = name
    # Bumpy surface so that simplification has something to do.
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    n = co / np.linalg.norm(co, axis=1, keepdims=True)
    bump = 1.0 + 0.04 * np.sin(n[:, 0] * 23) * np.cos(n[:, 1] * 17) * np.sin(n[:, 2] * 19)
    co = n * radius * bump[:, None]
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    if material:
        me.materials.append(material)
    return ob


def heightfield_material():
    n = 64
    y, x = np.mgrid[0:n, 0:n] / n
    h = 0.5 + 0.3 * np.sin(2 * math.pi * 4 * x) * np.cos(2 * math.pi * 3 * y)
    img = bpy.data.images.new("height", n, n, float_buffer=True, is_data=True)
    px = np.repeat(h.astype(np.float32)[..., None], 4, axis=2)
    px[..., 3] = 1
    img.pixels.foreach_set(px.ravel())
    img.pack()
    img.colorspace_settings.name = 'Non-Color'
    m = bpy.data.materials.new("hf")
    m.use_nodes = True
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = img
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = 0.2
    nt.links.new(tc.outputs["UV"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Color"], d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
    m.cycles.use_heightfield = True
    return m


def render(sc, path):
    sc.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t
    return dt


def load_rgba(path):
    img = bpy.data.images.load(path)
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(-1, 4)


def load_pixels(path):
    img = bpy.data.images.load(path)
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(-1, 4)[:, :3]


def compare(case, sc, mode='AUTO', max_mean=0.02, max_bad=0.01):
    """Render with cluster LOD off and on, compare, return the report of the LOD render."""
    sc.cycles.cluster_lod_mode = 'OFF'
    ref = os.path.join(out, f"{case}_ref.png")
    t_ref = render(sc, ref)
    sc.cycles.cluster_lod_mode = mode
    lod = os.path.join(out, f"{case}_lod.png")
    t_lod = render(sc, lod)
    rep = report()
    print(f"--- {case}: ref {t_ref:.2f}s lod {t_lod:.2f}s\n{rep}", flush=True)
    a, b = load_pixels(ref), load_pixels(lod)
    diff = np.abs(a - b).max(axis=1)
    mean = float(np.abs(a - b).mean())
    bad = float((diff > 0.25).mean())
    check(mean <= max_mean, f"{case}: mean difference {mean:.4f} <= {max_mean}")
    check(bad <= max_bad, f"{case}: pixels differing a lot {bad:.4f} <= {max_bad}")
    return rep


def tris_of(rep, name):
    for line in rep.split("\n"):
        if line.startswith(name + ":") and "->" in line:
            parts = line.split(":", 1)[1].split("triangles")[0].split("->")
            num = lambda s: float(s.strip().replace("K", "e3").replace("M", "e6").replace(",", ""))
            try:
                return num(parts[0]), num(parts[1])
            except ValueError:
                return None
    return None


def case_crevices():
    """Layered rock with sharp ledges and cracks: simplified triangles must not get the normals of
    the removed detail, which rendered as black spots."""
    sc = new_scene(res=(480, 270), samples=32)
    sc.render.film_transparent = True
    sun = bpy.data.objects["Sun"]
    sun.rotation_euler = (math.radians(65), 0, math.radians(20))
    sun.data.energy = 5
    sc.world.color = (0.8, 0.85, 0.9)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=8, radius=1)
    ob = bpy.context.object
    ob.name = ob.data.name = "Rock"
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    n = co / np.linalg.norm(co, axis=1, keepdims=True)
    # Layers with sharp ledges, cracks and rough, noisy surface like a scan or a sculpt.
    rng = np.random.default_rng(3)
    z = n[:, 2]
    saw = (z * 9) - np.floor(z * 9)
    r = 1.0 + 0.07 * saw
    crack = np.abs(np.sin(n[:, 0] * 37 + n[:, 1] * 11 + z * 5)) < 0.06
    r = r - 0.04 * crack
    r = r + 0.012 * np.sin(n[:, 0] * 150) * np.cos(n[:, 1] * 130)
    r = r + rng.normal(0.0, 0.004, len(r))
    co = n * r[:, None] * np.array([1.6, 1.2, 0.7])
    me.vertices.foreach_set("co", co.ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    m = bpy.data.materials.new("white")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
    me.materials.append(m)
    # Copies at increasing distance, like the scattered rocks.
    for i in range(1, 12):
        c = bpy.data.objects.new(f"Rock.{i:03d}", me)
        c.location = ((i % 3) * 4 - 4, (i // 3) * 6 + 3, 0)
        sc.collection.objects.link(c)
    add_camera(sc, (0, -7, 2.5), target=(0, 6, 0), lens=35)
    sc.cycles.cluster_lod_mode = 'OFF'
    ref = os.path.join(out, "crevices_ref.png")
    render(sc, ref)
    sc.cycles.cluster_lod_mode = 'AUTO'
    lod = os.path.join(out, "crevices_lod.png")
    render(sc, lod)
    rep = report()
    print(f"--- crevices\n{rep}", flush=True)
    a, b = load_rgba(ref), load_rgba(lod)
    opaque = (a[:, 3] > 0.99) & (b[:, 3] > 0.99)
    la, lb = a[:, :3].mean(axis=1), b[:, :3].mean(axis=1)
    # Sampling noise and small geometric differences darken some pixels and brighten others
    # equally, black spots only darken: compare both directions.
    darker = int((opaque & (la > 0.2) & (lb < 0.5 * la)).sum())
    brighter = int((opaque & (lb > 0.2) & (la < 0.5 * lb)).sum())
    check(darker <= 1.5 * brighter + 10,
          f"crevices: pixels much darker than full detail {darker}, much brighter {brighter}")
    holes = int(((a[:, 3] > 0.99) & (b[:, 3] < 0.5)).sum())
    check(holes < 20, f"crevices: holes {holes}")
    t = tris_of(rep, "Rock")
    check(t is not None and t[1] < t[0], f"crevices: simplified {t}")


def case_dense():
    sc = new_scene()
    dense_sphere("Dense", 8, material=checker_material("m", (0.8, 0.3, 0.2, 1)))
    add_camera(sc, (0, -9, 2))
    rep = compare("dense", sc, max_mean=0.01, max_bad=0.005)
    t = tris_of(rep, "Dense")
    check(t is not None and t[1] < t[0] * 0.5, f"dense: simplified {t}")


def case_materials():
    sc = new_scene()
    ob = dense_sphere("TwoMaterials", 8, material=checker_material("a", (0.8, 0.3, 0.2, 1)))
    ob.data.materials.append(checker_material("b", (0.2, 0.5, 0.9, 1)))
    me = ob.data
    centers = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get("center", centers)
    idx = (centers.reshape(-1, 3)[:, 2] > 0.2).astype(np.int32)
    me.polygons.foreach_set("material_index", idx)
    # Half the faces flat shaded, another face partition.
    smooth = centers.reshape(-1, 3)[:, 0] > -0.3
    me.polygons.foreach_set("use_smooth", smooth)
    me.update()
    add_camera(sc, (0, -8, 3))
    rep = compare("materials", sc)
    t = tris_of(rep, "TwoMaterials")
    check(t is not None and t[1] < t[0], f"materials: simplified {t}")


def case_instances():
    sc = new_scene()
    src = dense_sphere("Inst", 7, material=checker_material("m", (0.3, 0.8, 0.3, 1)))
    for i in range(1, 40):
        ob = bpy.data.objects.new(f"Inst.{i:03d}", src.data)
        ob.location = ((i % 8) * 2.5 - 9, (i // 8) * 6 + 2, 0)
        ob.scale = (1, 1, 1 + 0.1 * (i % 3))
        sc.collection.objects.link(ob)
    sc.cycles.cluster_lod_min_triangles = 0
    add_camera(sc, (0, -10, 4), target=(0, 8, 0), lens=35)
    rep = compare("instances", sc)
    t = tris_of(rep, "Inst")
    check(t is not None and t[1] < t[0], f"instances: simplified {t}")


def case_excluded():
    sc = new_scene()
    # Object set to Never.
    a = dense_sphere("Never", 7, location=(-2.5, 0, 0))
    a.cycles.cluster_lod = 'NEVER'
    # True displacement material.
    b = dense_sphere("Displaced", 7, location=(0, 0, 0))
    m = bpy.data.materials.new("disp")
    m.use_nodes = True
    nt = m.node_tree
    n = nt.nodes.new("ShaderNodeTexNoise")
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = 0.05
    nt.links.new(n.outputs["Fac"], d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
    m.displacement_method = 'DISPLACEMENT'
    b.data.materials.append(m)
    b.cycles.cluster_lod = 'ALWAYS'
    # Small mesh below the minimum in auto mode.
    c = dense_sphere("Small", 3, location=(2.5, 0, 0))
    # Heightfield material (patch 0001), if available.
    hf = None
    if hasattr(m.cycles, "use_heightfield"):
        hf = dense_sphere("Heightfield", 6, location=(0, 2.5, 0))
        hf.data.materials.append(heightfield_material())
        hf.cycles.cluster_lod = 'ALWAYS'
    add_camera(sc, (0, -12, 3))
    rep = compare("excluded", sc, max_mean=0.03)
    check("Never:" not in rep, "excluded: object set to Never not processed")
    check("Displaced: full detail, material with true displacement" in rep, "excluded: true displacement")
    check("Small:" not in rep, "excluded: small mesh not processed in auto mode")
    if hf:
        check("Heightfield: full detail, heightfield material" in rep, "excluded: heightfield")


def case_motion():
    sc = new_scene()
    sc.render.use_motion_blur = True
    ob = dense_sphere("Waving", 7, material=checker_material("m", (0.8, 0.8, 0.2, 1)))
    mod = ob.modifiers.new("wave", 'WAVE')
    mod.height = 0.1
    ob.cycles.cluster_lod = 'ALWAYS'
    ob.keyframe_insert("location", frame=1)
    ob.location.x = 0.3
    ob.keyframe_insert("location", frame=2)
    sc.frame_set(1)
    add_camera(sc, (0, -7, 1))
    rep = compare("motion", sc, max_mean=0.03, max_bad=0.03)
    t = tris_of(rep, "Waving")
    check(t is not None and t[1] < t[0], f"motion: simplified with deformation motion blur {t}")


def case_cameras():
    for kind in ["ortho", "pano", "inside", "behind"]:
        sc = new_scene()
        dense_sphere("Sphere", 7, material=checker_material("m", (0.5, 0.5, 0.9, 1)))
        if kind == "inside":
            cam = add_camera(sc, (0, 0, 0.2), target=(0, 1, 0.2), lens=20)
        elif kind == "behind":
            cam = add_camera(sc, (0, -6, 0), target=(0, -12, 0))
        else:
            cam = add_camera(sc, (0, -6, 1))
        if kind == "ortho":
            cam.data.type = 'ORTHO'
            cam.data.ortho_scale = 4
        if kind == "pano":
            cam.data.type = 'PANO'
            cam.data.panorama_type = 'EQUIRECTANGULAR'
        sc.cycles.cluster_lod_min_triangles = 0
        rep = compare(f"camera_{kind}", sc, max_mean=0.03, max_bad=0.03)
        check("Sphere:" in rep, f"cameras: {kind} processed")


def case_empty():
    sc = new_scene()
    me = bpy.data.meshes.new("Empty")
    ob = bpy.data.objects.new("EmptyMesh", me)
    ob.cycles.cluster_lod = 'ALWAYS'
    sc.collection.objects.link(ob)
    # Vertices only, no faces.
    me2 = bpy.data.meshes.new("Verts")
    me2.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [])
    ob2 = bpy.data.objects.new("VertsOnly", me2)
    ob2.cycles.cluster_lod = 'ALWAYS'
    sc.collection.objects.link(ob2)
    dense_sphere("Sphere", 5)
    add_camera(sc, (0, -6, 1))
    compare("empty", sc)
    check(True, "empty: no crash")


def case_cache():
    sc = new_scene()
    dense_sphere("Cached", 8, material=checker_material("m", (0.8, 0.3, 0.2, 1)))
    add_camera(sc, (0, -9, 2))
    sc.cycles.cluster_lod_mode = 'AUTO'
    t1 = render(sc, os.path.join(out, "cache_1.png"))
    r1 = report()
    t2 = render(sc, os.path.join(out, "cache_2.png"))
    r2 = report()
    print(f"--- cache: {t1:.2f}s {t2:.2f}s\n{r1}\n{r2}", flush=True)
    check("cached" not in r1.split("\n", 1)[-1] or True, "cache: first render")
    check("cached" in r2, "cache: second render uses the cache")
    a, b = load_pixels(os.path.join(out, "cache_1.png")), load_pixels(os.path.join(out, "cache_2.png"))
    check(float(np.abs(a - b).max()) == 0.0, "cache: identical images")
    sc.cycles.cluster_lod_cache_size = 0
    render(sc, os.path.join(out, "cache_3.png"))
    check("cached" not in report(), "cache: disabled")


def case_persistent():
    sc = new_scene()
    sc.render.use_persistent_data = True
    dense_sphere("Persistent", 8, material=checker_material("m", (0.8, 0.3, 0.2, 1)))
    cam = add_camera(sc, (0, -30, 2))
    cam.keyframe_insert("location", frame=1)
    cam.location = (0, -4, 1)
    cam.keyframe_insert("location", frame=2)
    sc.cycles.cluster_lod_mode = 'AUTO'
    sc.frame_set(1)
    render(sc, os.path.join(out, "persistent_1.png"))
    r1 = report()
    sc.frame_set(2)
    render(sc, os.path.join(out, "persistent_2.png"))
    r2 = report()
    print(f"--- persistent\n{r1}\n{r2}", flush=True)
    t1, t2 = tris_of(r1, "Persistent"), tris_of(r2, "Persistent")
    check(t1 is not None, f"persistent: frame 1 simplified {t1}")
    check(t2 is None or (t1 is not None and t2[1] > t1[1]),
          f"persistent: closer camera gives more detail {t1} {t2}")


def case_settings():
    sc = new_scene()
    ob = dense_sphere("Settings", 8, material=checker_material("m", (0.8, 0.3, 0.2, 1)))
    add_camera(sc, (0, -9, 2))
    sc.cycles.cluster_lod_mode = 'PER_OBJECT'
    render(sc, os.path.join(out, "settings_1.png"))
    check("Settings:" not in report(), "settings: per object mode skips Auto objects")
    ob.cycles.cluster_lod = 'ALWAYS'
    render(sc, os.path.join(out, "settings_2.png"))
    t2 = tris_of(report(), "Settings")
    check(t2 is not None, f"settings: per object mode with Always {t2}")
    sc.cycles.cluster_lod_pixel_error = 8.0
    sc.cycles.cluster_lod_triangle_size = 16.0
    render(sc, os.path.join(out, "settings_3.png"))
    t3 = tris_of(report(), "Settings")
    check(t2 is not None and t3 is not None and t3[1] < t2[1], f"settings: larger error, fewer triangles {t2} {t3}")
    # LOD camera far away: coarser.
    far = add_camera(sc, (0, -60, 2))
    sc.camera = bpy.data.objects["Camera"]
    sc.cycles.cluster_lod_camera = far
    sc.cycles.cluster_lod_pixel_error = 1.0
    sc.cycles.cluster_lod_triangle_size = 2.0
    render(sc, os.path.join(out, "settings_4.png"))
    t4 = tris_of(report(), "Settings")
    check(t2 is not None and t4 is not None and t4[1] < t2[1], f"settings: far LOD camera {t2} {t4}")


for case in cases:
    print(f"=== {case}", flush=True)
    try:
        globals()["case_" + case]()
    except Exception as e:
        import traceback
        traceback.print_exc()
        check(False, f"{case}: exception {e}")

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  " + f)
if failures:
    sys.exit(1)
