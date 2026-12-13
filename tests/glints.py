"""Glints of the Principled BSDF (patch 0011), Cycles CPU.

Run: blender -b --factory-startup --python-exit-code 1 -P glints.py -- OUTDIR"""
import bpy, math, os, sys, time
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def black_world(sc):
    w = bpy.data.worlds.new("w")
    w.color = (0, 0, 0)
    if w.node_tree is not None:
        for n in w.node_tree.nodes:
            if n.type == 'BACKGROUND':
                n.inputs["Strength"].default_value = 0.0
    sc.world = w


def principled_material(name, **inputs):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    for k, v in inputs.items():
        bsdf.inputs[k].default_value = v
    return mat, bsdf


def stats_scene(res=128, samples=16):
    """Orthographic camera straight down on a plane, sun from a fixed direction: without glints
    every pixel has the same value."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.pixel_filter_type = 'BOX'
    sc.cycles.filter_width = 1.0
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.view_settings.view_transform = 'Standard'
    black_world(sc)
    bpy.ops.mesh.primitive_plane_add(size=4.0)
    plane = bpy.context.object
    bpy.ops.object.camera_add(location=(0, 0, 5))
    cam = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 2.0
    sc.camera = cam
    sun_data = bpy.data.lights.new("sun", 'SUN')
    sun_data.energy = 3.0
    sun_data.angle = 0.0
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (math.radians(20), 0, 0)
    sc.collection.objects.link(sun)
    mat, bsdf = principled_material(
        "m", **{"Base Color": (0, 0, 0, 1), "Roughness": 0.4, "Glint Weight": 1.0,
                "Glint Size": 0.002, "Glint Density": 0.3})
    plane.data.materials.append(mat)
    return sc, plane, cam, bsdf


def render(sc, name):
    path = os.path.join(out, name + ".exr")
    sc.render.filepath = path
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[..., :3].mean(axis=2), dt


def save_png(arr, name, exposure=1.0):
    """Grey preview, simple tone curve."""
    h, w = arr.shape[:2]
    rgb = arr if arr.ndim == 3 else np.repeat(arr[..., None], 3, axis=2)
    v = rgb * exposure
    v = v / (1.0 + v)
    v = np.clip(v, 0, 1) ** (1 / 2.2)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.concatenate([v, np.ones((h, w, 1), np.float32)], axis=2)
                           .astype(np.float32).ravel())
    img.filepath_raw = os.path.join(out, name + ".png")
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def rel_std(a):
    return float(a.std() / max(a.mean(), 1e-9))


# Sockets ------------------------------------------------------------------------------------
bpy.ops.wm.read_factory_settings(use_empty=True)
m, b = principled_material("defaults")
check(abs(b.inputs["Glint Weight"].default_value) < 1e-9, "Glint Weight defaults to 0")
check(abs(b.inputs["Glint Size"].default_value - 0.002) < 1e-7, "Glint Size defaults to 2 mm")
check(abs(b.inputs["Glint Density"].default_value - 0.5) < 1e-7, "Glint Density defaults to 0.5")

# Energy and sparkles ------------------------------------------------------------------------
sc, plane, cam, bsdf = stats_scene()
bsdf.inputs["Glint Weight"].default_value = 0.0
smooth, t_smooth = render(sc, "smooth")
bsdf.inputs["Glint Weight"].default_value = 1.0
glint, t_glint = render(sc, "glint")
print(f"smooth mean {smooth.mean():.5f} rel std {rel_std(smooth):.4f}  {t_smooth:.2f} s")
print(f"glint  mean {glint.mean():.5f} rel std {rel_std(glint):.4f}  {t_glint:.2f} s")
check(smooth.mean() > 1e-3, "the sun highlight is visible without glints")
check(rel_std(smooth) < 0.05, "without glints the plane is uniform")
check(abs(glint.mean() / smooth.mean() - 1.0) < 0.05,
      f"glints keep the energy: mean ratio {glint.mean() / smooth.mean():.4f}")
check(rel_std(glint) > 0.5, f"glints make sparkles: relative std {rel_std(glint):.3f}")
check(float(glint.max()) > 5.0 * smooth.mean(), "sparkles are much brighter than the smooth highlight")
save_png(np.concatenate([smooth, glint], axis=1) / max(smooth.mean(), 1e-6) * 0.5,
         "stats_smooth_vs_glints")

# Weight in between ---------------------------------------------------------------------------
bsdf.inputs["Glint Weight"].default_value = 0.5
half, _ = render(sc, "half")
check(0.3 * rel_std(glint) < rel_std(half) < 0.7 * rel_std(glint),
      f"weight 0.5 halves the sparkles: {rel_std(half):.3f} vs {rel_std(glint):.3f}")
bsdf.inputs["Glint Weight"].default_value = 1.0

# Density ----------------------------------------------------------------------------------
bsdf.inputs["Glint Density"].default_value = 0.0
sparse, _ = render(sc, "density0")
bsdf.inputs["Glint Density"].default_value = 0.8
dense, _ = render(sc, "density08")
bsdf.inputs["Glint Density"].default_value = 0.3
print(f"density 0 rel std {rel_std(sparse):.3f}, 0.3 {rel_std(glint):.3f}, 0.8 {rel_std(dense):.3f}")
check(rel_std(sparse) > rel_std(glint) > rel_std(dense), "lower density gives stronger sparkles")
check(abs(sparse.mean() / smooth.mean() - 1.0) < 0.15 and abs(dense.mean() / smooth.mean() - 1.0) < 0.05,
      f"energy at density 0 and 0.8: {sparse.mean() / smooth.mean():.3f}, {dense.mean() / smooth.mean():.3f}")

# Far away: many flakes per pixel ------------------------------------------------------------
bsdf.inputs["Glint Size"].default_value = 0.00001
far, _ = render(sc, "far")
check(rel_std(far) < 0.1, f"flakes far below the pixel size give the smooth highlight: {rel_std(far):.3f}")
check(abs(far.mean() / smooth.mean() - 1.0) < 0.03, f"and the same energy: {far.mean() / smooth.mean():.4f}")
bsdf.inputs["Glint Size"].default_value = 0.002

# Stable sparkles: not sampling noise ----------------------------------------------------------
sc.cycles.seed = 7
glint_seed7, _ = render(sc, "glint_seed7")
sc.cycles.seed = 0
corr = float(np.corrcoef(glint.ravel(), glint_seed7.ravel())[0, 1])
check(corr > 0.9, f"the same sparkles with another sampling seed: correlation {corr:.3f}")

# Attached to the object --------------------------------------------------------------------
offset = (0.37, -1.23, 0.5)
for ob in (plane, cam):
    ob.location = tuple(a + b for a, b in zip(ob.location, offset))
moved, _ = render(sc, "moved")
diff = float(np.abs(moved - glint).mean() / glint.mean())
check(diff < 0.05, f"moving the object and camera together keeps the sparkles: diff {diff:.4f}")
for ob in (plane, cam):
    ob.location = tuple(a - b for a, b in zip(ob.location, offset))
plane.location = (0.5, 0.0, 0.0)
shifted, _ = render(sc, "object_moved")
plane.location = (0.0, 0.0, 0.0)
corr_shift = float(np.corrcoef(shifted.ravel(), glint.ravel())[0, 1])
check(corr_shift < 0.3, f"moving only the object moves the sparkles: correlation {corr_shift:.3f}")

# Metallic ----------------------------------------------------------------------------------
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Base Color"].default_value = (0.9, 0.9, 0.9, 1)
metal_glint, _ = render(sc, "metal_glint")
bsdf.inputs["Glint Weight"].default_value = 0.0
metal_smooth, _ = render(sc, "metal_smooth")
check(rel_std(metal_glint) > 0.5 and abs(metal_glint.mean() / metal_smooth.mean() - 1) < 0.05,
      f"metallic glints: rel std {rel_std(metal_glint):.3f}, mean ratio "
      f"{metal_glint.mean() / metal_smooth.mean():.4f}")

# Demo: ground under a low sun, perspective ---------------------------------------------------
def demo(weight, density, name):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 32
    sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    sc.render.image_settings.file_format = 'PNG'
    w = bpy.data.worlds.new("w")
    sc.world = w
    bg = w.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.35, 0.45, 0.6, 1)
    bg.inputs["Strength"].default_value = 0.6
    bpy.ops.mesh.primitive_plane_add(size=200.0)
    ground = bpy.context.object
    mat, b = principled_material(
        "ground", **{"Base Color": (0.3, 0.31, 0.33, 1), "Roughness": 0.45, "Glint Weight": weight,
                   "Glint Size": 0.002, "Glint Density": density})
    ground.data.materials.append(mat)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(1.4, 7.0, 0.5), segments=64,
                                         ring_count=32)
    bpy.ops.object.shade_smooth()
    ball = bpy.context.object
    mat2, b2 = principled_material(
        "paint", **{"Base Color": (0.5, 0.05, 0.05, 1), "Metallic": 1.0, "Roughness": 0.35,
                    "Glint Weight": weight, "Glint Size": 0.0005, "Glint Density": density,
                    "Coat Weight": 1.0})
    ball.data.materials.append(mat2)
    bpy.ops.object.camera_add(location=(0, -2, 1.6), rotation=(math.radians(80), 0, 0))
    sc.camera = bpy.context.object
    sun_data = bpy.data.lights.new("sun", 'SUN')
    sun_data.energy = 4.0
    sun_data.angle = math.radians(0.5)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (math.radians(-75), 0, 0)
    sc.collection.objects.link(sun)
    sc.render.filepath = os.path.join(out, name + ".png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return time.time() - t


t0 = demo(0.0, 0.3, "demo_no_glints")
t1 = demo(1.0, 0.3, "demo_glints")
t2 = demo(1.0, 0.1, "demo_glints_sparse")
print(f"demo render time: smooth {t0:.1f} s, glints {t1:.1f} s ({t1 / t0:.2f}x), sparse {t2:.1f} s")
check(t1 < 3.0 * t0, f"glints cost less than 3x render time: {t1 / t0:.2f}x")

with open(os.path.join(out, "result.txt"), "w") as f:
    f.write("FAILURES:\n" + "\n".join(failures) if failures else "ALL PASSED\n")
print("FAILURES:", failures if failures else "none")
if failures:
    sys.exit(1)
