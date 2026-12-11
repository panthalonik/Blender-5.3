"""Camera Bloom & Glare (patches 0004, 0008) with a light as bright as the sun, CPU compositor.

Run: blender -b --factory-startup --python-exit-code 1 -P postfx_sun.py -- OUTDIR
Renders a bright "sun" (an emissive sphere of 10^5) partly hidden behind bars, with the highlight
limit at its default and off, plus a moderate light that the limit must not change."""
import bpy, math, os, sys
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def build(strength):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'Standard'
    if hasattr(sc.render, "compositor_device"):
        sc.render.compositor_device = 'CPU'
    w = bpy.data.worlds.new("w")
    w.color = (0.6, 0.7, 0.9)
    sc.world = w
    # The sun.
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.15, location=(0, 10, 1))
    sun = bpy.context.object
    m = bpy.data.materials.new("sun")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Strength"].default_value = strength
    e.inputs["Color"].default_value = (1.0, 0.9, 0.75, 1.0)
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    sun.data.materials.append(m)
    # Bars in front of it, like branches.
    for i in range(-3, 4):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(i * 0.12, 9, 1))
        bpy.context.object.scale = (0.03, 0.03, 3)
        bpy.context.object.rotation_euler = (0, 0.3 * i, 0)
    bpy.ops.object.camera_add(location=(0, 0, 1), rotation=(math.radians(90), 0, 0))
    cam = bpy.context.object
    cam.data.lens = 50
    sc.camera = cam
    cam.data.postfx.enabled = True
    return sc, cam


def render(sc, name):
    path = os.path.join(out, name + ".png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[..., :3]


fx_has_limit = hasattr(bpy.types.Camera, "postfx")

# Sun: default limit keeps the glow moderate, no limit fills a large part of the image.
sc, cam = build(1e5)
check(hasattr(cam.data.postfx, "highlight_limit"), "highlight limit property exists")
a = render(sc, "sun_limited")
cam.data.postfx.highlight_limit = 0.0
b = render(sc, "sun_unlimited")
sat_a = int((a.min(axis=2) > 0.98).sum())
sat_b = int((b.min(axis=2) > 0.98).sum())
print(f"saturated pixels: limited {sat_a}, unlimited {sat_b}", flush=True)
check(sat_a < 0.02 * a.shape[0] * a.shape[1], f"sun: moderate glow with the default limit ({sat_a} px)")
check(sat_b > 2 * sat_a, "sun: the limit reduces the glow")
check(np.isfinite(a).all() and np.isfinite(b).all(), "sun: finite pixels")

# Round glow: the saturated area around the sun is about as wide as high (no square blocks).
ys, xs = np.nonzero(a.min(axis=2) > 0.9)
if len(xs):
    wd, ht = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    print(f"glow box {wd}x{ht}", flush=True)
    check(0.5 < wd / ht < 2.0, f"sun: glow is round ({wd}x{ht})")

# Moderate light: the default limit does not change anything.
sc, cam = build(30.0)
c = render(sc, "lamp_limited")
cam.data.postfx.highlight_limit = 0.0
d = render(sc, "lamp_unlimited")
diff = float(np.abs(c - d).max())
check(diff < 2.0 / 255.0, f"lamp: limit does not change moderate lights (max diff {diff:.4f})")

# Sparkles: many tiny, very bright highlights (like the sun on water) get only a tight glow with
# sparkle suppression, while the sun keeps its glow.
def sparkles(suppression):
    sc, cam = build(1e5)
    rng = np.random.default_rng(1)
    m = bpy.data.materials.new("spark")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Strength"].default_value = 3000.0
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    for i in range(150):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.012,
                                              location=(rng.uniform(-1.6, 1.6), 9.5, rng.uniform(0.1, 0.8)))
        bpy.context.object.data.materials.append(m)
    cam.data.postfx.sparkle_suppression = suppression
    # Even spread over the radii: the glow of unsuppressed sparkles is then easy to measure.
    cam.data.postfx.bloom_falloff = 1.0
    return render(sc, f"sparkles_{suppression:.0f}")


if hasattr(bpy.types.Camera, "postfx"):
    with_s = sparkles(1.0)
    without_s = sparkles(0.0)
    lower = slice(int(with_s.shape[0] * 0.55), None)  # below the sun: only sparkles
    sat_with = int((with_s[lower].min(axis=2) > 0.9).sum())
    sat_without = int((without_s[lower].min(axis=2) > 0.9).sum())
    print(f"sparkle glow pixels: suppressed {sat_with}, not suppressed {sat_without}", flush=True)
    check(sat_with < 0.5 * sat_without, "sparkles: suppression keeps sparkle glow tight")
    # Above the sun there are no sparkles: its glow must be as in the render of the sun alone.
    upper = slice(0, int(with_s.shape[0] * 0.45))
    sun_with = int((with_s[upper].min(axis=2) > 0.9).sum())
    sun_alone = int((a[upper].min(axis=2) > 0.9).sum())
    print(f"sun glow pixels: with suppressed sparkles {sun_with}, sun alone {sun_alone}", flush=True)
    check(sun_with >= 0.8 * sun_alone, "sparkles: the sun keeps its glow")

# Falloff: less wide haze far from the sun, the same core.
if hasattr(bpy.types.Camera, "postfx"):
    sc, cam = build(1e5)
    cam.data.postfx.bloom_falloff = 1.0
    even = render(sc, "falloff_1")
    cam.data.postfx.bloom_falloff = 0.5
    concentrated = render(sc, "falloff_05")
    corner = (slice(0, 60), slice(0, 100))
    haze_even = float(even[corner].mean())
    haze_conc = float(concentrated[corner].mean())
    print(f"haze far from the sun: falloff 1 {haze_even:.4f}, falloff 0.5 {haze_conc:.4f}", flush=True)
    check(haze_conc < haze_even, "falloff: lower falloff reduces the wide haze")
    core_even = int((even.min(axis=2) > 0.98).sum())
    core_conc = int((concentrated.min(axis=2) > 0.98).sum())
    print(f"bright core: falloff 1 {core_even}, falloff 0.5 {core_conc}", flush=True)
    check(core_conc > 0, "falloff: the sun still has a bright core")

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  " + f)
if failures:
    sys.exit(1)
