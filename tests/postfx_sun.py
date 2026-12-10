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
    px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(img.size[1], img.size[0], 4)[..., :3]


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

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  " + f)
if failures:
    sys.exit(1)
