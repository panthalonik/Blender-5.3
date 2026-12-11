"""Camera post effects, lens and volume (patch 0009): fog, light beams and lens flare.

Run: blender -b --factory-startup --python-exit-code 1 -P postfx_volume.py -- OUTDIR
Fog and light beams are rendered by Cycles (CPU here), the flare by the compositor (CPU). Linear
EXR output is compared with the analytic values: a black wall at a known distance in uniform fog
must show 1 - exp(-distance / extinction distance) of the fog color."""
import bpy, math, os, sys
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)

failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def black_material():
    m = bpy.data.materials.new("black")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Strength"].default_value = 0.0
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


def emission_material(strength, color=(1.0, 1.0, 1.0)):
    m = bpy.data.materials.new("emit")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Strength"].default_value = strength
    e.inputs["Color"].default_value = (*color, 1.0)
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


def build(world_color=(0.0, 0.0, 0.0), cam_z=0.0, wall=5.0, samples=16):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.render.resolution_x, sc.render.resolution_y = 320, 180
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.view_settings.view_transform = 'Standard'
    if hasattr(sc.render, "compositor_device"):
        sc.render.compositor_device = 'CPU'
    w = bpy.data.worlds.new("w")
    w.color = world_color
    w.use_nodes = True
    bg = next((n for n in w.node_tree.nodes if n.type == 'BACKGROUND'), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (*world_color, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    sc.world = w
    if wall is not None:
        # A black wall facing the camera, much larger than the view.
        bpy.ops.mesh.primitive_plane_add(size=200, location=(0, wall, cam_z),
                                         rotation=(math.radians(90), 0, 0))
        bpy.context.object.data.materials.append(black_material())
    bpy.ops.object.camera_add(location=(0, 0, cam_z), rotation=(math.radians(90), 0, 0))
    cam = bpy.context.object
    cam.data.lens = 50
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.sensor_width = 36
    sc.camera = cam
    fx = cam.data.postfx
    fx.enabled = True
    fx.bloom_power = 0.0
    fx.glare_power = 0.0
    return sc, cam


def render(sc, name, preview=False):
    path = os.path.join(out, name + ".exr")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    if preview:
        # A PNG to look at (the EXR files are not kept with the results).
        settings = sc.render.image_settings
        settings.file_format = 'PNG'
        settings.color_depth = '8'
        bpy.data.images["Render Result"].save_render(os.path.join(out, name + ".png"), scene=sc)
        settings.file_format = 'OPEN_EXR'
        settings.color_depth = '32'
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    # Rows from the bottom, like the image buffers.
    return px.reshape(h, w, 4)[..., :3]


def center(a, r=2):
    h, w = a.shape[:2]
    return a[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r].reshape(-1, 3).mean(axis=0)


sc, cam = build()
fx = cam.data.postfx
check(hasattr(fx, "fog") and hasattr(fx, "light_beams") and hasattr(fx, "lens_flare"),
      "properties exist")

# --- Fog ------------------------------------------------------------------------------------------

# Uniform fog, base color white, no environment: the black wall at 5 shows 1 - exp(-5 / 10).
sc, cam = build()
fx = cam.data.postfx
fx.fog = True
fx.fog_extinction_distance = 10.0
fx.fog_half_density_height = 0.0
fx.fog_env_contribution = 0.0
fx.fog_base_color = (1.0, 1.0, 1.0)
fx.medium_radius = 100.0
a = center(render(sc, "fog_uniform", True))
expected = 1.0 - math.exp(-0.5)
print(f"fog uniform: {a}, expected {expected:.4f}", flush=True)
check(np.all(np.abs(a - expected) < 0.004), "fog: uniform fog matches 1 - exp(-d / D)")

# The medium radius ends the fog.
fx.medium_radius = 2.0
a = center(render(sc, "fog_radius"))
expected = 1.0 - math.exp(-0.2)
print(f"fog radius 2: {a}, expected {expected:.4f}", flush=True)
check(np.all(np.abs(a - expected) < 0.004), "fog: limited to the medium radius")

# Fog off, or post effects disabled: nothing.
fx.medium_radius = 100.0
fx.fog = False
a = center(render(sc, "fog_off"))
check(np.all(np.abs(a) < 1e-4), f"fog: off gives black ({a})")
fx.fog = True
fx.enabled = False
a = center(render(sc, "fog_disabled"))
check(np.all(np.abs(a) < 1e-4), f"fog: disabled post effects give black ({a})")
fx.enabled = True

# Height fog: half density every 1 above the base level 0, camera at 3 looking horizontally.
sc, cam = build(cam_z=3.0)
fx = cam.data.postfx
fx.fog = True
fx.fog_extinction_distance = 10.0
fx.fog_base_level = 0.0
fx.fog_half_density_height = 1.0
fx.fog_env_contribution = 0.0
a = center(render(sc, "fog_height", True))
expected = 1.0 - math.exp(-0.5 / 8.0)
print(f"fog height: {a}, expected {expected:.4f}", flush=True)
check(np.all(np.abs(a - expected) < 0.002), "fog: density halves with height")

# Below the base level the density is full.
fx.fog_base_level = 5.0
a = center(render(sc, "fog_below_base"))
expected = 1.0 - math.exp(-0.5)
check(np.all(np.abs(a - expected) < 0.01), f"fog: full density below the base level ({a})")

# Environment color: a blue world gives blue fog of the same amount.
sc, cam = build(world_color=(0.2, 0.4, 0.8))
fx = cam.data.postfx
fx.fog = True
fx.fog_extinction_distance = 10.0
fx.fog_env_contribution = 1.0
a = center(render(sc, "fog_env", True))
expected = (1.0 - math.exp(-0.5)) * np.array([0.2, 0.4, 0.8])
print(f"fog environment: {a}, expected {expected}", flush=True)
check(np.all(np.abs(a - expected) < 0.01), "fog: environment contribution uses the world color")

# Directional environment: the fog takes the sky just above the horizon in the direction of the
# ray. World: red towards +X, blue towards -X, black below the horizon.
def direction_world(sc):
    w = sc.world
    nt = w.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = 'GREATER_THAN'
    gt.inputs[1].default_value = 0.0
    up = nt.nodes.new("ShaderNodeMath")
    up.operation = 'GREATER_THAN'
    up.inputs[1].default_value = 0.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.inputs["A"].default_value = (0.1, 0.2, 0.8, 1.0)
    mix.inputs["B"].default_value = (0.8, 0.2, 0.1, 1.0)
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = 'RGBA'
    mul.inputs["A"].default_value = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["X"], gt.inputs[0])
    nt.links.new(sep.outputs["Z"], up.inputs[0])
    nt.links.new(gt.outputs[0], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], mul.inputs["B"])
    nt.links.new(up.outputs[0], mul.inputs["Factor"])
    nt.links.new(mul.outputs["Result"], bg.inputs["Color"])
    nt.links.new(bg.outputs[0], out_n.inputs["Surface"])


for name, yaw, expected_rgb in (("x_plus", -90.0, (0.8, 0.2, 0.1)), ("x_minus", 90.0, (0.1, 0.2, 0.8))):
    sc, cam = build(wall=None)
    direction_world(sc)
    cam.rotation_euler = (math.radians(90), 0, math.radians(yaw))
    d = Vector((1.0, 0.0, 0.0)) if name == "x_plus" else Vector((-1.0, 0.0, 0.0))
    bpy.ops.mesh.primitive_plane_add(size=200, location=d * 5.0, rotation=(0, math.radians(90), 0))
    bpy.context.object.data.materials.append(black_material())
    fx = cam.data.postfx
    fx.fog = True
    fx.fog_extinction_distance = 10.0
    fx.fog_env_contribution = 1.0
    a = center(render(sc, f"fog_dir_{name}", True))
    expected = (1.0 - math.exp(-0.5)) * np.array(expected_rgb)
    print(f"fog direction {name}: {a}, expected {expected}", flush=True)
    check(np.all(np.abs(a - expected) < 0.012), f"fog: sky color above the horizon towards {name}")

# Clear zone: no fog up to 3 (hard edge), then full fog to the wall at 5.
sc, cam = build()
fx = cam.data.postfx
fx.fog = True
fx.fog_extinction_distance = 10.0
fx.fog_env_contribution = 0.0
fx.fog_clear_distance = 3.0
fx.fog_clear_fade = 0.0
fx.fog_clear_amount = 1.0
a = center(render(sc, "fog_clear"))
expected = 1.0 - math.exp(-0.2)
print(f"fog clear zone: {a}, expected {expected:.4f}", flush=True)
check(np.all(np.abs(a - expected) < 0.004), "fog: clear zone removes the fog near the camera")
fx.fog_clear_amount = 0.5
a = center(render(sc, "fog_clear_half"))
expected = 1.0 - math.exp(-(0.5 * 0.3 + 0.2))
check(np.all(np.abs(a - expected) < 0.004), f"fog: clearing 0.5 leaves half the fog ({a[0]:.4f} vs {expected:.4f})")

# Sun glow: black fog color, a sun lamp in front of the camera, Henyey-Greenstein g = 0.7.
sc, cam = build()
fx = cam.data.postfx
fx.fog = True
fx.fog_extinction_distance = 10.0
fx.fog_env_contribution = 0.0
fx.fog_base_color = (0.0, 0.0, 0.0)
fx.fog_sun_glow = 1.0
fx.fog_forward_glow = 0.7
ld = bpy.data.lights.new("sun", 'SUN')
ld.energy = 3.0
sun_ob = bpy.data.objects.new("sun", ld)
sc.collection.objects.link(sun_ob)
sun_ob.rotation_euler = (math.radians(-90), 0, 0)  # +Z towards +Y: the sun is in front of the camera
a = center(render(sc, "fog_sun_glow", True))
g = 0.7
hg = (1 - g * g) / (4 * math.pi * (1 + g * g - 2 * g) ** 1.5)
expected = (1.0 - math.exp(-0.5)) * 3.0 * hg
print(f"fog sun glow: {a}, expected {expected:.4f}", flush=True)
check(np.all(np.abs(a - expected) < 0.02 * expected), "fog: sun glow towards the sun")
sun_ob.rotation_euler = (math.radians(90), 0, 0)  # behind the camera
b = center(render(sc, "fog_sun_behind"))
check(float(b.max()) < 0.02 * expected, f"fog: little glow away from the sun ({b})")

# Ground layer alone: as the height fog above (base 0, halving every 1, camera at 3).
sc, cam = build(cam_z=3.0)
fx = cam.data.postfx
fx.fog = False
fx.ground_fog = True
fx.ground_fog_extinction_distance = 10.0
fx.ground_fog_base_level = 0.0
fx.ground_fog_half_density_height = 1.0
fx.fog_env_contribution = 0.0
a = center(render(sc, "fog_ground"))
expected = 1.0 - math.exp(-0.5 / 8.0)
print(f"ground fog: {a}, expected {expected:.4f}", flush=True)
check(np.all(np.abs(a - expected) < 0.002), "fog: ground layer")
# Both layers add up.
fx.fog = True
fx.fog_extinction_distance = 10.0
fx.fog_half_density_height = 0.0
a = center(render(sc, "fog_both"))
expected = 1.0 - math.exp(-0.5 / 8.0 - 0.5)
check(np.all(np.abs(a - expected) < 0.004), f"fog: two layers add up ({a[0]:.4f} vs {expected:.4f})")

# --- Light beams ----------------------------------------------------------------------------------


def beams_scene(kind, density=1.0, enabled=True):
    sc, cam = build(wall=15.0)
    fx = cam.data.postfx
    fx.light_beams = enabled
    fx.beam_density = density
    if kind == 'SPOT':
        ld = bpy.data.lights.new("spot", 'SPOT')
        ld.energy = 1000.0
        ld.spot_size = math.radians(30)
        ld.spot_blend = 0.1
        z = 3.0
    else:
        ld = bpy.data.lights.new("area", 'AREA')
        ld.energy = 1000.0
        ld.size = 1.0
        ld.spread = math.radians(10)
        z = 4.0
    ob = bpy.data.objects.new("light", ld)
    sc.collection.objects.link(ob)
    ob.location = (0, 6, z)  # points down (-Z)
    return sc, cam


def row_profile(a):
    h = a.shape[0]
    return a[h // 2 - 1:h // 2 + 2].mean(axis=0).mean(axis=1)


for kind in ('SPOT', 'AREA'):
    sc, cam = beams_scene(kind)
    on = render(sc, f"beams_{kind.lower()}", True)
    prof = row_profile(on)
    w = len(prof)
    # Half width of the view at the light's depth (6): 6 * 18 / 50.
    px_per_m = (w / 2) / (6 * 18 / 50)
    inside = float(prof[w // 2 - 3:w // 2 + 3].mean())
    off_x = int(px_per_m * (2.0 if kind == 'SPOT' else 1.6))
    outside = float(max(prof[w // 2 - off_x - 3:w // 2 - off_x + 3].mean(),
                        prof[w // 2 + off_x - 3:w // 2 + off_x + 3].mean()))
    left = float(prof[w // 2 - 10:w // 2 - 4].mean())
    right = float(prof[w // 2 + 5:w // 2 + 11].mean())
    print(f"beams {kind}: inside {inside:.4f}, outside {outside:.5f}, left {left:.4f}, "
          f"right {right:.4f}", flush=True)
    check(inside > 0.05, f"beams {kind}: the beam is visible")
    check(outside < 0.02 * inside, f"beams {kind}: dark outside the beam")
    check(abs(left - right) < 0.15 * max(left, right, 1e-6), f"beams {kind}: symmetric")
    check(np.isfinite(on).all(), f"beams {kind}: finite pixels")

    sc, cam = beams_scene(kind, density=2.0)
    double = float(row_profile(render(sc, f"beams_{kind.lower()}_x2"))[w // 2 - 3:w // 2 + 3].mean())
    check(abs(double / max(inside, 1e-9) - 2.0) < 0.1,
          f"beams {kind}: proportional to the density ({double / max(inside, 1e-9):.3f})")

    sc, cam = beams_scene(kind, enabled=False)
    off = render(sc, f"beams_{kind.lower()}_off")
    check(float(np.abs(off).max()) < 1e-4, f"beams {kind}: off gives black")

# --- Lens flare -----------------------------------------------------------------------------------


def flare_scene(intensity):
    sc, cam = build(wall=None)
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    fx = cam.data.postfx
    fx.bloom_power = 5.0
    fx.lens_flare = intensity
    fx.lens_flare_extent = 2.0
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.08, location=(-1.4, 10, 0.9))
    bpy.context.object.data.materials.append(emission_material(1e4))
    return sc, cam, Vector((-1.4, 10, 0.9))


sc, cam, sun = flare_scene(0.0)
no_flare = render(sc, "flare_off")
sc, cam, sun = flare_scene(2.0)
flare = render(sc, "flare_on", True)
h, w = flare.shape[:2]
uv = world_to_camera_view(sc, cam, sun)
sx, sy = uv.x * w, uv.y * h
# Ghost of scale -0.8 (the strongest): at the center minus 1.25 times the light's offset.
gx = w / 2 - 1.25 * (sx - w / 2)
gy = h / 2 - 1.25 * (sy - h / 2)
r = 12
box = (slice(int(gy) - r, int(gy) + r), slice(int(gx) - r, int(gx) + r))
ghost_on = float(flare[box].mean())
ghost_off = float(no_flare[box].mean())
print(f"flare: light at ({sx:.0f}, {sy:.0f}), ghost at ({gx:.0f}, {gy:.0f}): "
      f"on {ghost_on:.4f}, off {ghost_off:.4f}", flush=True)
check(ghost_on > ghost_off + 0.01, "flare: a ghost opposite the light")
check(np.isfinite(flare).all(), "flare: finite pixels")
# Far from the light and its ghosts (the corner on the light's side, away from the line) nothing.
corner = (slice(0, 30), slice(w - 30, w)) if sy > h / 2 else (slice(h - 30, h), slice(w - 30, w))
diff = float(np.abs(flare[corner] - no_flare[corner]).max())
print(f"flare: change in a corner {diff:.5f}", flush=True)

# Rendering again gives the same image (no state kept between renders).
sc, cam, sun = flare_scene(0.0)
again = render(sc, "flare_off_again")
check(float(np.abs(again - no_flare).max()) < 1e-5, "flare: deterministic")

# --- Showcase (a picture to look at, no checks) -----------------------------------------------------
sc, cam = build(world_color=(0.25, 0.35, 0.6), cam_z=1.6, wall=None, samples=64)
sc.render.resolution_x, sc.render.resolution_y = 960, 540
sc.view_settings.view_transform = 'AgX'
cam.rotation_euler = (math.radians(86), 0, 0)
fx = cam.data.postfx
fx.bloom_power = 5.0
fx.lens_flare = 1.0
fx.fog = True
fx.fog_extinction_distance = 40.0
fx.fog_half_density_height = 2.0
fx.fog_env_contribution = 1.0
fx.light_beams = True
fx.beam_density = 1.0
fx.ground_fog = True
fx.ground_fog_extinction_distance = 30.0
fx.ground_fog_half_density_height = 0.7
ground = bpy.data.materials.new("ground")
ground.use_nodes = True
ground.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.4, 0.4, 0.4, 1)
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
bpy.context.object.data.materials.append(ground)
for i in range(-4, 5):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(i * 2.2, 8 + abs(i) * 3, 0.5 + 0.4 * (i % 3)))
    bpy.context.object.data.materials.append(ground)
for x, kind in ((-3.0, 'SPOT'), (3.0, 'AREA')):
    ld = bpy.data.lights.new(kind, kind)
    ld.energy = 3000.0
    if kind == 'SPOT':
        ld.spot_size = math.radians(35)
        ld.spot_blend = 0.3
    else:
        ld.size = 1.0
        ld.spread = math.radians(25)
    ob = bpy.data.objects.new(kind, ld)
    sc.collection.objects.link(ob)
    ob.location = (x, 10, 5)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.5, location=(-25, 120, 14))
bpy.context.object.data.materials.append(emission_material(2000.0, (1.0, 0.8, 0.55)))
render(sc, "showcase", True)

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  " + f)
if failures:
    sys.exit(1)
