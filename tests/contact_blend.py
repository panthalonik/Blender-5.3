"""Contact Blend material option (patch 0015), Cycles CPU.

Two spheres cross each other (the contact is a circle in the plane x = 0, seen from the front
as a vertical line: the left sphere is in front on the left of it, the right one on the right).
Emission shaders with the object color give exact values: near the contact, a sphere must show
the other sphere's color in the share of the blend factor.

Run: blender -b --factory-startup --python-exit-code 1 -P contact_blend.py -- OUTDIR"""
import bpy, math, os, sys, time
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)
failures = []
RES = 320


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def new_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 128
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    bpy.ops.object.camera_add(location=(0.0, -6.0, 1.0))
    cam = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 3.6
    cam.rotation_euler = (math.radians(90), 0.0, 0.0)
    sc.camera = cam
    return sc, cam


def sphere(name, x, color, subdiv=5):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=1.0, location=(x, 0.0, 1.0))
    ob = bpy.context.object
    ob.name = name
    ob.color = color
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def emission_material(name, contact=True, **settings):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    info = nt.nodes.new("ShaderNodeObjectInfo")
    em = nt.nodes.new("ShaderNodeEmission")
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(info.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], outn.inputs["Surface"])
    c = mat.cycles
    c.use_contact_blend = contact
    c.contact_width = 0.3
    c.contact_sharpness = 0.0
    c.contact_breakup = 0.0
    c.contact_normal_blend = 0.0
    for k, v in settings.items():
        setattr(c, k, v)
    return mat


def assign(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(mat)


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
    return px.reshape(h, w, 4)[..., :3].copy(), dt


def save_png(rgb, name):
    h, w = rgb.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.concatenate([np.clip(rgb, 0, 1), np.ones((h, w, 1), np.float32)],
                                          axis=2).astype(np.float32).ravel())
    img.filepath_raw = os.path.join(out, name + ".png")
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def at(sc, cam, img, p, r=2):
    c = world_to_camera_view(sc, cam, Vector(p))
    x = int(c.x * img.shape[1])
    y = int(c.y * img.shape[0])
    return img[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, 3).mean(axis=0)


def front_point(cx, x, z):
    """Point on the front of the sphere centered at (cx, 0, 1) at given x, z."""
    y = -math.sqrt(max(1.0 - (x - cx) ** 2 - (z - 1.0) ** 2, 0.0))
    return (x, y, z)


RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)
A_NEAR = front_point(-0.6, -0.04, 1.0)   # left sphere, next to the contact
A_FAR = front_point(-0.6, -0.95, 1.0)    # left sphere, far from it
B_NEAR = front_point(0.6, 0.04, 1.0)

# Registration ---------------------------------------------------------------------------------
sc, cam = new_scene()
props = ("use_contact_blend", "contact_blend_with", "contact_width", "contact_sharpness",
         "contact_breakup", "contact_breakup_scale", "contact_normal_blend", "contact_priority",
         "contact_samples", "contact_indirect")
mat = bpy.data.materials.new("probe")
missing = [p for p in props if not hasattr(mat.cycles, p)]
check(not missing, f"material settings exist ({missing or 'all'})")
check(hasattr(bpy.types, "CYCLES_MATERIAL_PT_contact_blend"), "Contact Blend panel is registered")
if missing:
    sys.exit(1)

# 1. Same material, equal priority: both sides meet halfway ---------------------------------------
a = sphere("A", -0.6, RED)
b = sphere("B", 0.6, BLUE)
shared = emission_material("rock")
assign(a, shared)
assign(b, shared)
shared.cycles.use_contact_blend = False
img_off, t_off = render(sc, "same_off")
shared.cycles.use_contact_blend = True
img_on, t_on = render(sc, "same_on")
an, af, bn = at(sc, cam, img_on, A_NEAR), at(sc, cam, img_on, A_FAR), at(sc, cam, img_on, B_NEAR)
an_off = at(sc, cam, img_off, A_NEAR)
print(f"same material: A near {an.round(3)} A far {af.round(3)} B near {bn.round(3)}; off: A near {an_off.round(3)}")
check(an_off[2] < 0.01, "without Contact Blend the left sphere stays red at the contact")
check(0.15 < an[2] < 0.55, f"left sphere takes the right one's color near the contact ({an[2]:.3f})")
check(0.15 < bn[0] < 0.55, f"and the right sphere the left one's ({bn[0]:.3f})")
check(af[2] < 0.02, f"far from the contact nothing changes ({af[2]:.3f})")
check(abs(an.sum() - 1.0) < 0.06, "the blend keeps the total (one material per sample)")
save_png(np.concatenate([img_off, img_on], axis=1), "spheres_off_on")

# Width: a wider blend reaches further.
shared.cycles.contact_width = 0.8
img_w, _ = render(sc, "same_wide")
save_png(img_w, "spheres_wide")
mid = front_point(-0.6, -0.35, 1.0)
check(at(sc, cam, img_w, mid)[2] > at(sc, cam, img_on, mid)[2] + 0.05, "a larger Width reaches further")
shared.cycles.contact_width = 0.3

# 2. Priority: the higher one gives its material, the lower one takes it fully --------------------
mat_a = emission_material("A", contact_priority=1)
mat_b = emission_material("B", contact_priority=0)
assign(a, mat_a)
assign(b, mat_b)
img, _ = render(sc, "priority")
an, bn = at(sc, cam, img, A_NEAR), at(sc, cam, img, B_NEAR)
print(f"priority A 1, B 0: A near {an.round(3)}, B near {bn.round(3)}")
check(an[2] < 0.02, "the higher priority does not blend")
check(bn[0] > 0.5, f"the lower priority takes the other material fully ({bn[0]:.3f})")

# 3. Blend With ---------------------------------------------------------------------------------
mat_a.cycles.contact_priority = 0
mat_b.cycles.use_contact_blend = False
img, _ = render(sc, "with_contact")
check(at(sc, cam, img, A_NEAR)[2] < 0.02, "Contact Blend Materials: no blend with a material without it")
mat_a.cycles.contact_blend_with = 'ALL'
img, _ = render(sc, "with_all")
check(at(sc, cam, img, A_NEAR)[2] > 0.15, "All Surfaces: blends with any material")
mat_a.cycles.contact_blend_with = 'SAME'
img, _ = render(sc, "with_same")
check(at(sc, cam, img, A_NEAR)[2] < 0.02, "Same Material: no blend with another material")

# 4. Neighbor's own texture coordinates: a sphere on a checkered ground ---------------------------
sc, cam = new_scene()
cam.location = (0.0, -6.0, 0.6)
bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, 0.0))
ground = bpy.context.object
gm = bpy.data.materials.new("ground")
gm.use_nodes = True
nt = gm.node_tree
nt.nodes.clear()
tc = nt.nodes.new("ShaderNodeTexCoord")
chk = nt.nodes.new("ShaderNodeTexChecker")
chk.inputs["Scale"].default_value = 24.0
chk.inputs["Color1"].default_value = (1.0, 1.0, 0.0, 1.0)
chk.inputs["Color2"].default_value = (0.0, 0.0, 1.0, 1.0)
em = nt.nodes.new("ShaderNodeEmission")
o = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(tc.outputs["UV"], chk.inputs["Vector"])
nt.links.new(chk.outputs["Color"], em.inputs["Color"])
nt.links.new(em.outputs[0], o.inputs["Surface"])
gm.cycles.use_contact_blend = True
gm.cycles.contact_priority = 10
ground.data.materials.append(gm)
cam.rotation_euler = (math.radians(80), 0.0, 0.0)
rock = sphere("Rock", 0.0, (0.0, 1.0, 0.0, 1.0))
rock.location.z = 0.7
rm = emission_material("rock", contact_width=0.4)
assign(rock, rm)
img, _ = render(sc, "ground")
save_png(img, "ground_checker")
# Bottom band of the rock, just above the ground, in the middle of the image.
h, w = img.shape[:2]
c = world_to_camera_view(sc, cam, Vector((0.0, -0.76, 0.05)))
y = int(c.y * h)
band = img[y - 2:y + 4, w // 2 - 40:w // 2 + 40].reshape(-1, 3)
yellow = band[:, 0]  # the checker's yellow has red, green rock and blue checker do not
print(f"rock bottom band: red mean {yellow.mean():.3f}, spread {yellow.std():.3f}")
check(yellow.mean() > 0.15, "the rock takes the ground's material near the ground")
check(yellow.std() > 0.05, "with the ground's own checker pattern (its texture coordinates)")
top = at(sc, cam, img, (0.0, -0.9, 1.1))
check(top[1] > 0.9 and top[0] < 0.05, "the top of the rock stays green")

# 5. Lit render cost and preview: two rocky spheres with Principled ----------------------------
sc, cam = new_scene()
sc.cycles.samples = 64
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", 'SUN'))
sun.data.energy = 4.0
sun.rotation_euler = (math.radians(35), 0.0, math.radians(-25))
sc.collection.objects.link(sun)
a = sphere("A", -0.6, RED, subdiv=6)
b = sphere("B", 0.6, BLUE, subdiv=6)
b.rotation_euler = (0.4, 1.1, 0.3)
lit = bpy.data.materials.new("lit")
lit.use_nodes = True
nt = lit.node_tree
bsdf = nt.nodes["Principled BSDF"]
noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 6.0
tc = nt.nodes.new("ShaderNodeTexCoord")
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.12, 0.1, 0.08, 1)
ramp.color_ramp.elements[1].color = (0.7, 0.65, 0.55, 1)
bump = nt.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.4
nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
lit.cycles.contact_width = 0.35
assign(a, lit)
assign(b, lit)
lit.cycles.use_contact_blend = False
render(sc, "lit_off")  # warm-up
img_off, t_off = render(sc, "lit_off")
lit.cycles.use_contact_blend = True
img_on, t_on = render(sc, "lit_on")
ratio = t_on / max(t_off, 1e-6)
print(f"lit 64 spp: off {t_off:.2f} s, on {t_on:.2f} s ({ratio:.2f}x)")
check(ratio < 3.0, f"Contact Blend costs less than 3x ({ratio:.2f}x)")
check(np.isfinite(img_on).all(), "no NaN or Inf")
lit.cycles.contact_indirect = 'OFF'
_, t_offind = render(sc, "lit_indirect_off")
print(f"indirect off: {t_offind:.2f} s")
save_png(np.concatenate([img_off, img_on], axis=1), "rocks_off_on")

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  FAIL", f)
sys.exit(1 if failures else 0)
