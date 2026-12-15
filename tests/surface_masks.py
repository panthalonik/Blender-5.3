"""Surface mask nodes (patch 0013): Edge Mask, Cavity Mask, Thickness, Dirt / Wear, Leaks.
Cycles CPU. Checks the masks at known points of a test asset, a low-poly smooth cylinder and a
dense displaced mesh, measures the render cost, and writes preview sheets.

Run: blender -b --factory-startup --python-exit-code 1 -P surface_masks.py -- OUTDIR"""
import bpy, math, os, sys, time
import numpy as np
from mathutils import Vector, noise
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)
failures = []
RES = 384


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


# Scene -----------------------------------------------------------------------------------------

def cube(name, lo, hi):
    lo, hi = Vector(lo), Vector(hi)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lo + hi) / 2)
    ob = bpy.context.object
    ob.name = name
    ob.scale = hi - lo
    bpy.ops.object.transform_apply(scale=True)
    return ob


def boolean(target, other, op):
    m = target.modifiers.new("b", 'BOOLEAN')
    m.operation = op
    m.object = other
    m.solver = 'EXACT'
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier="b")
    bpy.data.objects.remove(other)


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 16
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

    # Block 2x2x2 standing on the ground, a groove across the front and a slab overhanging the
    # left half of the front face, all booleans (real topology, n-gons, sharp edges).
    block = cube("Block", (-1, -1, 0), (1, 1, 2))
    boolean(block, cube("groove", (-1.2, -1.2, 0.9), (1.2, -0.8, 1.1)), 'DIFFERENCE')
    boolean(block, cube("slab", (-1.0, -1.3, 1.75), (0.0, -0.5, 1.85)), 'UNION')
    bpy.ops.object.origin_set(type='ORIGIN_CURSOR')  # origin on the ground (z = 0)

    # Thin plate (4 cm) and a low-poly smooth-shaded cylinder.
    cube("Plate", (2.0, -0.02, 0.2), (3.4, 0.02, 1.8))
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.6, depth=1.5, location=(-2.6, 0, 0.75))
    cyl = bpy.context.object
    cyl.name = "Cylinder"
    for p in cyl.data.polygons:
        p.use_smooth = True

    bpy.ops.object.camera_add(location=(4.0, -6.0, 5.0))
    cam = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 8.5
    target = Vector((0.2, 0.0, 1.0))
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    return sc, cam


def mask_material():
    mat = bpy.data.materials.new("mask")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    outn = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs[0], outn.inputs["Surface"])
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            ob.data.materials.clear()
            ob.data.materials.append(mat)
    return mat, em


def show(mat, em, node, output):
    nt = mat.node_tree
    for l in list(em.inputs["Color"].links):
        nt.links.remove(l)
    nt.links.new(node.outputs[output], em.inputs["Color"])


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
    return px.reshape(h, w, 4)[..., 0].copy(), dt


def save_gray(arr, name):
    h, w = arr.shape
    v = np.clip(arr, 0.0, 1.0).astype(np.float32)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.stack([v, v, v, np.ones_like(v)], axis=2).ravel())
    img.filepath_raw = os.path.join(out, name + ".png")
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def save_rgb(arr, name):
    h, w = arr.shape[:2]
    v = np.clip(arr, 0.0, 1.0).astype(np.float32)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.concatenate([v, np.ones((h, w, 1), np.float32)], axis=2).ravel())
    img.filepath_raw = os.path.join(out, name + ".png")
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def at(sc, cam, img, p, r=1):
    """Mean of the pixels around the projection of world point p."""
    c = world_to_camera_view(sc, cam, Vector(p))
    x = int(c.x * img.shape[1])
    y = int(c.y * img.shape[0])
    return float(img[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].mean())


def region(sc, cam, img, pts):
    return float(np.mean([at(sc, cam, img, p, 0) for p in pts]))


def node(mat, idname, **inputs):
    n = mat.node_tree.nodes.new(idname)
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


# Points on the test asset (the camera looks from the front right, above).
FLAT = (0.5, -1.0, 1.55)              # front face, far from edges, groove and slab
EDGE_V = (0.975, -1.0, 1.4)           # front face next to the front-right vertical edge
EDGE_T = (0.5, -0.975, 2.0)           # top face next to the top-front edge
CORNER = (0.4, -0.825, 0.9)           # floor of the groove against its back wall
LOW = (0.5, -1.0, 0.12)               # front face near the ground
TOP = (0.4, 0.3, 2.0)                 # top face
PLATE = (2.7, -0.02, 1.0)             # thin plate
BLOCK_THICK = (0.0, -1.0, 0.45)       # front face of the block, below the groove
UNDER_SLAB = [(x, -1.0, z) for x in np.linspace(-0.85, -0.15, 8) for z in np.linspace(1.25, 1.6, 5)]
NO_SLAB = [(x, -1.0, z) for x in np.linspace(0.15, 0.85, 8) for z in np.linspace(1.25, 1.6, 5)]
cyl_dir = Vector((4.0 + 2.6, -6.0, 0.0)).normalized()
CYL_SIDE = [tuple(Vector((-2.6, 0, z)) + cyl_dir.copy() * 0.6) for z in (0.4, 0.75, 1.1)]
CYL_RIM = tuple(Vector((-2.6, 0, 1.5)) + cyl_dir * 0.585)
# The rim pixel is close to the cylinder top's silhouette: look at it from the top face side.
CYL_RIM_TOP = tuple(Vector((-2.6, 0, 1.5)) + cyl_dir * 0.575)

sc, cam = build_scene()
mat, em = mask_material()
sheets = {}

# Registration ----------------------------------------------------------------------------------
for idname in ("ShaderNodeEdgeMask", "ShaderNodeCavityMask", "ShaderNodeThicknessMask",
               "ShaderNodeDirtWear", "ShaderNodeLeaks"):
    try:
        n = mat.node_tree.nodes.new(idname)
        check(True, f"{idname} can be added ({n.name}, samples {n.samples})")
        mat.node_tree.nodes.remove(n)
    except Exception as ex:
        check(False, f"{idname} can be added: {ex}")
if failures:
    sys.exit(1)

# Edge Mask -------------------------------------------------------------------------------------
edge = node(mat, "ShaderNodeEdgeMask", **{"Width": 0.08, "Breakup": 0.0})
show(mat, em, edge, "Mask")
img, t_edge = render(sc, "edge_mask")
sheets["Edge Mask"] = img
e_v, e_t, e_f = at(sc, cam, img, EDGE_V), at(sc, cam, img, EDGE_T), at(sc, cam, img, FLAT)
print(f"edge: vertical edge {e_v:.3f} top edge {e_t:.3f} flat {e_f:.3f} corner {at(sc, cam, img, CORNER):.3f}")
check(e_v > 0.6 and e_t > 0.6, "Edge Mask is bright next to convex edges")
check(e_f < 0.05, "Edge Mask is dark on flat faces")
check(at(sc, cam, img, CORNER) < 0.3, "Edge Mask ignores concave corners by default")
side = region(sc, cam, img, CYL_SIDE)
rim = at(sc, cam, img, CYL_RIM_TOP)
print(f"edge cylinder: side {side:.3f} rim {rim:.3f}")
check(side < 0.15, "no false edges between the facets of a low-poly smooth-shaded cylinder")
check(rim > 0.4, "the cylinder's cap rim is an edge")
check(float(img.min()) >= -1e-4 and float(img.max()) <= 1.0001, "Edge Mask stays in 0..1")
edge.inputs["Amount"].default_value = 0.1
img_low, _ = render(sc, "edge_mask_amount")
check(img_low.mean() < img.mean(), f"lower Amount covers less ({img_low.mean():.4f} < {img.mean():.4f})")
edge.inputs["Amount"].default_value = 0.5
edge.inputs["Breakup"].default_value = 0.6
img_br, _ = render(sc, "edge_mask_breakup")
sheets["Edge Mask breakup"] = img_br
check(at(sc, cam, img_br, FLAT) < 0.02, "Breakup adds no mask away from the edges")
check(abs(img_br - img).max() > 0.5 and abs(img_br - img).sum() > 0.1 * img.sum(), "Breakup changes the mask (cuts gaps into the edges)")
show(mat, em, edge, "Curvature")
img_c, _ = render(sc, "edge_curvature")
check(at(sc, cam, img_c, EDGE_V) > at(sc, cam, img_c, FLAT) + 0.3, "Curvature is high at edges")
edge.include_concave = True
edge.inputs["Breakup"].default_value = 0.0
show(mat, em, edge, "Mask")
img_cc, _ = render(sc, "edge_mask_concave")
check(at(sc, cam, img_cc, CORNER) > at(sc, cam, img, CORNER) + 0.2,
      "Include Concave adds the concave corners")
mat.node_tree.nodes.remove(edge)

# Cavity Mask -----------------------------------------------------------------------------------
cav = node(mat, "ShaderNodeCavityMask", **{"Breakup": 0.0, "Distance": 0.3})
show(mat, em, cav, "Mask")
img, t_cav = render(sc, "cavity_mask")
sheets["Cavity Mask"] = img
c_c, c_f, c_e = at(sc, cam, img, CORNER), at(sc, cam, img, FLAT), at(sc, cam, img, EDGE_V)
print(f"cavity: corner {c_c:.3f} flat {c_f:.3f} edge {c_e:.3f}")
check(c_c > 0.5, "Cavity Mask is bright in the groove's inner corner")
check(c_f < 0.05 and c_e < 0.05, "Cavity Mask is dark on flat faces and convex edges")
check(region(sc, cam, img, CYL_SIDE) < 0.05, "no false cavities on the low-poly cylinder")
show(mat, em, cav, "Occlusion")
img_o, _ = render(sc, "cavity_occlusion")
check(at(sc, cam, img_o, CORNER) > at(sc, cam, img_o, FLAT) + 0.2, "Occlusion is high in the corner")
cav.inputs["Distance"].default_value = 0.8
show(mat, em, cav, "Mask")
img_d, _ = render(sc, "cavity_mask_distance")
check(img_d.mean() > img.mean(), "a larger Distance finds more cavity")
mat.node_tree.nodes.remove(cav)

# Thickness -------------------------------------------------------------------------------------
th = node(mat, "ShaderNodeThicknessMask", **{"Distance": 0.5})
show(mat, em, th, "Thickness")
img, t_th = render(sc, "thickness")
sheets["Thickness"] = img
t_p, t_b = at(sc, cam, img, PLATE), at(sc, cam, img, BLOCK_THICK)
print(f"thickness: plate {t_p:.3f} block {t_b:.3f}")
check(t_p < 0.3, "a 4 cm plate is thin for Distance 0.5")
check(t_b > 0.8, "the 2 m block is thick")
show(mat, em, th, "Thin")
img_t, _ = render(sc, "thin")
check(abs(at(sc, cam, img_t, PLATE) - (1.0 - t_p)) < 0.05, "Thin = 1 - Thickness")
mat.node_tree.nodes.remove(th)

# Dirt / Wear -----------------------------------------------------------------------------------
dw = node(mat, "ShaderNodeDirtWear", **{"Breakup": 0.0, "Ground": 0.0, "Top Dust": 0.0,
                                         "Cavity Distance": 0.3})
show(mat, em, dw, "Dirt")
img, t_dw = render(sc, "dirt_cavity")
check(at(sc, cam, img, CORNER) > at(sc, cam, img, FLAT) + 0.3, "Dirt collects in the groove")
dw.inputs["Cavity"].default_value = 0.0
dw.inputs["Ground"].default_value = 1.0
img, _ = render(sc, "dirt_ground")
d_low, d_high = at(sc, cam, img, LOW), at(sc, cam, img, FLAT)
print(f"dirt ground: low {d_low:.3f} high {d_high:.3f}")
check(d_low > d_high + 0.3, "ground dirt near the bottom of the object")
# Ground is measured from the bottom of the object, not from its origin: move the origin to the
# middle (like the default cube) and the band must stay at the bottom.
block = bpy.data.objects["Block"]
bpy.context.view_layer.objects.active = block
for o in bpy.data.objects:
    o.select_set(o == block)
bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY', center='BOUNDS')
img, _ = render(sc, "dirt_ground_origin_center")
MID = (0.5, -1.0, 0.75)
d_low2, d_mid2 = at(sc, cam, img, LOW), at(sc, cam, img, MID)
print(f"dirt ground with the origin in the middle: low {d_low2:.3f} middle {d_mid2:.3f}")
check(d_low2 > 0.3 and d_mid2 < 0.05, "ground dirt does not depend on where the origin is")
# Back to the origin on the ground: the noise patterns of the other masks are in object space.
sc.cursor.location = (0.0, 0.0, 0.0)
bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
dw.inputs["Ground"].default_value = 0.0
dw.inputs["Top Dust"].default_value = 1.0
img, _ = render(sc, "dirt_top")
check(at(sc, cam, img, TOP) > at(sc, cam, img, FLAT) + 0.3, "top dust on faces pointing up")
for k, v in {"Cavity": 1.0, "Ground": 0.5, "Top Dust": 0.3, "Breakup": 0.5}.items():
    dw.inputs[k].default_value = v
img, _ = render(sc, "dirt")
sheets["Dirt"] = img
check(at(sc, cam, img, FLAT) < 0.05, "Dirt with breakup leaves clean flat faces clean")
check(float(img.min()) >= -1e-4 and float(img.max()) <= 1.0001, "Dirt stays in 0..1")
show(mat, em, dw, "Wear")
dw.inputs["Breakup"].default_value = 0.0
dw.inputs["Edge Width"].default_value = 0.08
img, _ = render(sc, "wear")
check(at(sc, cam, img, EDGE_V) > at(sc, cam, img, FLAT) + 0.3, "Wear on convex edges")
dw.inputs["Breakup"].default_value = 0.5
img, _ = render(sc, "wear_breakup")
sheets["Wear"] = img
mat.node_tree.nodes.remove(dw)

# Leaks -----------------------------------------------------------------------------------------
lk = node(mat, "ShaderNodeLeaks", **{"Steep Faces": 0.0, "Under Overhangs": 1.0})
show(mat, em, lk, "Mask")
img, t_lk = render(sc, "leaks_overhang")
under, free = region(sc, cam, img, UNDER_SLAB), region(sc, cam, img, NO_SLAB)
print(f"leaks: under the slab {under:.3f}, without overhang {free:.3f}")
check(under > 0.08 and under > 3.0 * free + 0.02, "Leaks run down from under the overhang")
lk.inputs["Steep Faces"].default_value = 1.0
lk.inputs["Under Overhangs"].default_value = 0.0
img2, _ = render(sc, "leaks_steep")
check(region(sc, cam, img2, NO_SLAB) > free + 0.05, "Steep Faces adds streaks on any wall")
check(at(sc, cam, img2, TOP) < 0.05, "no streaks on top faces")
lk.inputs["Steep Faces"].default_value = 0.3
lk.inputs["Under Overhangs"].default_value = 1.0
img3, _ = render(sc, "leaks")
sheets["Leaks"] = img3
lk.inputs["Gravity"].default_value = (0.0, 0.0, 1.0)
img4, _ = render(sc, "leaks_up")
check(abs(img4 - img3).mean() > 1e-3, "Gravity changes the streaks")
mat.node_tree.nodes.remove(lk)

# Times of single-node renders (emission only, 16 samples).
print(f"times: edge {t_edge:.2f} cavity {t_cav:.2f} thickness {t_th:.2f} dirt/wear {t_dw:.2f} leaks {t_lk:.2f} s")

# Sheet -----------------------------------------------------------------------------------------
names = list(sheets)
row = [sheets[n] for n in names]
while len(row) % 4:
    row.append(np.zeros_like(row[0]))
rows = [np.concatenate(row[i:i + 4], axis=1) for i in range(0, len(row), 4)]
save_gray(np.concatenate(rows[::-1], axis=0), "sheet_masks")
print("sheet order (left to right, top to bottom):", ", ".join(names))


# Realistic material: cost and look -------------------------------------------------------------
def full_material(use_masks):
    m = bpy.data.materials.new("full" if use_masks else "plain")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    base = (0.45, 0.47, 0.5, 1)
    bsdf.inputs["Base Color"].default_value = base
    bsdf.inputs["Roughness"].default_value = 0.6
    if not use_masks:
        return m

    def mix(fac, a, b):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type = 'RGBA'
        nt.links.new(fac, n.inputs[0])
        if isinstance(a, tuple):
            n.inputs[6].default_value = a
        else:
            nt.links.new(a, n.inputs[6])
        n.inputs[7].default_value = b
        return n.outputs[2]
    dw = nt.nodes.new("ShaderNodeDirtWear")
    dw.inputs["Top Dust"].default_value = 0.3
    lk = nt.nodes.new("ShaderNodeLeaks")
    c = mix(dw.outputs["Dirt"], base, (0.12, 0.09, 0.06, 1))
    c = mix(lk.outputs["Mask"], c, (0.25, 0.12, 0.05, 1))
    c = mix(dw.outputs["Wear"], c, (0.85, 0.85, 0.82, 1))
    nt.links.new(c, bsdf.inputs["Base Color"])
    rough = nt.nodes.new("ShaderNodeMath")
    rough.operation = 'MULTIPLY_ADD'
    nt.links.new(lk.outputs["Mask"], rough.inputs[0])
    rough.inputs[1].default_value = -0.4
    rough.inputs[2].default_value = 0.7
    nt.links.new(rough.outputs[0], bsdf.inputs["Roughness"])
    return m


def lit_scene(m):
    for ob in bpy.data.objects:
        if ob.type == 'MESH':
            ob.data.materials.clear()
            ob.data.materials.append(m)


sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.5, 0.6, 0.8, 1)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", 'SUN'))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(45), math.radians(10), math.radians(30))
sc.collection.objects.link(sun)
sc.cycles.samples = 64
sc.render.image_settings.file_format = 'OPEN_EXR'

lit_scene(full_material(False))
render(sc, "lit_plain")  # warm-up (kernel load)
_, t_plain = render(sc, "lit_plain")
lit_scene(full_material(True))
lit, t_full = render(sc, "lit_masks")
ratio = t_full / max(t_plain, 1e-6)
print(f"render 64 spp {RES}px: plain {t_plain:.2f} s, with Dirt/Wear + Leaks {t_full:.2f} s ({ratio:.2f}x)")
check(ratio < 3.0, f"masks cost less than 3x the plain material render ({ratio:.2f}x)")


def save_lit(name):
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = os.path.join(out, name + ".png")
    bpy.ops.render.render(write_still=True)
    sc.render.image_settings.file_format = 'OPEN_EXR'


save_lit("lit_masks_preview")

# Dense displaced mesh: robustness and speed ---------------------------------------------------
for ob in list(bpy.data.objects):
    if ob.type == 'MESH':
        bpy.data.objects.remove(ob)
bpy.ops.mesh.primitive_monkey_add(size=3.0, location=(0, 0, 1.5))
head = bpy.context.object
mod = head.modifiers.new("s", 'SUBSURF')
mod.levels = 4
bpy.ops.object.modifier_apply(modifier="s")
for v in head.data.vertices:
    v.co += v.normal * 0.03 * noise.noise(v.co * 5.0)
for p in head.data.polygons:
    p.use_smooth = True
print("dense mesh triangles:", sum(len(p.vertices) - 2 for p in head.data.polygons))
cam.location = (0.0, -7.0, 2.0)
cam.rotation_euler = (Vector((0, 0, 1.5)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
cam.data.ortho_scale = 4.5
lit_scene(full_material(False))
_, t_plain = render(sc, "head_plain")
lit_scene(full_material(True))
_, t_full = render(sc, "head_masks")
print(f"dense mesh 64 spp: plain {t_plain:.2f} s, masks {t_full:.2f} s ({t_full / t_plain:.2f}x)")
check(t_full / t_plain < 3.5, "masks on the dense mesh cost less than 3.5x (CI timings vary about 10%)")
save_lit("head_masks_preview")
sc.cycles.samples = 16
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
mat, em = mask_material()
heads = []
for idname, output, kw in (("ShaderNodeEdgeMask", "Mask", {"Width": 0.03}),
                           ("ShaderNodeCavityMask", "Mask", {}),
                           ("ShaderNodeThicknessMask", "Thin", {"Distance": 0.3}),
                           ("ShaderNodeDirtWear", "Dirt", {"Ground": 0.0}),
                           ("ShaderNodeDirtWear", "Wear", {}),
                           ("ShaderNodeLeaks", "Mask", {})):
    n = node(mat, idname, **kw)
    show(mat, em, n, output)
    img, dt = render(sc, "head_" + idname[10:].lower() + "_" + output.lower())
    check(np.isfinite(img).all() and img.min() >= -1e-4 and img.max() <= 1.0001,
          f"{idname} {output} on the dense mesh: finite, 0..1 ({dt:.2f} s)")
    heads.append(img)
    mat.node_tree.nodes.remove(n)
save_gray(np.concatenate([np.concatenate(heads[:3], axis=1), np.concatenate(heads[3:], axis=1)][::-1],
                         axis=0), "sheet_dense_mesh")

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  FAIL", f)
sys.exit(1 if failures else 0)
