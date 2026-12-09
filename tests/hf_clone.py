"""Cloned heightfield material on a second object, heightfield toggled on one copy (CPU), like the
reported viewport crash: persistent data renders (incremental updates as in the rendered
viewport) compared with renders from scratch of the same state.

Run: blender -b --factory-startup -P hf_clone.py -- OUTDIR
"""
import bpy, math, os, sys
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)
failures = []


def height_image():
    path = os.path.join(out, "height.exr")
    if not os.path.exists(path):
        n = 256
        y, x = np.mgrid[0:n, 0:n] / n
        h = 0.5 + 0.3 * np.sin(2 * math.pi * 4 * x) * np.cos(2 * math.pi * 3 * y)
        h += 0.15 * ((x * 3 % 1) > 0.5)
        img = bpy.data.images.new("gen", n, n, float_buffer=True, is_data=True)
        px = np.repeat(h.astype(np.float32)[..., None], 4, axis=2)
        px[..., 3] = 1
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = path
        img.file_format = 'OPEN_EXR'
        img.save()
        bpy.data.images.remove(img)
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = 'Non-Color'
    return img


def material(name, color, img, chain="plain", tiling=(2, 2), loc=(0, 0), rot=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = color
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.name = "Mapping"
    mp.inputs["Scale"].default_value = (tiling[0], tiling[1], 1)
    mp.inputs["Location"].default_value = (loc[0], loc[1], 0)
    mp.inputs["Rotation"].default_value = (0, 0, rot)
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = img
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.name = "Displacement"
    d.inputs["Scale"].default_value = 0.4
    d.inputs["Midlevel"].default_value = 0.5
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
    height = tx.outputs["Color"]
    if chain == "ramp":
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].position = 0.3
        r.color_ramp.elements[1].position = 0.8
        nt.links.new(height, r.inputs["Fac"])
        height = r.outputs["Color"]
    elif chain == "math":
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = 'POWER'
        m1.inputs[1].default_value = 2.0
        nt.links.new(height, m1.inputs[0])
        rr = nt.nodes.new("NodeReroute")
        nt.links.new(m1.outputs[0], rr.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 0.1
        mr.inputs["To Max"].default_value = 0.9
        nt.links.new(rr.outputs[0], mr.inputs["Value"])
        height = mr.outputs["Result"]
    elif chain == "noise":
        nz = nt.nodes.new("ShaderNodeTexNoise")
        height = nz.outputs["Fac"]
    nt.links.new(height, d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], o.inputs["Displacement"])
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])
    m.cycles.use_heightfield = True
    return m


def scene(persistent):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 8
    sc.cycles.use_denoising = False
    sc.cycles.seed = 1
    sc.render.resolution_x, sc.render.resolution_y = 480, 270
    sc.render.use_persistent_data = persistent
    w = bpy.data.worlds.new("w")
    w.color = (0.3, 0.35, 0.45)
    sc.world = w
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(55), 0, math.radians(30)))
    bpy.context.object.data.energy = 3
    bpy.ops.object.camera_add(location=(0.5, -9, 5), rotation=(math.radians(62), 0, 0))
    sc.camera = bpy.context.object
    return sc


def plane(x, y, mat, size=2.5):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(x, y, 0))
    ob = bpy.context.object
    ob.data.materials.append(mat)
    return ob



def render(sc, name):
    sc.render.filepath = os.path.join(out, name + ".png")
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3]
    bpy.data.images.remove(img)
    return px


def build(persistent):
    sc = scene(persistent)
    img = height_image()
    m = material("Stone", (0.6, 0.5, 0.4, 1), img)
    a = plane(-1.4, 0, m)
    b = plane(1.4, 0, m)
    for ob in (a, b):
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.shade_smooth()
    return sc, m, a, b


# States: (label, clone on B, heightfield on the original, heightfield on the clone)
states = [
    ("shared", False, True, None),
    ("cloned", True, True, True),
    ("clone_off", True, True, False),     # the reported crash
    ("both_off", True, False, False),
    ("clone_on", True, False, True),
    ("both_on", True, True, True),
    ("orig_off", True, False, True),
    ("orig_on", True, True, True),
]


def apply(state, m, b):
    label, clone, orig_hf, clone_hf = state
    if clone and b.material_slots[0].material is m:
        m2 = m.copy()
        m2.name = "Stone.clone"
        b.material_slots[0].material = m2
    m.cycles.use_heightfield = orig_hf
    if clone:
        b.material_slots[0].material.cycles.use_heightfield = clone_hf


sc, m, a, b = build(True)
persistent = []
for i, st in enumerate(states):
    apply(st, m, b)
    print("STAGE", i, st[0], flush=True)
    persistent.append(render(sc, "p%02d_%s" % (i, st[0])))

for i, st in enumerate(states):
    sc, m, a, b = build(False)
    for prev in states[:i + 1]:
        apply(prev, m, b)
    fresh = render(sc, "f%02d_%s" % (i, st[0]))
    diff = np.abs(fresh - persistent[i]).max(axis=1)
    bad = float((diff > 0.1).mean())
    ok = bad < 0.01
    print(("OK  " if ok else "FAIL") + " %-10s persistent vs fresh: %.2f%% pixels differ" % (st[0], 100 * bad), flush=True)
    if not ok:
        failures.append(st[0])

print("FAILURES", failures, flush=True)
if failures:
    sys.exit(1)
