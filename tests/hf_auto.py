"""Heightfields read from the material nodes, and their updates (CPU, final render).

Run: blender -b --factory-startup -P hf_auto.py -- OUTDIR

Every check renders the same scene twice, once after interactive-like changes with persistent
data and once from scratch (or once from the nodes and once from equivalent settings), and
compares the images. Exits with an error if any pair differs."""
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


def compare(name, a, b, tol=0.02):
    d = np.abs(a - b)
    bad = (d.max(axis=1) > tol).mean()
    print("COMPARE %-28s max %.4f  pixels over %.2f: %.3f%%" % (name, d.max(), tol, bad * 100),
          flush=True)
    if bad > 0.002:
        failures.append(name)


def base(sc, img):
    m = [material("A", (0.8, 0.3, 0.2, 1), img),
         material("B", (0.3, 0.8, 0.3, 1), img, chain="ramp"),
         material("C", (0.3, 0.4, 0.9, 1), img, chain="math", tiling=(3, 1.5), rot=0.4),
         material("D", (0.9, 0.8, 0.2, 1), img, chain="noise")]
    obs = [plane(-3, 0, m[0]), plane(0, 0, m[1]), plane(3, 0, m[2]), plane(-1.5, 3, m[3])]
    return m, obs


img = None
print("VERSION", bpy.app.version_string, flush=True)

# 1. Nodes against the same mapping given in the settings (Source: Image).
sc = scene(False)
img = height_image()
ma = material("A", (0.8, 0.3, 0.2, 1), img, tiling=(2, 3), loc=(0.2, 0.1), rot=0.5)
plane(0, 0, ma, size=4)
a = render(sc, "1_nodes")
c = ma.cycles
c.heightfield_source = 'IMAGE'
c.heightfield_image = img
c.heightfield_scale = 0.4
c.heightfield_midlevel = 0.5
c.heightfield_tiling = (2, 3)
c.heightfield_offset = (0.2, 0.1)
c.heightfield_rotation = 0.5
b = render(sc, "1_settings")
compare("nodes vs settings", a, b)
ma.cycles.use_heightfield = False
flat = render(sc, "1_off")
d = np.abs(a - flat).max(axis=1)
print("CHECK heightfield changes the image: %.1f%% of pixels" % ((d > 0.02).mean() * 100), flush=True)
if (d > 0.02).mean() < 0.05:
    failures.append("heightfield has no effect")

# 2. Persistent data: change the mapping and the scale in the nodes, a setting, move and add
#    objects, then compare with a render from scratch.
sc = scene(True)
img = height_image()
m, obs = base(sc, img)
render(sc, "2_before")
m[0].node_tree.nodes["Mapping"].inputs["Scale"].default_value = (4, 1, 1)
m[1].node_tree.nodes["Displacement"].inputs["Scale"].default_value = 0.7
for mat in m[:2]:
    mat.update_tag()  # The UI tags edited node trees, scripts don't.
m[2].cycles.heightfield_filter = 3.0
obs[0].location.y -= 0.5
plane(3, 3, m[0])
a = render(sc, "2_changed_persistent")

sc = scene(False)
img = height_image()
m, obs = base(sc, img)
m[0].node_tree.nodes["Mapping"].inputs["Scale"].default_value = (4, 1, 1)
m[1].node_tree.nodes["Displacement"].inputs["Scale"].default_value = 0.7
m[2].cycles.heightfield_filter = 3.0
obs[0].location.y -= 0.5
plane(3, 3, m[0])
b = render(sc, "2_changed_scratch")
compare("persistent vs scratch", a, b)

# 3. Only an object moves (patches reused), compared with a render from scratch.
sc = scene(True)
img = height_image()
m, obs = base(sc, img)
render(sc, "3_before")
obs[2].location.x += 0.7
a = render(sc, "3_moved_persistent")
sc = scene(False)
img = height_image()
m, obs = base(sc, img)
obs[2].location.x += 0.7
b = render(sc, "3_moved_scratch")
compare("moved vs scratch", a, b)

# 4. Flat shaded cube (UV islands per face group): the three edge modes render, and differ.
imgs = {}
for edges in ('OPEN', 'SMOOTH', 'WALLS'):
    sc = scene(False)
    img = height_image()
    mc = material("Cube", (0.8, 0.8, 0.8, 1), img, tiling=(1, 1))
    mc.node_tree.nodes["Displacement"].inputs["Scale"].default_value = 0.3
    mc.cycles.heightfield_edges = edges
    bpy.ops.mesh.primitive_cube_add(size=2.5, location=(0, 0, 1.5))
    bpy.context.object.data.materials.append(mc)
    imgs[edges] = render(sc, "4_cube_" + edges.lower())
for a, b in (('OPEN', 'SMOOTH'), ('OPEN', 'WALLS'), ('SMOOTH', 'WALLS')):
    d = np.abs(imgs[a] - imgs[b]).max(axis=1)
    print("CHECK cube %s vs %s differ: %.1f%% of pixels" % (a, b, (d > 0.02).mean() * 100),
          flush=True)
    if (d > 0.02).mean() < 0.002:
        failures.append("edges %s and %s render the same" % (a, b))

if failures:
    raise RuntimeError("FAILED: " + ", ".join(failures))
print("ALL CHECKS PASSED", flush=True)
