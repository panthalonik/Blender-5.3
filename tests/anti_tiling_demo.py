"""A picture of material anti-tiling: the same repeating texture off (left) and on (right)."""
import bpy, math, os, sys
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 16
sc.cycles.use_denoising = False
sc.render.resolution_x, sc.render.resolution_y = 640, 400
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new("w")
sc.world = w
for n in w.node_tree.nodes:
    if n.type == 'BACKGROUND':
        n.inputs["Color"].default_value = (0.6, 0.7, 0.9, 1)
        n.inputs["Strength"].default_value = 1.0

# A tileable texture with a few distinct features (they show the repetition)
size = 256
rng = np.random.default_rng(3)
y, x = np.mgrid[0:size, 0:size] / size
img = np.zeros((size, size, 3), np.float32) + np.array([0.35, 0.3, 0.22])
for _ in range(14):
    cx, cy, r = rng.random(), rng.random(), 0.03 + 0.07 * rng.random()
    dx = np.minimum(abs(x - cx), 1 - abs(x - cx))
    dy = np.minimum(abs(y - cy), 1 - abs(y - cy))
    d = np.hypot(dx, dy)
    col = np.array([0.15, 0.12, 0.1]) if rng.random() < 0.6 else np.array([0.6, 0.55, 0.45])
    img[d < r] = col
ima = bpy.data.images.new("stones", size, size)
px = np.ones((size, size, 4), np.float32)
px[..., :3] = img
ima.pixels.foreach_set(px.ravel())
ima.pack()

bpy.ops.mesh.primitive_plane_add(size=60)
plane = bpy.context.object
mat = bpy.data.materials.new("ground")
plane.data.materials.append(mat)
nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = ima
tc = nt.nodes.new("ShaderNodeTexCoord")
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (20, 20, 20)
nt.links.new(tc.outputs["UV"], mp.inputs[0])
nt.links.new(mp.outputs[0], tex.inputs[0])
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", 'SUN'))
sun.data.energy = 3.0
sun.rotation_euler = (math.radians(40), 0, math.radians(30))
sc.collection.objects.link(sun)
bpy.ops.object.camera_add(location=(0, -14, 6), rotation=(math.radians(62), 0, 0))
sc.camera = bpy.context.object


def render(name):
    path = os.path.join(out, name + ".png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    shape = (im.size[1], im.size[0], 4)
    bpy.data.images.remove(im)
    return a.reshape(shape)


off = render("anti_tiling_off")
mat.anti_tiling.enabled = True
mat.anti_tiling.density = 1.0
on = render("anti_tiling_on")
both = np.concatenate([off, np.ones((off.shape[0], 8, 4), np.float32), on], axis=1)
res = bpy.data.images.new("both", both.shape[1], both.shape[0])
res.pixels.foreach_set(both.ravel())
res.filepath_raw = os.path.join(out, "anti_tiling_compare.png")
res.file_format = 'PNG'
res.save()
print("saved compare", flush=True)
