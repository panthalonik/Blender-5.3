"""Render time of a heavier heightfield scene (4K height map), for comparing builds.

Run: blender -b --factory-startup -P hf_bench.py -- OUTDIR"""
import bpy, math, os, sys, time
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)

path = os.path.join(out, "height4k.exr")
n = 4096
rng = np.random.default_rng(1)
h = np.zeros((n, n), np.float32)
for octave in range(7):
    k = 4 * 2 ** octave
    g = rng.random((k, k)).astype(np.float32)
    idx = (np.arange(n) * k // n)
    h += g[idx][:, idx] / (1.7 ** octave)
h = (h - h.min()) / (h.max() - h.min())
img = bpy.data.images.new("gen", n, n, float_buffer=True, is_data=True)
px = np.repeat(h[..., None], 4, axis=2)
px[..., 3] = 1
img.pixels.foreach_set(px.ravel())
img.filepath_raw = path
img.file_format = 'OPEN_EXR'
img.save()
bpy.data.images.remove(img)


def run(mode):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = 960, 540
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = 'Non-Color'
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(60), 0, math.radians(30)))
    bpy.ops.object.camera_add(location=(0, -3.0, 1.2), rotation=(math.radians(72), 0, 0))
    sc.camera = bpy.context.object
    bpy.ops.mesh.primitive_plane_add(size=8)
    ob = bpy.context.object
    m = bpy.data.materials.new("M")
    m.use_nodes = True
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2, 2, 2)
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = image
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = 0.3
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Color"], d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
    ob.data.materials.append(m)
    c = m.cycles
    c.use_heightfield = mode != "off"
    c.heightfield_image = image
    c.heightfield_scale = 0.3
    c.heightfield_midlevel = 0.5
    c.heightfield_tiling = (2, 2)
    if hasattr(c, "heightfield_source"):
        c.heightfield_source = 'IMAGE' if mode == "image" else 'DISPLACEMENT'
    sc.render.filepath = os.path.join(out, "bench_%s.png" % mode)
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print("BENCH %-12s %.2f s" % (mode, time.time() - t), flush=True)


print("VERSION", bpy.app.version_string, flush=True)
for mode in ("off", "image", "nodes", "image", "nodes"):
    run(mode)
