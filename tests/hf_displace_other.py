"""Heightfield on one object and true displacement (procedural texture) on another, rendered from
scratch (CPU). Displacement frees and rebuilds geometry device buffers, which must not drop the
heightfield buffers (the GPU crash "Illegal address ... integrator_intersect_closest").

Run: blender -b --factory-startup -P hf_displace_other.py -- OUTDIR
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


def displaced_material():
    m = bpy.data.materials.new("Concrete")
    m.use_nodes = True
    nt = m.node_tree
    out_node = nt.nodes["Material Output"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 8.0
    disp = nt.nodes.new("ShaderNodeDisplacement")
    disp.inputs["Scale"].default_value = 0.2
    nt.links.new(noise.outputs["Fac"], disp.inputs["Height"])
    nt.links.new(disp.outputs["Displacement"], out_node.inputs["Displacement"])
    m.displacement_method = 'BOTH'
    return m


def build(with_displacement, with_heightfield=True):
    sc = scene(False)
    img = height_image()
    m = material("Stone", (0.6, 0.5, 0.4, 1), img)
    m.cycles.use_heightfield = with_heightfield
    plane(-1.4, 0, m)
    bpy.ops.mesh.primitive_cube_add(size=1.5, location=(1.6, 0, 0.75))
    cube = bpy.context.object
    mod = cube.modifiers.new("subd", 'SUBSURF')
    mod.levels = mod.render_levels = 4
    cube.data.materials.append(displaced_material() if with_displacement else
                               material("Plain", (0.5, 0.5, 0.5, 1), img))
    if not with_displacement:
        cube.data.materials[0].cycles.use_heightfield = False
    return sc


ref = None
for label, disp in (("plain_other", False), ("displaced_other", True)):
    sc = build(disp)
    print("STAGE", label, flush=True)
    px = render(sc, label)
    # The heightfield plane (left half of the image) must look the same with or without the
    # displaced cube next to it.
    h, w = sc.render.resolution_y, sc.render.resolution_x
    left = px.reshape(h, w, 3)[:, : w * 2 // 5]
    if ref is None:
        ref = left
    else:
        diff = np.abs(left - ref).max(axis=2)
        bad = float((diff > 0.15).mean())
        ok = bad < 0.02
        print(("OK  " if ok else "FAIL") + " heightfield plane next to a displaced object: %.2f%% pixels differ" % (100 * bad), flush=True)
        if not ok:
            failures.append(label)

print("FAILURES", failures, flush=True)
if failures:
    sys.exit(1)
