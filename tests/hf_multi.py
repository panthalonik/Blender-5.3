"""Final render (F12 path) of several objects with heightfield materials, on the CPU.

Run: blender -b --factory-startup -P hf_multi.py -- OUTDIR [cases]
Writes one PNG per case to OUTDIR and prints what Cycles got for every object."""
import bpy, math, os, sys, time
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
cases = argv[1].split(",") if len(argv) > 1 else ["all", "motion_blur", "persistent", "no_hf"]
os.makedirs(out, exist_ok=True)


def height_image():
    path = os.path.join(out, "height.exr")
    if not os.path.exists(path):
        n = 256
        y, x = np.mgrid[0:n, 0:n] / n
        h = 0.5 + 0.3 * np.sin(2 * math.pi * 4 * x) * np.cos(2 * math.pi * 3 * y)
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


def material(name, color, img, use_hf):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = color
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2, 2, 1)
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = img
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = 0.4
    d.inputs["Midlevel"].default_value = 0.5
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Color"], d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], o.inputs["Displacement"])
    nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])
    c = m.cycles
    if hasattr(c, "use_heightfield"):
        c.use_heightfield = use_hf
        c.heightfield_image = img
        c.heightfield_scale = 0.4
        c.heightfield_midlevel = 0.5
        c.heightfield_tiling = (2, 2)
    return m


def build(case):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 8
    sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    sc.render.use_motion_blur = (case == "motion_blur")
    img = height_image()
    use_hf = case != "no_hf"

    w = bpy.data.worlds.new("w")
    w.color = (0.3, 0.35, 0.45)
    sc.world = w
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(55), 0, math.radians(30)))
    bpy.context.object.data.energy = 3
    bpy.ops.object.camera_add(location=(0.5, -11, 5.5), rotation=(math.radians(66), 0, 0))
    sc.camera = bpy.context.object

    objs = []
    # A: plane, B: plane with Subdivision (different render level), C: sphere, D: cube with
    # a Displace modifier, E: plane sharing the material of A (two users of one material).
    bpy.ops.mesh.primitive_plane_add(size=2.5, location=(-3, 0, 0))
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_plane_add(size=2.5, location=(0, 0, 0))
    mod = bpy.context.object.modifiers.new("sub", 'SUBSURF')
    mod.subdivision_type = 'SIMPLE'
    mod.levels, mod.render_levels = 1, 3
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.1, location=(3, 0, 1.0))
    bpy.ops.object.shade_smooth()
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(-1.5, 3, 0.7))
    tex = bpy.data.textures.new("t", 'CLOUDS')
    mod = bpy.context.object.modifiers.new("disp", 'DISPLACE')
    mod.texture, mod.strength = tex, 0.2
    objs.append(bpy.context.object)
    bpy.ops.mesh.primitive_plane_add(size=2.5, location=(1.5, 3, 0))
    objs.append(bpy.context.object)

    colors = [(0.8, 0.3, 0.2, 1), (0.3, 0.8, 0.3, 1), (0.3, 0.4, 0.9, 1), (0.9, 0.8, 0.2, 1)]
    mats = [material("M%d" % i, colors[i], img, use_hf) for i in range(4)]
    for i, ob in enumerate(objs):
        ob.data.materials.append(mats[min(i, 3)] if i < 4 else mats[0])
    return sc, objs, mats


def render(sc, name):
    sc.render.filepath = os.path.join(out, name + ".png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    print("RENDER %s %.2f s" % (name, time.time() - t), flush=True)


print("VERSION", bpy.app.version_string, bpy.app.build_hash)
for case in cases:
    sc, objs, mats = build(case)
    print("CASE", case, "has heightfield props:", hasattr(mats[0].cycles, "use_heightfield"))
    if case in ("persistent_tag", "persistent_node"):
        # Isolate why updates are lost with persistent data: tag the materials explicitly, or
        # also change a node in their tree.
        sc.render.use_persistent_data = True
        for m in mats[1:]:
            m.cycles.use_heightfield = False
        render(sc, case + "_1_only_red")
        for m in mats[1:]:
            m.cycles.use_heightfield = True
            if case == "persistent_tag":
                m.update_tag()
            else:
                m.node_tree.nodes["Displacement"].inputs["Scale"].default_value = 0.41
        render(sc, case + "_2_all")
    elif case == "persistent_scale":
        # All heightfields on from the start, then a change of the scale.
        sc.render.use_persistent_data = True
        render(sc, case + "_1")
        for m in mats:
            m.cycles.heightfield_scale = 0.8
        render(sc, case + "_2_scale08")
    elif case == "sequential":
        # Two renders without persistent data, heightfields enabled in between.
        for m in mats[1:]:
            m.cycles.use_heightfield = False
        render(sc, case + "_1_only_red")
        for m in mats[1:]:
            m.cycles.use_heightfield = True
        render(sc, case + "_2_all")
    elif case == "persistent":
        sc.render.use_persistent_data = True
        for m in mats[1:]:
            m.cycles.use_heightfield = False
        render(sc, case + "_1_only_red")
        for m in mats[1:]:
            m.cycles.use_heightfield = True
        render(sc, case + "_2_all")
        bpy.ops.mesh.primitive_plane_add(size=2.5, location=(4.5, 3, 0))
        bpy.context.object.data.materials.append(mats[2])
        render(sc, case + "_3_added")
    else:
        render(sc, case)
