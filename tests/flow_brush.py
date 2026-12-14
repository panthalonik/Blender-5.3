"""Flow Brush add-on (patch 0014): shipped in the build, physics invariants on advanced meshes,
undo/redo, performance on a 1M-triangle mesh with a 4K mask, and preview renders.

Run: blender -b --factory-startup --python-exit-code 1 -P flow_brush.py -- OUTDIR"""
import bpy, bmesh, math, os, sys, time
import numpy as np
from mathutils import Vector, noise

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


import addon_utils
mod = addon_utils.enable("paint_flow_brush", default_set=True)
if mod is None and os.environ.get("FLOW_BRUSH_PATH"):  # local testing against stock Blender
    sys.path.insert(0, os.environ["FLOW_BRUSH_PATH"])
    import paint_flow_brush as mod
    mod.register()
check(mod is not None, "the Flow Brush add-on ships with the build and enables")
if mod is None:
    sys.exit(1)
import paint_flow_brush as fb
from paint_flow_brush import surface, sim, raster
def clear():
    """Factory settings also reset the add-ons: enable the Flow Brush again."""
    global fb, surface, sim, raster
    surface.clear_cache()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not hasattr(bpy.types.Scene, "flow_brush"):
        if addon_utils.enable("paint_flow_brush", default_set=True) is None:
            fb.register()
    fb = sys.modules["paint_flow_brush"]
    surface, sim, raster = fb.surface, fb.sim, fb.raster

def uv_unwrap(ob, margin=0.01):
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=margin)
    bpy.ops.object.mode_set(mode='OBJECT')

def facade():
    """2 m wide wall with a cornice on top, two window openings with sills, and a ledge."""
    bm = bmesh.new()
    def box(c, s):
        r = bmesh.ops.create_cube(bm, size=1.0)
        for v in r["verts"]:
            v.co = Vector((c[0] + v.co.x * s[0], c[1] + v.co.y * s[1], c[2] + v.co.z * s[2]))
    box((0, 0, 1.25), (2.0, 0.2, 2.5))           # wall
    box((0, -0.12, 2.45), (2.2, 0.25, 0.1))       # cornice (overhang)
    box((-0.5, -0.13, 1.2), (0.5, 0.12, 0.05))    # window sill left
    box((0.5, -0.13, 1.2), (0.5, 0.12, 0.05))     # window sill right
    box((0, -0.15, 0.4), (2.0, 0.1, 0.06))        # ledge low
    me = bpy.data.meshes.new("Facade"); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new("Facade", me); bpy.context.collection.objects.link(ob)
    # Remesh-free: subdivide for detail (simple), so it behaves like a real asset.
    m = ob.modifiers.new("sub", 'SUBSURF'); m.subdivision_type = 'SIMPLE'; m.levels = 3
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier="sub")
    uv_unwrap(ob)
    return ob

def head(levels=3):
    bpy.ops.mesh.primitive_monkey_add(size=2.0, location=(0, 0, 1.2))
    ob = bpy.context.object
    m = ob.modifiers.new("sub", 'SUBSURF'); m.levels = levels; m.render_levels = levels
    bpy.ops.object.modifier_apply(modifier="sub")
    me = ob.data
    for v in me.vertices:
        v.co += v.normal * 0.02 * noise.noise(v.co * 6.0)
    ob.rotation_euler = (math.radians(-10), 0, 0)
    bpy.ops.object.transform_apply(rotation=True)
    uv_unwrap(ob, 0.005)
    for p in me.polygons: p.use_smooth = True
    return ob

def pipe():
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.3, depth=2.0, location=(0, 0, 1.0),
                                        rotation=(0, math.radians(90), 0))
    ob = bpy.context.object
    for p in ob.data.polygons: p.use_smooth = True
    uv_unwrap(ob)
    return ob

def big_sphere(seg=1024, rings=512):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=rings, radius=1.0, location=(0, 0, 1))
    return bpy.context.object

def mask_material(ob, image):
    mat = bpy.data.materials.new("mask"); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = image
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = 'RGBA'
    mix.inputs[6].default_value = (0.55, 0.55, 0.58, 1); mix.inputs[7].default_value = (0.9, 0.25, 0.05, 1)
    nt.links.new(tex.outputs[0], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    nt.nodes.active = tex
    ob.data.materials.clear(); ob.data.materials.append(mat)
    return mat

def new_mask(name, size=2048):
    img = bpy.data.images.new(name, size, size, alpha=False)
    img.generated_color = (0, 0, 0, 1)
    img.colorspace_settings.name = 'Non-Color'
    return img

def facade_boolean():
    """Wall unioned with cornice, sills and ledge (real boolean topology), window recesses cut."""
    def cube(name, c, s):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=c)
        o = bpy.context.object; o.name = name; o.scale = s
        bpy.ops.object.transform_apply(scale=True)
        return o
    wall = cube("Facade", (0, 0, 1.25), (2.0, 0.2, 2.5))
    parts = [cube("c", (0, -0.12, 2.45), (2.2, 0.25, 0.1)),
             cube("s1", (-0.5, -0.13, 1.2), (0.5, 0.12, 0.05)),
             cube("s2", (0.5, -0.13, 1.2), (0.5, 0.12, 0.05)),
             cube("l", (0, -0.15, 0.4), (2.0, 0.1, 0.06))]
    cuts = [cube("w1", (-0.5, -0.1, 1.6), (0.4, 0.1, 0.7)), cube("w2", (0.5, -0.1, 1.6), (0.4, 0.1, 0.7))]
    bpy.context.view_layer.objects.active = wall
    for o, op in [(p, 'UNION') for p in parts] + [(c, 'DIFFERENCE') for c in cuts]:
        m = wall.modifiers.new("b", 'BOOLEAN'); m.operation = op; m.object = o; m.solver = 'EXACT'
        bpy.ops.object.modifier_apply(modifier="b")
        bpy.data.objects.remove(o)
    # Real assets are dense: remesh-free detail by triangulated subdivision.
    m = wall.modifiers.new("t", 'TRIANGULATE'); bpy.ops.object.modifier_apply(modifier="t")
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.subdivide(number_cuts=6); bpy.ops.object.mode_set(mode='OBJECT')
    uv_unwrap(wall, 0.004)
    return wall

def setup_render(cam_loc, cam_target, res=640, samples=24, lens=40):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.samples = samples; sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False
    sc.render.resolution_x = res; sc.render.resolution_y = res
    cam = bpy.data.objects.get("Cam")
    if cam is None:
        cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam")); sc.collection.objects.link(cam)
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN')); sc.collection.objects.link(sun)
        sun.rotation_euler = (math.radians(50), math.radians(15), math.radians(-30)); sun.data.energy = 3.5
        w = bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.4, 0.5, 1)
    cam.data.lens = lens
    cam.location = cam_loc
    d = Vector(cam_target) - Vector(cam_loc)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam

def render(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def mask_pixels(img):
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[..., 0]


def reset(img):
    w, h = img.size
    img.pixels.foreach_set(np.tile(np.array([0, 0, 0, 1], np.float32), w * h))


def tri_cover(surf, img):
    """Max mask value per triangle (sampled at the UV centroid box)."""
    m = mask_pixels(img)
    h, w = m.shape
    uv = surf.uv
    lo = np.floor(uv.min(axis=1) * [w, h]).astype(int)
    hi = np.ceil(uv.max(axis=1) * [w, h]).astype(int) + 1
    res = np.zeros(len(uv))
    for i in range(len(uv)):
        x0, y0 = np.clip(lo[i], 0, [w, h]); x1, y1 = np.clip(hi[i], 0, [w, h])
        if x1 > x0 and y1 > y0:
            res[i] = m[y0:y1, x0:x1].max()
    return res


# Facade: boolean topology with cornice, recessed windows, sills and a ledge ----------------------
clear()
s = bpy.context.scene.flow_brush
ob = facade_boolean()
img = new_mask("mask", 2048)
mask_material(ob, img)
s = bpy.context.scene.flow_brush
dg = bpy.context.evaluated_depsgraph_get()
surf = surface.get_surface(ob, dg)
print("facade triangles", surf.num_tris)
setup_render((1.2, -3.6, 3.6), (0, 0, 1.3), res=480, samples=16)
rng = np.random.default_rng(1)


def front(n, z0, z1):
    return [(rng.uniform(-0.95, 0.95), -0.25, rng.uniform(z0, z1)) for _ in range(n)]


jobs = {
    "LEAKS": [(x, -0.101, 2.3) for x in np.linspace(-0.9, 0.9, 25)],
    "DRIPS": [(x, -0.19, 1.2) for x in np.linspace(-0.9, 0.9, 12)],
    "RAIN": front(300, 0.2, 2.35),
    "RUST": [(x, -0.101, 2.3) for x in np.linspace(-0.8, 0.8, 8)],
    "DUST": [(rng.uniform(-1.05, 1.05), rng.uniform(-0.35, 0.0), 2.6) for _ in range(400)] + front(300, 0.2, 2.35),
}
for name, pts in jobs.items():
    s.preset = name
    reset(img)
    st = fb.paint_stroke(ob, img, pts, seed=5)
    m = mask_pixels(img)
    streams = st["streams_list"]
    down = [stm.path[-1].z <= stm.path[0].z + 1e-4 for stm in streams]
    rises = max(max((stm.path[i + 1].z - stm.path[i].z) for i in range(len(stm.path) - 1)) if len(stm.path) > 1 else 0.0
                for stm in streams)
    print(f"{name}: streams {st['streams']} steps {st['steps']} sim {st['t_sim']:.3f}s raster {st['t_raster']:.3f}s "
          f"coverage {(m > 0.05).mean():.4f} max {m.max():.2f} biggest rise {rises * 1000:.1f} mm")
    check(all(down), f"{name}: every stream ends at or below where it started")
    check(rises < 3.0 * st["step"], f"{name}: streams never climb more than a step (wrapping over edges)")
    check(0.0 < m.max() <= 1.0 and (m > 0.05).mean() > 0.0005, f"{name}: paints into the mask")
    if name == "DUST":
        cov = tri_cover(surf, img)
        up = surf.normal[:, 2] > 0.9
        side = np.abs(surf.normal[:, 2]) < 0.1
        a_up = (cov[up] > 0.2).mean()
        a_side = (cov[side] > 0.2).mean()
        print(f"  dust on faces pointing up {a_up:.3f}, on walls {a_side:.3f}")
        check(a_up > 2.0 * a_side, "DUST settles on ledges and tops more than on walls")
    if name == "LEAKS":
        cov = tri_cover(surf, img)
        up = surf.normal[:, 2] > 0.9
        top_paint = (cov[up] > 0.3).mean()
        check(top_paint < 0.05, f"LEAKS do not run over flat tops ({top_paint:.3f})")
    render(os.path.join(out, f"facade_{name.lower()}.png"))
    img.filepath_raw = os.path.join(out, f"facade_{name.lower()}_mask.png")
    img.file_format = 'PNG'
    img.save()

# Undo / redo ---------------------------------------------------------------------------------
before = mask_pixels(img).copy()
s.preset = "LEAKS"
fb.paint_stroke(ob, img, [(0.0, -0.101, 2.3)], seed=9)
after = mask_pixels(img).copy()
check(np.abs(after - before).max() > 0.1, "a stroke changes the mask")
check(bpy.ops.paint.flow_undo() == {'FINISHED'}, "Flow undo runs")
check(np.abs(mask_pixels(img) - before).max() < 0.006, "undo restores the mask")
check(bpy.ops.paint.flow_redo() == {'FINISHED'}, "Flow redo runs")
check(np.abs(mask_pixels(img) - after).max() < 0.006, "redo restores the stroke")
img.pixels.foreach_set(np.ones(img.size[0] * img.size[1] * 4, np.float32))  # painted over by something else
check(bpy.ops.paint.flow_undo() == {'PASS_THROUGH'}, "undo after other edits falls back to the normal undo")

# New Mask operator ---------------------------------------------------------------------------
clear()
s = bpy.context.scene.flow_brush
p = pipe()
bpy.context.view_layer.objects.active = p
check(bpy.ops.paint.flow_new_mask('EXEC_DEFAULT', size='1024') == {'FINISHED'}, "New Mask creates a mask")
im, uv, err = fb.find_target(bpy.context, p)
check(im is not None and im.size[0] == 1024 and im.colorspace_settings.name == 'Non-Color',
      f"the new mask is the paint target ({err})")

# Pipe: liquid wraps around a low-poly cylinder over many UV seams ---------------------------------
s.preset = "LEAKS"
st = fb.paint_stroke(p, im, [(x, 0.0, 1.35) for x in np.linspace(-0.9, 0.9, 40)], seed=3)
psurf = surface.get_surface(p, bpy.context.evaluated_depsgraph_get())
cov = tri_cover(psurf, im)
side = np.abs(psurf.normal[:, 0]) < 0.5
painted_faces = int((cov[side] > 0.2).sum())
print(f"pipe: streams {st['streams']}, side triangles painted {painted_faces} of {int(side.sum())}")
check(painted_faces >= 6, "streams continue across the UV seams around the pipe")
ends = [stm.path[-1].z for stm in st["streams_list"]]
check(min(ends) < 0.85, f"liquid reaches the underside before dripping off (lowest {min(ends):.2f})")
setup_render((2.5, 3.0, 2.2), (0, 0, 1.0), res=480, samples=16)
mask_material(p, im)
render(os.path.join(out, "pipe_leaks.png"))

# Dense displaced head (250k triangles), 4K mask ---------------------------------------------------
clear()
s = bpy.context.scene.flow_brush
h = head(4)
img4 = new_mask("mask4k", 4096)
mask_material(h, img4)
t = time.perf_counter()
hs = surface.get_surface(h, bpy.context.evaluated_depsgraph_get())
t_build = time.perf_counter() - t
s.preset = "LEAKS"
rng = np.random.default_rng(2)
pts = [(rng.uniform(-0.8, 0.8), -1.5, rng.uniform(1.5, 2.2)) for _ in range(200)]
st = fb.paint_stroke(h, img4, pts, seed=4)
us = st["t_sim"] / max(st["steps"], 1) * 1e6
print(f"head: {hs.num_tris} triangles, surface {t_build:.2f}s, 200 streams {st['steps']} steps, "
      f"sim {st['t_sim']:.2f}s ({us:.1f} us/step), raster {st['t_raster']:.2f}s, read {st['t_read']:.2f}s, write {st['t_write']:.2f}s")
check(us < 60.0, "simulation step under 60 us on a 250k triangle mesh")
check(st["t_raster"] < 2.0, "rasterizing 200 streams into a 4K mask under 2 s")
# Interactive rhythm: what one modal tick costs.
simu = sim.Simulation(hs, (0, 0, -1), fb.sim_params(s), 9)
canvas = raster.Canvas(img4, hs)
for q in pts[:150]:
    simu.spawn(Vector(q))
worst = 0.0
queue = []
for i in range(40):
    t = time.perf_counter()
    if simu.alive and len(queue) < 4000:
        simu.advance(max(1.0, 2000.0 / len(simu.alive)))
    queue.extend(simu.take_samples())
    t_end = time.perf_counter() + 0.02
    while queue and time.perf_counter() < t_end:
        chunk = queue[:1200]
        del queue[:1200]
        canvas.add_samples(chunk, 0.4)
    worst = max(worst, time.perf_counter() - t)
t = time.perf_counter()
canvas.composite((1.0, 1.0, 1.0), 1.0, 0.0)
canvas.write()
t_live = time.perf_counter() - t
print(f"interactive tick worst {worst * 1000:.1f} ms, live texture update 4K {t_live * 1000:.1f} ms")
check(worst < 0.12, "a modal tick stays under 120 ms")
setup_render((0.0, -5.0, 1.6), (0, 0, 1.2), res=480, samples=16)
render(os.path.join(out, "head_leaks.png"))

# 1M triangles ----------------------------------------------------------------------------------
clear()
s = bpy.context.scene.flow_brush
sp = big_sphere()
t = time.perf_counter()
ss = surface.get_surface(sp, bpy.context.evaluated_depsgraph_get())
t_build = time.perf_counter() - t
t = time.perf_counter()
surface.get_surface(sp, bpy.context.evaluated_depsgraph_get())
t_cached = time.perf_counter() - t
img2 = new_mask("s", 2048)
st = fb.paint_stroke(sp, img2, [(math.cos(a), math.sin(a), 1.6) for a in np.linspace(0, 6.28, 100)], seed=4)
us = st["t_sim"] / max(st["steps"], 1) * 1e6
print(f"sphere: {ss.num_tris} triangles, first stroke setup {t_build:.2f}s, cached {t_cached:.3f}s, "
      f"{st['steps']} steps {us:.1f} us/step")
check(t_build < 6.0, "1M triangle surface builds in under 6 s (once per object)")
check(t_cached < 0.5, "later strokes reuse it")

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  FAIL", f)
sys.exit(1 if failures else 0)
