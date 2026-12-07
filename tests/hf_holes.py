"""Holes in heightfield shells at sharp edges and UV seams (CPU, final render).

Run: blender -b --factory-startup -P hf_holes.py -- OUTDIR [objects] [modes]

Scenes like a user report: a flat shaded default cube (Displacement Scale 0.93, Mapping x3) and a
blocky rock with sharp edges by angle and box projected UVs (Scale 0.32, Mapping x3), with a
rock-like height texture. For every object and Edges mode it renders:

- beauty_*: the user's camera with sun and sky,
- diag_*: the same view with an emission shader, white on front faces and red on back faces.
  A heightfield seen from outside never shows back faces, red pixels are holes through which the
  inside of the object is visible,
- close_*: a close-up of an edge and a corner, diagnostic shader,
- graze_*: the rock surface at a grazing angle from nearby, diagnostic shader,
- inside_*: an equirectangular camera inside the object with transparent film. A closed object
  covers every direction, transparent pixels are holes.

Prints a STAT line per render with the fraction of hole pixels."""
import bpy, bmesh, math, os, sys, time
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) == 2 and ";" in argv[1]:
    # The test workflow passes a single argument: "objects;modes;midlevel".
    argv = argv[:1] + argv[1].split(";")
out = os.path.abspath(argv[0] if argv else "out")
objects = argv[1].split(",") if len(argv) > 1 and argv[1] else ["cube", "rock"]
modes = argv[2].split(",") if len(argv) > 2 and argv[2] else ["OPEN", "SMOOTH", "WALLS"]
midlevel = float(argv[3]) if len(argv) > 3 and argv[3] else 0.5
os.makedirs(out, exist_ok=True)
stats = []


def height_image(n=1024):
    """Tileable rock-like height texture: fractal noise with ridges and terraces."""
    path = os.path.join(out, "rock_height%s.exr" % ("" if n == 1024 else str(n)))
    if not os.path.exists(path):
        rng = np.random.default_rng(7)
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.fftfreq(n)[None, :]
        f = np.sqrt(fx * fx + fy * fy)
        f[0, 0] = 1.0
        spec = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / f ** 1.6
        spec[0, 0] = 0
        h = np.real(np.fft.ifft2(spec))
        h = (h - h.min()) / (h.max() - h.min())
        # Sharp cracks and blocky terraces like a rock scan.
        spec2 = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / f ** 1.2
        spec2[0, 0] = 0
        c = np.real(np.fft.ifft2(spec2))
        c = np.abs(c / np.abs(c).max())
        h = 0.75 * h + 0.25 * np.clip(c * 4.0, 0, 1)
        h = np.floor(h * 6.0) / 6.0 * 0.5 + h * 0.5
        h = (h - h.min()) / (h.max() - h.min())
        img = bpy.data.images.new("rock_height", n, n, float_buffer=True, is_data=True)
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


def material(name, img, scale, edges, diag):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (3, 3, 3)
    tx = nt.nodes.new("ShaderNodeTexImage")
    tx.image = img
    d = nt.nodes.new("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = scale
    d.inputs["Midlevel"].default_value = midlevel
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], tx.inputs["Vector"])
    nt.links.new(tx.outputs["Color"], d.inputs["Height"])
    nt.links.new(d.outputs["Displacement"], o.inputs["Displacement"])
    if diag:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        e1 = nt.nodes.new("ShaderNodeEmission")
        e1.inputs["Color"].default_value = (1, 1, 1, 1)
        e2 = nt.nodes.new("ShaderNodeEmission")
        e2.inputs["Color"].default_value = (1, 0, 0, 1)
        mix = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(geo.outputs["Backfacing"], mix.inputs["Fac"])
        nt.links.new(e1.outputs["Emission"], mix.inputs[1])
        nt.links.new(e2.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], o.inputs["Surface"])
    else:
        b = nt.nodes.new("ShaderNodeBsdfPrincipled")
        b.inputs["Base Color"].default_value = (0.55, 0.5, 0.45, 1)
        b.inputs["Roughness"].default_value = 0.8
        nt.links.new(b.outputs["BSDF"], o.inputs["Surface"])
    m.cycles.use_heightfield = True
    m.cycles.heightfield_edges = edges
    return m


def scene(diag):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 8 if diag else 24
    sc.cycles.use_denoising = False
    sc.cycles.seed = 1
    sc.cycles.max_bounces = 0 if diag else 4
    sc.render.resolution_x, sc.render.resolution_y = 640, 360
    sc.render.film_transparent = diag
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new("w")
    w.color = (0.0, 0.0, 0.0) if diag else (0.35, 0.4, 0.5)
    sc.world = w
    if not diag:
        bpy.ops.object.light_add(type='SUN', rotation=(math.radians(50), 0, math.radians(35)))
        bpy.context.object.data.energy = 3
    return sc


def camera(sc, loc, rot=None, target=None, lens=50, pano=False):
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.object
    if target is not None:
        d = Vector(target) - Vector(loc)
        cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    elif rot is not None:
        cam.rotation_euler = rot
    cam.data.lens = lens
    cam.data.clip_start = 0.001
    if pano:
        cam.data.type = 'PANO'
        try:
            cam.data.panorama_type = 'EQUIRECTANGULAR'
        except Exception:
            cam.data.cycles.panorama_type = 'EQUIRECTANGULAR'
    sc.camera = cam
    return cam


def make_cube(mat):
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
    ob = bpy.context.object
    ob.name = "Cube"
    ob.data.materials.append(mat)
    return ob


def make_rock(mat, loc=(0, -4.1138, 0)):
    """Blocky rock: a sphere cut by random planes, sharp edges by angle, box projected UVs."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1.0, location=loc)
    ob = bpy.context.object
    ob.name = "Rock"
    me = ob.data
    rng = np.random.default_rng(3)
    normals = rng.normal(size=(14, 3))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = rng.uniform(0.7, 0.95, size=14)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    d = co / np.linalg.norm(co, axis=1)[:, None]
    r = np.full(len(d), 1.25)
    for nrm, off in zip(normals, offsets):
        c = d @ nrm
        with np.errstate(divide='ignore'):
            rr = np.where(c > 1e-3, off / c, np.inf)
        r = np.minimum(r, rr)
    co = d * r[:, None] * np.array([1.3, 1.0, 0.8])
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.update()
    # Smooth by angle 30 degrees.
    bpy.ops.object.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(30))
    # Box UV: every face projected along the dominant axis of its normal.
    bm = bmesh.new()
    bm.from_mesh(me)
    uv = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda k: abs(n[k]))
        for l in f.loops:
            p = l.vert.co
            if ax == 0:
                l[uv].uv = (p.y * 0.5, p.z * 0.5)
            elif ax == 1:
                l[uv].uv = (p.x * 0.5, p.z * 0.5)
            else:
                l[uv].uv = (p.x * 0.5, p.y * 0.5)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    return ob


def load_png(path):
    img = bpy.data.images.load(path)
    px = np.array(img.pixels[:], dtype=np.float32).reshape(img.size[1], img.size[0], 4)
    bpy.data.images.remove(img)
    return px


def render(sc, name, kind):
    sc.render.filepath = os.path.join(out, name + ".png")
    sc.render.image_settings.color_mode = 'RGBA'
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t
    px = load_png(sc.render.filepath)
    a = px[..., 3]
    if kind == "inside":
        hole = a < 0.98
        msg = "holes %.4f%% of directions" % (100.0 * hole.mean())
    elif kind in ("diag", "close", "graze"):
        cover = a > 0.5
        red = cover & (px[..., 0] > 0.5) & (px[..., 1] < 0.5 * px[..., 0])
        msg = "object %d px, back faces %d px (%.3f%%)" % (
            cover.sum(), red.sum(), 100.0 * red.sum() / max(cover.sum(), 1))
    else:
        msg = ""
    line = "STAT %-28s %6.1fs %s" % (name, dt, msg)
    print(line, flush=True)
    stats.append(line)


def main():
    img = None
    for obj in objects:
        center = (0, 0, 0) if obj == "cube" else (0, -4.1138, 0)
        scale = 0.93 if obj == "cube" else 0.32
        for mode in modes:
            kinds = ("beauty", "diag", "close", "graze", "inside") if obj == "rock" else (
                "beauty", "diag", "close", "inside")
            for kind in kinds:
                diag = kind != "beauty"
                sc = scene(diag)
                img = height_image()
                mat = material("M_" + mode, img, scale, mode, diag)
                if obj == "cube":
                    make_cube(mat)
                else:
                    make_rock(mat, center)
                if kind in ("beauty", "diag"):
                    # Camera of the report (looks at the cube, the rock is to its left).
                    cam = camera(sc, (7.3589, -6.9258, 4.9583), rot=(1.1093, 0.0, 0.8149))
                    if obj == "rock":
                        camera(sc, (4.2, -9.6, 3.0), target=center, lens=50)
                elif kind == "graze":
                    c = Vector(center)
                    camera(sc, tuple(c + Vector((1.25, -1.45, 0.75))),
                           target=tuple(c + Vector((-0.2, -0.6, 0.35))), lens=40)
                elif kind == "close":
                    c = Vector(center)
                    camera(sc, tuple(c + Vector((2.6, -2.2, 2.0))), target=tuple(c + Vector((0.6, -0.6, 0.5))),
                           lens=35)
                else:
                    camera(sc, center, rot=(math.radians(90), 0, 0), pano=True)
                    sc.render.resolution_x, sc.render.resolution_y = 720, 360
                render(sc, "%s_%s_%s" % (kind, obj, mode.lower()), kind)

    with open(os.path.join(out, "stats.txt"), "w") as f:
        f.write("\n".join(stats) + "\n")
    print("\n".join(stats))


if __name__ == "__main__":
    main()
