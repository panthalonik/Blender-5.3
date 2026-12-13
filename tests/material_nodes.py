"""Height Blend node and material anti-tiling (patch 0010), Cycles CPU.

Run: blender -b --factory-startup --python-exit-code 1 -P material_nodes.py -- OUTDIR"""
import bpy, math, os, sys
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
os.makedirs(out, exist_ok=True)
failures = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


def scene_with_plane(res=(256, 256)):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 4
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.pixel_filter_type = 'BOX'
    sc.cycles.filter_width = 0.01
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new("w")
    w.color = (0, 0, 0)
    if w.node_tree is not None:                 # new worlds have a grey background node
        for n in w.node_tree.nodes:
            if n.type == 'BACKGROUND':
                n.inputs["Strength"].default_value = 0.0
    sc.world = w
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    plane = bpy.context.object
    bpy.ops.object.camera_add(location=(0, 0, 5))
    cam = bpy.context.object
    cam.data.type = 'ORTHO'
    cam.data.ortho_scale = 2.0
    sc.camera = cam
    mat = bpy.data.materials.new("m")
    mat.use_nodes = True
    plane.data.materials.append(mat)
    nt = mat.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return sc, mat, nt, e


def render(sc, name):
    path = os.path.join(out, name + ".exr")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[..., :3]


def height_blend_ref(f, ha, hb, t):
    t = max(t, 0.0)
    k = 1.0 + t
    a = ha + (1.0 - f) * k
    b = hb + f * k
    m = max(a, b) - t
    wa, wb = max(a - m, 0.0), max(b - m, 0.0)
    s = wa + wb
    fac = wb / s if s > 0 else (1.0 if b > a else 0.0)
    return fac, ha + (hb - ha) * fac


# --- Height Blend -----------------------------------------------------------------------------------
check(hasattr(bpy.types, "ShaderNodeHeightBlend"), "Height Blend node exists")
sc, mat, nt, e = scene_with_plane()
tc = nt.nodes.new("ShaderNodeTexCoord")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
hb = nt.nodes.new("ShaderNodeHeightBlend")
nt.links.new(tc.outputs["Generated"], sep.inputs[0])
nt.links.new(sep.outputs["X"], hb.inputs["Factor"])          # factor 0..1 across the plane
hb.inputs["Height A"].default_value = 0.3
hb.inputs["Height B"].default_value = 0.35
hb.inputs["Transition"].default_value = 0.1
comb = nt.nodes.new("ShaderNodeCombineXYZ")
nt.links.new(hb.outputs["Factor"], comb.inputs["X"])
nt.links.new(hb.outputs["Height"], comb.inputs["Y"])
nt.links.new(comb.outputs[0], e.inputs["Color"])
img = render(sc, "height_blend")
h, w = img.shape[:2]
errs = []
for col in (16, 64, 100, 128, 156, 200, 240):
    # the pixel averages the mask over its width: compare with the range of the formula there
    refs = [height_blend_ref((col + d) / w, 0.3, 0.35, 0.1) for d in np.linspace(0.0, 1.0, 21)]
    rf = [r[0] for r in refs]
    rh = [r[1] for r in refs]
    e_f = max(0.0, min(rf) - img[h // 2, col, 0], img[h // 2, col, 0] - max(rf))
    e_h = max(0.0, min(rh) - img[h // 2, col, 1], img[h // 2, col, 1] - max(rh))
    errs.append(max(e_f, e_h))
print("height blend max error", max(errs), flush=True)
check(max(errs) < 1e-3, "Height Blend: factor and height match the formula across the mask")
check(img[h // 2, 2, 0] < 1e-4 and img[h // 2, w - 3, 0] > 1 - 1e-4, "Height Blend: mask 0 = A, 1 = B")
# Sharp edge: transition 0 gives only 0 or 1
hb.inputs["Transition"].default_value = 0.0
img = render(sc, "height_blend_sharp")
vals = img[h // 2, :, 0]
check(np.all((vals < 1e-4) | (vals > 1 - 1e-4)), "Height Blend: transition 0 is a sharp edge")

# --- Anti-tiling ------------------------------------------------------------------------------------
check(hasattr(bpy.types.Material, "anti_tiling") and hasattr(bpy.types.ShaderNodeTexImage,
                                                                "anti_tiling_exclude"),
      "anti-tiling properties exist")
check(hasattr(bpy.types, "MATERIAL_PT_anti_tiling"), "anti-tiling panel registered")


def make_image(name, fn, size=64):
    im = bpy.data.images.new(name, size, size, float_buffer=True)
    im.colorspace_settings.name = 'Non-Color'
    y, x = np.mgrid[0:size, 0:size]
    u = (x + 0.5) / size
    v = (y + 0.5) / size
    rgb = fn(u, v)
    px = np.ones((size, size, 4), np.float32)
    px[..., :3] = rgb
    im.pixels.foreach_set(px.ravel())
    im.pack()
    return im


IMAGES = {
    "grad": lambda u, v: np.stack([u, v, np.zeros_like(u)], -1),
    "tilt": lambda u, v: np.stack([np.full_like(u, 0.75), np.full_like(u, 0.5),
                                   np.full_like(u, 0.933)], -1),
}


def tex_scene(image, projection='FLAT', extension='REPEAT', normal_map=False, scale=4.0):
    sc, mat, nt, e = scene_with_plane()        # resets the file: make the image afterwards
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = make_image(image, IMAGES[image])
    tex.projection = projection
    tex.extension = extension
    tex.interpolation = 'Closest'
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(tc.outputs["Generated" if projection == 'FLAT' else "Object"], mp.inputs[0])
    nt.links.new(mp.outputs[0], tex.inputs[0])
    nt.links.new(tex.outputs["Color"], e.inputs["Color"])
    if normal_map:
        # A used Normal Map node marks the texture as a normal map (the diffuse adds nothing: no
        # lights, black world).
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
        nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
        add = nt.nodes.new("ShaderNodeAddShader")
        out_node = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL')
        nt.links.new(e.outputs[0], add.inputs[0])
        nt.links.new(bsdf.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], out_node.inputs["Surface"])
    return sc, mat, tex


sc, mat, tex = tex_scene("grad")
plain = render(sc, "at_plain")
mat.anti_tiling.enabled = True
hexed = render(sc, "at_hex")
diff = float(np.abs(hexed - plain).mean())
print(f"anti-tiling mean change {diff:.4f}", flush=True)
check(diff > 0.05, "anti-tiling changes the repeating texture")
check(np.isfinite(hexed).all() and hexed.min() >= -1e-4 and hexed.max() <= 1 + 1e-4,
      "anti-tiling: finite, a blend of texture values")
mat.anti_tiling.seed = 7
seeded = render(sc, "at_seed")
check(float(np.abs(seeded - hexed).mean()) > 0.02, "anti-tiling: the seed changes the layout")
mat.anti_tiling.seed = 0
mat.anti_tiling.rotation = 0.0
mat.anti_tiling.offset = 0.0
same = render(sc, "at_no_random")
check(float(np.abs(same - plain).max()) < 2e-3, "anti-tiling: no rotation and offset = the original")
mat.anti_tiling.rotation = 1.0
mat.anti_tiling.offset = 1.0
tex.anti_tiling_exclude = True
excl = render(sc, "at_excluded")
check(float(np.abs(excl - plain).max()) < 1e-5, "anti-tiling: excluded node unchanged")
tex.anti_tiling_exclude = False
tex.extension = 'EXTEND'
plain_ext = None
mat.anti_tiling.enabled = False
plain_ext = render(sc, "at_extend_plain")
mat.anti_tiling.enabled = True
ext = render(sc, "at_extend")
check(float(np.abs(ext - plain_ext).max()) < 1e-5, "anti-tiling: Extend textures unchanged")

# Normal maps: a constant tilted normal turns with the tiles (only when it feeds a Normal Map node).
for nm in (False, True):
    sc, mat, tex = tex_scene("tilt", normal_map=nm)
    mat.anti_tiling.enabled = True
    img = render(sc, f"at_normal_{int(nm)}")
    nx = img[..., 0] * 2 - 1
    ny = img[..., 1] * 2 - 1
    mag = np.hypot(nx, ny)
    ang = np.arctan2(ny, nx)
    strong = mag > 0.45                       # inside a tile, away from the seams
    spread = float(np.std(ang[strong])) if strong.any() else 0.0
    print(f"normal map {nm}: max |xy| {mag.max():.3f}, angle spread {spread:.3f}", flush=True)
    if nm:
        check(abs(mag.max() - 0.5) < 0.02, "anti-tiling: turned normals keep their tilt")
        check(spread > 0.5, "anti-tiling: normals of a normal map turn with the tiles")
    else:
        check(spread < 1e-3, "anti-tiling: colour textures are not turned like normals")

# Box projection
sc, mat, tex = tex_scene("grad", projection='BOX')
plain = render(sc, "at_box_plain")
mat.anti_tiling.enabled = True
boxed = render(sc, "at_box")
check(np.isfinite(boxed).all() and float(np.abs(boxed - plain).mean()) > 0.02,
      "anti-tiling: box projection")

print(f"\n{len(failures)} failure(s)")
for f in failures:
    print("  " + f)
if failures:
    sys.exit(1)
