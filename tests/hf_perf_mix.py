"""Render time of heightfield materials mixed with other shaders (CPU, final render).

Run: blender -b --factory-startup -P hf_perf_mix.py -- OUTDIR [variants] [patch sizes] [texture size]

A blocky rock with a heightfield material (like hf_holes.py) is rendered with the shader parts of
a snow overlay mixed in by the normal Z, one at a time, each with and without the heightfield.
The difference between both columns is the cost of the heightfield for that shader part.

Times are of a second render with persistent data, without scene synchronization and BVH build.
With patch settings the heightfield column is repeated for each of them, e.g. "t32f0,f0.5,f1":
t<texels> sets CYCLES_HEIGHTFIELD_PATCH_TEXELS, f<factor> CYCLES_HEIGHTFIELD_PATCH_HEIGHT_FACTOR and
l<resolution> the Level of Detail of the material (0 for the original resolution)
(builds that support them), a plain number is t<number>.

The variant "plane" is a large flat plane of two triangles with a plain material instead of the
rock, many texture repeats per triangle."""
import bpy, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_holes as H  # noqa: E402  (only its helpers, guarded by __main__ there)

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) == 2 and ";" in argv[1]:
    # The test workflow passes a single argument: "variants;patch sizes;texture size".
    argv = argv[:1] + argv[1].split(";")
out = os.path.abspath(argv[0] if argv else "out")
variants = argv[1].split(",") if len(argv) > 1 and argv[1] else [
    "plain", "mixz", "mixz_sss", "mixz_ao", "mixz_ao_global", "mixz_bump", "snow"]
patch_sizes = argv[2].split(",") if len(argv) > 2 and argv[2] else [""]
if len(argv) > 3 and argv[3]:
    os.environ["HF_TEST_TEXTURE_SIZE"] = argv[3]
os.makedirs(out, exist_ok=True)
H.out = out


def material(variant, img, use_hf):
    m = bpy.data.materials.new(variant)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N = nt.nodes.new
    L = nt.links.new
    o = N("ShaderNodeOutputMaterial")
    tc = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (3, 3, 3)
    tx = N("ShaderNodeTexImage")
    tx.image = img
    d = N("ShaderNodeDisplacement")
    d.inputs["Scale"].default_value = 0.32
    d.inputs["Midlevel"].default_value = 0.5
    L(tc.outputs["UV"], mp.inputs["Vector"])
    L(mp.outputs["Vector"], tx.inputs["Vector"])
    L(tx.outputs["Color"], d.inputs["Height"])
    L(d.outputs["Displacement"], o.inputs["Displacement"])
    rock = N("ShaderNodeBsdfPrincipled")
    rock.inputs["Base Color"].default_value = (0.4, 0.35, 0.25, 1)
    rock.inputs["Roughness"].default_value = 0.8
    surface = rock.outputs["BSDF"]
    if variant != "plain":
        geo = N("ShaderNodeNewGeometry")
        sep = N("ShaderNodeSeparateXYZ")
        L(geo.outputs["Normal"], sep.inputs["Vector"])
        fac = N("ShaderNodeMapRange")
        fac.inputs["From Min"].default_value = 0.5
        fac.inputs["From Max"].default_value = 0.8
        L(sep.outputs["Z"], fac.inputs["Value"])
        snow = N("ShaderNodeBsdfPrincipled")
        snow.inputs["Base Color"].default_value = (0.86, 0.9, 0.94, 1)
        snow.inputs["Roughness"].default_value = 0.65
        if variant in ("mixz_sss", "snow", "mixz_sss_burley", "snow_fast"):
            snow.subsurface_method = 'BURLEY' if variant in ("mixz_sss_burley", "snow_fast") else 'RANDOM_WALK'
            snow.inputs["Subsurface Weight"].default_value = 0.3
            snow.inputs["Subsurface Scale"].default_value = 0.003
        f = fac.outputs["Result"]
        if variant in ("mixz_cavity", "snow_fast"):
            # Cavities from the height texture instead of ambient occlusion: free.
            cav = N("ShaderNodeMapRange")
            cav.inputs["From Min"].default_value = 0.3
            cav.inputs["From Max"].default_value = 0.6
            L(tx.outputs["Color"], cav.inputs["Value"])
            mul = N("ShaderNodeMath")
            mul.operation = 'MULTIPLY'
            L(f, mul.inputs[0])
            L(cav.outputs["Result"], mul.inputs[1])
            f = mul.outputs[0]
        if variant in ("mixz_ao", "mixz_ao_global", "snow", "mixz_ao2"):
            ao = N("ShaderNodeAmbientOcclusion")
            ao.samples = 2 if variant == "mixz_ao2" else 4
            ao.only_local = variant != "mixz_ao_global"
            ao.inputs["Distance"].default_value = 0.6
            mul = N("ShaderNodeMath")
            mul.operation = 'MULTIPLY'
            L(f, mul.inputs[0])
            L(ao.outputs["AO"], mul.inputs[1])
            f = mul.outputs[0]
        if variant in ("mixz_bump", "snow", "snow_fast"):
            for strength, scale in ((0.12, 40.0), (0.25, 8.0)):
                nz = N("ShaderNodeTexNoise")
                nz.inputs["Scale"].default_value = scale
                nz.inputs["Detail"].default_value = 3.0
                bp = N("ShaderNodeBump")
                bp.inputs["Strength"].default_value = strength
                bp.inputs["Distance"].default_value = 0.001
                L(nz.outputs["Fac"], bp.inputs["Height"])
                L(bp.outputs["Normal"], snow.inputs["Normal"])
        mix = N("ShaderNodeMixShader")
        L(f, mix.inputs["Fac"])
        L(surface, mix.inputs[1])
        L(snow.outputs["BSDF"], mix.inputs[2])
        surface = mix.outputs["Shader"]
    if variant in ("weather", "weather_merged"):
        surface = weathering(nt, rock, variant == "weather_merged")
    if variant == "weather_cam":
        # The weathering only for camera rays, the plain rock for all other rays: Cycles skips
        # the whole weathering branch of the shader when the mix factor is 0.
        rock2 = N("ShaderNodeBsdfPrincipled")
        rock2.inputs["Base Color"].default_value = (0.4, 0.35, 0.25, 1)
        rock2.inputs["Roughness"].default_value = 0.8
        weather = weathering(nt, rock, False)
        lp = N("ShaderNodeLightPath")
        mix = N("ShaderNodeMixShader")
        L(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
        L(rock2.outputs["BSDF"], mix.inputs[1])
        L(weather, mix.inputs[2])
        surface = mix.outputs["Shader"]
    L(surface, o.inputs["Surface"])
    m.cycles.use_heightfield = use_hf
    m.cycles.heightfield_edges = 'WALLS'
    lod = os.environ.get("HF_LOD", "")
    if lod:
        m.cycles.heightfield_resolution = lod
    return m


def weathering(nt, rock, merged):
    """A layered weathering overlay like a user's: 5 layers (dust, moss, dark stains, wet and
    snow), each masked by the normal Z, the height and noise, with a bumped noise per layer.
    Separate: every layer has its own Principled and Diffuse BSDF mixed by Mix Shader nodes
    (10 BSDFs, 6 Bump nodes). Merged: the masks mix the colors, roughness and bump heights into a
    single Principled BSDF with one Bump node, the same look with one closure."""
    N = nt.nodes.new
    L = nt.links.new
    geo = N("ShaderNodeNewGeometry")
    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    L(geo.outputs["Normal"], sep.inputs["Vector"])
    colors = [(0.6, 0.55, 0.45), (0.2, 0.35, 0.1), (0.05, 0.05, 0.04), (0.1, 0.1, 0.1), (0.9, 0.92, 0.95)]
    rough = [0.9, 0.8, 0.35, 0.05, 0.6]
    masks = []
    heights = []
    for k in range(5):
        nz = N("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 3.0 + 4.0 * k
        nz.inputs["Detail"].default_value = 2.0
        nz.inputs["Distortion"].default_value = 0.3
        L(tc.outputs["Object"], nz.inputs["Vector"])
        mr = N("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.3 + 0.1 * k
        mr.inputs["From Max"].default_value = 0.6 + 0.05 * k
        L(sep.outputs["Z"], mr.inputs["Value"])
        mul = N("ShaderNodeMath")
        mul.operation = 'MULTIPLY'
        L(mr.outputs["Result"], mul.inputs[0])
        L(nz.outputs["Fac"], mul.inputs[1])
        for _ in range(30):  # mask shaping, like the many math nodes of such groups
            m2 = N("ShaderNodeMath")
            m2.operation = 'MULTIPLY_ADD'
            m2.inputs[1].default_value = 1.01
            m2.inputs[2].default_value = -0.001
            m2.use_clamp = True
            L(mul.outputs[0], m2.inputs[0])
            mul = m2
        masks.append(mul.outputs[0])
        hz = N("ShaderNodeTexNoise")
        hz.inputs["Scale"].default_value = 40.0 + 10 * k
        hz.inputs["Detail"].default_value = 2.0
        L(tc.outputs["Object"], hz.inputs["Vector"])
        heights.append(hz.outputs["Fac"])
    if not merged:
        surface = rock.outputs["BSDF"]
        for k in range(5):
            bp = N("ShaderNodeBump")
            bp.inputs["Distance"].default_value = 0.002
            L(heights[k], bp.inputs["Height"])
            pb = N("ShaderNodeBsdfPrincipled")
            pb.inputs["Base Color"].default_value = colors[k] + (1.0,)
            pb.inputs["Roughness"].default_value = rough[k]
            L(bp.outputs["Normal"], pb.inputs["Normal"])
            df = N("ShaderNodeBsdfDiffuse")
            df.inputs["Color"].default_value = colors[k] + (1.0,)
            L(bp.outputs["Normal"], df.inputs["Normal"])
            inner = N("ShaderNodeMixShader")
            inner.inputs["Fac"].default_value = 0.3
            L(pb.outputs["BSDF"], inner.inputs[1])
            L(df.outputs["BSDF"], inner.inputs[2])
            mix = N("ShaderNodeMixShader")
            L(masks[k], mix.inputs["Fac"])
            L(surface, mix.inputs[1])
            L(inner.outputs["Shader"], mix.inputs[2])
            surface = mix.outputs["Shader"]
        bp = N("ShaderNodeBump")
        L(heights[0], bp.inputs["Height"])
        L(bp.outputs["Normal"], rock.inputs["Normal"])
        return surface
    col = rock.inputs["Base Color"].default_value[:]
    color_out = None
    rough_out = None
    height_out = None
    for k in range(5):
        mc = N("ShaderNodeMix")
        mc.data_type = 'RGBA'
        L(masks[k], mc.inputs["Factor"])
        if color_out is None:
            mc.inputs[6].default_value = col
        else:
            L(color_out, mc.inputs[6])
        mc.inputs[7].default_value = colors[k] + (1.0,)
        color_out = mc.outputs[2]
        mrr = N("ShaderNodeMix")
        mrr.data_type = 'FLOAT'
        L(masks[k], mrr.inputs["Factor"])
        if rough_out is None:
            mrr.inputs[2].default_value = 0.8
        else:
            L(rough_out, mrr.inputs[2])
        mrr.inputs[3].default_value = rough[k]
        rough_out = mrr.outputs[0]
        mh = N("ShaderNodeMix")
        mh.data_type = 'FLOAT'
        L(masks[k], mh.inputs["Factor"])
        if height_out is None:
            L(heights[0], mh.inputs[2])
        else:
            L(height_out, mh.inputs[2])
        L(heights[k], mh.inputs[3])
        height_out = mh.outputs[0]
    bp = N("ShaderNodeBump")
    bp.inputs["Distance"].default_value = 0.002
    L(height_out, bp.inputs["Height"])
    L(color_out, rock.inputs["Base Color"])
    L(rough_out, rock.inputs["Roughness"])
    L(bp.outputs["Normal"], rock.inputs["Normal"])
    return rock.outputs["BSDF"]


lines = []


def render_time(variant, use_hf):
    sc = H.scene(False)
    sc.cycles.samples = 16
    sc.render.resolution_x, sc.render.resolution_y = 480, 270
    sc.render.use_persistent_data = True
    img = H.height_image(int(os.environ.get("HF_TEST_TEXTURE_SIZE", "1024")))
    if variant == "plane":
        bpy.ops.mesh.primitive_plane_add(size=4.0)
        ob = bpy.context.object
        ob.data.materials.append(material("plain", img, use_hf))
        H.camera(sc, (2.2, -2.6, 1.3), target=(0, 0, 0), lens=35)
    else:
        H.make_rock(material(variant, img, use_hf), (0, 0, 0))
        H.camera(sc, (3.2, -3.6, 2.2), target=(0, 0, 0.1), lens=50)
    patch = os.environ.get("HF_PATCH_LABEL", "")
    sc.render.filepath = os.path.join(out, "%s_%s%s.png" % (
        variant, "hf" if use_hf else "flat", patch))
    t = time.time()
    bpy.ops.render.render(write_still=True)  # scene sync, BVH, image loading
    t_first = time.time() - t
    t = time.time()
    bpy.ops.render.render(write_still=True)
    return t_first, time.time() - t


ENV_KEYS = ("CYCLES_HEIGHTFIELD_PATCH_TEXELS", "CYCLES_HEIGHTFIELD_PATCH_HEIGHT_FACTOR", "HF_LOD")


def set_patch_env(setting):
    for key in ENV_KEYS:
        os.environ.pop(key, None)
    os.environ["HF_PATCH_LABEL"] = setting
    if setting and setting[0].isdigit():
        setting = "t" + setting
    for token in setting.replace("f", " f").replace("t", " t").replace("l", " l").split():
        key = {"t": ENV_KEYS[0], "f": ENV_KEYS[1], "l": ENV_KEYS[2]}[token[0]]
        os.environ[key] = token[1:]


for variant in variants:
    set_patch_env("")
    first_flat, flat = render_time(variant, False)
    cols = ["flat %6.2fs" % flat]
    for patch in patch_sizes:
        set_patch_env(patch)
        first, hf = render_time(variant, True)
        cols.append("hf%s %6.2fs (first %5.2fs, x%.1f)" % (patch, hf, first, hf / max(flat, 1e-6)))
    line = "PERF %-16s " % variant + "  ".join(cols)
    print(line, flush=True)
    lines.append(line)

with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
