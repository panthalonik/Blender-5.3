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
    L(surface, o.inputs["Surface"])
    m.cycles.use_heightfield = use_hf
    m.cycles.heightfield_edges = 'WALLS'
    lod = os.environ.get("HF_LOD", "")
    if lod:
        m.cycles.heightfield_resolution = lod
    return m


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
