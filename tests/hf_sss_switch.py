"""Heightfield switch of a snow-like overlay: Burley instead of random walk subsurface scattering
and no AO rays, selected by a constant group input (CPU).

Builds a small overlay group on the heightfield materials of a user scene (a stand-in for the
snow overlay of an add-on: random walk SSS, AO with only local, mask from the normal) in two
versions: "orig" without the switch, "switch" with a Heightfield input that picks a twin BSDF with
Burley SSS and replaces the AO by a height term. Checks that with the input at 0 the render is
identical to "orig" (the switch must not change materials without a heightfield) and measures
the time with the input at 1 on heightfield materials.

Run: blender -b --factory-startup -P hf_sss_switch.py -- OUTDIR "name;width;samples"
"""
import bpy, os, subprocess, sys, time

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
parts = (argv[1] if len(argv) > 1 else "with;320;16").split(";")
name = parts[0]
width = int(parts[1]) if len(parts) > 1 and parts[1] else 320
samples = int(parts[2]) if len(parts) > 2 and parts[2] else 16
os.makedirs(out, exist_ok=True)

path = os.path.join(out, name + ".blend")
subprocess.run(["git", "fetch", "--depth", "1", "origin", "user-scenes"], check=True)
with open(path, "wb") as f:
    k = 0
    while True:
        r = subprocess.run(["git", "show", "FETCH_HEAD:%s.blend.part%02d" % (name, k)],
                           capture_output=True)
        if r.returncode != 0:
            break
        f.write(r.stdout)
        k += 1


def build_group(with_switch):
    ng = bpy.data.node_groups.new("T_Overlay_%d" % with_switch, "ShaderNodeTree")
    ng.interface.new_socket("Shader", in_out="INPUT", socket_type="NodeSocketShader")
    ng.interface.new_socket("Height", in_out="INPUT", socket_type="NodeSocketFloat")
    if with_switch:
        ng.interface.new_socket("Heightfield", in_out="INPUT", socket_type="NodeSocketFloat")
    ng.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    N, L = ng.nodes, ng.links
    gin = N.new("NodeGroupInput")
    gout = N.new("NodeGroupOutput")
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], sep.inputs[0])
    mask = N.new("ShaderNodeMapRange")
    L.new(sep.outputs["Z"], mask.inputs[0])
    mask.inputs[1].default_value = 0.5
    mask.inputs[2].default_value = 0.8

    def principled(method):
        p = N.new("ShaderNodeBsdfPrincipled")
        p.subsurface_method = method
        p.inputs["Base Color"].default_value = (0.82, 0.86, 0.9, 1.0)
        p.inputs["Roughness"].default_value = 0.5
        p.inputs["IOR"].default_value = 1.31
        p.inputs["Subsurface Weight"].default_value = 0.6
        p.inputs["Subsurface Radius"].default_value = (0.65, 0.85, 1.25)
        p.inputs["Subsurface Scale"].default_value = 0.03
        return p

    snow = principled("RANDOM_WALK")
    snow_out = snow.outputs[0]
    # frost-like term: AO (only local) decides a mix with a second closure
    ao = N.new("ShaderNodeAmbientOcclusion")
    ao.only_local = True
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.1
    open_ = N.new("ShaderNodeMapRange")
    L.new(ao.outputs["AO"], open_.inputs[0])
    open_.inputs[1].default_value = 0.4
    open_out = open_.outputs[0]
    if with_switch:
        hf = gin.outputs["Heightfield"]
        twin = principled("BURLEY")
        pick = N.new("ShaderNodeMixShader")
        L.new(hf, pick.inputs[0])
        L.new(snow.outputs[0], pick.inputs[1])
        L.new(twin.outputs[0], pick.inputs[2])
        snow_out = pick.outputs[0]
        oh = N.new("ShaderNodeMapRange")
        L.new(gin.outputs["Height"], oh.inputs[0])
        oh.inputs[1].default_value = 0.2
        oh.inputs[2].default_value = 0.7
        inv = N.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
        L.new(hf, inv.inputs[1])
        a = N.new("ShaderNodeMath"); a.operation = "MULTIPLY"
        L.new(open_out, a.inputs[0]); L.new(inv.outputs[0], a.inputs[1])
        b = N.new("ShaderNodeMath"); b.operation = "MULTIPLY"
        L.new(oh.outputs[0], b.inputs[0]); L.new(hf, b.inputs[1])
        add = N.new("ShaderNodeMath"); add.operation = "ADD"
        L.new(a.outputs[0], add.inputs[0]); L.new(b.outputs[0], add.inputs[1])
        open_out = add.outputs[0]
    frost_amt = N.new("ShaderNodeMath"); frost_amt.operation = "MULTIPLY"
    L.new(open_out, frost_amt.inputs[0]); frost_amt.inputs[1].default_value = 0.5
    rime = N.new("ShaderNodeBsdfDiffuse")
    rime.inputs["Color"].default_value = (0.9, 0.92, 0.95, 1.0)
    frosted = N.new("ShaderNodeMixShader")
    L.new(frost_amt.outputs[0], frosted.inputs[0])
    L.new(gin.outputs["Shader"], frosted.inputs[1])
    L.new(rime.outputs[0], frosted.inputs[2])
    mix = N.new("ShaderNodeMixShader")
    L.new(mask.outputs[0], mix.inputs[0])
    L.new(frosted.outputs[0], mix.inputs[1])
    L.new(snow_out, mix.inputs[2])
    L.new(mix.outputs[0], gout.inputs[0])
    return ng


def run(label, use_hf, variant, flag):
    bpy.ops.wm.open_mainfile(filepath=path)
    sc = bpy.context.scene
    sc.render.use_compositing = False
    sc.render.use_sequencer = False
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.seed = 3
    aspect = sc.render.resolution_y / sc.render.resolution_x
    sc.render.resolution_percentage = 100
    sc.render.resolution_x = width
    sc.render.resolution_y = int(round(width * aspect))
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    groups = {}
    for m in [m for m in bpy.data.materials if getattr(m.cycles, "use_heightfield", False)]:
        m.cycles.use_heightfield = use_hf
        if variant == "none":
            continue
        with_switch = variant == "switch"
        if with_switch not in groups:
            groups[with_switch] = build_group(with_switch)
        nt = m.node_tree
        outn = next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
        src = outn.inputs["Surface"].links[0].from_socket
        g = nt.nodes.new("ShaderNodeGroup")
        g.node_tree = groups[with_switch]
        nt.links.new(src, g.inputs["Shader"])
        nt.links.new(g.outputs[0], outn.inputs["Surface"])
        g.inputs["Height"].default_value = 0.5
        if with_switch:
            g.inputs["Heightfield"].default_value = flag
    sc.render.filepath = os.path.join(out, label + ".png")
    t = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t
    img = bpy.data.images.load(sc.render.filepath)
    px = list(img.pixels)
    line = "RESULT %-16s %6.1f s" % (label, dt)
    print(line, flush=True)
    return line, px


lines = []
results = {}
for label, use_hf, variant, flag in [
    ("plain_nohf", False, "orig", 0.0),
    ("switch0_nohf", False, "switch", 0.0),
    ("none_hf", True, "none", 0.0),
    ("orig_hf", True, "orig", 0.0),
    ("switch0_hf", True, "switch", 0.0),
    ("switch1_hf", True, "switch", 1.0),
]:
    line, px = run(label, use_hf, variant, flag)
    lines.append(line)
    results[label] = px


def diff(a, b):
    pa, pb = results[a], results[b]
    d = max(abs(x - y) for x, y in zip(pa, pb))
    n = sum(1 for x, y in zip(pa, pb) if x != y)
    return "DIFF %s vs %s: max %.6f, %d of %d values differ" % (a, b, d, n, len(pa))


for a, b in [("plain_nohf", "switch0_nohf"), ("orig_hf", "switch0_hf"), ("orig_hf", "switch1_hf")]:
    line = diff(a, b)
    print(line, flush=True)
    lines.append(line)

os.remove(path)
with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
