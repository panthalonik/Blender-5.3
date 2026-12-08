"""Approximate EEVEE anisotropy: renders in EEVEE (software OpenGL from Mesa, the test runner has
no GPU) and Cycles (CPU) of brushed metal / glossy test objects.

Run: blender -b --factory-startup -P eevee_aniso.py -- OUTDIR "width;eevee samples;cycles samples"
The parent process puts Mesa's opengl32.dll next to blender.exe and renders in a child process
with the OpenGL backend.
"""
import bpy, json, os, shutil, subprocess, sys, tempfile, time, urllib.request

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def install_mesa():
    bindir = os.path.dirname(bpy.app.binary_path)
    if os.path.exists(os.path.join(bindir, "libgallium_wgl.dll")):
        return
    req = urllib.request.Request("https://api.github.com/repos/pal1000/mesa-dist-win/releases/latest",
                                 headers={"User-Agent": "blender-test"})
    rel = json.load(urllib.request.urlopen(req))
    asset = next(a for a in rel["assets"]
                 if "release-msvc" in a["name"] and a["name"].endswith(".7z"))
    print("Mesa", rel["tag_name"], asset["name"], flush=True)
    tmp = tempfile.mkdtemp()
    archive = os.path.join(tmp, asset["name"])
    urllib.request.urlretrieve(asset["browser_download_url"], archive)
    subprocess.run(["7z", "x", "-y", "-o" + os.path.join(tmp, "mesa"), archive], check=True,
                   stdout=subprocess.DEVNULL)
    x64 = os.path.join(tmp, "mesa", "x64")
    for name in ("opengl32.dll", "libgallium_wgl.dll", "libglapi.dll", "dxil.dll"):
        src = os.path.join(x64, name)
        if os.path.exists(src):
            shutil.copy(src, bindir)
            print("copied", name, flush=True)


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    world = bpy.data.worlds.new("W")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sky = nt.nodes.new("ShaderNodeTexGradient")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.02, 0.02, 0.025, 1)
    ramp.color_ramp.elements[1].color = (0.6, 0.65, 0.8, 1)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(coord.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs[0])

    bpy.ops.object.camera_add(location=(0, -8.5, 7.5), rotation=(0.85, 0, 0))
    sc.camera = bpy.context.object
    if "side" in os.environ.get("ANISO_OPTS", "").split(","):
        # One strong light from the left, the right halves of the objects almost in shadow.
        ramp.color_ramp.elements[0].color = (0.002, 0.002, 0.0025, 1)
        ramp.color_ramp.elements[1].color = (0.03, 0.032, 0.04, 1)
        bpy.ops.object.light_add(type='AREA', location=(-6, -1, 2.5))
        light = bpy.context.object
        light.data.energy = 3000
        light.data.size = 1.5
        light.rotation_euler = (0.0, -1.35, 0.0)
    else:
        bpy.ops.object.light_add(type='AREA', location=(2.5, -2, 4))
        bpy.context.object.data.energy = 400
        bpy.context.object.data.size = 0.6
        bpy.ops.object.light_add(type='POINT', location=(-3, -1.5, 2.5))
        bpy.context.object.data.energy = 300
        bpy.context.object.data.shadow_soft_size = 0.05

    def principled(name, aniso, rot=0.0, rough=0.35):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        p = m.node_tree.nodes["Principled BSDF"]
        p.inputs["Base Color"].default_value = (0.9, 0.9, 0.92, 1)
        p.inputs["Metallic"].default_value = 1.0
        p.inputs["Roughness"].default_value = rough
        p.inputs["Anisotropic"].default_value = aniso
        p.inputs["Anisotropic Rotation"].default_value = rot
        return m

    def glossy(name, aniso):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.remove(nt.nodes["Principled BSDF"])
        g = nt.nodes.new("ShaderNodeBsdfGlossy")
        g.inputs["Color"].default_value = (0.95, 0.8, 0.6, 1)
        g.inputs["Roughness"].default_value = 0.3
        g.inputs["Anisotropy"].default_value = aniso
        nt.links.new(g.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
        return m

    # Row of discs: brushed metal with the default radial tangent.
    for i, (aniso, rot) in enumerate([(0.0, 0.0), (0.5, 0.0), (0.9, 0.0), (0.9, 0.25)]):
        bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.9, depth=0.1,
                                            location=(-3.3 + 2.2 * i, -2.3, 0.05))
        bpy.ops.object.shade_smooth()
        bpy.context.object.data.materials.append(principled("disc_%d" % i, aniso, rot))
    # Spheres: Principled (radial tangent) and Glossy positive / negative.
    for i, mat in enumerate([principled("sph_p", 0.8), glossy("sph_g+", 0.8), glossy("sph_g-", -0.8)]):
        lowpoly = "lowpoly" in os.environ.get("ANISO_OPTS", "")
        bpy.ops.mesh.primitive_uv_sphere_add(segments=32 if lowpoly else 64,
                                             ring_count=16 if lowpoly else 32, radius=0.8,
                                             location=(-2.4 + 2.4 * i, 0.9, 0.8))
        bpy.ops.object.shade_smooth()
        bpy.context.object.data.materials.append(mat)
    bpy.ops.mesh.primitive_plane_add(size=20)
    floor = bpy.data.materials.new("floor")
    floor.use_nodes = True
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.2, 0.2, 1)
    bpy.context.object.data.materials.append(floor)
    return sc


def worker(out, width, eevee_samples, cycles_samples, engines):
    sc = build_scene()
    sc.render.resolution_x = width
    sc.render.resolution_y = width * 9 // 16
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    for engine in engines:
        sc.render.engine = engine
        if engine == 'CYCLES':
            sc.cycles.device = 'CPU'
            sc.cycles.samples = cycles_samples
            sc.cycles.use_denoising = True
        else:
            sc.eevee.taa_render_samples = eevee_samples
            if "rt" in os.environ.get("ANISO_OPTS", "").split(","):
                sc.eevee.use_raytracing = True
        sc.render.filepath = os.path.join(out, "aniso_%s.png" % engine.lower())
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print("RESULT %s %.1f s" % (engine, time.time() - t), flush=True)


if len(argv) >= 2 and argv[0] == "--worker":
    worker(argv[1], int(argv[2]), int(argv[3]), int(argv[4]), argv[5].split(","))
else:
    out = os.path.abspath(argv[0] if argv else "out")
    os.makedirs(out, exist_ok=True)
    parts = (argv[1] if len(argv) > 1 else "480;16;64").split(";")
    width, es, cs = int(parts[0]), int(parts[1]), int(parts[2])
    engines = parts[3] if len(parts) > 3 else "BLENDER_EEVEE,CYCLES"
    try:
        install_mesa()
    except Exception as exc:
        print("Mesa install failed:", exc, flush=True)
    env = dict(os.environ, GALLIUM_DRIVER="llvmpipe", ANISO_OPTS=parts[4] if len(parts) > 4 else "")
    r = subprocess.run([bpy.app.binary_path, "-b", "--factory-startup", "--gpu-backend", "opengl",
                        "-P", os.path.abspath(__file__), "--", "--worker", out, str(width),
                        str(es), str(cs), engines],
                       env=env, capture_output=True, text=True, errors="replace")
    print(r.stdout[-6000:])
    print(r.stderr[-3000:])
    with open(os.path.join(out, "stats.txt"), "w") as f:
        f.write("\n".join(l for l in r.stdout.splitlines() if l.startswith("RESULT")) + "\n")
