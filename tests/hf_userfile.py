"""Render a user's scene from the branch user-scenes (split .blend files) in variants (CPU).

Run: blender -b --factory-startup -P hf_userfile.py -- OUTDIR "name;variants;resolution;samples"

name: the file in user-scenes (name.blend.part00, part01, ...), variants: comma separated
  hf      heightfield as saved (Soften Seams of the build's default unless saved),
  s<x>    heightfield with Soften Seams x,
  off     heightfield off for all materials (the displacement node is then ignored),
resolution: width in pixels (height from the scene aspect), samples: render samples.
Every variant is rendered twice, with persistent data; the second render time is without scene
synchronization."""
import bpy, os, subprocess, sys, time

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
parts = (argv[1] if len(argv) > 1 else "with").split(";")
name = parts[0]
variants = parts[1].split(",") if len(parts) > 1 and parts[1] else ["hf", "s0", "off"]
width = int(parts[2]) if len(parts) > 2 and parts[2] else 640
samples = int(parts[3]) if len(parts) > 3 and parts[3] else 16
os.makedirs(out, exist_ok=True)

# Fetch and join the parts.
path = os.path.join(out, name + ".blend")
subprocess.run(["git", "fetch", "--depth", "1", "origin", "user-scenes"], check=True)
with open(path, "wb") as f:
    k = 0
    while True:
        part = "%s.blend.part%02d" % (name, k)
        r = subprocess.run(["git", "show", "FETCH_HEAD:" + part], capture_output=True)
        if r.returncode != 0:
            break
        f.write(r.stdout)
        k += 1
print("joined %d parts, %d bytes" % (k, os.path.getsize(path)), flush=True)

lines = []
for variant in variants:
    bpy.ops.wm.open_mainfile(filepath=path)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.cycles.seed = 1
    aspect = sc.render.resolution_y / sc.render.resolution_x
    sc.render.resolution_percentage = 100
    sc.render.resolution_x = width
    sc.render.resolution_y = int(round(width * aspect))
    sc.render.use_persistent_data = True
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    info = []
    for m in bpy.data.materials:
        c = m.cycles
        if not getattr(c, "use_heightfield", False):
            continue
        if variant == "off":
            c.use_heightfield = False
        elif variant.startswith("s"):
            c.heightfield_seam_soften = float(variant[1:])
        info.append("%s: edges %s soften %s lod %s" % (
            m.name, c.heightfield_edges, getattr(c, "heightfield_seam_soften", "-"),
            c.heightfield_resolution))
    print("VARIANT", variant, "; ".join(info), flush=True)
    sc.render.filepath = os.path.join(out, "%s_%s.png" % (name, variant))
    t = time.time()
    bpy.ops.render.render(write_still=True)
    t_first = time.time() - t
    t = time.time()
    bpy.ops.render.render(write_still=True)
    t_second = time.time() - t
    line = "TIME %-8s %-6s first %6.1fs  second %6.1fs  (%dx%d, %d samples)" % (
        name, variant, t_first, t_second, sc.render.resolution_x, sc.render.resolution_y, samples)
    print(line, flush=True)
    lines.append(line)

os.remove(path)
with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
