"""Toggle displacement method and heightfield between renders of one session (CPU).

Mimics the viewport: with persistent data every render after the first is an incremental
update of the same Cycles scene, like edits in a rendered viewport.

Run: blender -b --factory-startup -P hf_toggle.py -- OUTDIR "name;width;samples"
"""
import bpy, os, subprocess, sys, time

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
parts = (argv[1] if len(argv) > 1 else "with").split(";")
name = parts[0]
width = int(parts[1]) if len(parts) > 1 and parts[1] else 320
samples = int(parts[2]) if len(parts) > 2 and parts[2] else 4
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

bpy.ops.wm.open_mainfile(filepath=path)
sc = bpy.context.scene
sc.render.use_compositing = False
sc.render.use_sequencer = False
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = samples
sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = False
aspect = sc.render.resolution_y / sc.render.resolution_x
sc.render.resolution_percentage = 100
sc.render.resolution_x = width
sc.render.resolution_y = int(round(width * aspect))
sc.render.use_persistent_data = True
sc.render.image_settings.file_format = 'PNG'
sc.render.image_settings.color_mode = 'RGB'

mats = [m for m in bpy.data.materials if getattr(m.cycles, "use_heightfield", False)]
print("MATERIALS", [m.name for m in mats], flush=True)

steps = [
    ("off_bump", False, 'BUMP'),
    ("off_both", False, 'BOTH'),
    ("on_both", True, 'BOTH'),        # the reported crash: Displacement and Bump, then heightfield
    ("on_disp", True, 'DISPLACEMENT'),
    ("off_disp", False, 'DISPLACEMENT'),
    ("on_disp2", True, 'DISPLACEMENT'),
    ("on_bump", True, 'BUMP'),
    ("on_both2", True, 'BOTH'),
    ("off_both2", False, 'BOTH'),
    ("on_both3", True, 'BOTH'),
]
lines = []
for i, (label, use_hf, method) in enumerate(steps):
    for m in mats:
        m.displacement_method = method
        m.cycles.use_heightfield = use_hf
    print("STAGE %d %s" % (i, label), flush=True)
    sc.render.filepath = os.path.join(out, "%02d_%s.png" % (i, label))
    t = time.time()
    bpy.ops.render.render(write_still=True)
    line = "STEP %02d %-10s %6.1fs" % (i, label, time.time() - t)
    print(line, flush=True)
    lines.append(line)

os.remove(path)
with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
