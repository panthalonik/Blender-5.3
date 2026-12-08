"""GPU render times of a scene with heightfield and weathering on and off (run on your own computer).

Usage (Windows, in a command prompt):
  "C:\\path\\to\\blender.exe" -b -P hf_gpu_variants.py -- "C:\\path\\to\\scene.blend" [percentage]

percentage: optional render resolution percentage (default: as saved in the file).

Every variant renders the scene in a separate Blender process. Weathering off mutes the shader
groups whose node group name contains "Weathering", and the overlays of the Snow & Ground Cover
addon (SNOW_Overlay and the other covers); the shader input then passes through.
"fixed" variants turn adaptive sampling off, so every pixel gets all samples. Times and images
are written next to the .blend file (hf_variants_*.png and hf_variants.txt)."""
import bpy, os, subprocess, sys, time

# label: (heightfield, weathering, adaptive sampling)
VARIANTS = [
    ("hf_weather", True, True, True),
    ("hf", True, False, True),
    ("weather", False, True, True),
    ("plain", False, False, True),
    ("hf_fixed", True, False, False),
    ("plain_fixed", False, False, False),
]

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def worker(label, percentage):
    use_hf, use_weather, adaptive = next(v[1:] for v in VARIANTS if v[0] == label)
    sc = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == prefs.compute_device_type
    sc.cycles.device = 'GPU'
    if os.environ.get("HF_TEST_CPU"):
        # Test runner without GPU.
        sc.cycles.device = 'CPU'
        sc.render.use_compositing = False
        sc.render.use_sequencer = False
        sc.cycles.samples = 8
    if percentage:
        sc.render.resolution_percentage = int(percentage)
    sc.cycles.use_adaptive_sampling = adaptive and sc.cycles.use_adaptive_sampling

    num_hf = 0
    num_weather = 0
    for m in bpy.data.materials:
        if getattr(m.cycles, "use_heightfield", False):
            num_hf += 1
            if not use_hf:
                m.cycles.use_heightfield = False
        if m.node_tree:
            for node in m.node_tree.nodes:
                ng = node.node_tree if node.type == 'GROUP' else None
                if ng and ("weathering" in ng.name.lower() or ng.get("cover_role") == "overlay" or
                           "_overlay" in ng.name.lower()):
                    num_weather += 1
                    if not use_weather:
                        node.mute = True

    sc.render.filepath = os.path.join(os.path.dirname(bpy.data.filepath),
                                      "hf_variants_%s.png" % label)
    sc.render.image_settings.file_format = 'PNG'
    t = time.time()
    bpy.ops.render.render(write_still=True)
    t_render = time.time() - t
    devices = ",".join(d.name for d in prefs.devices if d.use)
    print("HFRESULT %-12s %6.1f s   (heightfield materials %d, weathering/cover groups %d, adaptive %s, "
          "samples %d, %d%%) %s %s" % (
              label, t_render, num_hf, num_weather,
              "on" if sc.cycles.use_adaptive_sampling else "off", sc.cycles.samples,
              sc.render.resolution_percentage, prefs.compute_device_type, devices), flush=True)


if len(argv) >= 2 and argv[0] == "--worker":
    worker(argv[1], argv[2] if len(argv) > 2 else "")
else:
    blend = os.path.abspath(argv[0])
    percentage = argv[1] if len(argv) > 1 else ""
    if os.path.isdir(blend) and os.environ.get("GITHUB_ACTIONS"):
        # Test runner: OUTDIR "name;percentage" with the scene from the user-scenes branch.
        parts = (argv[1] if len(argv) > 1 else "with;5").split(";")
        percentage = parts[1] if len(parts) > 1 else "5"
        path = os.path.join(blend, parts[0] + ".blend")
        subprocess.run(["git", "fetch", "--depth", "1", "origin", "user-scenes"], check=True)
        with open(path, "wb") as f:
            k = 0
            while True:
                r = subprocess.run(["git", "show", "FETCH_HEAD:%s.blend.part%02d" % (parts[0], k)],
                                   capture_output=True)
                if r.returncode != 0:
                    break
                f.write(r.stdout)
                k += 1
        blend = path
        os.environ["HF_TEST_CPU"] = "1"
    if not os.path.isfile(blend):
        print("\nNie ma pliku: %s\n" % blend)
        sys.exit(1)
    lines = []
    for label, *_ in VARIANTS:
        print("=== %s" % label, flush=True)
        r = subprocess.run([bpy.app.binary_path, "-b", blend, "-P", os.path.abspath(__file__),
                            "--", "--worker", label, percentage],
                           capture_output=True, text=True, errors="replace")
        found = [l for l in r.stdout.splitlines() if l.startswith("HFRESULT")]
        if found:
            line = found[0][9:]
        else:
            tail = "\n".join((r.stdout + "\n" + r.stderr).splitlines()[-30:])
            line = "%s failed (exit code %d)\n%s" % (label, r.returncode, tail)
        print(line, flush=True)
        lines.append(line)
    text = "Scene: %s\n" % blend + "\n".join(lines) + "\n"
    with open(os.path.join(os.path.dirname(blend), "hf_variants.txt"), "w") as f:
        f.write(text)
    print("\n" + text)
