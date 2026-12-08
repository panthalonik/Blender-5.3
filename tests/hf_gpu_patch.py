"""GPU render times of a scene for several heightfield patch sizes (run on your own computer).

Usage (Windows, in a command prompt):
  "C:\\path\\to\\blender.exe" -b -P hf_gpu_patch.py -- "C:\\path\\to\\scene.blend" [percentage]

percentage: optional render resolution percentage (default: as saved in the file).

Every setting renders the scene in a separate Blender process, so the patches are built from
scratch. The times and images are written next to the .blend file (hf_gpu_patch_*.png and
hf_gpu_patch.txt). Patch settings are passed with the environment variables
CYCLES_HEIGHTFIELD_PATCH_TEXELS and CYCLES_HEIGHTFIELD_PATCH_HEIGHT_FACTOR, which the build reads
when it builds the patches (defaults 32 and 1.0)."""
import bpy, os, subprocess, sys, time

SETTINGS = [
    ("default", None, None),
    ("t16", "16", None),
    ("t16_f05", "16", "0.5"),
    ("t8_f025", "8", "0.25"),
    ("t64", "64", None),
]

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def worker(label, percentage):
    sc = bpy.context.scene
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    if prefs.compute_device_type == 'NONE':
        for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                prefs.compute_device_type = kind
                prefs.refresh_devices()
                if any(d.type == kind for d in prefs.devices):
                    break
            except TypeError:
                pass
    for d in prefs.devices:
        d.use = d.type == prefs.compute_device_type
    sc.cycles.device = 'GPU'
    if os.environ.get("HF_TEST_CPU"):
        # Test runner without GPU: CPU rendering, no compositing.
        sc.cycles.device = 'CPU'
        sc.render.use_compositing = False
        sc.render.use_sequencer = False
        sc.cycles.samples = 8
    if percentage:
        sc.render.resolution_percentage = int(percentage)
    sc.render.use_persistent_data = True
    out = os.path.join(os.path.dirname(bpy.data.filepath), "hf_gpu_patch_%s.png" % label)
    sc.render.filepath = out
    sc.render.image_settings.file_format = 'PNG'
    t = time.time()
    bpy.ops.render.render(write_still=True)
    t_first = time.time() - t
    t = time.time()
    bpy.ops.render.render(write_still=True)
    t_second = time.time() - t
    devices = ",".join(d.name for d in prefs.devices if d.use)
    print("HFRESULT %s first %.1f second %.1f device %s %s" % (
        label, t_first, t_second, prefs.compute_device_type, devices), flush=True)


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
    if os.path.isdir(blend):
        found = sorted(f for f in os.listdir(blend) if f.lower().endswith(".blend"))
        if len(found) == 1:
            blend = os.path.join(blend, found[0])
        else:
            print("\nPodaj plik .blend, nie folder. Pliki w tym folderze: %s\n" % ", ".join(found))
            sys.exit(1)
    if not os.path.isfile(blend):
        folder = os.path.dirname(blend)
        found = sorted(f for f in os.listdir(folder) if f.lower().endswith(".blend")) \
            if os.path.isdir(folder) else []
        print("\nNie ma pliku: %s\nPliki .blend w tym folderze: %s\n" % (
            blend, ", ".join(found) or "(brak folderu albo plikow)"))
        sys.exit(1)
    print("Scene: %s" % blend, flush=True)
    lines = []
    errors = []
    for label, texels, factor in SETTINGS:
        env = dict(os.environ)
        env.pop("CYCLES_HEIGHTFIELD_PATCH_TEXELS", None)
        env.pop("CYCLES_HEIGHTFIELD_PATCH_HEIGHT_FACTOR", None)
        if texels:
            env["CYCLES_HEIGHTFIELD_PATCH_TEXELS"] = texels
        if factor:
            env["CYCLES_HEIGHTFIELD_PATCH_HEIGHT_FACTOR"] = factor
        print("=== %s (texels %s, height factor %s)" % (label, texels or "32", factor or "1.0"),
              flush=True)
        r = subprocess.run([bpy.app.binary_path, "-b", blend, "-P", os.path.abspath(__file__),
                            "--", "--worker", label, percentage],
                           env=env, capture_output=True, text=True, errors="replace")
        found = [l for l in r.stdout.splitlines() if l.startswith("HFRESULT")]
        line = found[0][9:] if found else "%s failed (exit code %d)" % (label, r.returncode)
        if not found:
            tail = "\n".join((r.stdout + "\n" + r.stderr).splitlines()[-40:])
            print(tail)
            errors.append("--- %s ---\n%s" % (label, tail))
        print(line, flush=True)
        lines.append(line)
    text = ("Scene: %s\n" % blend +
            "Render time in seconds: first = with building the scene, second = render only.\n" +
            "\n".join(lines) + "\n" + ("\nErrors:\n" + "\n".join(errors) + "\n" if errors else ""))
    with open(os.path.join(os.path.dirname(blend), "hf_gpu_patch.txt"), "w") as f:
        f.write(text)
    print("\n" + text)
