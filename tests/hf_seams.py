"""Soften Seams on UV seams: steps, holes and render time (CPU, final render).

Run: blender -b --factory-startup -P hf_seams.py -- OUTDIR ["objects;softening values"]

A blocky rock with box projected UVs (many seams, like a Box UV modifier) and a default cube
(UV cross), Walls edges, for every Soften Seams value:
- low_*: close-up with a low sun, the steps at seams cast long shadows,
- graze_* (rock): diagnostic shader at a grazing angle, red = back faces,
- inside_*: equirectangular camera inside, transparent = holes.
Prints a STAT line per render with times and fractions."""
import bpy, math, os, sys, time
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hf_holes as H  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
objects = ["rock", "cube"]
values = [0.0, 1.0, 2.0, 4.0]
if len(argv) > 1 and argv[1]:
    parts = argv[1].split(";")
    if parts[0]:
        objects = parts[0].split(",")
    if len(parts) > 1 and parts[1]:
        values = [float(v) for v in parts[1].split(",")]
os.makedirs(out, exist_ok=True)
H.out = out
stats = []


def build(obj, soften, kind):
    diag = kind in ("graze", "inside")
    sc = H.scene(diag)
    if kind == "low":
        # Low sun from the side: shadows of steps are long.
        for ob in list(bpy.data.objects):
            if ob.type == 'LIGHT':
                bpy.data.objects.remove(ob)
        bpy.ops.object.light_add(type='SUN', rotation=(math.radians(78), 0, math.radians(-60)))
        bpy.context.object.data.energy = 4
        sc.world.color = (0.05, 0.06, 0.08)
        sc.cycles.samples = 32
    img = H.height_image()
    scale = 0.32 if obj == "rock" else 0.93
    mat = H.material("M", img, scale, 'WALLS', diag)
    mat.cycles.heightfield_seam_soften = soften
    center = (0, -4.1138, 0) if obj == "rock" else (0, 0, 0)
    if obj == "rock":
        H.make_rock(mat, center)
    else:
        H.make_cube(mat)
    c = Vector(center)
    if kind == "low":
        if obj == "rock":
            H.camera(sc, tuple(c + Vector((1.5, -1.6, 0.9))), target=tuple(c + Vector((0.1, -0.5, 0.2))),
                     lens=50)
        else:
            H.camera(sc, (2.9, -3.3, 2.4), target=(0.2, -0.2, 0.3), lens=50)
    elif kind == "graze":
        H.camera(sc, tuple(c + Vector((1.25, -1.45, 0.75))), target=tuple(c + Vector((-0.2, -0.6, 0.35))),
                 lens=40)
    else:
        H.camera(sc, center, rot=(math.radians(90), 0, 0), pano=True)
        sc.render.resolution_x, sc.render.resolution_y = 720, 360
    return sc


for obj in objects:
    for soften in values:
        kinds = ("low", "graze", "inside") if obj == "rock" else ("low", "inside")
        for kind in kinds:
            sc = build(obj, soften, kind)
            name = "%s_%s_s%g" % (kind, obj, soften)
            sc.render.filepath = os.path.join(out, name + ".png")
            sc.render.image_settings.color_mode = 'RGBA'
            t = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t
            px = H.load_png(sc.render.filepath)
            a = px[..., 3]
            if kind == "inside":
                msg = "holes %.4f%% of directions" % (100.0 * (a < 0.98).mean())
            elif kind == "graze":
                cover = a > 0.5
                red = cover & (px[..., 0] > 0.5) & (px[..., 1] < 0.5 * px[..., 0])
                msg = "back faces %.3f%%" % (100.0 * red.sum() / max(cover.sum(), 1))
            else:
                lum = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
                cover = a > 0.5
                msg = "dark pixels (<0.02) %.2f%%" % (100.0 * ((lum < 0.02) & cover).sum() / max(cover.sum(), 1))
            line = "STAT %-22s %6.1fs %s" % (name, dt, msg)
            print(line, flush=True)
            stats.append(line)

with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(stats) + "\n")
print("\n".join(stats))
