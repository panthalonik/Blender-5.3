"""Physical lens "Fit to Image Circle" (build with patch 0005): the sensor is cropped so the frame
corners stay inside the image circle, follows focal length and render size changes, keeps the
user's sensor as the maximum and restores it when turned off. Renders the frame corners.

Run: blender -b --factory-startup -P lens_fit.py -- OUTDIR
"""
import bpy, math, os, sys

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else os.path.abspath("lens_fit_out")
os.makedirs(OUT, exist_ok=True)
failures = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        failures.append(msg)


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = 32
sc.cycles.use_denoising = False
sc.render.resolution_x = 360
sc.render.resolution_y = 240
sc.render.resolution_percentage = 100
world = bpy.data.worlds.new("W")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
bpy.ops.object.camera_add(location=(0, -6, 1.2), rotation=(math.radians(85), 0, 0))
sc.camera = bpy.context.object
cam = sc.camera.data
cam.cycles_lens.use_physical = True


def update():
    bpy.context.view_layer.update()


def design_id(name_start):
    for item in cam.cycles_lens.bl_rna.properties["design"].enum_items:
        if item.name.startswith(name_start):
            return item.identifier
    raise KeyError(name_start)


def corner_lum(tag):
    sc.render.filepath = os.path.join(OUT, tag + ".png")
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(sc.render.filepath)
    w, h = im.size
    px = list(im.pixels)
    def lum(x, y):
        i = (y * w + x) * 4
        return 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]
    corners = [lum(2, 2), lum(w - 3, 2), lum(2, h - 3), lum(w - 3, h - 3)]
    bpy.data.images.remove(im)
    return min(corners)


print("RESULT fit default", cam.cycles_lens.fit_image_circle, flush=True)
check(cam.cycles_lens.fit_image_circle, "Fit to Image Circle is on by default")

# A user sensor larger than the image circle (like the Lens Sim framing): cropped.
cam.sensor_width = 60.0
cam.cycles_lens.design = design_id("35mm f2.0 Helios-23")
update()
update()
print(f"RESULT Helios-23 lens {cam.lens} sensor {cam.sensor_width:.2f} max {cam.cycles_lens.fit_max_sensor:.2f}", flush=True)
check(cam.sensor_width < 30.0, "Helios-23 at 35 mm: sensor cropped below 30 mm")
check(abs(cam.cycles_lens.fit_max_sensor - 60.0) < 1e-3, "user sensor kept as maximum")
lum_fit = corner_lum("helios23_fit")
print(f"RESULT corner fit {lum_fit:.4f}", flush=True)
check(lum_fit > 0.02, "no black corners with fit")

# Longer focal length: the scaled lens covers more, the sensor grows (up to the maximum).
s35 = cam.sensor_width
cam.lens = 50.0
update()
update()
print(f"RESULT Helios-23 at 50 mm sensor {cam.sensor_width:.2f}", flush=True)
check(cam.sensor_width > s35, "sensor follows the focal length")

# Fit off: back to the user sensor, black corners again.
cam.cycles_lens.fit_image_circle = False
update()
print(f"RESULT fit off sensor {cam.sensor_width:.2f}", flush=True)
check(abs(cam.sensor_width - 60.0) < 1e-3, "fit off restores the user sensor")
lum_off = corner_lum("helios23_nofit")
print(f"RESULT corner no fit {lum_off:.4f}", flush=True)
check(lum_off < 0.01, "without fit the corners are outside the image circle")

# Anamorphic, wide render: ellipse fit.
cam.cycles_lens.fit_image_circle = True
cam.lens = 59.0
cam.cycles_lens.design = design_id("59mm f2.0 Helios-44, 2x")
sc.render.resolution_x = 480
sc.render.resolution_y = 200
update()
update()
print(f"RESULT anamorphic sensor {cam.sensor_width:.2f}", flush=True)
lum_ana = corner_lum("helios44_anamorphic_fit")
print(f"RESULT corner anamorphic {lum_ana:.4f}", flush=True)
check(lum_ana > 0.02, "anamorphic: no black corners with fit")

# The user changes the sensor while fit is on: becomes the new maximum.
cam.cycles_lens.design = design_id("50mm f2.0 Leica Summicron R")
cam.lens = 50.0
update()
cam.sensor_width = 23.6
update()
update()
print(f"RESULT Summicron sensor {cam.sensor_width:.2f} max {cam.cycles_lens.fit_max_sensor:.2f}", flush=True)
check(abs(cam.sensor_width - 23.6) < 1e-3, "covered lens keeps the user sensor (APS-C)")

print("RESULT failures", len(failures), flush=True)
if failures:
    sys.exit(1)
