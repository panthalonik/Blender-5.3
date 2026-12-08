"""Check the Camera.postfx property group of the bloom/glare patch on any 5.3 build: registers the
patched bl_ui module, sets values and prints how they are stored (what the C++ reader expects)."""
import bpy, importlib.util, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "bl_ui.properties_data_camera_patched", os.path.join(HERE, "postfx", "properties_data_camera_patched.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
already = hasattr(bpy.types.Camera, "postfx")
print("RESULT build already has Camera.postfx:", already)
if not already:
    bpy.utils.register_class(mod.CameraPostFXSettings)
    bpy.utils.register_class(mod.DATA_PT_camera_postfx)
    mod.register_props()

cam = bpy.data.cameras.new("C")
fx = cam.postfx
print("RESULT defaults", fx.enabled, fx.cutoff, fx.bloom_power, fx.glare_power, fx.glare_rays,
      round(fx.glare_angle, 6), fx.glare_blur, fx.spectral_intensity, fx.spectral_shift,
      fx.spread_start, fx.spread_end)
sp = cam.bl_system_properties_get() if hasattr(cam, "bl_system_properties_get") else None
print("RESULT system props before:", None if sp is None else dict(sp))
fx.enabled = True
fx.bloom_power = 12.5
fx.glare_rays = 6
fx.glare_angle = 0.5
sp = cam.bl_system_properties_get()
g = sp.get("postfx")
print("RESULT group type:", type(g).__name__)
for k in g.keys():
    v = g[k]
    print("RESULT key", k, type(v).__name__, v)
print("RESULT user props:", list(cam.keys()))
