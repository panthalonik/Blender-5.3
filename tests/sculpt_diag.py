"""Where does multires sculpting spend its time? Run inside Blender (Text Editor > Run Script)
with the multires object active and in Sculpt Mode, at the level that feels slow, and the object
filling most of the 3D view (the strokes go across the middle of the view).

Use a copy of the file: the script makes two very weak strokes (strength 0.002) across the view.

Measures:
  draw      time to draw the viewport (what limits navigation)
  stroke    time of a stroke across the view without drawing (brush computation, CPU)
  update    first redraw after a stroke minus a normal redraw (sending the changed
            parts of the mesh to the GPU)
Results: printed, shown in a popup and saved in the text block "sculpt_diag.txt".
"""
import bpy, time
from mathutils import Vector

ctx = bpy.context
ob = ctx.active_object
lines = []


def log(s):
    print(s)
    lines.append(s)


def view3d():
    best = None
    for area in ctx.window.screen.areas:
        if area.type == 'VIEW_3D':
            for region in area.regions:
                if region.type == 'WINDOW' and (best is None or region.width * region.height >
                                                best[1].width * best[1].height):
                    best = (area, region)
    return best


def draw_time(area, region, n):
    with ctx.temp_override(area=area, region=region):
        t = time.perf_counter()
        bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=n)
        return (time.perf_counter() - t) / n


def make_stroke(region, steps=100):
    tpl = {"name": "stroke", "mouse": (0.0, 0.0), "mouse_event": (0, 0), "is_start": True,
           "location": (0, 0, 0), "pressure": 1.0, "time": 1.0, "size": 1.0, "x_tilt": 0, "y_tilt": 0}
    a = Vector((region.width * 0.2, region.height * 0.2))
    b = Vector((region.width * 0.8, region.height * 0.8))
    out = []
    for i in range(steps):
        s = tpl.copy()
        s["mouse_event"] = a + (b - a) * (i / (steps - 1))
        out.append(s)
    return out


if ob is None or ob.mode != 'SCULPT':
    raise RuntimeError("Make the multires object active and switch to Sculpt Mode first")
mr = next((m for m in ob.modifiers if m.type == 'MULTIRES'), None)
area, region = view3d()
prefs = ctx.preferences
backend = getattr(prefs.system, "gpu_backend", "?")
log("Blender %s, GPU backend %s, viewport %dx%d" % (bpy.app.version_string, backend, region.width, region.height))
if mr:
    faces = len(ob.data.polygons) * 4 ** mr.sculpt_levels
    log("Multires: sculpt level %d of %d, about %.1f M faces at the sculpt level" % (
        mr.sculpt_levels, mr.total_levels, faces / 1e6))
else:
    log("No multires modifier, %d faces" % len(ob.data.polygons))
sc = ctx.tool_settings.sculpt
log("Fast Navigate: %s, shading: %s, overlays: %s" % (
    getattr(sc, "show_low_resolution", "?"), area.spaces.active.shading.type,
    area.spaces.active.overlay.show_overlays))

draw_time(area, region, 3)                      # warm up
d = draw_time(area, region, 20)
log("draw:   %.1f ms per frame (%.0f fps)" % (d * 1000, 1.0 / max(d, 1e-6)))

brush = sc.brush
# Unified settings moved from the tool settings to each paint mode in Blender 5.
ups = getattr(sc, "unified_paint_settings", None) or getattr(ctx.tool_settings, "unified_paint_settings", None)
unified = ups is not None and getattr(ups, "use_unified_strength", False)
holder = ups if unified else brush
old_strength = holder.strength
holder.strength = 0.002
try:
    for k in range(2):
        with ctx.temp_override(area=area, region=region):
            t = time.perf_counter()
            bpy.ops.sculpt.brush_stroke(stroke=make_stroke(region), override_location=True)
            s = time.perf_counter() - t
        first = draw_time(area, region, 1)
        normal = draw_time(area, region, 5)
        log("stroke %d (%s, 100 steps): stroke %.0f ms (%.1f ms per step), update %.0f ms" % (
            k + 1, brush.name, s * 1000, s * 10, max(first - normal, 0.0) * 1000))
finally:
    holder.strength = old_strength

txt = bpy.data.texts.get("sculpt_diag.txt") or bpy.data.texts.new("sculpt_diag.txt")
txt.from_string("\n".join(lines) + "\n")


def popup(self, _context):
    for l in lines:
        self.layout.label(text=l)


ctx.window_manager.popup_menu(popup, title="Sculpt diagnostics (also in text sculpt_diag.txt)")
