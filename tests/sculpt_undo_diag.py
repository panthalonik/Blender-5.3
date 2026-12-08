"""Where does sculpt undo spend its time? Run inside Blender (Text Editor > Run Script) with the
object active and in Sculpt Mode, the object filling most of the 3D view.

Use a copy of the file: the script makes weak strokes and undoes / redoes them.

Measures (each including the first redraw afterwards, which uploads changes to the GPU):
  stroke undo / redo      undo of a brush stroke (sculpt undo step)
  settings step           an undo step of a non-sculpt change (like changing a setting in the
                          UI): saving it, and undoing back over it
Results: printed, shown in a popup and saved in the text block "sculpt_undo_diag.txt".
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


area, region = view3d()


def redraw():
    with ctx.temp_override(area=area, region=region):
        t = time.perf_counter()
        bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        return time.perf_counter() - t


def timed(fn):
    t = time.perf_counter()
    fn()
    a = time.perf_counter() - t
    b = redraw()
    return a, b


def make_stroke(k, steps=60):
    tpl = {"name": "stroke", "mouse": (0.0, 0.0), "mouse_event": (0, 0), "is_start": True,
           "location": (0, 0, 0), "pressure": 1.0, "time": 1.0, "size": 1.0, "x_tilt": 0, "y_tilt": 0}
    y = region.height * (0.35 + 0.1 * k)
    a = Vector((region.width * 0.25, y))
    b = Vector((region.width * 0.75, y))
    out = []
    for i in range(steps):
        s = tpl.copy()
        s["mouse_event"] = a + (b - a) * (i / (steps - 1))
        out.append(s)
    return out


def do_stroke(k):
    with ctx.temp_override(area=area, region=region):
        bpy.ops.sculpt.brush_stroke(stroke=make_stroke(k), override_location=True)


def undo():
    with ctx.temp_override(area=area, region=region):
        bpy.ops.ed.undo()


def redo():
    with ctx.temp_override(area=area, region=region):
        bpy.ops.ed.redo()


def fmt(name, ab):
    return "%-34s %7.0f ms  (+ redraw %4.0f ms)" % (name, ab[0] * 1000, ab[1] * 1000)


if ob is None or ob.mode != 'SCULPT':
    raise RuntimeError("Make the object active and switch to Sculpt Mode first")
mr = next((m for m in ob.modifiers if m.type == 'MULTIRES'), None)
log("Blender %s, GPU backend %s, undo steps %d, undo memory limit %d MB" % (
    bpy.app.version_string, getattr(ctx.preferences.system, "gpu_backend", "?"),
    ctx.preferences.edit.undo_steps, ctx.preferences.edit.undo_memory_limit))
if mr:
    log("Multires: sculpt level %d of %d, base %d faces, about %.1f M faces at the sculpt level" % (
        mr.sculpt_levels, mr.total_levels, len(ob.data.polygons),
        len(ob.data.polygons) * 4 ** mr.sculpt_levels / 1e6))
else:
    log("No multires modifier, %.1f M faces" % (len(ob.data.polygons) / 1e6))

def strength_holder():
    # Looked up again each time: a global undo can replace the data blocks behind references.
    sc = bpy.context.tool_settings.sculpt
    ups = getattr(sc, "unified_paint_settings", None) or getattr(bpy.context.tool_settings,
                                                                 "unified_paint_settings", None)
    return ups if (ups is not None and getattr(ups, "use_unified_strength", False)) else sc.brush


old_strength = strength_holder().strength
strength_holder().strength = 0.002
redraw()
try:
    # Brush strokes: sculpt undo steps.
    log(fmt("stroke 1", timed(lambda: do_stroke(0))))
    log(fmt("stroke 2", timed(lambda: do_stroke(1))))
    log(fmt("undo stroke 2", timed(undo)))
    log(fmt("undo stroke 1", timed(undo)))
    log(fmt("redo stroke 1", timed(redo)))
    log(fmt("redo stroke 2", timed(redo)))

    # A setting change: a regular (global) undo step in the middle of sculpting.
    def settings_step():
        o = bpy.context.active_object
        o["sculpt_undo_diag"] = o.get("sculpt_undo_diag", 0) + 1
        bpy.ops.ed.undo_push(message="sculpt_undo_diag setting")
    log(fmt("settings step (save)", timed(settings_step)))
    log(fmt("stroke 3", timed(lambda: do_stroke(2))))
    log(fmt("undo stroke 3", timed(undo)))
    log(fmt("undo settings step", timed(undo)))
    log(fmt("redo settings step", timed(redo)))
    log(fmt("redo stroke 3", timed(redo)))
finally:
    strength_holder().strength = old_strength

txt = bpy.data.texts.get("sculpt_undo_diag.txt") or bpy.data.texts.new("sculpt_undo_diag.txt")
txt.from_string("\n".join(lines) + "\n")


def popup(self, _context):
    for l in lines:
        self.layout.label(text=l)


ctx.window_manager.popup_menu(popup, title="Sculpt undo diagnostics (also in text sculpt_undo_diag.txt)")
