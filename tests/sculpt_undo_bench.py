"""Sculpt undo / redo times (CPU, background mode).

A grid in sculpt mode (plain mesh or Multires), a few strokes, then undo and redo of each.

Run: blender -b --factory-startup -P sculpt_undo_bench.py -- OUTDIR "cases"
cases: comma separated grid:level (level 0 = plain mesh), default "307:3,2450:0"
"""
import bpy, os, sys, time
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
cases = [tuple(int(v) for v in c.split(":")) for c in
         (argv[1] if len(argv) > 1 and argv[1] else "307:3,2450:0").split(",")]
os.makedirs(out, exist_ok=True)
STROKES = 3


def view3d_override():
    ctx = bpy.context.copy()
    for area in ctx["screen"].areas:
        if area.type == 'VIEW_3D':
            for region in area.regions:
                if region.type == 'WINDOW':
                    ctx["area"] = area
                    ctx["region"] = region
    return ctx


def make_grid(size):
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    bpy.ops.outliner.orphans_purge()
    group = bpy.data.node_groups.new("Grid", 'GeometryNodeTree')
    group.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gout = group.nodes.new('NodeGroupOutput')
    grid = group.nodes.new('GeometryNodeMeshGrid')
    for k, v in (("Size X", 2.0), ("Size Y", 2.0), ("Vertices X", size), ("Vertices Y", size)):
        grid.inputs[k].default_value = v
    group.links.new(grid.outputs["Mesh"], gout.inputs[0])
    bpy.ops.mesh.primitive_plane_add(size=2)
    ob = bpy.context.object
    md = ob.modifiers.new("Grid", 'NODES')
    md.node_group = group
    bpy.ops.object.modifier_apply(modifier="Grid")
    return ob


def stroke(ctx, frac, num_steps=50):
    tpl = {"name": "stroke", "mouse": (0.0, 0.0), "mouse_event": (0, 0), "is_start": True,
           "location": (0, 0, 0), "pressure": 1.0, "time": 1.0, "size": 1.0, "x_tilt": 0, "y_tilt": 0}
    w, h = ctx["area"].width, ctx["area"].height
    a = Vector((w * 0.5, h * 0.5))
    b = Vector((w * (0.5 + frac), h * (0.5 + frac * 0.3)))
    steps = []
    for i in range(num_steps):
        s = tpl.copy()
        s["mouse_event"] = a + (b - a) * (i / (num_steps - 1))
        steps.append(s)
    return steps


lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


for size, level in cases:
    bpy.ops.wm.read_factory_settings(use_empty=False)
    ob = make_grid(size)
    bpy.ops.ed.undo_push(message="start")
    t = time.time()
    bpy.ops.object.mode_set(mode='SCULPT')
    if level:
        bpy.ops.object.subdivision_set(level=level)
    bpy.ops.ed.undo_push(message="sculpt mode")
    t_setup = time.time() - t
    faces = (size - 1) ** 2 * 4 ** level
    ctx = view3d_override()
    bpy.ops.brush.asset_activate(
        asset_library_type='ESSENTIALS',
        relative_asset_identifier='brushes/essentials_brushes-mesh_sculpt.blend/Brush/Draw')
    with bpy.context.temp_override(**ctx):
        for k in range(STROKES):
            t = time.time()
            bpy.ops.sculpt.brush_stroke(stroke=stroke(ctx, 0.1 + 0.1 * k), override_location=True)
            ts = time.time() - t
            t = time.time()
            bpy.ops.ed.undo_push(message="stroke %d" % k)
            tp = time.time() - t
            log("case %d:%d (%.1fM faces) stroke %d: stroke %.3f s, push %.3f s" % (
                size, level, faces / 1e6, k, ts, tp))
        undo_t = []
        for k in range(STROKES):
            t = time.time()
            bpy.ops.ed.undo()
            undo_t.append(time.time() - t)
        redo_t = []
        for k in range(STROKES):
            t = time.time()
            bpy.ops.ed.redo()
            redo_t.append(time.time() - t)
    mem = getattr(bpy.app, "memory_usage_undo", lambda: 0)()
    log("CASE %d:%d (%.1fM faces, setup %.1f s): undo %s s, redo %s s, undo memory %.0f MB" % (
        size, level, faces / 1e6, t_setup, " ".join("%.3f" % x for x in undo_t),
        " ".join("%.3f" % x for x in redo_t), mem / 1e6))

with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
