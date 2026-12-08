"""Multires sculpting benchmark (CPU, background mode).

Like tests/performance/tests/sculpt.py of Blender: a grid with a Multires modifier at a high
level, brush strokes over the full diagonal, time per stroke. Also times subdividing to the level
and entering sculpt mode.

Run: blender -b --factory-startup -P sculpt_multires_bench.py -- OUTDIR "cases"
cases: comma separated grid:level, default "150:3,150:4,75:5"
"""
import bpy, os, sys, time
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
out = os.path.abspath(argv[0] if argv else "out")
cases = [tuple(int(v) for v in c.split(":")) for c in
         (argv[1] if len(argv) > 1 and argv[1] else "150:3,150:4,75:5").split(",")]
os.makedirs(out, exist_ok=True)
BRUSHES = ["Draw", "Clay Strips", "Smooth"]
STROKES = 3


def view3d_override():
    ctx = bpy.context.copy()
    for area in ctx["screen"].areas:
        if area.type != 'VIEW_3D':
            continue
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
    grid.inputs["Size X"].default_value = 2.0
    grid.inputs["Size Y"].default_value = 2.0
    grid.inputs["Vertices X"].default_value = size
    grid.inputs["Vertices Y"].default_value = size
    group.links.new(grid.outputs["Mesh"], gout.inputs[0])
    bpy.ops.mesh.primitive_plane_add(size=2)
    ob = bpy.context.object
    md = ob.modifiers.new("Grid", 'NODES')
    md.node_group = group
    bpy.ops.object.modifier_apply(modifier="Grid")
    return ob


def stroke(ctx, num_steps=100):
    template = {"name": "stroke", "mouse": (0.0, 0.0), "mouse_event": (0, 0), "is_start": True,
                "location": (0, 0, 0), "pressure": 1.0, "time": 1.0, "size": 1.0,
                "x_tilt": 0, "y_tilt": 0}
    start = Vector((ctx["area"].width, ctx["area"].height))
    delta = (Vector((0, 0)) - start) / (num_steps - 1)
    steps = []
    for i in range(num_steps):
        s = template.copy()
        s["mouse_event"] = start + delta * i
        steps.append(s)
    return steps


lines = []
bpy.ops.ed.undo_push()
for size, level in cases:
    ob = make_grid(size)
    t = time.time()
    bpy.ops.object.mode_set(mode='SCULPT')
    t_enter = time.time() - t
    t = time.time()
    bpy.ops.object.subdivision_set(level=level)
    t_subdiv = time.time() - t
    ctx = view3d_override()
    ctx_faces = (size - 1) ** 2 * 4 ** level
    for brush in BRUSHES:
        bpy.ops.brush.asset_activate(
            asset_library_type='ESSENTIALS',
            relative_asset_identifier='brushes/essentials_brushes-mesh_sculpt.blend/Brush/' + brush)
        bpy.context.tool_settings.sculpt.brush.strength = 0.1
        times = []
        with bpy.context.temp_override(**ctx):
            for _ in range(STROKES):
                t = time.time()
                bpy.ops.sculpt.brush_stroke(stroke=stroke(ctx), override_location=True)
                times.append(time.time() - t)
                t2 = time.time()
                bpy.ops.ed.undo_push()
                times[-1] = (times[-1], time.time() - t2)
        stroke_t = min(a for a, _ in times)
        undo_t = min(b for _, b in times)
        line = ("CASE grid %d level %d (%.1fM faces): %-12s stroke %.3f s  undo push %.3f s  "
                "(subdivide %.2f s)" % (size, level, ctx_faces / 1e6, brush, stroke_t, undo_t, t_subdiv))
        print(line, flush=True)
        lines.append(line)
    bpy.ops.object.mode_set(mode='OBJECT')
    t = time.time()
    bpy.ops.object.mode_set(mode='SCULPT')
    line = "CASE grid %d level %d: enter sculpt mode %.2f s" % (size, level, time.time() - t)
    print(line, flush=True)
    lines.append(line)

with open(os.path.join(out, "stats.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
