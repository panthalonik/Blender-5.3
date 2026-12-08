"""Print whether some RNA attributes exist (API checks for scripts run in the UI)."""
import bpy
ts = bpy.context.tool_settings
sc = ts.sculpt
print("CHECK sculpt.unified_paint_settings", hasattr(sc, "unified_paint_settings"))
ups = getattr(sc, "unified_paint_settings", None)
print("CHECK ups.use_unified_strength", hasattr(ups, "use_unified_strength"), hasattr(ups, "strength"))
print("CHECK sculpt.show_low_resolution", hasattr(sc, "show_low_resolution"))
print("CHECK sculpt.brush", hasattr(sc, "brush"))
print("CHECK prefs.system.gpu_backend", hasattr(bpy.context.preferences.system, "gpu_backend"))
print("CHECK multires sculpt_levels", "sculpt_levels" in bpy.types.MultiresModifier.bl_rna.properties)
print("CHECK redraw_timer types", [i.identifier for i in bpy.ops.wm.redraw_timer.get_rna_type().properties["type"].enum_items])
