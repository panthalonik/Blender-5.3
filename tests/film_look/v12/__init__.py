# SPDX-License-Identifier: GPL-3.0-or-later
"""Film Look - OCIO view transforms built from measured film response curves.

The add-on copies your Blender's color management config into the user folder
(datafiles/colormanagement) and adds new View Transforms based on measured response
curves of films and cameras (DoRF database, Columbia University). Blender's own files
are never modified. A restart is needed after installing.

Live look controls (contrast, saturation, fade, crossover) live in
Render Properties > Color Management, right below Look.
"""

bl_info = {
    "name": "Film Look (OCIO)",
    "author": "Claude",
    "version": (1, 2, 0),
    "blender": (5, 0, 0),
    "location": "Preferences > Add-ons > Film Look; Render Properties > Color Management",
    "description": "Film response curve view transforms (like Octane's response curves) with live look controls",
    "category": "Render",
}

ADDON_VERSION = (1, 2, 0)   # keep in sync with blender_manifest.toml (bl_info is dropped for extensions)

import json
import os
import shutil
import time

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

from . import lutgen

SETTINGS_FILE = "settings.json"
OLD_PREFIXES = ("Film: ",)   # view names used by v1.0

DEFAULT_ON = {
    "agfacolor-futura-100CD", "agfacolor-futuraII-200CD", "agfacolor-hdc-100-plusCD",
    "agfacolor-vista-200CD", "agfacolor-optimaII-100CD", "Gold-200CD", "Portra-160NCCD",
    "Portra-400VCCD", "Max-Zoom-800CD", "F125CD", "Advantix-100CD", "agfapan-apx-100CD",
}

_catalog = None


def catalog():
    global _catalog
    if _catalog is None:
        _catalog = lutgen.load_catalog()
    return _catalog


def addon_prefs(context=None):
    context = context or bpy.context
    return context.preferences.addons[__package__].preferences


def system_cm_dir():
    return bpy.utils.system_resource('DATAFILES', path="colormanagement")


def user_cm_dir():
    return bpy.utils.user_resource('DATAFILES', path="colormanagement", create=False)


def read_installed():
    """Settings of the currently installed Film Look config, or None."""
    p = os.path.join(user_cm_dir(), lutgen.LUT_DIR, SETTINGS_FILE)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def is_ours(cm_dir):
    cfg = os.path.join(cm_dir, "config.ocio")
    if not os.path.isfile(cfg):
        return False
    with open(cfg, "r", encoding="utf-8", errors="replace") as f:
        return f.readline().startswith(lutgen.MARKER)


def ocio_override():
    """(variable, path) if an environment variable makes Blender load a config other than ours."""
    for var in ("BLENDER_OCIO", "OCIO"):
        path = os.environ.get(var, "").strip().strip('"')
        if not path:
            continue
        if os.path.isfile(path) and not is_ours(os.path.dirname(path)):
            return var, path
        return None  # points at our config (or nothing loadable): our views are what Blender uses
    return None


def is_film_view(name):
    return name.startswith(lutgen.VIEW_PREFIX) or name.startswith(OLD_PREFIXES)


# ----------------------------------------------------------------------------- live looks

def expected_look(scene):
    fl = scene.film_look
    return lutgen.look_name(scene.view_settings.view_transform,
                            fl.contrast, fl.saturation, fl.fade, fl.crossover)


def apply_look(scene):
    """Set the scene's Look to the combination chosen with the Film Look sliders."""
    vs = scene.view_settings
    if not vs.view_transform.startswith(lutgen.VIEW_PREFIX):
        return False
    name = expected_look(scene)
    if vs.look == name:
        return True
    try:
        vs.look = name
        return True
    except TypeError:  # installed without live looks, or a view from an older install
        return False


def _on_slider(self, context):
    apply_look(context.scene)


class FILMLOOK_PG_scene(bpy.types.PropertyGroup):
    contrast: IntProperty(name="Contrast", default=0, min=min(lutgen.CONTRAST), max=max(lutgen.CONTRAST),
                          update=_on_slider,
                          description="Contrast around middle grey (middle grey itself does not move)")
    saturation: IntProperty(name="Saturation", default=0, min=min(lutgen.SATURATION),
                            max=max(lutgen.SATURATION), update=_on_slider,
                            description="Color density, like the dye strength of a film stock")
    fade: IntProperty(name="Fade", default=0, min=min(lutgen.FADE), max=max(lutgen.FADE), update=_on_slider,
                      description="Lifts the blacks for a matte, printed-film look")
    crossover: IntProperty(name="Crossover", default=0, min=min(lutgen.CROSSOVER), max=max(lutgen.CROSSOVER),
                           update=_on_slider,
                           description="Cooler shadows and warmer highlights, a classic film color crossover")


_msgbus_owner = object()


def _on_view_change(*_args):
    for scene in bpy.data.scenes:
        apply_look(scene)


def subscribe():
    """Re-apply the slider look whenever the View changes (a look belongs to one view)."""
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    bpy.msgbus.subscribe_rna(key=(bpy.types.ColorManagedViewSettings, "view_transform"),
                             owner=_msgbus_owner, args=(), notify=_on_view_change)


@persistent
def _load_post(*_args):
    subscribe()


class FILMLOOK_OT_reset_look(bpy.types.Operator):
    bl_idname = "film_look.reset_look"
    bl_label = "Reset Film Look"
    bl_description = "Set all Film Look sliders back to 0"
    bl_options = {'UNDO'}

    def execute(self, context):
        fl = context.scene.film_look
        fl.contrast = fl.saturation = fl.fade = fl.crossover = 0
        apply_look(context.scene)
        return {'FINISHED'}


class FILMLOOK_OT_reapply_look(bpy.types.Operator):
    bl_idname = "film_look.reapply_look"
    bl_label = "Apply Sliders"
    bl_description = "Set the Look back to the combination chosen with the Film Look sliders"
    bl_options = {'UNDO'}

    def execute(self, context):
        if not apply_look(context.scene):
            self.report({'WARNING'}, "This view has no Film Look looks. Reinstall with 'Live look controls' on.")
            return {'CANCELLED'}
        return {'FINISHED'}


def draw_color_management(self, context):
    """Appended to Render Properties > Color Management (shows right below Look / Exposure / Gamma)."""
    scene = context.scene
    vs = scene.view_settings
    if not is_film_view(vs.view_transform):
        return
    layout = self.layout
    box = layout.box()
    head = box.row()
    head.label(text="Film Look", icon='IMAGE_RGB_ALPHA')
    head.operator("film_look.reset_look", text="", icon='LOOP_BACK', emboss=False)
    if not vs.view_transform.startswith(lutgen.VIEW_PREFIX):
        box.label(text="View from an older version. Reinstall the views in Preferences.", icon='ERROR')
        return
    col = box.column(align=True)
    fl = scene.film_look
    col.prop(fl, "contrast", slider=True)
    col.prop(fl, "saturation", slider=True)
    col.prop(fl, "fade", slider=True)
    col.prop(fl, "crossover", slider=True)

    # White point, like Octane's imager: the same setting as Color Management > White Balance
    wb = box.column(align=True)
    head = wb.row(align=True)
    head.prop(vs, "use_white_balance", text="White Point")
    sub = wb.column(align=True)
    sub.active = vs.use_white_balance
    row = sub.row(align=True)
    row.prop(vs, "white_balance_temperature", text="Temperature")
    row.prop(vs, "white_balance_whitepoint", text="")
    sub.prop(vs, "white_balance_tint", text="Tint")
    if vs.look != expected_look(scene):
        row = box.row()
        row.label(text="Look was changed by hand.", icon='INFO')
        row.operator("film_look.reapply_look", text="Apply Sliders")


# ----------------------------------------------------------------------------- preferences / install

class FILMLOOK_PG_film(bpy.types.PropertyGroup):
    film_id: StringProperty()
    label: StringProperty()
    category: StringProperty()
    enabled: BoolProperty(name="", default=False)


def sync_films(prefs):
    """Make sure the preferences list mirrors the catalog (keeps user choices)."""
    have = {f.film_id for f in prefs.films}
    for film in catalog():
        if film["id"] not in have:
            item = prefs.films.add()
            item.film_id = film["id"]
            item.label = film["name"]
            item.category = film["category"]
            item.enabled = film["id"] in DEFAULT_ON


class FILMLOOK_OT_install(bpy.types.Operator):
    bl_idname = "film_look.install"
    bl_label = "Install / Update Views"
    bl_description = ("Copy Blender's color management config to the user folder and add the selected "
                      "film views. Restart Blender afterwards")

    def execute(self, context):
        prefs = addon_prefs(context)
        sync_films(prefs)
        modes = [m for m, on in (("balanced", prefs.mode_balanced), ("original", prefs.mode_original),
                                 ("neutral", prefs.mode_neutral)) if on]
        if not modes:
            self.report({'ERROR'}, "Select at least one mode (e.g. Balanced).")
            return {'CANCELLED'}
        by_id = {f["id"]: f for f in catalog()}
        chosen = [by_id[f.film_id] for f in prefs.films if f.enabled and f.film_id in by_id]
        if not chosen:
            self.report({'ERROR'}, "No film selected.")
            return {'CANCELLED'}

        src = system_cm_dir()
        dst = user_cm_dir()
        if not os.path.isfile(os.path.join(src, "config.ocio")):
            self.report({'ERROR'}, f"Blender's color config was not found in {src}")
            return {'CANCELLED'}
        if os.path.isdir(dst) and not is_ours(dst):
            backup = dst + "_backup_" + time.strftime("%Y%m%d_%H%M%S")
            shutil.move(dst, backup)
            self.report({'WARNING'}, f"Existing user config moved to {backup}")

        tmp = dst + "_film_look_tmp"
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
        try:
            films = [(f, m) for f in chosen for m in modes]
            added = lutgen.build_config(src, tmp, films, highlight=prefs.highlight, to_white=prefs.to_white,
                                        gamut=prefs.gamut, looks=prefs.live_looks,
                                        white_clip=prefs.white_clip)
            settings = {
                "addon_version": list(ADDON_VERSION),
                "blender_version": list(bpy.app.version),
                "highlight": prefs.highlight,
                "to_white": prefs.to_white,
                "white_clip": prefs.white_clip,
                "gamut": prefs.gamut,
                "live_looks": prefs.live_looks,
                "modes": modes,
                "films": [f["id"] for f in chosen],
                "views": added,
            }
            with open(os.path.join(tmp, lutgen.LUT_DIR, SETTINGS_FILE), "w", encoding="utf-8") as f:
                json.dump(settings, f, indent=1)
        except Exception as e:  # leave the current install untouched on failure
            shutil.rmtree(tmp, ignore_errors=True)
            self.report({'ERROR'}, f"Could not build the config: {e}")
            return {'CANCELLED'}

        if os.path.isdir(dst):
            shutil.rmtree(dst)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(tmp, dst)
        self.report({'INFO'}, f"Added {len(added)} views. Restart Blender to see them.")
        return {'FINISHED'}


class FILMLOOK_OT_uninstall(bpy.types.Operator):
    bl_idname = "film_look.uninstall"
    bl_label = "Remove Views"
    bl_description = "Remove the Film Look config from the user folder (restores Blender's own). Restart afterwards"

    def execute(self, context):
        dst = user_cm_dir()
        if not os.path.isdir(dst):
            self.report({'INFO'}, "Nothing to remove.")
            return {'CANCELLED'}
        if not is_ours(dst):
            self.report({'ERROR'}, "The config in the user folder was not created by Film Look - leaving it alone.")
            return {'CANCELLED'}
        # views used in open scenes disappear after a restart: fall back to AgX now
        for scene in bpy.data.scenes:
            if is_film_view(scene.view_settings.view_transform):
                try:
                    scene.view_settings.view_transform = "AgX"
                except TypeError:
                    pass
        shutil.rmtree(dst)
        self.report({'INFO'}, "Removed. Restart Blender.")
        return {'FINISHED'}


class FILMLOOK_OT_select(bpy.types.Operator):
    bl_idname = "film_look.select"
    bl_label = "Select"
    bl_options = {'INTERNAL'}

    action: StringProperty()

    def execute(self, context):
        prefs = addon_prefs(context)
        sync_films(prefs)
        for f in prefs.films:
            if self.action == "SYNC":
                break
            if self.action == "ALL":
                f.enabled = True
            elif self.action == "NONE":
                f.enabled = False
            elif self.action == "DEFAULT":
                f.enabled = f.film_id in DEFAULT_ON
        return {'FINISHED'}


class FILMLOOK_AP_prefs(bpy.types.AddonPreferences):
    bl_idname = __package__

    films: CollectionProperty(type=FILMLOOK_PG_film)
    highlight: FloatProperty(
        name="Highlight Compression", default=0.5, min=0.0, max=2.0,
        description=("0 = raw curve, hard clip above white. Higher = the shoulder starts earlier and "
                     "highlights roll off more softly. Above 1 = strong, Octane-like compression that "
                     "starts in the upper midtones"))
    white_clip: FloatProperty(
        name="White Clip", default=lutgen.WHITE_CLIP_DEFAULT, min=0.0, max=lutgen.WHITE_CLIP_MAX,
        subtype='NONE', unit='NONE', precision=1, step=50,
        description=("Stops above display white where the highlight shoulder reaches full white. "
                     "Lower = whites burn to pure white sooner, higher = more gradation in very bright "
                     "areas. 0 = never fully white (v1.1 behaviour, the brightest areas stop at ~97%)"))
    to_white: FloatProperty(
        name="Highlight Path to White", default=0.6, min=0.0, max=1.0,
        description=("How much very bright colors fade to white, like on film. 0 keeps full color "
                     "(a hot lamp stays a flat orange blob), 1 = strongest whitening"))
    gamut: BoolProperty(
        name="Gamut Compression", default=True,
        description=("Gently pull extremely saturated colors (neon, LEDs, fire, out-of-gamut values) "
                     "back into range instead of clipping them"))
    live_looks: BoolProperty(
        name="Live Look Controls", default=True,
        description=("Add the Contrast / Saturation / Fade / Crossover sliders in Color Management. "
                     "Adds 143 looks per view to the config"))
    mode_balanced: BoolProperty(
        name="Balanced", default=True,
        description=("The film's contrast and saturation without its color cast. Middle grey is as bright "
                     "as in AgX. Best starting point"))
    mode_original: BoolProperty(
        name="Raw", default=False,
        description="The measured curve as is: original brightness and color cast of the film (like Octane)")
    mode_neutral: BoolProperty(
        name="Neutral", default=False,
        description="One averaged curve for R, G and B: only the film's contrast, no color change")
    show_all: BoolProperty(name="Show All Films", default=False)

    def draw(self, context):
        layout = self.layout
        if len(self.films) < len(catalog()):
            layout.operator("film_look.select", text="Load Film List", icon='FILE_REFRESH').action = "SYNC"
            return
        inst = read_installed()
        box = layout.box()
        override = ocio_override()
        if override:
            box.label(text=f"{override[0]} points to a different config: {override[1]}", icon='ERROR')
            box.label(text="If no \"Film /\" views show up under View, this is why.")
        if inst:
            box.label(text=f"{len(inst.get('views', []))} views installed "
                           f"(highlight compression {inst.get('highlight', 0):.2f}, "
                           f"path to white {inst.get('to_white', 0):.2f}, "
                           f"white clip {inst.get('white_clip', 0):.1f} stops).", icon='CHECKMARK')
            if tuple(inst.get("blender_version", [])[:2]) != tuple(bpy.app.version[:2]):
                box.label(text="Installed for a different Blender version - click Install again.", icon='ERROR')
            elif tuple(inst.get("addon_version", [1, 0, 0])[:2]) != tuple(ADDON_VERSION[:2]):
                box.label(text="Installed by an older add-on version - click Install again.", icon='ERROR')
        else:
            box.label(text="Views are not installed.", icon='INFO')
        box.label(text="Restart Blender after installing or changing. Views: Render > Color Management > View.")

        col = layout.column(align=True)
        col.prop(self, "highlight", slider=True)
        col.prop(self, "to_white", slider=True)
        col.prop(self, "white_clip", slider=True)
        row = layout.row()
        row.prop(self, "gamut")
        row.prop(self, "live_looks")
        row = layout.row(align=True)
        row.label(text="Modes:")
        row.prop(self, "mode_balanced", toggle=True)
        row.prop(self, "mode_original", toggle=True)
        row.prop(self, "mode_neutral", toggle=True)

        row = layout.row(align=True)
        row.operator("film_look.select", text="Defaults").action = "DEFAULT"
        row.operator("film_look.select", text="All").action = "ALL"
        row.operator("film_look.select", text="None").action = "NONE"
        row.prop(self, "show_all", toggle=True)

        cats = []
        for f in self.films:
            if f.category not in cats:
                cats.append(f.category)
        grid = layout.grid_flow(columns=2, even_columns=True)
        for cat in cats:
            items = [f for f in self.films if f.category == cat]
            if not self.show_all:
                items = [f for f in items if f.enabled or f.film_id in DEFAULT_ON]
                if not items:
                    continue
            b = grid.box()
            b.label(text=cat)
            if cat == "Slide":
                b.label(text="Narrow latitude - for bright scenes.", icon='INFO')
            for f in items:
                b.prop(f, "enabled", text=f.label)

        n = sum(1 for f in self.films if f.enabled) * sum((self.mode_balanced, self.mode_original, self.mode_neutral))
        row = layout.row()
        row.scale_y = 1.4
        row.operator("film_look.install", text=f"Install / Update ({n} views)", icon='IMPORT')
        row.operator("film_look.uninstall", icon='TRASH')


classes = (FILMLOOK_PG_scene, FILMLOOK_PG_film, FILMLOOK_OT_reset_look, FILMLOOK_OT_reapply_look,
           FILMLOOK_OT_install, FILMLOOK_OT_uninstall, FILMLOOK_OT_select, FILMLOOK_AP_prefs)


def _deferred_sync():
    try:
        sync_films(addon_prefs())
    except Exception:
        pass
    return None


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.film_look = PointerProperty(type=FILMLOOK_PG_scene)
    bpy.types.RENDER_PT_color_management.append(draw_color_management)
    bpy.app.handlers.load_post.append(_load_post)
    subscribe()
    bpy.app.timers.register(_deferred_sync, first_interval=0.1)


def unregister():
    bpy.msgbus.clear_by_owner(_msgbus_owner)
    if _load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_post)
    bpy.types.RENDER_PT_color_management.remove(draw_color_management)
    del bpy.types.Scene.film_look
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
