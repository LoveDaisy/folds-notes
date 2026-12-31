#!/usr/bin/env python3
"""Single-process Blender 4.5 Cycles CUDA batch renderer for the 5 museum-grade
3D plates in《万物成形 · 褶皱》.

Reads manifest.json exported by compose_series_3d.py and renders all textless,
tight-cropped, transparent-background RGBA PNGs with shared group cameras,
exact 1:1 XYZ scales, and museum ceramic/porcelain studio shaders.

Usage (Blender 4.5+):
  blender --background --python code/render_series_3d.py -- \
      --manifest EXPORT_DIR/manifest.json --out-dir RAW_DIR \
      --samples 112 --device cuda
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--samples", type=int, default=112)
    p.add_argument("--device", choices=("auto", "cuda", "optix", "cpu"), default="cuda")
    p.add_argument("--only-group", choices=("ep2_restarts", "ep2_seeds", "ep2_fork_grid",
                                              "ep3_refinement_detail", "ep4_curvature_trio"),
                   default=None, help="Optional single group name to re-render")
    args = p.parse_args(argv)
    if args.samples < 1:
        p.error("--samples must be positive")
    if Path(args.out_dir).resolve().exists():
        p.error("--out-dir must not already exist; use a new render directory")
    return args


def srgb_to_linear(c):
    def f(x):
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
    return (f(c[0]), f(c[1]), f(c[2]), 1.0)


def hex_to_linear(h: str):
    h = h.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return srgb_to_linear((r, g, b))


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(requested: str, samples: int, res_x: int, res_y: int, exposure: float = 0.0):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    order = ("OPTIX", "CUDA") if requested == "auto" else ((requested.upper(),) if requested != "cpu" else ())
    active = "CPU"
    for backend in order:
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            matching = [d for d in prefs.devices if d.type == backend]
            if matching:
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                active = backend
                break
        except Exception:
            pass
    if active == "CPU":
        prefs.compute_device_type = "NONE"
        scene.cycles.device = "CPU"

    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX" if active == "OPTIX" else "OPENIMAGEDENOISE"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.012
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.sample_clamp_indirect = 8.0

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True

    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except Exception:
            scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = exposure
    return active


def set_bsdf(bsdf, name: str, val):
    sock = bsdf.inputs.get(name)
    if sock is not None:
        sock.default_value = val


def setup_world():
    world = bpy.data.worlds.new("SeriesStudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.018, 0.022, 0.030, 1.0)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = (0.055, 0.062, 0.078, 1.0)
    bg.inputs["Strength"].default_value = 0.42
    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def aim_at(obj, target: Vector):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_area_light(name, loc, target, energy, color, size, spread_deg=65.0):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "DISK"
    ld.size = size
    if hasattr(ld, "spread"):
        ld.spread = math.radians(spread_deg)
    lo = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector(loc)
    aim_at(lo, target)
    lo.visible_camera = False
    return lo


def setup_lights(center: Vector, radius: float, az_deg: float, mode: str = "standard"):
    az = math.radians(az_deg)
    s2 = radius * radius

    def polar(d_az, elev, dist_mult):
        a = az + math.radians(d_az)
        e = math.radians(elev)
        d = radius * dist_mult
        return center + Vector((d * math.cos(e) * math.cos(a), d * math.cos(e) * math.sin(a), d * math.sin(e)))

    if mode == "raking":
        # Strong low-angle grazing key light to sculpt subtle ±0.034 waves with crisp chiaroscuro!
        add_area_light("KeyLight", polar(-78.0, 13.0, 3.4), center, 44.0 * s2, (1.0, 0.93, 0.84), radius * 0.85, 38.0)
        add_area_light("RimLight", polar(138.0, 18.0, 3.1), center, 58.0 * s2, (0.86, 0.93, 1.0), radius * 0.90, 42.0)
        add_area_light("FillLight", polar(75.0, 28.0, 4.5), center, 5.5 * s2, (0.82, 0.88, 1.0), radius * 2.2, 85.0)
        add_area_light("UnderBounce", polar(-15.0, -35.0, 3.8), center, 4.0 * s2, (0.90, 0.84, 0.78), radius * 2.4, 90.0)
    elif mode == "fork_raking":
        # Directional sculptural raking light: carves BOTH broad 4-wave ridges AND fine 16-peak narrow-edge ripples!
        add_area_light("KeyLight", polar(-74.0, 21.0, 3.4), center, 36.0 * s2, (1.0, 0.95, 0.88), radius * 0.92, 42.0)
        add_area_light("RimLight", polar(138.0, 25.0, 3.2), center, 42.0 * s2, (0.82, 0.91, 1.0), radius * 0.95, 45.0)
        add_area_light("FillLight", polar(74.0, 28.0, 4.6), center, 4.8 * s2, (0.82, 0.88, 1.0), radius * 2.2, 85.0)
        add_area_light("UnderBounce", polar(-18.0, -38.0, 4.0), center, 3.2 * s2, (0.90, 0.86, 0.80), radius * 2.4, 95.0)
    else:
        add_area_light("KeyLight", polar(-58.0, 36.0, 3.5), center, 28.0 * s2, (1.0, 0.96, 0.90), radius * 1.35, 54.0)
        add_area_light("RimLight", polar(132.0, 40.0, 3.4), center, 34.0 * s2, (0.84, 0.92, 1.0), radius * 1.15, 52.0)
        add_area_light("FillLight", polar(68.0, 24.0, 4.4), center, 9.0 * s2, (0.84, 0.90, 1.0), radius * 2.3, 85.0)
        add_area_light("UnderBounce", polar(-20.0, -38.0, 3.8), center, 6.0 * s2, (0.92, 0.88, 0.84), radius * 2.4, 95.0)


# =============================================================================
# Museum Ceramic / Porcelain / Inlaid Metallic Materials
# =============================================================================

def make_ceramic_material(name: str, base_hex: str, ao_hex: str, roughness: float = 0.38,
                          subsurface: float = 0.18, coat: float = 0.12, metallic: float = 0.0,
                          emission_hex: str | None = None, emission_strength: float = 0.0,
                          ao_dist: float = 0.28):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.only_local = True
    ao.inputs["Distance"].default_value = ao_dist

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = hex_to_linear(ao_hex)
    mix.inputs["B"].default_value = hex_to_linear(base_hex)

    # Very subtle porcelain micro-grain so surfaces feel tactile, never CG-plastic
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 32.0
    noise.inputs["Detail"].default_value = 5.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.025
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(ao.outputs["AO"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_bsdf(bsdf, "Roughness", roughness)
    set_bsdf(bsdf, "Metallic", metallic)
    set_bsdf(bsdf, "Specular IOR Level", 0.42)
    set_bsdf(bsdf, "Subsurface Weight", subsurface)
    set_bsdf(bsdf, "Subsurface Scale", 0.018)
    set_bsdf(bsdf, "Subsurface Radius", (1.0, 0.72, 0.45))
    set_bsdf(bsdf, "Coat Weight", coat)
    set_bsdf(bsdf, "Coat Roughness", 0.18)
    if emission_hex is not None and emission_strength > 0.0:
        set_bsdf(bsdf, "Emission Color", hex_to_linear(emission_hex))
        set_bsdf(bsdf, "Emission Strength", emission_strength)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_height_ceramic_material(z_mid: float, z_limit: float):
    """Smooth porcelain tinted continuously by true height z (Prussian slate -> ivory -> vermilion)."""
    mat = bpy.data.materials.new("Mat_HeightCeramic")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = z_mid - z_limit
    mr.inputs["From Max"].default_value = z_mid + z_limit
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    cr.elements[0].position = 0.0
    cr.elements[0].color = hex_to_linear("#214d7a")
    cr.elements[1].position = 1.0
    cr.elements[1].color = hex_to_linear("#bf3d28")
    e1 = cr.elements.new(0.25)
    e1.color = hex_to_linear("#467ba8")
    e2 = cr.elements.new(0.50)
    e2.color = hex_to_linear("#dfd8cb")
    e3 = cr.elements.new(0.75)
    e3.color = hex_to_linear("#d47348")

    # Gentle AO shadow modulation
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.only_local = True
    ao.inputs["Distance"].default_value = 0.25

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.22

    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], ao_mix.inputs["A"])
    nt.links.new(ao.outputs["Color"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

    set_bsdf(bsdf, "Roughness", 0.36)
    set_bsdf(bsdf, "Specular IOR Level", 0.44)
    set_bsdf(bsdf, "Subsurface Weight", 0.14)
    set_bsdf(bsdf, "Subsurface Scale", 0.015)
    set_bsdf(bsdf, "Coat Weight", 0.16)
    set_bsdf(bsdf, "Coat Roughness", 0.18)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_fork_height_ceramic_material(z_mid: float, z_limit: float):
    """Refined true-height z stoneware/porcelain shader harmonized with Wonderloom & ep2_seeds,
    moderated luminance so it NEVER clips white and keeps the luminous satin-gold inner ring popping."""
    mat = bpy.data.materials.new("Mat_ForkHeightCeramic")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.clamp = True
    mr.inputs["From Min"].default_value = z_mid - z_limit
    mr.inputs["From Max"].default_value = z_mid + z_limit
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    cr.elements[0].position = 0.0
    cr.elements[0].color = hex_to_linear("#2c547a")  # cool slate-blue troughs
    cr.elements[1].position = 1.0
    cr.elements[1].color = hex_to_linear("#be5238")  # muted terracotta crests
    e1 = cr.elements.new(0.25)
    e1.color = hex_to_linear("#527ea5")
    e2 = cr.elements.new(0.50)
    e2.color = hex_to_linear("#cfc8bc")              # soft warm parchment midplane (no white blowout)
    e3 = cr.elements.new(0.75)
    e3.color = hex_to_linear("#cc7a59")

    # Pronounced AO crease depth so both broad lobes and tiny 16-peak narrow-edge ruffles sculpt crisply
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.only_local = True
    ao.inputs["Distance"].default_value = 0.34

    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.36

    # Subtle tactile bisque porcelain micro-texture
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 36.0
    noise.inputs["Detail"].default_value = 5.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.028
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], ao_mix.inputs["A"])
    nt.links.new(ao.outputs["Color"], ao_mix.inputs["B"])
    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    set_bsdf(bsdf, "Roughness", 0.42)
    set_bsdf(bsdf, "Specular IOR Level", 0.36)
    set_bsdf(bsdf, "Subsurface Weight", 0.08)
    set_bsdf(bsdf, "Subsurface Scale", 0.012)
    set_bsdf(bsdf, "Coat Weight", 0.10)
    set_bsdf(bsdf, "Coat Roughness", 0.22)

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def get_shader(name: str, z_mid: float = 0.0, z_limit: float = 0.27):
    if name == "terracotta_porcelain":
        return make_ceramic_material(
            "Mat_Terracotta", "#a85238", "#4d1e12", roughness=0.28, subsurface=0.12, coat=0.24, ao_dist=0.40
        )
    elif name == "ivory_porcelain":
        return make_ceramic_material(
            "Mat_IvoryPorcelain", "#dfd7c8", "#948978", roughness=0.38, subsurface=0.18, coat=0.14, ao_dist=0.32
        )
    elif name == "cream_porcelain":
        return make_ceramic_material(
            "Mat_CreamPorcelain", "#e3dbcc", "#9d9382", roughness=0.36, subsurface=0.16, coat=0.14, ao_dist=0.32
        )
    elif name == "height_ceramic":
        return make_height_ceramic_material(z_mid=z_mid, z_limit=z_limit)
    elif name == "fork_height_ceramic":
        return make_fork_height_ceramic_material(z_mid=z_mid, z_limit=z_limit)
    elif name == "inlaid_gold":
        return make_ceramic_material(
            "Mat_InlaidGold", "#ebb044", "#a8721e", roughness=0.22, subsurface=0.0, coat=0.25,
            metallic=0.72, emission_hex="#e6a234", emission_strength=0.32, ao_dist=0.08
        )
    elif name == "inlaid_gold_bright":
        return make_ceramic_material(
            "Mat_InlaidGoldBright", "#f5c44c", "#b8821c", roughness=0.18, subsurface=0.0, coat=0.30,
            metallic=0.70, emission_hex="#f7c242", emission_strength=0.52, ao_dist=0.06
        )
    elif name == "inlaid_vermilion":
        return make_ceramic_material(
            "Mat_InlaidVermilion", "#d14730", "#8c2818", roughness=0.24, subsurface=0.05, coat=0.35,
            emission_hex="#d64a32", emission_strength=0.18, ao_dist=0.08
        )
    elif name == "inlaid_prussian":
        return make_ceramic_material(
            "Mat_InlaidPrussian", "#386e9e", "#1d3d5e", roughness=0.26, subsurface=0.04, coat=0.28,
            emission_hex="#3c76aa", emission_strength=0.16, ao_dist=0.08
        )
    raise ValueError(f"Unknown shader: {name}")


def assign_refinement_materials(obj):
    """Replace named OBJ material slots on Plate 4 with museum slate/coral/gold shaders."""
    palette = {
        "ctx_slate_up": make_ceramic_material(
            "Mat_CtxSlate", "#8e9eb0", "#4b5766", roughness=0.38, subsurface=0.06, coat=0.14, ao_dist=0.09
        ),
        "ctx_coral_down": make_ceramic_material(
            "Mat_CtxCoral", "#cc5539", "#782816", roughness=0.34, subsurface=0.08, coat=0.18, ao_dist=0.09
        ),
        "core_gold_up": make_ceramic_material(
            "Mat_CoreGoldUp", "#ebad3f", "#9e6816", roughness=0.24, subsurface=0.04, coat=0.26,
            metallic=0.48, emission_hex="#e6a638", emission_strength=0.18, ao_dist=0.07
        ),
        "core_gold_down": make_ceramic_material(
            "Mat_CoreGoldDown", "#db8d2c", "#8a4b10", roughness=0.26, subsurface=0.04, coat=0.24,
            metallic=0.42, emission_hex="#d48426", emission_strength=0.18, ao_dist=0.07
        ),
    }
    for i, slot in enumerate(obj.material_slots):
        base_name = slot.name.split(".")[0]
        if base_name in palette:
            obj.data.materials[i] = palette[base_name]


# =============================================================================
# Mesh Loading, Modifiers & Shared Camera Framing
# =============================================================================

def import_obj(path: str, name: str, smooth: bool = True):
    before = set(bpy.context.scene.objects)
    bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    added = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in added:
        o.select_set(True)
    bpy.context.view_layer.objects.active = added[0]
    if len(added) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.data.polygons.foreach_set("use_smooth", [smooth] * len(obj.data.polygons))
    obj.data.update()
    return obj


def add_modifiers(obj, thickness: float, subsurf: int, edge_split_deg: float | None = None):
    if edge_split_deg is not None:
        ms = obj.modifiers.new("EdgeSplit", "EDGE_SPLIT")
        ms.use_edge_angle = True
        ms.split_angle = math.radians(edge_split_deg)
    if thickness > 0.0:
        m = obj.modifiers.new("Solidify", "SOLIDIFY")
        m.thickness = thickness
        m.offset = 0.0
        m.use_even_offset = False
        m.use_rim = True
    if subsurf > 0:
        msu = obj.modifiers.new("Subsurf", "SUBSURF")
        msu.subdivision_type = "CATMULL_CLARK"
        msu.levels = subsurf
        msu.render_levels = subsurf


def eval_world_verts(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(deps)
    em = eo.to_mesh()
    mat = eo.matrix_world
    verts = [mat @ v.co for v in em.vertices]
    eo.to_mesh_clear()
    return verts


def compute_framing(verts, az_deg: float, elev_deg: float, lens_mm: float, res_x: int, res_y: int, fill_ratio: float):
    sensor_width = 36.0
    az = math.radians(az_deg)
    el = math.radians(elev_deg)
    view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))).normalized()
    up_ref = Vector((0.0, 0.0, 1.0)) if abs(view_dir.z) < 0.995 else Vector((0.0, 1.0, 0.0))
    right = up_ref.cross(view_dir).normalized()
    up = view_dir.cross(right).normalized()

    aspect = res_x / float(res_y)
    if aspect >= 1.0:
        sw, sh = sensor_width, sensor_width / aspect
    else:
        sh, sw = sensor_width, sensor_width * aspect
    tan_h = (0.5 * sw) / lens_mm
    tan_v = (0.5 * sh) / lens_mm

    vmin = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
    vmax = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
    center = 0.5 * (vmin + vmax)

    xs = [(v - center).dot(right) for v in verts]
    ys = [(v - center).dot(up) for v in verts]
    target = center + right * (0.5 * (min(xs) + max(xs))) + up * (0.5 * (min(ys) + max(ys)))

    req_d = 0.2
    for v in verts:
        rel = v - target
        px = abs(rel.dot(right))
        py = abs(rel.dot(up))
        pz = rel.dot(view_dir)
        req_d = max(req_d, pz + px / (fill_ratio * tan_h), pz + py / (fill_ratio * tan_v))

    radius = max(0.5 * (vmax - vmin).length, 1e-4)
    return target, req_d, center, radius, view_dir


def render_group(job: dict, base_dir: str, out_dir: str, samples: int, device: str):
    group = job["group"]
    res_x, res_y = job["res"]
    az = job["azimuth"]
    el = job["elevation"]
    lens = job["lens"]
    fill = job["fill_ratio"]
    thickness = job["thickness"]
    subsurf = job["subsurf"]
    edge_split_deg = job.get("edge_split_deg")
    shader_name = job["shader"]
    shared_origin = job.get("shared_world_origin", False)

    t_group = time.time()
    clear_scene()
    exp = -0.14 if shader_name == "fork_height_ceramic" else -0.08
    backend = configure_cycles(device, samples, res_x, res_y, exposure=exp)
    setup_world()

    # Load all items in the group so we compute ONE IDENTICAL camera & XYZ scale across the entire group!
    loaded = []
    all_verts = []
    for idx, item in enumerate(job["items"]):
        mpath = os.path.join(base_dir, item["mesh"])
        obj = import_obj(mpath, name=f"Main_{item['id']}", smooth=True)
        add_modifiers(obj, thickness=thickness, subsurf=subsurf, edge_split_deg=edge_split_deg)
        overlays = []
        for oi, ov in enumerate(item.get("overlays", [])):
            ov_obj = import_obj(os.path.join(base_dir, ov["mesh"]), name=f"Ov_{item['id']}_{oi}", smooth=True)
            ov_mat = get_shader(ov["shader"])
            ov_obj.data.materials.clear()
            ov_obj.data.materials.append(ov_mat)
            overlays.append(ov_obj)
        loaded.append((item, obj, overlays))

    bpy.context.view_layer.update()

    # Center handling:
    # - If shared_world_origin (Plate 4), shift ALL items by the EXACT SAME midpoint so relative 3D displacement is preserved!
    # - Otherwise, shift each item's XY center to (0,0) (all rings already sit at (0,0,0), curvature trio already centered).
    if shared_origin:
        raw_v = []
        for _, obj, overlays in loaded:
            raw_v.extend(eval_world_verts(obj))
        vmin = Vector((min(v.x for v in raw_v), min(v.y for v in raw_v), min(v.z for v in raw_v)))
        vmax = Vector((max(v.x for v in raw_v), max(v.y for v in raw_v), max(v.z for v in raw_v)))
        mid = 0.5 * (vmin + vmax)
        for _, obj, overlays in loaded:
            obj.location = -mid
            for ov in overlays:
                ov.location = -mid
    bpy.context.view_layer.update()

    # Assign main shaders & gather union evaluated vertices
    for item, obj, overlays in loaded:
        if shader_name == "refinement_multi":
            assign_refinement_materials(obj)
        else:
            mat = get_shader(shader_name, z_mid=0.0, z_limit=job.get("z_limit", 0.27))
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        all_verts.extend(eval_world_verts(obj))
        for ov in overlays:
            all_verts.extend(eval_world_verts(ov))

    target, dist, center, radius, view_dir = compute_framing(all_verts, az, el, lens, res_x, res_y, fill)

    # Setup shared lights & shared camera
    light_mode = job.get("lighting", "raking" if group == "ep2_restarts" else "standard")
    setup_lights(center, radius, az, mode=light_mode)
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = lens
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.002
    cam_data.clip_end = 200.0
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.location = target + view_dir * dist
    aim_at(cam, target)

    # Hide all items initially, then unhide one by one and render!
    for _, obj, overlays in loaded:
        obj.hide_render = True
        obj.hide_viewport = True
        for ov in overlays:
            ov.hide_render = True
            ov.hide_viewport = True

    os.makedirs(out_dir, exist_ok=True)
    for item, obj, overlays in loaded:
        obj.hide_render = False
        obj.hide_viewport = False
        for ov in overlays:
            ov.hide_render = False
            ov.hide_viewport = False

        out_path = os.path.join(out_dir, f"{item['id']}.png")
        bpy.context.scene.render.filepath = out_path
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"[render:{backend}] {group}/{item['id']}.png ({res_x}x{res_y}, {samples} spp) in {time.time()-t0:.2f}s", flush=True)

        obj.hide_render = True
        obj.hide_viewport = True
        for ov in overlays:
            ov.hide_render = True
            ov.hide_viewport = True

    print(f"[group] Finished {group} ({len(loaded)} renders) in {time.time()-t_group:.2f}s", flush=True)


def main():
    args = parse_args()
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(args.manifest))
    t_all = time.time()
    for job in manifest["jobs"]:
        if args.only_group and job["group"] != args.only_group:
            continue
        render_group(job, base_dir, args.out_dir, args.samples, args.device)
    print(f"[done] All requested groups finished in {time.time()-t_all:.2f}s", flush=True)


if __name__ == "__main__":
    main()
