"""
MY Ai Live Blender Bridge (Startup Script / Add-on)
Runs inside Blender's Python runtime on a local UNIX socket (/tmp/docai_blender.sock)
so MY Ai can build and modify 3D scenes live inside an open Blender window.
100% offline, zero localhost HTTP ports.
"""

bl_info = {
    "name": "MY AI Live Blender Bridge",
    "author": "MY AI Offline Assistant",
    "version": (1, 1, 0),
    "blender": (3, 6, 0),
    "location": "Background UNIX Socket (/tmp/docai_blender.sock)",
    "description": "Lets local offline MY AI execute Python & 3D modeling commands live inside Blender 5.3+.",
    "category": "System",
}

import atexit
import io
import json
import math
import os
import queue
import random
import socket
import sys
import threading
import traceback
from contextlib import redirect_stdout

try:
    import bmesh
    import bpy
    from mathutils import Euler, Matrix, Vector
except ImportError:
    bmesh = None
    bpy = None
    Euler = None
    Matrix = None
    Vector = None

try:
    import numpy as np
except ImportError:
    np = None

SOCKET_PATH = "/tmp/docai_blender.sock"
_CMD_QUEUE: "queue.Queue[tuple]" = queue.Queue()
_SERVER_STARTED = False


def _ensure_object_mode():
    if bpy and bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass


def clear_scene():
    """Clears all objects, lights, cameras, and orphan meshes from the active scene."""
    if not bpy:
        return
    _ensure_object_mode()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection_attr in ("meshes", "materials", "cameras", "lights", "curves"):
        coll = getattr(bpy.data, collection_attr, None)
        if coll is None:
            continue
        for item in list(coll):
            if item.users == 0:
                coll.remove(item)


def _ensure_mat_nodes(mat):
    """Safely returns the material node_tree without triggering Blender 5.3 deprecation warnings when already enabled."""
    if mat is None:
        return None
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        try:
            mat.use_nodes = True
            nt = getattr(mat, "node_tree", None)
        except Exception:
            nt = None
    return nt


def _assign_material(obj, mat):
    data = getattr(obj, "data", None)
    if data is not None and getattr(data, "materials", None) is not None:
        data.materials.clear()
        data.materials.append(mat)
    return mat


def _rgba_tuple(color, default=(0.8, 0.8, 0.8, 1.0)):
    if color is None:
        return default
    if len(color) == 3:
        return (float(color[0]), float(color[1]), float(color[2]), 1.0)
    return (float(color[0]), float(color[1]), float(color[2]), float(color[3]))


def _resolve_obj(obj):
    if bpy and isinstance(obj, str):
        return bpy.data.objects.get(obj)
    return obj


def set_material(
    obj,
    name="Material",
    color=(0.8, 0.8, 0.8, 1.0),
    roughness=0.4,
    metallic=0.0,
    emission=0.0,
    emission_color=None,
    coat=0.0,
    coat_roughness=0.05,
    transmission=0.0,
    ior=1.45,
    subsurface=0.0,
    subsurface_scale=0.05,
    sheen=0.0,
    alpha=1.0,
    anisotropic=0.0,
):
    """Creates/assigns a full Principled BSDF material compatible with Blender 3.x, 4.x, and 5.3+."""
    obj = _resolve_obj(obj)
    if not bpy or obj is None:
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            set_material(
                item, name=name, color=color, roughness=roughness, metallic=metallic,
                emission=emission, emission_color=emission_color, coat=coat,
                coat_roughness=coat_roughness, transmission=transmission, ior=ior,
                subsurface=subsurface, subsurface_scale=subsurface_scale,
                sheen=sheen, alpha=alpha, anisotropic=anisotropic,
            )
        return obj
    if isinstance(obj, dict):
        if isinstance(obj.get("objects"), (list, tuple)):
            set_material(
                obj["objects"], name=name, color=color, roughness=roughness, metallic=metallic,
                emission=emission, emission_color=emission_color, coat=coat,
                coat_roughness=coat_roughness, transmission=transmission, ior=ior,
                subsurface=subsurface, subsurface_scale=subsurface_scale,
                sheen=sheen, alpha=alpha, anisotropic=anisotropic,
            )
        return obj
    if getattr(obj, "type", None) and hasattr(obj, "get") and obj.get("_preserve_multi_mat"):
        return obj
    rgba = _rgba_tuple(color)
    em_rgba = _rgba_tuple(emission_color, default=rgba) if emission_color is not None else rgba

    mat = bpy.data.materials.new(name=name)
    node_tree = _ensure_mat_nodes(mat)
    bsdf = None
    if node_tree is not None:
        bsdf = next((n for n in node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)

    if bsdf:
        if "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = rgba
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = float(roughness)
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = float(metallic)
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = float(ior)
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = float(alpha)
        if "Anisotropic" in bsdf.inputs:
            bsdf.inputs["Anisotropic"].default_value = float(anisotropic)
        if transmission and float(transmission) > 0.0:
            if "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = float(transmission)
            elif "Transmission" in bsdf.inputs:
                bsdf.inputs["Transmission"].default_value = float(transmission)
        if subsurface and float(subsurface) > 0.0:
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = float(subsurface)
            if "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = float(subsurface_scale)
        if sheen and float(sheen) > 0.0:
            if "Sheen Weight" in bsdf.inputs:
                bsdf.inputs["Sheen Weight"].default_value = float(sheen)
        if coat and float(coat) > 0.0:
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = float(coat)
            elif "Clearcoat" in bsdf.inputs:
                bsdf.inputs["Clearcoat"].default_value = float(coat)
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
            elif "Clearcoat Roughness" in bsdf.inputs:
                bsdf.inputs["Clearcoat Roughness"].default_value = float(coat_roughness)
        if emission and float(emission) > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = em_rgba
            elif "Emission" in bsdf.inputs:
                bsdf.inputs["Emission"].default_value = em_rgba
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = float(emission)

    return _assign_material(obj, mat)


_PROCEDURAL_PRESETS = {
    "wood": {"c1": (0.20, 0.10, 0.04, 1.0), "c2": (0.44, 0.24, 0.10, 1.0), "rough": 0.36, "metal": 0.0, "coat": 0.25, "bump": 0.12, "pattern": "wave_wood"},
    "bark": {"c1": (0.14, 0.09, 0.05, 1.0), "c2": (0.30, 0.20, 0.12, 1.0), "rough": 0.88, "metal": 0.0, "coat": 0.0, "bump": 0.45, "pattern": "noise_stretched"},
    "brushed_metal": {"c1": (0.64, 0.66, 0.70, 1.0), "c2": (0.78, 0.80, 0.84, 1.0), "rough": 0.24, "metal": 0.96, "coat": 0.0, "bump": 0.08, "pattern": "noise_aniso"},
    "anodized_metal": {"c1": (0.16, 0.18, 0.22, 1.0), "c2": (0.22, 0.25, 0.30, 1.0), "rough": 0.30, "metal": 0.92, "coat": 0.15, "bump": 0.05, "pattern": "noise_fine"},
    "chrome": {"c1": (0.88, 0.90, 0.92, 1.0), "c2": (0.94, 0.95, 0.97, 1.0), "rough": 0.05, "metal": 1.0, "coat": 0.0, "bump": 0.01, "pattern": "noise_fine"},
    "gold": {"c1": (0.82, 0.60, 0.16, 1.0), "c2": (0.95, 0.76, 0.28, 1.0), "rough": 0.14, "metal": 1.0, "coat": 0.0, "bump": 0.03, "pattern": "noise_fine"},
    "copper": {"c1": (0.72, 0.34, 0.18, 1.0), "c2": (0.88, 0.48, 0.28, 1.0), "rough": 0.18, "metal": 1.0, "coat": 0.0, "bump": 0.04, "pattern": "noise_fine"},
    "ceramic_glaze": {"c1": (0.85, 0.85, 0.83, 1.0), "c2": (0.94, 0.94, 0.92, 1.0), "rough": 0.08, "metal": 0.0, "coat": 1.0, "bump": 0.02, "pattern": "noise_soft"},
    "leather": {"c1": (0.22, 0.11, 0.06, 1.0), "c2": (0.34, 0.18, 0.09, 1.0), "rough": 0.42, "metal": 0.0, "coat": 0.12, "bump": 0.08, "pattern": "voronoi_leather"},
    "fabric": {"c1": (0.24, 0.28, 0.36, 1.0), "c2": (0.32, 0.36, 0.45, 1.0), "rough": 0.85, "metal": 0.0, "coat": 0.0, "bump": 0.22, "pattern": "wave_weave", "sheen": 0.6},
    "velvet": {"c1": (0.35, 0.06, 0.12, 1.0), "c2": (0.52, 0.10, 0.18, 1.0), "rough": 0.78, "metal": 0.0, "coat": 0.0, "bump": 0.15, "pattern": "noise_fine", "sheen": 0.95},
    "rubber": {"c1": (0.04, 0.04, 0.05, 1.0), "c2": (0.08, 0.08, 0.09, 1.0), "rough": 0.72, "metal": 0.0, "coat": 0.0, "bump": 0.10, "pattern": "noise_fine"},
    "matte_plastic": {"c1": (0.45, 0.46, 0.48, 1.0), "c2": (0.52, 0.53, 0.55, 1.0), "rough": 0.52, "metal": 0.0, "coat": 0.0, "bump": 0.03, "pattern": "noise_fine"},
    "glossy_plastic": {"c1": (0.70, 0.12, 0.12, 1.0), "c2": (0.80, 0.16, 0.16, 1.0), "rough": 0.14, "metal": 0.0, "coat": 0.8, "bump": 0.01, "pattern": "noise_soft"},
    "glass": {"c1": (0.94, 0.97, 1.0, 1.0), "c2": (0.96, 0.98, 1.0, 1.0), "rough": 0.03, "metal": 0.0, "coat": 0.3, "bump": 0.0, "pattern": "flat", "transmission": 0.95, "ior": 1.52},
    "frosted_glass": {"c1": (0.90, 0.95, 0.98, 1.0), "c2": (0.94, 0.97, 1.0, 1.0), "rough": 0.26, "metal": 0.0, "coat": 0.1, "bump": 0.08, "pattern": "noise_fine", "transmission": 0.88, "ior": 1.50},
    "water": {"c1": (0.12, 0.42, 0.52, 1.0), "c2": (0.18, 0.52, 0.62, 1.0), "rough": 0.03, "metal": 0.0, "coat": 0.2, "bump": 0.08, "pattern": "noise_soft", "transmission": 0.90, "ior": 1.333},
    "stone": {"c1": (0.34, 0.34, 0.33, 1.0), "c2": (0.52, 0.51, 0.49, 1.0), "rough": 0.78, "metal": 0.0, "coat": 0.0, "bump": 0.32, "pattern": "noise_craggy"},
    "marble": {"c1": (0.88, 0.87, 0.84, 1.0), "c2": (0.48, 0.47, 0.45, 1.0), "rough": 0.12, "metal": 0.0, "coat": 0.85, "bump": 0.04, "pattern": "wave_marble"},
    "concrete": {"c1": (0.44, 0.45, 0.44, 1.0), "c2": (0.58, 0.58, 0.56, 1.0), "rough": 0.84, "metal": 0.0, "coat": 0.0, "bump": 0.24, "pattern": "noise_craggy"},
    "brick": {"c1": (0.48, 0.18, 0.12, 1.0), "c2": (0.62, 0.26, 0.18, 1.0), "rough": 0.82, "metal": 0.0, "coat": 0.0, "bump": 0.30, "pattern": "brick"},
    "foliage": {"c1": (0.08, 0.34, 0.09, 1.0), "c2": (0.18, 0.52, 0.15, 1.0), "rough": 0.65, "metal": 0.0, "coat": 0.0, "bump": 0.18, "pattern": "noise_craggy", "subsurface": 0.25},
    "fur_coat": {"c1": (0.28, 0.18, 0.10, 1.0), "c2": (0.52, 0.36, 0.22, 1.0), "rough": 0.82, "metal": 0.0, "coat": 0.0, "bump": 0.28, "pattern": "noise_stretched", "sheen": 0.75},
    "skin_sss": {"c1": (0.76, 0.54, 0.44, 1.0), "c2": (0.84, 0.62, 0.52, 1.0), "rough": 0.42, "metal": 0.0, "coat": 0.08, "bump": 0.06, "pattern": "noise_fine", "subsurface": 0.35},
    "car_paint": {"c1": (0.72, 0.04, 0.05, 1.0), "c2": (0.85, 0.08, 0.08, 1.0), "rough": 0.14, "metal": 0.55, "coat": 1.0, "bump": 0.01, "pattern": "noise_fine"},
    "carbon_fiber": {"c1": (0.04, 0.04, 0.05, 1.0), "c2": (0.12, 0.12, 0.14, 1.0), "rough": 0.26, "metal": 0.25, "coat": 0.85, "bump": 0.14, "pattern": "wave_weave"},
    "emissive_neon": {"c1": (0.12, 0.82, 1.0, 1.0), "c2": (0.24, 0.92, 1.0, 1.0), "rough": 0.15, "metal": 0.0, "coat": 0.4, "bump": 0.0, "pattern": "flat", "emission": 6.0},
}


_PRESET_ALIASES = {
    "brass": ("gold", {"c1": (0.76, 0.56, 0.22, 1.0), "c2": (0.88, 0.68, 0.30, 1.0), "rough": 0.22, "metal": 0.96}),
    "bronze": ("copper", {"c1": (0.48, 0.32, 0.16, 1.0), "c2": (0.62, 0.42, 0.22, 1.0), "rough": 0.28, "metal": 0.92}),
    "steel": ("brushed_metal", {"c1": (0.62, 0.65, 0.70, 1.0), "c2": (0.76, 0.78, 0.82, 1.0), "rough": 0.22, "metal": 0.96}),
    "iron": ("brushed_metal", {"c1": (0.28, 0.30, 0.33, 1.0), "c2": (0.38, 0.40, 0.44, 1.0), "rough": 0.42, "metal": 0.90}),
    "titanium": ("brushed_metal", {"c1": (0.55, 0.57, 0.60, 1.0), "c2": (0.68, 0.70, 0.73, 1.0), "rough": 0.24, "metal": 0.94}),
    "metal": ("brushed_metal", {}),
    "silver": ("chrome", {"c1": (0.86, 0.88, 0.91, 1.0), "c2": (0.94, 0.95, 0.97, 1.0), "rough": 0.10, "metal": 0.98}),
    "walnut": ("wood", {"c1": (0.16, 0.08, 0.03, 1.0), "c2": (0.32, 0.17, 0.07, 1.0), "rough": 0.34}),
    "oak": ("wood", {"c1": (0.34, 0.20, 0.09, 1.0), "c2": (0.52, 0.34, 0.16, 1.0), "rough": 0.40}),
    "pine": ("wood", {"c1": (0.52, 0.36, 0.18, 1.0), "c2": (0.68, 0.50, 0.28, 1.0), "rough": 0.45}),
    "mahogany": ("wood", {"c1": (0.22, 0.09, 0.05, 1.0), "c2": (0.34, 0.16, 0.09, 1.0), "rough": 0.28}),
    "ceramic": ("ceramic_glaze", {}),
    "porcelain": ("ceramic_glaze", {"c1": (0.93, 0.92, 0.89, 1.0), "c2": (0.97, 0.97, 0.95, 1.0), "rough": 0.08}),
    "plastic": ("matte_plastic", {}),
    "fur": ("fur_coat", {}),
    "feathers": ("fur_coat", {"rough": 0.76, "bump": 0.32}),
    "scales": ("leather", {"c1": (0.14, 0.34, 0.22, 1.0), "c2": (0.24, 0.50, 0.32, 1.0), "rough": 0.36, "coat": 0.28, "bump": 0.22}),
    "moss": ("foliage", {"c1": (0.12, 0.30, 0.08, 1.0), "c2": (0.22, 0.46, 0.14, 1.0), "rough": 0.85, "bump": 0.35}),
    "snow": ("ceramic_glaze", {"c1": (0.92, 0.95, 0.98, 1.0), "c2": (0.84, 0.90, 0.96, 1.0), "rough": 0.45, "coat": 0.15, "bump": 0.12}),
    "ice": ("frosted_glass", {"c1": (0.80, 0.92, 0.99, 1.0), "c2": (0.90, 0.97, 1.0, 1.0), "rough": 0.16}),
    "sand": ("concrete", {"c1": (0.76, 0.66, 0.48, 1.0), "c2": (0.84, 0.74, 0.56, 1.0), "rough": 0.86, "bump": 0.18}),
    "paper": ("fabric", {"c1": (0.90, 0.87, 0.80, 1.0), "c2": (0.84, 0.80, 0.72, 1.0), "rough": 0.76, "bump": 0.04}),
    "tinted_glass": ("glass", {}),
}


def set_procedural_material(
    obj,
    preset="matte_plastic",
    name=None,
    color=None,
    secondary_color=None,
    scale=6.0,
    roughness=None,
    metallic=None,
    coat=None,
    bump_strength=None,
    emission=None,
):
    """Creates a rich procedural PBR node-graph material with micro-surface variation and bump."""
    obj = _resolve_obj(obj)
    if not bpy or obj is None:
        return None
    if isinstance(obj, (list, tuple)):
        for item in obj:
            set_procedural_material(
                item, preset=preset, name=name, color=color, secondary_color=secondary_color,
                scale=scale, roughness=roughness, metallic=metallic, coat=coat,
                bump_strength=bump_strength, emission=emission,
            )
        return obj
    if isinstance(obj, dict):
        if isinstance(obj.get("objects"), (list, tuple)):
            set_procedural_material(
                obj["objects"], preset=preset, name=name, color=color, secondary_color=secondary_color,
                scale=scale, roughness=roughness, metallic=metallic, coat=coat,
                bump_strength=bump_strength, emission=emission,
            )
        return obj
    if getattr(obj, "type", None) and hasattr(obj, "get") and obj.get("_preserve_multi_mat"):
        return obj

    key = str(preset or "matte_plastic").lower().strip()
    alias = _PRESET_ALIASES.get(key)
    if alias is not None:
        base_key, overrides = alias
        spec = dict(_PROCEDURAL_PRESETS.get(base_key, _PROCEDURAL_PRESETS["matte_plastic"]))
        spec.update(overrides)
    else:
        spec = _PROCEDURAL_PRESETS.get(key, _PROCEDURAL_PRESETS["matte_plastic"])
    c1 = _rgba_tuple(color, spec["c1"]) if color is not None else spec["c1"]
    if secondary_color is not None:
        c2 = _rgba_tuple(secondary_color, spec["c2"])
    elif color is not None:
        c2 = (
            min(1.0, c1[0] * 1.24 + 0.03),
            min(1.0, c1[1] * 1.24 + 0.03),
            min(1.0, c1[2] * 1.24 + 0.03),
            c1[3],
        )
    else:
        c2 = spec["c2"]

    r_val = float(roughness if roughness is not None else spec["rough"])
    m_val = float(metallic if metallic is not None else spec["metal"])
    coat_val = float(coat if coat is not None else spec["coat"])
    bump_val = float(bump_strength if bump_strength is not None else spec["bump"])
    em_val = float(emission if emission is not None else spec.get("emission", 0.0))

    mat_name = name or f"{obj.name}_{preset}_Mat"
    mat = bpy.data.materials.new(name=mat_name)
    nt = _ensure_mat_nodes(mat)
    if nt is None:
        return set_material(obj, name=mat_name, color=c1, roughness=r_val, metallic=m_val, coat=coat_val)

    try:
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            return set_material(obj, name=mat_name, color=c1, roughness=r_val, metallic=m_val, coat=coat_val)

        if "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = c1
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = r_val
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = m_val
        if coat_val > 0.0 and "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat_val
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.04
        if spec.get("transmission", 0.0) > 0.0 and "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = float(spec["transmission"])
        if spec.get("ior") and "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = float(spec["ior"])
        if spec.get("subsurface", 0.0) > 0.0 and "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = float(spec["subsurface"])
        if spec.get("sheen", 0.0) > 0.0 and "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = float(spec["sheen"])
        if em_val > 0.0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = c1
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = em_val

        pattern = spec.get("pattern", "noise_fine")
        if pattern == "flat":
            return _assign_material(obj, mat)

        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        if pattern == "wave_wood":
            mapping.inputs["Scale"].default_value = (2.0, 6.0, 2.0)
        elif pattern == "noise_aniso":
            mapping.inputs["Scale"].default_value = (1.0, 28.0, 1.0)
        elif pattern == "noise_stretched":
            mapping.inputs["Scale"].default_value = (2.0, 10.0, 2.0)
        else:
            mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
        coord_out = tex_coord.outputs["Generated"] if pattern == "wave_wood" else tex_coord.outputs["Object"]
        nt.links.new(coord_out, mapping.inputs["Vector"])

        fac_out = None
        if pattern in ("wave_wood", "wave_marble", "wave_weave"):
            wave = nt.nodes.new("ShaderNodeTexWave")
            if pattern == "wave_wood":
                wave.wave_type = "RINGS"
                wave.rings_direction = "X"
                wave.inputs["Scale"].default_value = float(scale) * 0.55
                wave.inputs["Distortion"].default_value = 2.8
                wave.inputs["Detail"].default_value = 3.5
            elif pattern == "wave_marble":
                wave.wave_type = "BANDS"
                wave.inputs["Scale"].default_value = float(scale) * 0.4
                wave.inputs["Distortion"].default_value = 8.0
                wave.inputs["Detail"].default_value = 6.0
            else:
                wave.wave_type = "BANDS"
                wave.inputs["Scale"].default_value = float(scale) * 6.0
                wave.inputs["Distortion"].default_value = 0.4
            nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
            fac_out = wave.outputs["Fac"]
        elif pattern == "voronoi_leather":
            vor = nt.nodes.new("ShaderNodeTexVoronoi")
            vor.feature = "F1"
            vor.inputs["Scale"].default_value = float(scale) * 18.0
            nt.links.new(mapping.outputs["Vector"], vor.inputs["Vector"])
            fac_out = vor.outputs["Distance"]
        elif pattern == "brick":
            brick = nt.nodes.new("ShaderNodeTexBrick")
            brick.inputs["Scale"].default_value = float(scale) * 0.8
            brick.inputs["Color1"].default_value = c1
            brick.inputs["Color2"].default_value = c2
            brick.inputs["Mortar"].default_value = (0.62, 0.60, 0.56, 1.0)
            nt.links.new(mapping.outputs["Vector"], brick.inputs["Vector"])
            nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
            fac_out = brick.outputs["Fac"]
        else:
            noise = nt.nodes.new("ShaderNodeTexNoise")
            if pattern == "noise_craggy":
                noise.inputs["Scale"].default_value = float(scale) * 1.4
                noise.inputs["Detail"].default_value = 8.0
                noise.inputs["Roughness"].default_value = 0.65
            elif pattern == "noise_soft":
                noise.inputs["Scale"].default_value = float(scale) * 0.7
                noise.inputs["Detail"].default_value = 2.0
            else:
                noise.inputs["Scale"].default_value = float(scale) * 4.5
                noise.inputs["Detail"].default_value = 5.0
                noise.inputs["Roughness"].default_value = 0.55
            nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
            fac_out = noise.outputs["Fac"]

        if pattern != "brick" and fac_out is not None and "Base Color" in bsdf.inputs:
            ramp = nt.nodes.new("ShaderNodeValToRGB")
            ramp.color_ramp.elements[0].position = 0.22
            ramp.color_ramp.elements[0].color = c1
            ramp.color_ramp.elements[1].position = 0.82
            ramp.color_ramp.elements[1].color = c2
            nt.links.new(fac_out, ramp.inputs["Fac"])
            nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

        if fac_out is not None and "Roughness" in bsdf.inputs:
            r_map = nt.nodes.new("ShaderNodeMapRange")
            r_map.inputs["From Min"].default_value = 0.0
            r_map.inputs["From Max"].default_value = 1.0
            r_map.inputs["To Min"].default_value = max(0.02, r_val - 0.07)
            r_map.inputs["To Max"].default_value = min(0.98, r_val + 0.08)
            nt.links.new(fac_out, r_map.inputs["Value"])
            nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

        if bump_val > 0.001 and fac_out is not None and "Normal" in bsdf.inputs:
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = min(1.0, max(0.0, bump_val))
            bump.inputs["Distance"].default_value = 0.02
            nt.links.new(fac_out, bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        return _assign_material(obj, mat)
    except Exception:
        return set_material(obj, name=mat_name, color=c1, roughness=r_val, metallic=m_val, coat=coat_val)


def set_wood_material(
    obj,
    name="WoodMat",
    color_dark=(0.20, 0.10, 0.04, 1.0),
    color_light=(0.44, 0.24, 0.10, 1.0),
    roughness=0.36,
):
    """Creates a procedural wood-grain Principled BSDF shader for Blender 5.3."""
    return set_procedural_material(
        obj,
        preset="wood",
        name=name,
        color=color_dark,
        secondary_color=color_light,
        roughness=roughness,
    )


def _apply_transform_and_mat(obj, name, loc, rot, scale, color, roughness, metallic, emission=None):
    if name is not None:
        obj.name = name if isinstance(name, str) else str(name)
    if loc is not None:
        obj.location = loc
    if rot is not None:
        obj.rotation_euler = rot
    if scale is not None:
        obj.scale = scale
    if color is not None:
        set_material(obj, name=f"{obj.name}_Mat", color=color, roughness=roughness, metallic=metallic, emission=float(emission or 0.0))
    return obj


def _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=None):
    if material_preset and obj is not None:
        set_procedural_material(obj, preset=material_preset, color=color, roughness=roughness, metallic=metallic, emission=emission)
    return obj


def add_box(name="Box", loc=(0, 0, 0), scale=(1, 1, 1), size=None, rot=(0, 0, 0), color=None, material_preset=None, roughness=0.4, metallic=0.0, emission=None):
    if size is not None:
        if isinstance(size, (int, float)):
            scale = (float(size), float(size), float(size))
        elif isinstance(size, (tuple, list)) and len(size) == 3:
            scale = size
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, scale, None if material_preset else color, roughness, metallic, emission=emission)
    return _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)


def add_cylinder(name="Cylinder", loc=(0, 0, 0), radius=0.5, depth=1.0, rot=(0, 0, 0), vertices=32, color=None, material_preset=None, roughness=0.4, metallic=0.0, emission=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, None, None if material_preset else color, roughness, metallic, emission=emission)
    return _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)


def add_sphere(name="Sphere", loc=(0, 0, 0), radius=0.5, scale=(1, 1, 1), rot=(0, 0, 0), segments=32, color=None, material_preset=None, roughness=0.4, metallic=0.0, emission=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segments, ring_count=max(16, segments // 2), radius=radius, location=loc)
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, scale, None if material_preset else color, roughness, metallic, emission=emission)
    return _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)


def add_cone(name="Cone", loc=(0, 0, 0), radius1=0.5, radius2=0.0, depth=1.0, rot=(0, 0, 0), vertices=32, color=None, material_preset=None, roughness=0.4, metallic=0.0, emission=None):
    bpy.ops.mesh.primitive_cone_add(vertices=max(3, int(vertices)), radius1=radius1, radius2=radius2, depth=depth, location=loc)
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, None, None if material_preset else color, roughness, metallic, emission=emission)
    return _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)


def add_torus(name="Torus", loc=(0, 0, 0), major_radius=0.5, minor_radius=0.15, rot=(0, 0, 0), color=None, material_preset=None, roughness=0.4, metallic=0.0, emission=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=major_radius, minor_radius=minor_radius, location=loc)
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, None, None if material_preset else color, roughness, metallic, emission=emission)
    return _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)


def add_plane(name="Plane", loc=(0, 0, 0), size=10.0, scale=None, width=None, depth=None, rot=(0, 0, 0), color=None, material_preset=None, roughness=0.6, metallic=0.0, emission=None):
    if width is not None or depth is not None:
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc)
        scale = (float(width if width is not None else size), float(depth if depth is not None else size), 1.0)
    else:
        bpy.ops.mesh.primitive_plane_add(size=size, location=loc)
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, scale, None if material_preset else color, roughness, metallic, emission=emission)
    return _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)


def add_light(kind="AREA", loc=(3, -3, 5), energy=200.0, size=3.0, color=(1.0, 1.0, 1.0)):
    bpy.ops.object.light_add(type=kind, location=loc)
    obj = bpy.context.active_object
    obj.data.energy = float(energy)
    obj.data.color = (float(color[0]), float(color[1]), float(color[2]))
    if hasattr(obj.data, "size"):
        obj.data.size = float(size)
    return obj


def add_softbox_light(
    name="StudioSoftbox",
    loc=(0.0, 0.0, 4.0),
    target=(0.0, 0.0, 0.6),
    width=5.0,
    length=1.4,
    energy=450.0,
    color=(1.0, 0.98, 0.96),
):
    """Creates a rectangular studio softbox AREA light aimed at target for crisp car/product reflections."""
    if not bpy:
        return None
    bpy.ops.object.light_add(type="AREA", location=loc)
    obj = bpy.context.active_object
    obj.name = str(name)
    obj.data.energy = float(energy)
    obj.data.color = (float(color[0]), float(color[1]), float(color[2]))
    if hasattr(obj.data, "shape"):
        obj.data.shape = "RECTANGLE"
    if hasattr(obj.data, "size"):
        obj.data.size = float(width)
    if hasattr(obj.data, "size_y"):
        obj.data.size_y = float(length)
    if Vector is not None:
        direction = Vector((float(target[0]), float(target[1]), float(target[2]))) - obj.location
        if direction.length > 1e-6:
            obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def add_camera(loc=(5, -5, 4), look_at=(0, 0, 0.5)):
    bpy.ops.object.camera_add(location=loc)
    cam = bpy.context.active_object
    if Vector is not None:
        direction = Vector(look_at) - cam.location
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def smooth(obj):
    obj = _resolve_obj(obj)
    if not bpy or obj is None or obj.type != "MESH":
        return obj
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def add_bevel(obj, width=0.03, segments=3):
    obj = _resolve_obj(obj)
    if not bpy or obj is None:
        return obj
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = float(width)
    mod.segments = int(segments)
    return obj


def add_subsurf(obj, levels=2):
    obj = _resolve_obj(obj)
    if not bpy or obj is None:
        return obj
    mod = obj.modifiers.new(name="Subdivision", type="SUBSURF")
    mod.levels = int(levels)
    mod.render_levels = int(levels)
    return obj


def add_crease_edges(obj, angle_deg=35.0, crease=0.88):
    """Writes edge crease weights onto sharp edges (by dihedral angle) so Subsurf keeps crisp character lines."""
    obj = _resolve_obj(obj)
    if not bpy or not bmesh or obj is None or obj.type != "MESH" or obj.data is None:
        return obj
    try:
        threshold = math.radians(float(angle_deg))
        crease_val = max(0.0, min(1.0, float(crease)))
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        sharp_indices = []
        for e in bm.edges:
            if len(e.link_faces) == 2:
                try:
                    ang = e.calc_face_angle(0.0)
                except Exception:
                    ang = 0.0
                if ang >= threshold:
                    sharp_indices.append(e.index)
        bm.free()

        if not sharp_indices:
            return obj

        if hasattr(obj.data, "attributes"):
            attr = obj.data.attributes.get("crease_edge")
            if attr is None:
                attr = obj.data.attributes.new("crease_edge", "FLOAT", "EDGE")
            for idx in sharp_indices:
                if 0 <= idx < len(attr.data):
                    attr.data[idx].value = crease_val
        obj.data.update()
    except Exception:
        pass
    return obj


def add_hollow_cylinder(
    name="Cup",
    loc=(0, 0, 0),
    radius=0.5,
    depth=1.0,
    wall_thickness=0.06,
    rot=(0, 0, 0),
    vertices=48,
    color=None,
    material_preset=None,
    roughness=0.25,
    metallic=0.0,
    emission=None,
):
    """Creates a hollow open-top vessel (cup/mug/bowl/pot) using bmesh + Solidify."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    if bmesh is not None and obj is not None and obj.type == "MESH":
        try:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            top_faces = [f for f in bm.faces if f.normal.z > 0.9]
            if top_faces:
                bmesh.ops.delete(bm, geom=top_faces, context="FACES")
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
        except Exception:
            pass
    if obj is not None:
        mod = obj.modifiers.new(name="WallThickness", type="SOLIDIFY")
        mod.thickness = max(0.01, float(wall_thickness))
        mod.offset = -1.0
        if hasattr(mod, "use_even_offset"):
            mod.use_even_offset = True
    _apply_transform_and_mat(obj, name, loc, rot, None, None if material_preset else color, roughness, metallic, emission=emission)
    _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)
    smooth(obj)
    return obj


def add_tapered_cylinder(
    name="Trunk",
    loc=(0, 0, 0),
    radius_bottom=0.3,
    radius_top=0.15,
    radius1=None,
    radius2=None,
    depth=2.0,
    rot=(0, 0, 0),
    vertices=32,
    color=None,
    material_preset=None,
    roughness=0.7,
    metallic=0.0,
    emission=None,
):
    """Creates a tapered cylinder (tree trunk, limb, chimney, spire, leg)."""
    if radius1 is not None:
        radius_bottom = radius1
    if radius2 is not None:
        radius_top = radius2
    bpy.ops.mesh.primitive_cone_add(
        vertices=vertices,
        radius1=max(0.01, float(radius_bottom)),
        radius2=max(0.0, float(radius_top)),
        depth=max(0.01, float(depth)),
        location=loc,
    )
    obj = bpy.context.active_object
    _apply_transform_and_mat(obj, name, loc, rot, None, None if material_preset else color, roughness, metallic, emission=emission)
    _maybe_apply_preset(obj, material_preset, color, roughness, metallic, emission=emission)
    smooth(obj)
    return obj


def add_handle_arc(
    name="Handle",
    loc=(0.5, 0, 0.5),
    major_radius=0.35,
    minor_radius=0.06,
    arc_deg=200.0,
    rot=(0, 0, 0),
    color=None,
    roughness=0.25,
    metallic=0.0,
):
    """Builds a smooth C-shaped curved handle in the X-Z plane converted to a mesh."""
    if not bpy:
        return None
    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = 16
    curve_data.bevel_depth = max(0.005, float(minor_radius))
    curve_data.bevel_resolution = 8
    if hasattr(curve_data, "use_fill_caps"):
        curve_data.use_fill_caps = True

    spline = curve_data.splines.new(type="POLY")
    steps = 24
    spline.points.add(steps)
    half_rad = math.radians(max(20.0, min(350.0, float(arc_deg))) * 0.5)
    r_maj = max(0.02, float(major_radius))
    for i in range(steps + 1):
        ang = -half_rad + (2.0 * half_rad * i / steps)
        x = r_maj * math.cos(ang)
        z = r_maj * math.sin(ang)
        spline.points[i].co = (x, 0.0, z, 1.0)

    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    if rot is not None:
        obj.rotation_euler = rot

    try:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")
        obj = bpy.context.active_object or obj
    except Exception:
        pass

    _apply_transform_and_mat(obj, name, loc, rot, None, color, roughness, metallic)
    smooth(obj)
    return obj


# MARK: - Studio BMesh Geometry, Curve, Metaball & Modifier Helpers


def _finalize_bmesh_object(
    bm,
    name: str,
    loc=(0, 0, 0),
    rot=(0, 0, 0),
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
    is_smooth=True,
):
    if not bpy:
        return None
    name = name if isinstance(name, str) else "MeshObj"
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if loc is not None:
        obj.location = loc
    if rot is not None:
        obj.rotation_euler = rot
    if material_preset:
        set_procedural_material(obj, preset=material_preset, color=color, roughness=roughness, metallic=metallic, emission=emission)
    elif color is not None:
        set_material(
            obj,
            name=f"{name}_Mat",
            color=color,
            roughness=0.35 if roughness is None else roughness,
            metallic=0.0 if metallic is None else metallic,
            emission=float(emission or 0.0),
        )
    if is_smooth:
        smooth(obj)
    return obj


def make_lathe(
    name="LatheObj",
    profile_rz=None,
    loc=(0, 0, 0),
    rot=(0, 0, 0),
    segments=64,
    close_caps=True,
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
):
    """Revolves a 2D (radius, z) profile around the local Z axis into a smooth manifold mesh."""
    if not bpy or not bmesh:
        return None
    pts = list(profile_rz or [(0.0, 0.0), (0.35, 0.0), (0.42, 0.4), (0.28, 0.8), (0.32, 1.0)])
    if len(pts) < 2:
        raise ValueError("make_lathe requires at least 2 (r, z) points")

    bm = bmesh.new()
    rz_pts = [
        (
            max(0.0, float(math.hypot(p[0], p[1]) if len(p) >= 3 else p[0])),
            float(p[2] if len(p) >= 3 else p[1]),
        )
        for p in pts
    ]
    verts = [bm.verts.new((r, 0.0, z)) for r, z in rz_pts]
    for i in range(len(verts) - 1):
        bm.edges.new((verts[i], verts[i + 1]))

    geom = list(bm.verts) + list(bm.edges)
    bmesh.ops.spin(
        bm,
        geom=geom,
        cent=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        angle=math.pi * 2.0,
        steps=max(12, int(segments)),
        use_merge=True,
    )
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
    if close_caps:
        boundary_edges = [e for e in bm.edges if e.is_boundary]
        if boundary_edges:
            try:
                bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=0)
            except Exception:
                pass
    return _finalize_bmesh_object(
        bm, name, loc=loc, rot=rot, color=color,
        material_preset=material_preset, roughness=roughness, metallic=metallic, emission=emission, is_smooth=True,
    )


def make_loft(
    name="LoftObj",
    sections=None,
    loc=(0, 0, 0),
    rot=(0, 0, 0),
    cap_start=True,
    cap_end=True,
    closed_u=True,
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
):
    """Lofts a smooth quad mesh through a list of 3D cross-section vertex rings."""
    if not bpy or not bmesh:
        return None
    secs = list(sections or [])
    if (
        len(secs) >= 2
        and isinstance(secs[0], (list, tuple))
        and len(secs[0]) == 2
        and isinstance(secs[0][0], (int, float))
    ):
        return make_lathe(
            name=name,
            profile_rz=secs,
            loc=loc,
            rot=rot,
            color=color,
            material_preset=material_preset,
            roughness=roughness,
            metallic=metallic,
            emission=emission,
        )
    if len(secs) < 2 or len(secs[0]) < 3:
        raise ValueError("make_loft requires >=2 sections with >=3 points each")
    n_u = len(secs[0])
    centroids = []
    for s in secs:
        if len(s) != n_u:
            raise ValueError("All loft sections must have the same number of points")
        cx = sum(float(p[0]) for p in s) / float(n_u)
        cy = sum(float(p[1]) for p in s) / float(n_u)
        cz = sum(float(p[2]) for p in s) / float(n_u)
        centroids.append((cx, cy, cz))
    span_x = max(c[0] for c in centroids) - min(c[0] for c in centroids)
    span_y = max(c[1] for c in centroids) - min(c[1] for c in centroids)
    span_z = max(c[2] for c in centroids) - min(c[2] for c in centroids)
    if max(span_x, span_y, span_z) < 0.02:
        raise ValueError(
            "make_loft() sections are collapsed/coplanar (zero span along the loft axis — e.g. all stations at y=0). "
            "Each station must advance along the loft axis, such as y = -2.2 + 4.4 * (i / (N - 1))."
        )

    bm = bmesh.new()
    rings = [[bm.verts.new((float(p[0]), float(p[1]), float(p[2]))) for p in sec] for sec in secs]
    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        u_limit = n_u if closed_u else (n_u - 1)
        for u in range(u_limit):
            u_next = (u + 1) % n_u
            try:
                bm.faces.new((r0[u], r0[u_next], r1[u_next], r1[u]))
            except ValueError:
                pass
    if cap_start and len(rings[0]) >= 3:
        try:
            bm.faces.new(list(reversed(rings[0])))
        except ValueError:
            pass
    if cap_end and len(rings[-1]) >= 3:
        try:
            bm.faces.new(list(rings[-1]))
        except ValueError:
            pass
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
    return _finalize_bmesh_object(
        bm, name, loc=loc, rot=rot, color=color,
        material_preset=material_preset, roughness=roughness, metallic=metallic, emission=emission, is_smooth=True,
    )


def make_tube_along_curve(
    name="TubeCurve",
    points=None,
    radius=0.05,
    thickness=None,
    radii=None,
    resolution=16,
    bevel_res=8,
    smooth_spline=True,
    fill_caps=True,
    loc=(0, 0, 0),
    rot=(0, 0, 0),
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
):
    """Builds a smooth tapered tube along arbitrary 3D points and converts it to a clean mesh."""
    if not bpy:
        return None
    name = name if isinstance(name, str) else "TubeCurve"
    if thickness is not None:
        radius = float(thickness)
    raw_pts = list(points or [(0, 0, 0), (0, 0, 0.5), (0.3, 0, 1.0)])
    pts = [
        (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)
        for p in raw_pts
    ]
    if len(pts) < 2:
        raise ValueError("make_tube_along_curve requires at least 2 points")

    curve_data = bpy.data.curves.new(name=f"{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = max(4, int(resolution))
    curve_data.bevel_depth = max(0.002, float(radius))
    curve_data.bevel_resolution = max(2, int(bevel_res))
    if hasattr(curve_data, "use_fill_caps"):
        curve_data.use_fill_caps = bool(fill_caps)

    spline_type = "NURBS" if (smooth_spline and len(pts) >= 3) else "POLY"
    spline = curve_data.splines.new(type=spline_type)
    spline.points.add(len(pts) - 1)
    for i, pt in enumerate(pts):
        spline.points[i].co = (float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
        if radii is not None and i < len(radii):
            spline.points[i].radius = max(0.01, float(radii[i]) / max(0.002, float(radius)))
    if spline_type == "NURBS":
        spline.use_endpoint_u = True
        spline.order_u = min(4, len(pts))

    curve_obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(curve_obj)
    curve_obj.location = loc
    if rot is not None:
        curve_obj.rotation_euler = rot

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = curve_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(eval_obj)
    bpy.data.objects.remove(curve_obj, do_unlink=True)
    bpy.data.curves.remove(curve_data)

    mesh.name = f"{name}_Mesh"
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    if rot is not None:
        obj.rotation_euler = rot

    if material_preset:
        set_procedural_material(obj, preset=material_preset, color=color, roughness=roughness, metallic=metallic, emission=emission)
    elif color is not None:
        set_material(
            obj,
            name=f"{name}_Mat",
            color=color,
            roughness=0.35 if roughness is None else roughness,
            metallic=0.0 if metallic is None else metallic,
            emission=float(emission or 0.0),
        )
    smooth(obj)
    return obj


def make_extruded_profile(
    name="ExtrudedProfile",
    points_xy=None,
    depth=0.2,
    loc=(0, 0, 0),
    rot=(0, 0, 0),
    bevel_width=0.01,
    bevel_segments=3,
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
):
    """Extrudes a 2D polygon profile along +Z with optional beveled edges."""
    if not bpy or not bmesh:
        return None
    pts = list(points_xy or [(-0.4, -0.2), (0.4, -0.2), (0.5, 0.2), (-0.5, 0.2)])
    if len(pts) < 3:
        raise ValueError("make_extruded_profile requires at least 3 2D points")

    bm = bmesh.new()
    verts = [bm.verts.new((float(p[0]), float(p[1]), 0.0)) for p in pts]
    face = bm.faces.new(verts)
    ret = bmesh.ops.extrude_face_region(bm, geom=[face])
    extruded_verts = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=extruded_verts, vec=(0.0, 0.0, float(depth)))

    obj = _finalize_bmesh_object(
        bm, name, loc=loc, rot=rot, color=color,
        material_preset=material_preset, roughness=roughness, metallic=metallic, emission=emission, is_smooth=False,
    )
    if obj and bevel_width and float(bevel_width) > 0:
        add_bevel(obj, width=float(bevel_width), segments=int(bevel_segments))
    return obj


def _build_capsule_bmesh(bm, r: float, sx: float, sy: float, sz: float, p0=None, p1=None):
    """Creates a clean UV-capsule aligned to (p0->p1) or along the longest scale axis."""
    if p0 is not None and p1 is not None and Vector is not None:
        v0 = Vector((float(p0[0]), float(p0[1]), float(p0[2])))
        v1 = Vector((float(p1[0]), float(p1[1]), float(p1[2])))
        seg = v1 - v0
        half_len = max(0.0, seg.length * 0.5)
        cross_rx = cross_ry = max(0.01, float(r))
        mid = (v0 + v1) * 0.5
        q = Vector((0.0, 0.0, 1.0)).rotation_difference(seg.normalized()) if seg.length > 1e-5 else None
        rot_mat = q.to_matrix().to_4x4() if q is not None else Matrix.Identity(4)
        offset_mat = Matrix.Translation(mid) @ rot_mat
    else:
        ext = [max(0.01, r * sx), max(0.01, r * sy), max(0.01, r * sz)]
        axis = max(range(3), key=lambda k: ext[k])
        half_len = max(0.0, ext[axis] - min(ext[(axis + 1) % 3], ext[(axis + 2) % 3]) * 0.4)
        other = [ext[i] for i in range(3) if i != axis]
        cross_rx, cross_ry = other[0], other[1]
        if axis == 0:
            rot_mat = Euler((0.0, math.pi * 0.5, 0.0)).to_matrix().to_4x4()
        elif axis == 1:
            rot_mat = Euler((-math.pi * 0.5, 0.0, 0.0)).to_matrix().to_4x4()
        else:
            rot_mat = Matrix.Identity(4)
        offset_mat = rot_mat

    rings = []
    segs = 20
    cap_rings = 6
    # Bottom hemisphere -> cylinder waist -> top hemisphere along local Z
    z_profile = []
    for i in range(cap_rings):
        ang = -math.pi * 0.5 + (math.pi * 0.5) * (i / float(cap_rings))
        rr = max(1e-4, math.cos(ang))
        zz = -half_len + min(cross_rx, cross_ry) * math.sin(ang)
        z_profile.append((rr, zz))
    if half_len > 1e-4:
        z_profile.append((1.0, 0.0))
    for i in range(cap_rings + 1):
        ang = (math.pi * 0.5) * (i / float(cap_rings))
        rr = max(1e-4, math.cos(ang))
        zz = half_len + min(cross_rx, cross_ry) * math.sin(ang)
        z_profile.append((rr, zz))

    for rr, zz in z_profile:
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * (s / float(segs))
            pt = Vector((cross_rx * rr * math.cos(a), cross_ry * rr * math.sin(a), zz))
            pt = offset_mat @ pt
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    for r_i in range(len(rings) - 1):
        r0 = rings[r_i]
        r1 = rings[r_i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            try:
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            except ValueError:
                pass
    bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)


def make_metaball_organic(
    name="OrganicMesh",
    blobs=None,
    resolution=0.04,
    threshold=0.6,
    loc=(0, 0, 0),
    rot=(0, 0, 0),
    smooth_iters=2,
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
):
    """
    Creates a smooth sculpted organic mesh by fusing 3D ellipsoids/capsules via voxel remesh + Laplacian smoothing.
    Each blob dict: {'type': 'BALL'|'CAPSULE'|'ELLIPSOID', 'co': (x,y,z), 'radius': 0.3,
                     'size_x': 1.0, 'size_y': 1.0, 'size_z': 1.0, 'rot': (rx,ry,rz),
                     'p0': (x,y,z), 'p1': (x,y,z), 'negative': False}
    Uses intuitive exact radii (`radius * size_x/y/z`) so ellipsoids & capsules never distort.
    """
    if not bpy or not bmesh or Vector is None:
        return None
    blob_list = list(blobs or [{"type": "BALL", "co": (0, 0, 0.4), "radius": 0.4}])
    pos_blobs = [b for b in blob_list if not bool(b.get("negative", False))]
    neg_blobs = [b for b in blob_list if bool(b.get("negative", False))]
    if not pos_blobs:
        pos_blobs = [{"type": "BALL", "co": (0, 0, 0.4), "radius": 0.3}]

    def _blobs_to_mesh_obj(specs, obj_name: str):
        bm_all = bmesh.new()
        min_dim = 10.0
        for spec in specs:
            btype = str(spec.get("type", "BALL")).upper()
            r = max(0.015, float(spec.get("radius", 0.3)))
            sx = max(0.05, float(spec.get("size_x", 1.0)))
            sy = max(0.05, float(spec.get("size_y", 1.0)))
            sz = max(0.05, float(spec.get("size_z", 1.0)))
            co = spec.get("co", (0.0, 0.0, 0.0))
            b_rot = spec.get("rot")
            min_dim = min(min_dim, r * sx, r * sy, r * sz)

            bm_part = bmesh.new()
            if btype == "CAPSULE":
                _build_capsule_bmesh(bm_part, r, sx, sy, sz, p0=spec.get("p0"), p1=spec.get("p1"))
            else:
                bmesh.ops.create_icosphere(bm_part, subdivisions=3, radius=1.0)
                for v in bm_part.verts:
                    v.co.x *= r * sx
                    v.co.y *= r * sy
                    v.co.z *= r * sz

            if b_rot is not None:
                rm = Euler((float(b_rot[0]), float(b_rot[1]), float(b_rot[2]))).to_matrix().to_4x4()
                bmesh.ops.transform(bm_part, matrix=rm, verts=list(bm_part.verts))
            if not (btype == "CAPSULE" and spec.get("p0") is not None and spec.get("p1") is not None):
                tm = Matrix.Translation((float(co[0]), float(co[1]), float(co[2])))
                bmesh.ops.transform(bm_part, matrix=tm, verts=list(bm_part.verts))

            tmp_me = bpy.data.meshes.new(f"_{obj_name}_part")
            bm_part.to_mesh(tmp_me)
            bm_part.free()
            bm_all.from_mesh(tmp_me)
            bpy.data.meshes.remove(tmp_me)

        bmesh.ops.recalc_face_normals(bm_all, faces=list(bm_all.faces))
        raw_me = bpy.data.meshes.new(f"_{obj_name}_raw")
        bm_all.to_mesh(raw_me)
        bm_all.free()
        raw_obj = bpy.data.objects.new(f"_{obj_name}_raw_obj", raw_me)
        bpy.context.collection.objects.link(raw_obj)
        return raw_obj, min_dim

    raw_obj, min_dim = _blobs_to_mesh_obj(pos_blobs, name)
    raw_me = raw_obj.data
    # Adaptive voxel size so small anatomical features never disappear
    vox = max(0.010, min(float(resolution), max(0.012, min_dim * 0.35)))
    rem = raw_obj.modifiers.new(name="OrganicFuse", type="REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = vox
    rem.use_smooth_shade = True

    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = raw_obj.evaluated_get(depsgraph)
    mesh = bpy.data.meshes.new_from_object(eval_obj)
    mesh.name = f"{name}_Mesh"
    bpy.data.objects.remove(raw_obj, do_unlink=True)
    if raw_me is not None and raw_me != mesh and raw_me.users == 0:
        bpy.data.meshes.remove(raw_me)

    if len(mesh.vertices) == 0:
        # Fallback if voxel remesh returned empty on ultra-tiny inputs
        bpy.data.meshes.remove(mesh)
        raw_obj, _ = _blobs_to_mesh_obj(pos_blobs, name)
        mesh = raw_obj.data.copy()
        mesh.name = f"{name}_Mesh"
        old_me = raw_obj.data
        bpy.data.objects.remove(raw_obj, do_unlink=True)
        if old_me is not None and old_me.users == 0:
            bpy.data.meshes.remove(old_me)

    n_smooth = max(3, int(smooth_iters) + 2)
    if bmesh and len(mesh.vertices) > 0:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        for _ in range(n_smooth):
            bmesh.ops.smooth_vert(bm, verts=list(bm.verts), factor=0.55, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        bm.free()

    mesh.name = f"{name}_Mesh"
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    if neg_blobs:
        try:
            neg_obj, _ = _blobs_to_mesh_obj(neg_blobs, f"{name}_Cut")
            bool_op(obj, neg_obj, operation="DIFFERENCE", apply_mod=True, hide_cutter=True)
            bpy.data.objects.remove(neg_obj, do_unlink=True)
        except Exception:
            pass

    obj.location = loc
    if rot is not None:
        obj.rotation_euler = rot

    if material_preset:
        set_procedural_material(obj, preset=material_preset, color=color, roughness=roughness, metallic=metallic, emission=emission)
    elif color is not None:
        set_material(
            obj,
            name=f"{name}_Mat",
            color=color,
            roughness=0.55 if roughness is None else roughness,
            metallic=0.0 if metallic is None else metallic,
            emission=float(emission or 0.0),
        )
    smooth(obj)
    return obj


def add_strut(
    name="Strut",
    p0=(0, 0, 0),
    p1=(0, 0, 1),
    r0=0.05,
    r1=None,
    vertices=24,
    color=None,
    material_preset=None,
    roughness=None,
    metallic=None,
    emission=None,
):
    """Creates a tapered cylindrical strut connecting exact 3D endpoints p0 and p1 with zero Euler guesswork."""
    if not bpy or Vector is None:
        return None
    v0 = Vector((float(p0[0]), float(p0[1]), float(p0[2])))
    v1 = Vector((float(p1[0]), float(p1[1]), float(p1[2])))
    seg = v1 - v0
    length = max(1e-3, float(seg.length))
    mid = (v0 + v1) * 0.5
    q = Vector((0.0, 0.0, 1.0)).rotation_difference(seg.normalized())
    rot_eul = q.to_euler()
    top_r = float(r1 if r1 is not None else r0)
    obj = add_tapered_cylinder(
        name=name,
        loc=(mid.x, mid.y, mid.z),
        radius_bottom=max(0.002, float(r0)),
        radius_top=max(0.0, top_r),
        depth=length,
        rot=rot_eul,
        vertices=max(8, int(vertices)),
        color=None if material_preset else color,
        roughness=0.4 if roughness is None else roughness,
        metallic=0.0 if metallic is None else metallic,
        emission=emission,
    )
    if obj and material_preset:
        set_procedural_material(obj, preset=material_preset, color=color, roughness=roughness, metallic=metallic, emission=emission)
    return obj


def make_truncated_icosahedron(
    name="SoccerBall",
    loc=(0, 0, 0.5),
    radius=0.5,
    seam_inset=0.014,
    pent_color=(0.04, 0.04, 0.05),
    hex_color=(0.94, 0.94, 0.91),
    seam_color=(0.08, 0.08, 0.09),
):
    """
    Creates a geometrically exact 32-panel truncated icosahedron soccer ball
    (12 black pentagons + 20 white hexagons) with recessed stitched seams and leather PBR.
    """
    if not bpy or not bmesh:
        return None
    r = max(0.05, float(radius))
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=0, radius=1.0)
    bmesh.ops.bevel(
        bm,
        geom=list(bm.verts),
        offset=33.3333,
        offset_type="PERCENT",
        affect="VERTICES",
        clamp_overlap=True,
    )
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)

    for v in bm.verts:
        if v.co.length > 1e-6:
            v.co = v.co.normalized() * r

    # Inset each panel cleanly to form recessed stitched seams
    panel_faces = list(bm.faces)
    bmesh.ops.inset_individual(
        bm,
        faces=panel_faces,
        thickness=max(0.002, float(seam_inset) * r * 1.8),
        depth=max(0.002, float(seam_inset) * r * 1.5),
        use_even_offset=True,
    )
    poly_mats = []
    for f in bm.faces:
        n_v = len(f.verts)
        if n_v == 5:
            m_i = 0
        elif n_v == 6:
            m_i = 1
        else:
            m_i = 2
        f.material_index = m_i
        poly_mats.append(m_i)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name=f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc

    m_pent = set_procedural_material(obj, preset="leather", name=f"{name}_PentMat", color=pent_color, roughness=0.38)
    m_hex = set_procedural_material(obj, preset="leather", name=f"{name}_HexMat", color=hex_color, roughness=0.34)
    m_seam = set_material(obj, name=f"{name}_SeamMat", color=seam_color, roughness=0.72)
    obj.data.materials.clear()
    for m in (m_pent, m_hex, m_seam):
        if m is not None:
            obj.data.materials.append(m)
    # Restore material indices AFTER materials.clear(), which resets polygon material_index to 0
    for poly, m_i in zip(obj.data.polygons, poly_mats):
        poly.material_index = m_i

    add_subsurf(obj, levels=2)
    cast = obj.modifiers.new(name="SphericalInflation", type="CAST")
    cast.cast_type = "SPHERE"
    cast.factor = 0.42
    cast.radius = r
    smooth(obj)
    return obj


def make_american_football(
    name="AmericanFootball",
    loc=(0, 0, 0.28),
    length=0.92,
    radius=0.28,
    color=(0.34, 0.14, 0.06),
    stripe_color=(0.94, 0.94, 0.92),
):
    """Creates a prolate leather American football with 4 panel seams, end stripes, and raised laces."""
    if not bpy or not bmesh:
        return None
    half_l = max(0.1, float(length) * 0.5)
    rad = max(0.05, float(radius))
    objs = []

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=1.0)
    for v in bm.verts:
        # Rotate so major axis is along X
        x_u = max(-1.0, min(1.0, v.co.z))
        profile = max(0.02, (1.0 - abs(x_u) ** 1.95) ** 0.58)
        ang = math.atan2(v.co.y, v.co.x)
        # Subtle 4-panel seam indentation every 90 deg
        seam_dip = 0.975 if min(abs((ang % (math.pi * 0.5))), abs((math.pi * 0.5) - (ang % (math.pi * 0.5)))) < 0.08 else 1.0
        v.co.x = x_u * half_l
        v.co.y = math.cos(ang) * rad * profile * seam_dip
        v.co.z = math.sin(ang) * rad * profile * seam_dip

    poly_mats = []
    for f in bm.faces:
        cx = abs(f.calc_center_median().x)
        m_i = 1 if (0.52 * half_l <= cx <= 0.64 * half_l) else 0
        f.material_index = m_i
        poly_mats.append(m_i)

    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    mesh = bpy.data.meshes.new(name=f"{name}_BodyMesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    body = bpy.data.objects.new(f"{name}_Body", mesh)
    bpy.context.collection.objects.link(body)
    body.location = loc
    m_leather = set_procedural_material(body, preset="leather", name=f"{name}_LeatherMat", color=color, roughness=0.42)
    m_stripe = set_material(body, name=f"{name}_StripeMat", color=stripe_color, roughness=0.45)
    body.data.materials.clear()
    for m in (m_leather, m_stripe):
        if m is not None:
            body.data.materials.append(m)
    for poly, m_i in zip(body.data.polygons, poly_mats):
        poly.material_index = m_i
    smooth(body)
    objs.append(body)

    # Raised central lace spine + 8 stitched cross laces along top (+Z)
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    spine_pts = []
    for i in range(11):
        t = -0.34 + 0.68 * (i / 10.0)
        x_u = t
        prof = (1.0 - abs(x_u) ** 1.95) ** 0.58
        spine_pts.append((bx + x_u * half_l, by, bz + rad * prof + 0.008))
    spine = make_tube_along_curve(
        name=f"{name}_LaceSpine",
        points=spine_pts,
        radius=0.012 * (rad / 0.28),
        color=stripe_color,
        roughness=0.55,
    )
    objs.append(spine)
    for idx in range(8):
        x_u = -0.28 + 0.56 * (idx / 7.0)
        prof = (1.0 - abs(x_u) ** 1.95) ** 0.58
        z_top = bz + rad * prof + 0.012
        w = 0.055 * (rad / 0.28)
        lace = make_tube_along_curve(
            name=f"{name}_CrossLace{idx + 1}",
            points=[(bx + x_u * half_l, by - w, z_top - 0.008), (bx + x_u * half_l, by, z_top + 0.006), (bx + x_u * half_l, by + w, z_top - 0.008)],
            radius=0.009 * (rad / 0.28),
            color=stripe_color,
            roughness=0.55,
        )
        objs.append(lace)

    return {"objects": objs, "top_z": round(bz + rad + 0.02, 4), "center": [bx, by, bz]}


def make_wheel_assembly(
    name="Wheel",
    loc=(0.0, 0.0, 0.34),
    radius=0.34,
    width=0.25,
    spokes=5,
    axis="X",
    side=1,
    rim_color=(0.76, 0.78, 0.82),
    caliper_color=(0.82, 0.06, 0.05),
):
    """Builds a high-detail automotive wheel (lathed tire, stepped alloy rim, twin-Y spokes, rotor, caliper)."""
    if not bpy:
        return []
    cx, cy, cz = float(loc[0]), float(loc[1]), float(loc[2])
    r = max(0.08, float(radius))
    w = max(0.06, float(width))
    hw = w * 0.5
    r_rim = r * 0.64
    r_inner = r_rim * 0.90
    s_dir = 1.0 if int(side) >= 0 else -1.0
    ax = str(axis or "X").upper()

    rot_wheel = (0.0, math.radians(90.0), 0.0) if ax == "X" else (math.radians(90.0), 0.0, 0.0)

    def _to_world(lx, ly, lz):
        # Local Z points outward along s_dir * +axis; X/Y lie in the wheel plane
        if ax == "X":
            return (cx + lz * s_dir, cy + ly, cz + lx)
        return (cx + lx, cy + lz * s_dir, cz + ly)

    objs = []

    # 1. Rounded-shoulder rubber tire (profile in (r, z) around local Z)
    tire_prof = [
        (r_rim * 0.96, -hw * 0.84),
        (r * 0.88, -hw * 0.98),
        (r * 0.98, -hw * 0.82),
        (r, -hw * 0.35),
        (r, hw * 0.35),
        (r * 0.98, hw * 0.82),
        (r * 0.88, hw * 0.98),
        (r_rim * 0.96, hw * 0.84),
        (r_rim * 0.90, hw * 0.55),
        (r_rim * 0.90, -hw * 0.55),
    ]
    tire = make_lathe(
        name=f"{name}_Tire",
        profile_rz=tire_prof,
        loc=loc,
        rot=rot_wheel,
        segments=48,
        close_caps=False,
        material_preset="rubber",
        color=(0.04, 0.04, 0.045),
    )
    add_bevel(tire, width=0.004, segments=2)
    objs.append(tire)

    # 2. Stepped alloy outer rim barrel + inner lip (hollow ring barrel)
    barrel_prof = [
        (r_rim, -hw * 0.80),
        (r_rim * 1.02, -hw * 0.84),
        (r_rim * 1.02, hw * 0.84),
        (r_rim, hw * 0.80),
        (r_inner, hw * 0.72),
        (r_inner, hw * 0.38),
        (r_rim * 0.93, hw * 0.20),
        (r_rim * 0.93, -hw * 0.65),
        (r_inner, -hw * 0.72),
    ]
    barrel = make_lathe(
        name=f"{name}_RimBarrel",
        profile_rz=barrel_prof,
        loc=loc,
        rot=rot_wheel,
        segments=48,
        close_caps=False,
        material_preset="brushed_metal",
        color=rim_color,
    )
    objs.append(barrel)

    # 3. Center hub + chrome center cap facing outward
    hub_center = _to_world(0.0, 0.0, hw * 0.36)
    hub = add_cylinder(
        name=f"{name}_Hub",
        loc=hub_center,
        radius=r_rim * 0.28,
        depth=hw * 0.50,
        rot=rot_wheel,
        vertices=24,
        color=rim_color,
        roughness=0.22,
        metallic=0.92,
    )
    set_procedural_material(hub, preset="brushed_metal", color=rim_color)
    objs.append(hub)

    cap_center = _to_world(0.0, 0.0, hw * 0.62)
    cap = add_cylinder(
        name=f"{name}_CenterCap",
        loc=cap_center,
        radius=r_rim * 0.14,
        depth=hw * 0.14,
        rot=rot_wheel,
        vertices=24,
        color=(0.88, 0.88, 0.90),
        roughness=0.10,
        metallic=0.98,
    )
    set_procedural_material(cap, preset="chrome")
    objs.append(cap)

    # 4. Twin-Y metallic spokes from center hub to outer barrel
    n_spokes = max(3, int(spokes))
    split_rad = math.radians(11.0)
    spoke_r = max(0.008, r * 0.036)
    z_hub = hw * 0.42
    z_outer = hw * 0.58
    for i in range(n_spokes):
        base_a = 2.0 * math.pi * i / n_spokes
        p_hub = _to_world(math.cos(base_a) * (r_rim * 0.18), math.sin(base_a) * (r_rim * 0.18), z_hub)
        for j, delta in enumerate((-split_rad, split_rad)):
            ang_out = base_a + delta
            p_out = _to_world(math.cos(ang_out) * (r_inner * 0.96), math.sin(ang_out) * (r_inner * 0.96), z_outer)
            sp = add_strut(
                name=f"{name}_Spoke_{i + 1}_{j + 1}",
                p0=p_hub,
                p1=p_out,
                r0=spoke_r,
                r1=spoke_r * 0.82,
                vertices=12,
                color=rim_color,
                material_preset="brushed_metal",
            )
            objs.append(sp)

    # 5. Recessed steel brake rotor disc
    rotor_center = _to_world(0.0, 0.0, hw * 0.05)
    rotor = add_cylinder(
        name=f"{name}_BrakeRotor",
        loc=rotor_center,
        radius=r_rim * 0.78,
        depth=max(0.014, w * 0.08),
        rot=rot_wheel,
        vertices=36,
        color=(0.55, 0.57, 0.60),
        roughness=0.28,
        metallic=0.95,
    )
    set_procedural_material(rotor, preset="steel")
    objs.append(rotor)

    # 6. Painted brake caliper tucked on rear/upper rotor quadrant
    cal_world = _to_world(r_rim * 0.35, r_rim * 0.56, hw * 0.08)
    cal_scale = (r * 0.24, r * 0.34, max(0.04, w * 0.24)) if ax == "Y" else (max(0.04, w * 0.24), r * 0.34, r * 0.24)
    caliper = add_box(
        name=f"{name}_Caliper",
        loc=cal_world,
        scale=cal_scale,
        color=caliper_color,
        roughness=0.18,
        metallic=0.6,
    )
    add_bevel(caliper, width=min(cal_scale) * 0.14, segments=2)
    set_procedural_material(caliper, preset="car_paint", color=caliper_color)
    objs.append(caliper)

    wheel_obj = None
    try:
        wheel_obj = join_objects(objs, name=name)
    except Exception:
        wheel_obj = objs[0] if objs else None
    if wheel_obj is not None:
        try:
            wheel_obj["_preserve_multi_mat"] = True
        except Exception:
            pass
    return wheel_obj


def bool_op(target, cutter, operation="DIFFERENCE", apply_mod=True, hide_cutter=True):
    """Applies a Boolean modifier (DIFFERENCE, UNION, INTERSECT) safely."""
    if not bpy or target is None or cutter is None:
        return target
    mod = target.modifiers.new(name=f"Bool_{operation}", type="BOOLEAN")
    mod.operation = str(operation).upper()
    mod.object = cutter
    if hasattr(mod, "solver"):
        mod.solver = "EXACT"
    if apply_mod:
        try:
            bpy.context.view_layer.update()
            bpy.ops.object.select_all(action="DESELECT")
            target.select_set(True)
            bpy.context.view_layer.objects.active = target
            bpy.ops.object.modifier_apply(modifier=mod.name)
            if hide_cutter:
                bpy.data.objects.remove(cutter, do_unlink=True)
        except Exception:
            if hide_cutter:
                cutter.hide_set(True)
                cutter.hide_render = True
    elif hide_cutter:
        cutter.hide_set(True)
        cutter.hide_render = True
    return target


def mirror_x(obj, merge=True, clipping=True):
    if not bpy or obj is None:
        return obj
    mod = obj.modifiers.new(name="MirrorX", type="MIRROR")
    mod.use_axis[0] = True
    mod.use_axis[1] = False
    mod.use_axis[2] = False
    mod.use_clip = bool(clipping)
    mod.use_mirror_merge = bool(merge)
    return obj


def add_solidify(obj, thickness=0.03, offset=-1.0):
    if not bpy or obj is None:
        return obj
    mod = obj.modifiers.new(name="Solidify", type="SOLIDIFY")
    mod.thickness = float(thickness)
    mod.offset = float(offset)
    if hasattr(mod, "use_even_offset"):
        mod.use_even_offset = True
    return obj


def add_array(obj, count=4, offset=(1.0, 0.0, 0.0)):
    if not bpy or obj is None:
        return obj
    mod = obj.modifiers.new(name="Array", type="ARRAY")
    mod.count = max(1, int(count))
    mod.use_relative_offset = False
    mod.use_constant_offset = True
    mod.constant_offset_displace = (float(offset[0]), float(offset[1]), float(offset[2]))
    return obj


def add_voxel_remesh(obj, voxel_size=0.02, smooth_iters=1):
    if not bpy or obj is None or obj.type != "MESH":
        return obj
    mod = obj.modifiers.new(name="VoxelRemesh", type="REMESH")
    mod.mode = "VOXEL"
    mod.voxel_size = max(0.004, float(voxel_size))
    mod.use_smooth_shade = True
    try:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception:
        pass
    if bmesh and smooth_iters > 0:
        try:
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            for _ in range(int(smooth_iters)):
                bmesh.ops.smooth_vert(bm, verts=list(bm.verts), factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
            bm.to_mesh(obj.data)
            bm.free()
            obj.data.update()
        except Exception:
            pass
    smooth(obj)
    return obj


def add_displace_noise(obj, strength=0.03, scale=2.0, **_extra):
    obj = _resolve_obj(obj)
    if not bpy or obj is None:
        return obj
    tex = bpy.data.textures.new(name=f"{obj.name}_NoiseTex", type="CLOUDS")
    tex.noise_scale = float(scale)
    mod = obj.modifiers.new(name="DisplaceNoise", type="DISPLACE")
    mod.texture = tex
    mod.strength = float(strength)
    return obj


def add_weighted_normals(obj):
    obj = _resolve_obj(obj)
    if not bpy or obj is None or obj.type != "MESH":
        return obj
    try:
        mod = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        mod.keep_sharp = True
    except Exception:
        pass
    return obj


def snap_to_ground(obj, z=0.0):
    obj = _resolve_obj(obj)
    if not bpy or obj is None or Vector is None:
        return obj
    bpy.context.view_layer.update()
    bmin, _ = _world_bbox(obj)
    dz = float(z) - float(bmin.z)
    obj.location.z += dz
    bpy.context.view_layer.update()
    return obj


def stack_on(obj, base_obj, overlap=0.004):
    if not bpy or obj is None or base_obj is None or Vector is None:
        return obj
    bpy.context.view_layer.update()
    _, base_max = _world_bbox(base_obj)
    obj_min, _ = _world_bbox(obj)
    obj.location.z += (float(base_max.z) - float(overlap)) - float(obj_min.z)
    bpy.context.view_layer.update()
    return obj


def join_objects(objs, name="JoinedObject"):
    valid = [o for o in (objs or []) if o is not None and o.type == "MESH"]
    if not bpy or not valid:
        return None
    if len(valid) == 1:
        valid[0].name = name
        return valid[0]
    try:
        bpy.ops.object.select_all(action="DESELECT")
        for o in valid:
            o.select_set(True)
        bpy.context.view_layer.objects.active = valid[0]
        bpy.ops.object.join()
        res = bpy.context.active_object
        if res:
            res.name = name
        return res
    except Exception:
        return valid[0]


def make_collection(name="AssetGroup"):
    if not bpy:
        return None
    coll = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    return coll


def _world_bbox(obj, depsgraph=None):
    if depsgraph is not None and obj.type == "MESH":
        try:
            eval_obj = obj.evaluated_get(depsgraph)
            corners = [eval_obj.matrix_world @ Vector(c) for c in eval_obj.bound_box]
            xs = [p.x for p in corners]
            ys = [p.y for p in corners]
            zs = [p.z for p in corners]
            return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))
        except Exception:
            pass
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in corners]
    ys = [p.y for p in corners]
    zs = [p.z for p in corners]
    bmin = Vector((min(xs), min(ys), min(zs)))
    bmax = Vector((max(xs), max(ys), max(zs)))
    return bmin, bmax


def _is_ground_plane(obj) -> bool:
    if obj.type != "MESH":
        return False
    low = obj.name.lower()
    if any(k in low for k in ("cyclorama", "backdrop", "studiosurface", "asphaltground", "launchpad")):
        return True
    dims = obj.dimensions
    return dims.z < 0.08 and max(dims.x, dims.y) >= 4.0


def _subject_bounds():
    if not bpy:
        return Vector((0, 0, 0.7)), 3.0
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    subjects = [o for o in meshes if not _is_ground_plane(o)] or meshes
    if not subjects:
        return Vector((0, 0, 0.7)), 3.0

    mins = []
    maxs = []
    for o in subjects:
        bmin, bmax = _world_bbox(o, depsgraph=depsgraph)
        mins.append(bmin)
        maxs.append(bmax)

    gmin = Vector((min(v.x for v in mins), min(v.y for v in mins), min(v.z for v in mins)))
    gmax = Vector((max(v.x for v in maxs), max(v.y for v in maxs), max(v.z for v in maxs)))
    center = (gmin + gmax) * 0.5
    size = gmax - gmin
    span = max(float(size.x), float(size.y), float(size.z), 0.5)
    return center, span


def _ensure_studio_world(bg_color=(0.14, 0.16, 0.20, 1.0), strength=0.85):
    if not bpy:
        return
    try:
        scene = bpy.context.scene
        if scene.world is None:
            scene.world = bpy.data.worlds.new("MYAIStudioWorld")
        w = scene.world
        nt = _ensure_mat_nodes(w)
        if nt is None:
            return
        bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
        out = next((n for n in nt.nodes if n.type == "OUTPUT_WORLD"), None)
        if bg:
            bg.inputs[0].default_value = _rgba_tuple(bg_color)
            bg.inputs[1].default_value = float(strength)
        if bg and out and float(bg_color[0]) < 0.25 and float(bg_color[2]) < 0.30:
            try:
                tc = nt.nodes.new("ShaderNodeTexCoord")
                sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                ramp = nt.nodes.new("ShaderNodeValToRGB")
                elems = ramp.color_ramp.elements
                elems[0].position = 0.0
                elems[0].color = (bg_color[0] * 0.6, bg_color[1] * 0.6, bg_color[2] * 0.6, 1.0)
                elems[1].position = 1.0
                elems[1].color = (bg_color[0] * 0.9, bg_color[1] * 0.95, bg_color[2] * 1.05, 1.0)
                mid = ramp.color_ramp.elements.new(0.46)
                mid.color = (0.42, 0.45, 0.52, 1.0)
                nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
                nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
                nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
                nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
            except Exception:
                pass
    except Exception:
        pass


def setup_render_engine(samples=32, resolution=(1280, 960), engine="AUTO"):
    """Configures Blender 5.3 EEVEE + AgX color management safely."""
    if not bpy:
        return "BLENDER_EEVEE"
    scene = bpy.context.scene
    avail = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    chosen = str(engine).upper() if str(engine).upper() in avail else ("BLENDER_EEVEE" if "BLENDER_EEVEE" in avail else avail[0])
    scene.render.engine = chosen
    scene.render.resolution_x = max(128, int(resolution[0]))
    scene.render.resolution_y = max(128, int(resolution[1]))
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    if hasattr(scene, "eevee"):
        for attr, val in (("taa_render_samples", int(samples)), ("samples", int(samples)), ("use_raytracing", True), ("use_gtao", True)):
            if hasattr(scene.eevee, attr):
                try:
                    setattr(scene.eevee, attr, val)
                except Exception:
                    pass

    try:
        vs = scene.view_settings
        try:
            vs.view_transform = "AgX"
        except Exception:
            vs.view_transform = "Filmic"
        try:
            vs.look = "AgX - Medium High Contrast"
        except Exception:
            try:
                vs.look = "None"
            except Exception:
                pass
        vs.exposure = 0.15
    except Exception:
        pass
    return chosen


def add_cyclorama_backdrop(
    name="StudioBackdrop",
    width=28.0,
    depth=28.0,
    height=12.0,
    curve_radius=10.0,
    color=(0.14, 0.15, 0.18),
    roughness=0.72,
):
    """Builds a wide 360-degree seamless studio cyclorama disk grounded at Z=0 so cameras are never occluded."""
    if not bpy or not bmesh:
        return None
    flat_r = max(28.0, float(width), float(depth))
    r_curve = max(4.0, float(curve_radius))
    h_max = max(6.0, float(height))
    profile_rz = [(0.0, 0.0), (flat_r, 0.0)]
    steps = 12
    for i in range(1, steps + 1):
        ang = -math.pi * 0.5 + (math.pi * 0.5) * (i / steps)
        rad = flat_r + r_curve * math.cos(ang)
        z = r_curve + r_curve * math.sin(ang)
        if z <= h_max:
            profile_rz.append((rad, z))
    if profile_rz[-1][1] < h_max:
        profile_rz.append((flat_r + r_curve, h_max))

    obj = make_lathe(
        name=name,
        profile_rz=profile_rz,
        loc=(0.0, 0.0, 0.0),
        segments=48,
        close_caps=False,
        color=color,
        roughness=roughness,
        metallic=0.0,
    )
    return obj


def _is_hero_prop(obj) -> bool:
    if obj.type != "MESH" or _is_ground_plane(obj):
        return False
    low = obj.name.lower()
    if low.startswith("woodentable") or low.startswith("table") or low.startswith("desk"):
        return False
    return True


def _hero_focus_bounds():
    if not bpy:
        return Vector((0, 0, 0.7)), 3.0
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and not _is_ground_plane(o)]
    heroes = [o for o in meshes if _is_hero_prop(o)] or meshes
    if not heroes:
        return _subject_bounds()
    mins, maxs = [], []
    for o in heroes:
        bmin, bmax = _world_bbox(o, depsgraph=depsgraph)
        mins.append(bmin)
        maxs.append(bmax)
    gmin = Vector((min(v.x for v in mins), min(v.y for v in mins), min(v.z for v in mins)))
    gmax = Vector((max(v.x for v in maxs), max(v.y for v in maxs), max(v.z for v in maxs)))
    center = (gmin + gmax) * 0.5
    size = gmax - gmin
    span = max(float(size.x), float(size.y), float(size.z), 0.5)
    return center, span


def add_studio_lighting(target=None, span=None, style="studio"):
    """Adds clean 3-point lighting ('studio', 'dramatic', 'daylight', 'warm_interior', 'night') and world ambient."""
    if not bpy:
        return []
    st = str(style or "studio").lower()
    if st == "daylight":
        _ensure_studio_world(bg_color=(0.45, 0.62, 0.85, 1.0), strength=1.15)
    elif st == "dramatic":
        _ensure_studio_world(bg_color=(0.05, 0.06, 0.09, 1.0), strength=0.35)
    elif st == "warm_interior":
        _ensure_studio_world(bg_color=(0.14, 0.11, 0.09, 1.0), strength=0.65)
    elif st == "night":
        _ensure_studio_world(bg_color=(0.03, 0.05, 0.11, 1.0), strength=0.30)
    else:
        _ensure_studio_world(bg_color=(0.15, 0.17, 0.21, 1.0), strength=0.85)

    if target is None or span is None:
        auto_center, auto_span = _hero_focus_bounds()
        if target is None:
            target = tuple(auto_center)
        if span is None:
            span = float(auto_span)
    cx, cy, cz = float(target[0]), float(target[1]), float(target[2])
    d = max(2.2, float(span) * 1.45)
    base_e = max(80.0, (d ** 2) * 16.0)
    area_sz = max(0.85, min(3.4, float(span) * 0.65))

    if st == "daylight":
        sun = add_light(kind="SUN", loc=(cx + d, cy - d, cz + d * 1.6), energy=3.2, size=0.1, color=(1.0, 0.96, 0.88))
        sun.name = "DaylightSun"
        fill = add_light(kind="AREA", loc=(cx - d * 1.2, cy - d * 0.5, cz + d * 0.9), energy=base_e * 0.55, size=area_sz * 1.6, color=(0.76, 0.88, 1.0))
        fill.name = "SkyFillLight"
        lights = [sun, fill]
    elif st == "dramatic":
        key = add_light(kind="AREA", loc=(cx + d * 1.1, cy - d * 0.9, cz + d * 1.2), energy=base_e * 1.9, size=area_sz * 0.8, color=(1.0, 0.92, 0.82))
        key.name = "DramaticKey"
        rim = add_light(kind="AREA", loc=(cx - d * 0.9, cy + d * 1.1, cz + d * 0.9), energy=base_e * 1.35, size=area_sz * 0.75, color=(0.72, 0.86, 1.0))
        rim.name = "DramaticRim"
        soft = add_softbox_light(
            name="StudioOverheadSoftbox",
            loc=(cx, cy, cz + d * 1.15),
            target=(cx, cy, cz),
            width=max(1.8, float(span) * 1.35),
            length=max(0.55, float(span) * 0.35),
            energy=base_e * 1.2,
            color=(1.0, 0.99, 0.97),
        )
        lights = [key, rim] + ([soft] if soft is not None else [])
    else:
        key_col = (1.0, 0.88, 0.72) if st == "warm_interior" else (1.0, 0.96, 0.90)
        fill_col = (0.78, 0.86, 1.0) if st == "night" else (0.86, 0.93, 1.0)
        key = add_light(kind="AREA", loc=(cx + d, cy - d, cz + d * 1.15), energy=base_e * 1.35, size=area_sz, color=key_col)
        key.name = "StudioKeyLight"
        fill = add_light(kind="AREA", loc=(cx - d * 1.1, cy - d * 0.6, cz + d * 0.75), energy=base_e * 0.65, size=area_sz * 1.2, color=fill_col)
        fill.name = "StudioFillLight"
        rim = add_light(kind="AREA", loc=(cx - d * 0.4, cy + d * 1.1, cz + d * 1.0), energy=base_e * 0.95, size=area_sz * 0.9, color=(1.0, 1.0, 1.0))
        rim.name = "StudioRimLight"
        soft = add_softbox_light(
            name="StudioOverheadSoftbox",
            loc=(cx, cy, cz + d * 1.15),
            target=(cx, cy, cz),
            width=max(1.8, float(span) * 1.35),
            length=max(0.55, float(span) * 0.35),
            energy=base_e * 1.45,
            color=(1.0, 0.99, 0.97),
        )
        lights = [key, fill, rim] + ([soft] if soft is not None else [])

    if Vector is not None:
        tgt_v = Vector((cx, cy, cz))
        for lt in lights:
            direction = tgt_v - lt.location
            lt.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lights


def auto_frame_camera(padding=1.55, lens=50.0):
    """Computes hero bounding box and aims 50mm camera cleanly at a 3/4 product angle."""
    if not bpy or Vector is None:
        return None
    center, span = _hero_focus_bounds()
    cam_loc = center + Vector((span * padding, -span * padding * 1.25, span * 0.68 + 0.15))
    cam = add_camera(loc=tuple(cam_loc), look_at=tuple(center))
    if cam and hasattr(cam.data, "lens"):
        cam.data.lens = float(lens)
    if cam and hasattr(cam.data, "clip_start"):
        cam.data.clip_start = max(0.005, span * 0.01)
        cam.data.clip_end = max(100.0, span * 50.0)
    return cam


def _bboxes_adjacent(a_min, a_max, b_min, b_max, tol: float) -> bool:
    return (
        a_min.x <= b_max.x + tol and a_max.x >= b_min.x - tol
        and a_min.y <= b_max.y + tol and a_max.y >= b_min.y - tol
        and a_min.z <= b_max.z + tol and a_max.z >= b_min.z - tol
    )


def scene_audit() -> dict:
    """Computes depsgraph-evaluated world bounds, vertex/poly counts, connectivity BFS, and material audits."""
    if not bpy:
        return {
            "mesh_count": 0,
            "total_vertices": 0,
            "total_polygons": 0,
            "untextured_objects": [],
            "floating_objects": [],
            "sinking_objects": [],
            "subject_center": [0, 0, 0],
            "subject_size": [0, 0, 0],
            "issues": ["bpy unavailable"],
            "objects": [],
        }
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    grounds = [o for o in meshes if _is_ground_plane(o)]
    subjects = [o for o in meshes if o not in grounds]

    obj_entries = []
    subj_bounds = []
    total_verts = 0
    total_polys = 0
    untextured = []

    for o in bpy.context.scene.objects:
        if o.type == "MESH":
            try:
                eval_o = o.evaluated_get(depsgraph)
                eval_mesh = eval_o.to_mesh()
                v_cnt = len(eval_mesh.vertices)
                p_cnt = len(eval_mesh.polygons)
                eval_o.to_mesh_clear()
            except Exception:
                v_cnt = len(o.data.vertices)
                p_cnt = len(o.data.polygons)
            total_verts += v_cnt
            total_polys += p_cnt
            mat_cnt = len(getattr(o.data, "materials", []) or [])
            if mat_cnt == 0 and o not in grounds:
                untextured.append(o.name)
        else:
            v_cnt = 0
            p_cnt = 0
            mat_cnt = 0

        if Vector is not None and len(o.bound_box) == 8:
            bmin, bmax = _world_bbox(o, depsgraph=depsgraph)
            c = (bmin + bmax) * 0.5
            d = bmax - bmin
            entry = {
                "name": o.name,
                "type": o.type,
                "is_ground": o in grounds,
                "vertices": v_cnt,
                "polygons": p_cnt,
                "materials": mat_cnt,
                "bbox_min": [round(float(bmin.x), 3), round(float(bmin.y), 3), round(float(bmin.z), 3)],
                "bbox_max": [round(float(bmax.x), 3), round(float(bmax.y), 3), round(float(bmax.z), 3)],
                "center": [round(float(c.x), 3), round(float(c.y), 3), round(float(c.z), 3)],
                "dimensions": [round(float(d.x), 3), round(float(d.y), 3), round(float(d.z), 3)],
            }
            if o in subjects:
                subj_bounds.append((o.name, bmin, bmax, c))
        else:
            entry = {
                "name": o.name,
                "type": o.type,
                "is_ground": False,
                "center": [round(float(v), 3) for v in o.location],
                "dimensions": [round(float(v), 3) for v in o.dimensions],
            }
        obj_entries.append(entry)

    issues = []
    floating_objs = []
    sinking_objs = []
    if len(meshes) == 0:
        issues.append("Scene has no mesh objects")
    if untextured:
        issues.append(f"Objects missing materials: {', '.join(untextured[:6])}")

    subj_center = [0.0, 0.0, 0.0]
    subj_size = [0.0, 0.0, 0.0]
    if subj_bounds:
        min_x = min(b[1].x for b in subj_bounds)
        min_y = min(b[1].y for b in subj_bounds)
        min_z = min(b[1].z for b in subj_bounds)
        max_x = max(b[2].x for b in subj_bounds)
        max_y = max(b[2].y for b in subj_bounds)
        max_z = max(b[2].z for b in subj_bounds)
        scx = (min_x + max_x) * 0.5
        scy = (min_y + max_y) * 0.5
        scz = (min_z + max_z) * 0.5
        sx = max_x - min_x
        sy = max_y - min_y
        sz = max_z - min_z
        span = max(float(sx), float(sy), float(sz), 0.5)
        subj_center = [round(float(scx), 3), round(float(scy), 3), round(float(scz), 3)]
        subj_size = [round(float(sx), 3), round(float(sy), 3), round(float(sz), 3)]

        if math.hypot(scx, scy) > max(3.5, span * 1.5):
            issues.append(f"Subject is far off-center at ({scx:.2f}, {scy:.2f})")

        def _ground_floor_z(g_obj) -> float:
            gbmin, gbmax = _world_bbox(g_obj, depsgraph=depsgraph)
            # Cyclorama sweeps curve upward at the back wall; their floor surface sits at gbmin.z.
            if (gbmax.z - gbmin.z) > 0.5 or "cyclorama" in g_obj.name.lower() or "backdrop" in g_obj.name.lower():
                return float(gbmin.z)
            return float(gbmax.z)

        ground_top = max((_ground_floor_z(g) for g in grounds), default=0.0) if grounds else min_z
        tol = max(0.06, span * 0.06)

        if grounds:
            for name, bmin, _, _ in subj_bounds:
                if bmin.z < ground_top - max(0.25, span * 0.15):
                    sinking_objs.append(name)
                    issues.append(f"Object sinks below ground: {name}")

        # 3D bounding-box adjacency BFS starting from lowest / ground-resting objects
        grounded_indices = [
            idx for idx, (_, bmin, _, _) in enumerate(subj_bounds)
            if bmin.z <= ground_top + max(0.18, span * 0.12)
        ]
        if not grounded_indices and subj_bounds:
            lowest_idx = min(range(len(subj_bounds)), key=lambda i: subj_bounds[i][1].z)
            grounded_indices = [lowest_idx]
            if grounds and subj_bounds[lowest_idx][1].z > ground_top + tol * 2.0:
                floating_objs.append(subj_bounds[lowest_idx][0])
                issues.append(f"Entire subject floats above ground ({subj_bounds[lowest_idx][1].z:.2f} > {ground_top:.2f})")

        visited = set(grounded_indices)
        q = list(grounded_indices)
        while q:
            cur = q.pop(0)
            _, cmin, cmax, _ = subj_bounds[cur]
            for nxt in range(len(subj_bounds)):
                if nxt in visited:
                    continue
                _, nmin, nmax, _ = subj_bounds[nxt]
                if _bboxes_adjacent(cmin, cmax, nmin, nmax, tol):
                    visited.add(nxt)
                    q.append(nxt)

        for idx, (name, _, _, _) in enumerate(subj_bounds):
            if idx not in visited and name not in floating_objs:
                floating_objs.append(name)
                issues.append(f"Floating disconnected object: {name}")

    return {
        "mesh_count": len(meshes),
        "total_vertices": total_verts,
        "total_polygons": total_polys,
        "untextured_objects": untextured,
        "floating_objects": floating_objs,
        "sinking_objects": sinking_objs,
        "subject_center": subj_center,
        "subject_size": subj_size,
        "issues": issues,
        "objects": obj_entries,
    }


# MARK: - Studio Procedural Asset Builders (Parametric, Grounded & Connected)


def _orient_between(obj, p0, p1):
    if Vector is None or obj is None:
        return
    v0 = Vector(p0)
    v1 = Vector(p1)
    diff = v1 - v0
    if diff.length < 1e-5:
        return
    obj.location = tuple((v0 + v1) * 0.5)
    obj.rotation_euler = diff.to_track_quat("Z", "Y").to_euler()


def build_wooden_table(
    name="WoodenTable",
    loc=(0, 0, 0),
    width=2.8,
    depth=1.8,
    height=1.15,
    color=None,
    roughness=0.36,
):
    """Builds a beveled wood-grain table with apron and 4 legs resting flush on loc[2]."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    top_thick = 0.10
    apron_h = 0.08
    leg_h = max(0.2, float(height) - top_thick)

    dark = (0.19, 0.09, 0.035, 1.0)
    light = (*color[:3], 1.0) if (color and len(color) >= 3) else (0.42, 0.22, 0.09, 1.0)

    top = add_box(
        name=f"{name}_Top",
        loc=(bx, by, bz + height - top_thick * 0.5),
        scale=(width, depth, top_thick),
        roughness=roughness,
    )
    add_bevel(top, width=0.015, segments=3)
    set_wood_material(top, name=f"{name}_WoodTopMat", color_dark=dark, color_light=light, roughness=roughness)

    apron = add_box(
        name=f"{name}_Apron",
        loc=(bx, by, bz + height - top_thick - apron_h * 0.5),
        scale=(max(0.4, width - 0.24), max(0.4, depth - 0.24), apron_h),
        roughness=roughness + 0.05,
    )
    set_wood_material(apron, name=f"{name}_WoodApronMat", color_dark=dark, color_light=light, roughness=roughness + 0.05)

    ox = width * 0.5 - 0.16
    oy = depth * 0.5 - 0.16
    legs = []
    for idx, (sx, sy) in enumerate(((-ox, -oy), (ox, -oy), (-ox, oy), (ox, oy)), start=1):
        leg = add_tapered_cylinder(
            name=f"{name}_Leg{idx}",
            loc=(bx + sx, by + sy, bz + leg_h * 0.5),
            radius_bottom=0.042,
            radius_top=0.062,
            depth=leg_h,
            roughness=roughness + 0.05,
        )
        set_wood_material(leg, name=f"{name}_WoodLeg{idx}Mat", color_dark=dark, color_light=light, roughness=roughness + 0.05)
        legs.append(leg)

    return {
        "objects": [top, apron] + legs,
        "top_z": round(bz + float(height), 4),
        "center": [bx, by, bz + float(height) * 0.5],
    }


def build_coffee_mug(
    name="CoffeeMug",
    loc=(0, 0, 0),
    radius=0.40,
    height=0.90,
    scale=1.0,
    color=(0.76, 0.03, 0.03),
    roughness=0.09,
    metallic=0.0,
    coat=1.0,
    has_handle=True,
    has_coffee=True,
    has_coaster=True,
):
    """
    Builds a studio-quality hollow glazed ceramic coffee mug with an anchored
    C-shaped handle, coffee inside, and optional cork coaster, resting flush on loc[2].
    """
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    r = float(radius) * float(scale)
    h = float(height) * float(scale)
    wall = max(0.03, 0.055 * float(scale))
    objs = []

    coaster_h = 0.045 * float(scale) if has_coaster else 0.0
    if has_coaster:
        coaster = add_cylinder(
            name=f"{name}_Coaster",
            loc=(bx, by, bz + coaster_h * 0.5),
            radius=r * 1.42,
            depth=coaster_h,
            vertices=48,
            color=(0.52, 0.34, 0.18),
            roughness=0.82,
        )
        add_bevel(coaster, width=0.008 * float(scale), segments=3)
        smooth(coaster)
        objs.append(coaster)

    mug_base_z = bz + coaster_h
    body = add_hollow_cylinder(
        name=f"{name}_Body",
        loc=(bx, by, mug_base_z + h * 0.5),
        radius=r,
        depth=h,
        wall_thickness=wall,
        vertices=64,
        color=color,
        roughness=roughness,
        metallic=metallic,
    )
    set_material(body, name=f"{name}_CeramicMat", color=color, roughness=roughness, metallic=metallic, coat=coat, coat_roughness=0.03)
    add_bevel(body, width=0.014 * float(scale), segments=4)
    smooth(body)
    objs.append(body)

    if has_handle:
        handle_major_r = h * 0.31
        handle_minor_r = 0.052 * float(scale)
        anchor_x = bx + r - 0.045 * float(scale)
        handle = add_handle_arc(
            name=f"{name}_Handle",
            loc=(anchor_x, by, mug_base_z + h * 0.52),
            major_radius=handle_major_r,
            minor_radius=handle_minor_r,
            arc_deg=180.0,
            rot=(0.0, 0.0, 0.0),
            color=color,
            roughness=roughness,
            metallic=metallic,
        )
        set_material(handle, name=f"{name}_HandleMat", color=color, roughness=roughness, metallic=metallic, coat=coat, coat_roughness=0.03)
        smooth(handle)
        objs.append(handle)

    if has_coffee:
        coffee_r = max(0.05, (r - wall) * 0.98)
        coffee = add_cylinder(
            name=f"{name}_Coffee",
            loc=(bx, by, mug_base_z + h * 0.78),
            radius=coffee_r,
            depth=0.025 * float(scale),
            vertices=48,
            color=(0.08, 0.035, 0.015),
            roughness=0.06,
        )
        set_material(coffee, name=f"{name}_CoffeeMat", color=(0.08, 0.035, 0.015), roughness=0.06, coat=0.9, coat_roughness=0.02)
        smooth(coffee)
        objs.append(coffee)

    return {
        "objects": objs,
        "top_z": round(mug_base_z + h, 4),
        "center": [bx, by, mug_base_z + h * 0.5],
    }


def build_tree(
    name="Tree",
    loc=(0, 0, 0),
    height=3.6,
    trunk_color=(0.28, 0.15, 0.07),
    leaf_color=(0.12, 0.44, 0.14),
    style="oak",
    add_ground=True,
):
    """Builds a grounded stylized tree (oak or pine) with trunk, branches, and layered canopy."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    s = float(height) / 3.6
    objs = []

    if add_ground:
        ground = add_plane(name=f"{name}_Grass", loc=(bx, by, bz), size=10.0 * max(1.0, s), color=(0.13, 0.39, 0.13), roughness=0.88)
        objs.append(ground)

    if style == "pine":
        trunk_h = 1.6 * s
        trunk = add_tapered_cylinder(
            name=f"{name}_Trunk",
            loc=(bx, by, bz + trunk_h * 0.5),
            radius_bottom=0.22 * s,
            radius_top=0.10 * s,
            depth=trunk_h,
            color=trunk_color,
            roughness=0.88,
        )
        objs.append(trunk)
        tiers = [(1.35 * s, 1.4 * s, 1.3 * s), (1.05 * s, 1.2 * s, 2.0 * s), (0.78 * s, 1.0 * s, 2.65 * s), (0.50 * s, 0.85 * s, 3.2 * s)]
        for i, (rad, dep, zoff) in enumerate(tiers, start=1):
            c = add_cone(
                name=f"{name}_PineTier{i}",
                loc=(bx, by, bz + zoff),
                radius1=rad,
                radius2=0.0,
                depth=dep,
                color=(leaf_color[0] * (0.9 + 0.06 * i), min(1.0, leaf_color[1] * (0.92 + 0.05 * i)), leaf_color[2]),
                roughness=0.78,
            )
            smooth(c)
            objs.append(c)
        return {"objects": objs, "top_z": round(bz + 3.65 * s, 4), "center": [bx, by, bz + 1.8 * s]}

    trunk_h = 2.2 * s
    trunk = add_tapered_cylinder(
        name=f"{name}_Trunk",
        loc=(bx, by, bz + trunk_h * 0.5),
        radius_bottom=0.30 * s,
        radius_top=0.14 * s,
        depth=trunk_h,
        color=trunk_color,
        roughness=0.88,
    )
    objs.append(trunk)

    trunk_top = (bx, by, bz + trunk_h * 0.82)
    branch_targets = [
        (bx - 0.65 * s, by + 0.15 * s, bz + 2.65 * s),
        (bx + 0.68 * s, by - 0.12 * s, bz + 2.70 * s),
        (bx + 0.10 * s, by + 0.62 * s, bz + 2.60 * s),
        (bx - 0.12 * s, by - 0.58 * s, bz + 2.55 * s),
    ]
    for i, bt in enumerate(branch_targets, start=1):
        br_len = math.dist(trunk_top, bt)
        br = add_tapered_cylinder(
            name=f"{name}_Branch{i}",
            loc=trunk_top,
            radius_bottom=0.11 * s,
            radius_top=0.045 * s,
            depth=br_len,
            color=trunk_color,
            roughness=0.88,
        )
        _orient_between(br, trunk_top, bt)
        objs.append(br)

    canopy_specs = [
        ((bx, by, bz + 3.05 * s), 0.95 * s, (1.1, 1.1, 0.9), leaf_color),
        ((bx - 0.72 * s, by + 0.12 * s, bz + 2.82 * s), 0.68 * s, (1.0, 1.0, 0.95), (min(1.0, leaf_color[0] + 0.03), min(1.0, leaf_color[1] + 0.06), leaf_color[2])),
        ((bx + 0.75 * s, by - 0.10 * s, bz + 2.86 * s), 0.70 * s, (1.0, 1.0, 0.95), (leaf_color[0], max(0.0, leaf_color[1] - 0.04), leaf_color[2])),
        ((bx + 0.12 * s, by + 0.68 * s, bz + 2.78 * s), 0.64 * s, (1.0, 1.0, 0.95), leaf_color),
        ((bx - 0.12 * s, by - 0.64 * s, bz + 2.74 * s), 0.62 * s, (1.0, 1.0, 0.95), (min(1.0, leaf_color[0] + 0.02), min(1.0, leaf_color[1] + 0.04), leaf_color[2])),
        ((bx, by, bz + 3.55 * s), 0.65 * s, (1.05, 1.05, 0.85), (min(1.0, leaf_color[0] + 0.04), min(1.0, leaf_color[1] + 0.08), leaf_color[2])),
    ]
    for i, (cloc, crad, cscale, ccol) in enumerate(canopy_specs, start=1):
        leaf = add_sphere(name=f"{name}_Canopy{i}", loc=cloc, radius=crad, scale=cscale, color=ccol, roughness=0.76)
        smooth(leaf)
        objs.append(leaf)

    return {"objects": objs, "top_z": round(bz + 4.15 * s, 4), "center": [bx, by, bz + 2.1 * s]}


def build_house(
    name="House",
    loc=(0, 0, 0),
    width=3.2,
    depth=2.6,
    wall_height=2.0,
    wall_color=(0.90, 0.86, 0.78),
    roof_color=(0.58, 0.16, 0.12),
    add_ground=True,
):
    """Builds a grounded stylized house with plinth, beveled walls, pitched roof, door & windows."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []
    if add_ground:
        objs.append(add_plane(name=f"{name}_Ground", loc=(bx, by, bz), size=12.0, color=(0.15, 0.40, 0.14), roughness=0.85))

    plinth = add_box(name=f"{name}_Foundation", loc=(bx, by, bz + 0.08), scale=(width + 0.25, depth + 0.25, 0.16), color=(0.42, 0.42, 0.44), roughness=0.85)
    add_bevel(plinth, width=0.02)
    objs.append(plinth)

    walls = add_box(name=f"{name}_Walls", loc=(bx, by, bz + 0.16 + wall_height * 0.5), scale=(width, depth, wall_height), color=wall_color, roughness=0.72)
    add_bevel(walls, width=0.025)
    objs.append(walls)

    roof_h = 1.25
    roof_z = bz + 0.16 + wall_height + roof_h * 0.5 - 0.02
    roof = add_cone(name=f"{name}_Roof", loc=(bx, by, roof_z), radius1=max(width, depth) * 0.76, radius2=0.0, depth=roof_h, rot=(0, 0, math.radians(45)), color=roof_color, roughness=0.58)
    objs.append(roof)

    door = add_box(name=f"{name}_Door", loc=(bx, by - depth * 0.5 - 0.03, bz + 0.16 + 0.62), scale=(0.62, 0.08, 1.24), color=(0.30, 0.16, 0.08), roughness=0.6)
    objs.append(door)

    for idx, wx in enumerate((-width * 0.30, width * 0.30), start=1):
        win = add_box(name=f"{name}_Window{idx}", loc=(bx + wx, by - depth * 0.5 - 0.03, bz + 0.16 + wall_height * 0.55), scale=(0.48, 0.07, 0.48), color=(0.55, 0.78, 0.95), roughness=0.12)
        set_material(win, name=f"{name}_WinMat{idx}", color=(0.85, 0.90, 0.70), roughness=0.1, emission=1.2)
        objs.append(win)

    chimney = add_box(name=f"{name}_Chimney", loc=(bx + width * 0.25, by + depth * 0.18, bz + 0.16 + wall_height + 0.68), scale=(0.36, 0.36, 0.85), color=(0.48, 0.22, 0.18), roughness=0.8)
    objs.append(chimney)
    return {"objects": objs, "top_z": round(bz + 0.16 + wall_height + roof_h, 4), "center": [bx, by, bz + 1.6]}


def build_chair(name="Chair", loc=(0, 0, 0), rot_z=0.0, wood_color=(0.35, 0.19, 0.09), cushion_color=(0.18, 0.28, 0.42)):
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []
    seat_h = 0.72
    seat = add_box(name=f"{name}_Seat", loc=(bx, by, bz + seat_h), scale=(0.85, 0.85, 0.10), color=cushion_color, roughness=0.65)
    add_bevel(seat, width=0.02, segments=3)
    objs.append(seat)

    back = add_box(name=f"{name}_Backrest", loc=(bx, by + 0.38, bz + seat_h + 0.48), scale=(0.82, 0.09, 0.88), color=wood_color, roughness=0.4)
    add_bevel(back, width=0.015)
    objs.append(back)

    for i, (lx, ly) in enumerate(((-0.34, -0.34), (0.34, -0.34), (-0.34, 0.34), (0.34, 0.34)), start=1):
        leg = add_cylinder(name=f"{name}_Leg{i}", loc=(bx + lx, by + ly, bz + (seat_h - 0.05) * 0.5), radius=0.04, depth=seat_h - 0.05, color=wood_color, roughness=0.4)
        objs.append(leg)
    return {"objects": objs, "top_z": round(bz + seat_h + 0.92, 4), "center": [bx, by, bz + 0.7]}


def build_desk_lamp(name="DeskLamp", loc=(0, 0, 0), color=(0.14, 0.17, 0.22), accent_color=(0.85, 0.72, 0.35)):
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    base = add_cylinder(name=f"{name}_Base", loc=(bx, by, bz + 0.04), radius=0.28, depth=0.08, color=color, roughness=0.25, metallic=0.8)
    add_bevel(base, width=0.015)
    stem1 = add_cylinder(name=f"{name}_StemLower", loc=(bx, by + 0.06, bz + 0.36), radius=0.025, depth=0.62, rot=(math.radians(-12), 0, 0), color=accent_color, roughness=0.25, metallic=0.9)
    stem2 = add_cylinder(name=f"{name}_StemUpper", loc=(bx, by - 0.02, bz + 0.82), radius=0.022, depth=0.45, rot=(math.radians(28), 0, 0), color=accent_color, roughness=0.25, metallic=0.9)
    shade = add_cone(name=f"{name}_Shade", loc=(bx, by - 0.14, bz + 0.95), radius1=0.22, radius2=0.07, depth=0.28, rot=(math.radians(32), 0, 0), color=color, roughness=0.22, metallic=0.7)
    bulb = add_sphere(name=f"{name}_Bulb", loc=(bx, by - 0.14, bz + 0.88), radius=0.06, color=(1.0, 0.92, 0.70))
    set_material(bulb, name=f"{name}_BulbEmit", color=(1.0, 0.92, 0.70), emission=6.0)
    return {"objects": [base, stem1, stem2, shade, bulb], "top_z": round(bz + 1.1, 4), "center": [bx, by, bz + 0.55]}


def build_laptop(name="Laptop", loc=(0, 0, 0), rot_z=0.0, color=(0.76, 0.78, 0.82)):
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    base = add_box(name=f"{name}_Base", loc=(bx, by, bz + 0.02), scale=(0.95, 0.66, 0.04), color=color, roughness=0.25, metallic=0.88)
    add_bevel(base, width=0.008)
    lid = add_box(name=f"{name}_Lid", loc=(bx, by + 0.32, bz + 0.34), scale=(0.95, 0.025, 0.64), rot=(math.radians(-15), 0, 0), color=color, roughness=0.25, metallic=0.88)
    add_bevel(lid, width=0.006)
    screen = add_box(name=f"{name}_Screen", loc=(bx, by + 0.305, bz + 0.34), scale=(0.88, 0.01, 0.56), rot=(math.radians(-15), 0, 0), color=(0.12, 0.45, 0.78))
    set_material(screen, name=f"{name}_ScreenMat", color=(0.18, 0.62, 0.95), roughness=0.1, emission=1.4)
    return {"objects": [base, lid, screen], "top_z": round(bz + 0.66, 4), "center": [bx, by, bz + 0.32]}


def build_supercar(name="Supercar", loc=(0, 0, 0), color=(0.68, 0.02, 0.04)):
    """Builds a multi-part studio supercar: 12-station creased body, boolean wheel wells, 4 twin-Y wheels, glass cabin, headlights, splitter, diffuser, twin exhausts."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    # 12 longitudinal stations from nose (Y = -2.25) to tail (Y = +2.25), 14 vertices per cross-section
    station_specs = [
        (-2.22, 0.56, 0.20, 0.14, 1.00),
        (-1.85, 0.84, 0.34, 0.12, 0.96),
        (-1.42, 0.98, 0.44, 0.11, 0.92),
        (-1.00, 1.00, 0.50, 0.10, 0.88),
        (-0.55, 1.02, 0.62, 0.10, 0.82),
        (-0.15, 1.03, 0.72, 0.10, 0.78),
        (0.28, 1.04, 0.74, 0.10, 0.78),
        (0.72, 1.04, 0.68, 0.10, 0.82),
        (1.18, 1.03, 0.58, 0.11, 0.88),
        (1.58, 1.00, 0.54, 0.12, 0.92),
        (1.96, 0.92, 0.48, 0.15, 0.95),
        (2.22, 0.76, 0.38, 0.18, 0.98),
    ]
    sections = []
    for y, hw, h, z0, top_taper in station_specs:
        ring = []
        for k in range(14):
            ang = 2.0 * math.pi * k / 14.0
            ca, sa = math.cos(ang), math.sin(ang)
            x = bx + hw * ca * (top_taper if sa > 0.25 else 1.0)
            z = bz + z0 + h * (0.5 + 0.5 * sa)
            ring.append((x, by + y, z))
        sections.append(ring)

    body = make_loft(
        name=f"{name}_Body",
        sections=sections,
        cap_start=True,
        cap_end=True,
        color=color,
        material_preset="car_paint",
    )
    # Carve 4 recessed wheel wells before creasing & subsurf
    well_coords = [(-0.88, -1.38), (0.88, -1.38), (-0.90, 1.42), (0.90, 1.42)]
    for wi, (wx, wy) in enumerate(well_coords, start=1):
        cutter = add_cylinder(
            name=f"{name}_WellCutter{wi}",
            loc=(bx + wx, by + wy, bz + 0.34),
            radius=0.41,
            depth=0.46,
            rot=(0.0, math.radians(90.0), 0.0),
            vertices=28,
        )
        bool_op(body, cutter, operation="DIFFERENCE", apply_mod=True, hide_cutter=True)

    add_crease_edges(body, angle_deg=30.0, crease=0.86)
    add_subsurf(body, levels=2)
    add_weighted_normals(body)
    objs.append(body)

    # Sculpted tinted glass cockpit canopy + interior seats
    canopy_secs = []
    for y, cw, ch, cz in (
        (-0.78, 0.52, 0.24, 0.60),
        (-0.32, 0.72, 0.42, 0.64),
        (0.18, 0.74, 0.44, 0.64),
        (0.75, 0.64, 0.32, 0.62),
        (1.15, 0.46, 0.18, 0.58),
    ):
        ring = []
        for k in range(10):
            ang = 2.0 * math.pi * k / 10.0
            ring.append((bx + cw * math.cos(ang), by + y, bz + cz + ch * max(-0.15, math.sin(ang))))
        canopy_secs.append(ring)
    canopy = make_loft(
        name=f"{name}_Canopy",
        sections=canopy_secs,
        cap_start=True,
        cap_end=True,
        material_preset="tinted_glass",
        color=(0.05, 0.07, 0.10),
    )
    add_subsurf(canopy, levels=1)
    objs.append(canopy)

    # 4 high-detail twin-Y alloy wheels + red brake calipers
    for wi, (wx, wy) in enumerate(well_coords, start=1):
        side = 1 if wx > 0 else -1
        w_obj = make_wheel_assembly(
            name=f"{name}_Wheel{wi}",
            loc=(bx + wx, by + wy, bz + 0.34),
            radius=0.34,
            width=0.25,
            spokes=5,
            axis="X",
            side=side,
            rim_color=(0.78, 0.80, 0.84),
            caliper_color=(0.86, 0.06, 0.05),
        )
        if w_obj is not None:
            objs.append(w_obj)

    # Carbon front splitter + side skirts + rear diffuser + twin chrome exhausts + rear wing
    splitter = add_box(name=f"{name}_FrontSplitter", loc=(bx, by - 2.15, bz + 0.14), scale=(1.78, 0.42, 0.045), color=(0.05, 0.05, 0.06))
    set_procedural_material(splitter, preset="carbon_fiber")
    add_bevel(splitter, width=0.008)
    objs.append(splitter)

    for s_idx, sx in enumerate((-0.98, 0.98), start=1):
        skirt = add_box(name=f"{name}_SideSkirt{s_idx}", loc=(bx + sx, by + 0.02, bz + 0.14), scale=(0.08, 1.95, 0.06), color=(0.05, 0.05, 0.06))
        set_procedural_material(skirt, preset="carbon_fiber")
        objs.append(skirt)

    # Recessed LED headlights
    for h_idx, hx in enumerate((-0.62, 0.62), start=1):
        hl = add_box(name=f"{name}_Headlight{h_idx}", loc=(bx + hx, by - 2.02, bz + 0.34), scale=(0.28, 0.14, 0.07), rot=(math.radians(15), 0, math.radians(-12 if hx < 0 else 12)), color=(0.95, 0.98, 1.0))
        set_material(hl, name=f"{name}_HeadlightEmit{h_idx}", color=(0.95, 0.98, 1.0), emission=4.5, roughness=0.05)
        objs.append(hl)

    # Rear wing + dual struts + rear diffuser + twin exhaust pipes + LED light bar
    wing_blade = add_box(name=f"{name}_RearWing", loc=(bx, by + 2.08, bz + 0.92), scale=(1.86, 0.30, 0.045), rot=(math.radians(-6), 0, 0), color=(0.05, 0.05, 0.06))
    set_procedural_material(wing_blade, preset="carbon_fiber")
    add_bevel(wing_blade, width=0.006)
    objs.append(wing_blade)

    for wi, wx in enumerate((-0.44, 0.44), start=1):
        objs.append(add_strut(f"{name}_WingStrut{wi}", p0=(bx + wx, by + 1.96, bz + 0.54), p1=(bx + wx, by + 2.08, bz + 0.91), r0=0.028, r1=0.024, material_preset="carbon_fiber"))
    for ei, ex in enumerate((-0.93, 0.93), start=1):
        ep = add_box(name=f"{name}_WingEndplate{ei}", loc=(bx + ex, by + 2.08, bz + 0.92), scale=(0.03, 0.36, 0.18), color=(0.05, 0.05, 0.06))
        set_procedural_material(ep, preset="carbon_fiber")
        objs.append(ep)

    diffuser = add_box(name=f"{name}_RearDiffuser", loc=(bx, by + 2.12, bz + 0.20), scale=(1.42, 0.28, 0.10), color=(0.05, 0.05, 0.06))
    set_procedural_material(diffuser, preset="carbon_fiber")
    objs.append(diffuser)

    for fi, fx in enumerate((-0.45, -0.15, 0.15, 0.45), start=1):
        fin = add_box(name=f"{name}_DiffuserFin{fi}", loc=(bx + fx, by + 2.18, bz + 0.18), scale=(0.03, 0.22, 0.12), color=(0.06, 0.06, 0.07))
        set_procedural_material(fin, preset="carbon_fiber")
        objs.append(fin)

    for ti, tx in enumerate((-0.34, 0.34), start=1):
        tip = add_hollow_cylinder(name=f"{name}_Exhaust{ti}", loc=(bx + tx, by + 2.24, bz + 0.24), radius=0.062, depth=0.16, wall_thickness=0.012, rot=(math.radians(90), 0, 0), vertices=32, color=(0.85, 0.87, 0.90), roughness=0.15, metallic=0.95)
        set_procedural_material(tip, preset="chrome")
        objs.append(tip)

    tailbar = add_box(name=f"{name}_TailLightBar", loc=(bx, by + 2.22, bz + 0.42), scale=(1.32, 0.04, 0.035), color=(1.0, 0.06, 0.05))
    set_material(tailbar, name=f"{name}_TailEmit", color=(1.0, 0.06, 0.05), emission=5.0, roughness=0.08)
    objs.append(tailbar)

    return {"objects": objs, "top_z": round(bz + 1.08, 4), "center": [bx, by, bz + 0.55]}


def build_car(name="Car", loc=(0, 0, 0), color=(0.75, 0.06, 0.06), scale=1.0):
    return build_supercar(name=name, loc=loc, color=color)


def build_motorcycle(name="Superbike", loc=(0, 0, 0), color=(0.72, 0.03, 0.05)):
    """Builds a detailed sport motorcycle: front & rear alloy wheels, trellis frame struts, gold inverted forks, creased fuel tank & fairing, clip-on handlebars, titanium exhaust."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    # Grounded front & rear wheels along X axis (bike faces -Y)
    fw = make_wheel_assembly(name=f"{name}_FrontWheel", loc=(bx, by - 0.78, bz + 0.33), radius=0.33, width=0.14, spokes=5, axis="X", side=1, rim_color=(0.75, 0.77, 0.80), caliper_color=(0.82, 0.62, 0.14))
    rw = make_wheel_assembly(name=f"{name}_RearWheel", loc=(bx, by + 0.78, bz + 0.34), radius=0.34, width=0.20, spokes=5, axis="X", side=1, rim_color=(0.75, 0.77, 0.80), caliper_color=(0.82, 0.62, 0.14))
    for w_obj in (fw, rw):
        if w_obj is not None:
            objs.append(w_obj)

    # Inverted gold front forks + triple clamp + clip-on handlebars + front fender
    for side_i, fx in enumerate((-0.11, 0.11), start=1):
        objs.append(add_strut(f"{name}_Fork{side_i}", p0=(bx + fx, by - 0.78, bz + 0.33), p1=(bx + fx, by - 0.42, bz + 0.96), r0=0.024, r1=0.030, material_preset="gold"))
        objs.append(add_strut(f"{name}_ClipOn{side_i}", p0=(bx + fx, by - 0.42, bz + 0.94), p1=(bx + fx * 3.1, by - 0.34, bz + 0.90), r0=0.018, r1=0.016, material_preset="anodized_metal"))

    fender_f = add_box(name=f"{name}_FrontFender", loc=(bx, by - 0.78, bz + 0.66), scale=(0.17, 0.42, 0.045), rot=(math.radians(14), 0, 0), color=(0.06, 0.06, 0.07))
    set_procedural_material(fender_f, preset="carbon_fiber")
    add_bevel(fender_f, width=0.01)
    objs.append(fender_f)

    # Sculpted rear swingarm + shock + trellis frame
    for si, sx in enumerate((-0.12, 0.12), start=1):
        objs.append(add_strut(f"{name}_Swingarm{si}", p0=(bx + sx, by + 0.78, bz + 0.34), p1=(bx + sx * 0.9, by + 0.14, bz + 0.42), r0=0.026, r1=0.032, material_preset="brushed_metal"))
        objs.append(add_strut(f"{name}_TrellisUpper{si}", p0=(bx + sx * 1.1, by - 0.40, bz + 0.88), p1=(bx + sx * 1.2, by + 0.12, bz + 0.76), r0=0.020, r1=0.020, color=color, material_preset="car_paint"))
        objs.append(add_strut(f"{name}_TrellisLower{si}", p0=(bx + sx * 1.1, by - 0.42, bz + 0.72), p1=(bx + sx * 1.1, by + 0.14, bz + 0.44), r0=0.018, r1=0.018, color=color, material_preset="car_paint"))
        objs.append(add_strut(f"{name}_Subframe{si}", p0=(bx + sx * 0.9, by + 0.14, bz + 0.72), p1=(bx + sx * 0.6, by + 0.88, bz + 0.96), r0=0.017, r1=0.015, material_preset="anodized_metal"))

    engine = add_box(name=f"{name}_EngineBlock", loc=(bx, by - 0.06, bz + 0.50), scale=(0.30, 0.46, 0.36), color=(0.14, 0.15, 0.17), roughness=0.35, metallic=0.88)
    add_bevel(engine, width=0.025)
    set_procedural_material(engine, preset="anodized_metal")
    objs.append(engine)

    # Sculpted fuel tank & front nose fairing (creased loft)
    tank_secs = []
    for y, hw, hh, zc in (
        (-0.46, 0.14, 0.14, 0.84),
        (-0.22, 0.24, 0.20, 0.90),
        (0.02, 0.22, 0.18, 0.88),
        (0.20, 0.16, 0.11, 0.82),
    ):
        ring = [(bx + hw * math.cos(2 * math.pi * k / 12), by + y, bz + zc + hh * math.sin(2 * math.pi * k / 12)) for k in range(12)]
        tank_secs.append(ring)
    tank = make_loft(name=f"{name}_FuelTank", sections=tank_secs, color=color, material_preset="car_paint")
    add_crease_edges(tank, angle_deg=34.0, crease=0.80)
    add_subsurf(tank, levels=2)
    objs.append(tank)

    fairing_secs = []
    for y, fw_x, fh_z, zc in (
        (-0.84, 0.16, 0.13, 0.84),
        (-0.62, 0.25, 0.21, 0.86),
        (-0.34, 0.27, 0.24, 0.82),
    ):
        ring = [(bx + fw_x * math.cos(2 * math.pi * k / 12), by + y, bz + zc + fh_z * math.sin(2 * math.pi * k / 12)) for k in range(12)]
        fairing_secs.append(ring)
    fairing = make_loft(name=f"{name}_FrontFairing", sections=fairing_secs, color=color, material_preset="car_paint")
    add_crease_edges(fairing, angle_deg=32.0, crease=0.82)
    add_subsurf(fairing, levels=2)
    objs.append(fairing)

    windscreen = add_box(name=f"{name}_Windscreen", loc=(bx, by - 0.56, bz + 1.06), scale=(0.26, 0.28, 0.03), rot=(math.radians(48), 0, 0), color=(0.06, 0.08, 0.12))
    set_procedural_material(windscreen, preset="tinted_glass")
    objs.append(windscreen)

    for hi, hx in enumerate((-0.09, 0.09), start=1):
        hl = add_box(name=f"{name}_Headlight{hi}", loc=(bx + hx, by - 0.82, bz + 0.82), scale=(0.08, 0.05, 0.045), color=(0.95, 0.98, 1.0))
        set_material(hl, name=f"{name}_HeadlightMat{hi}", color=(0.95, 0.98, 1.0), emission=4.5)
        objs.append(hl)

    seat = add_box(name=f"{name}_Seat", loc=(bx, by + 0.38, bz + 0.81), scale=(0.26, 0.42, 0.08), rot=(math.radians(-8), 0, 0), color=(0.07, 0.07, 0.08))
    set_procedural_material(seat, preset="leather")
    add_bevel(seat, width=0.02)
    objs.append(seat)

    tail = add_box(name=f"{name}_TailCowl", loc=(bx, by + 0.78, bz + 0.93), scale=(0.24, 0.48, 0.11), rot=(math.radians(-16), 0, 0), color=color)
    set_procedural_material(tail, preset="car_paint", color=color)
    add_bevel(tail, width=0.025)
    objs.append(tail)

    # Brushed titanium exhaust pipe
    exhaust = make_tube_along_curve(
        name=f"{name}_Exhaust",
        points=[(bx + 0.14, by - 0.18, bz + 0.42), (bx + 0.19, by + 0.22, bz + 0.30), (bx + 0.23, by + 0.74, bz + 0.44)],
        radii=[0.026, 0.032, 0.052],
        material_preset="titanium",
        color=(0.68, 0.66, 0.62),
    )
    objs.append(exhaust)
    return {"objects": objs, "top_z": round(bz + 1.18, 4), "center": [bx, by, bz + 0.60]}


def build_hourglass(name="Hourglass", loc=(0, 0, 0), brass_color=(0.78, 0.60, 0.24)):
    """Builds a luxury antique brass & blown-glass hourglass with golden sand on a dark walnut pedestal."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    pedestal = add_box(name=f"{name}_WalnutPedestal", loc=(bx, by, bz + 0.06), scale=(1.25, 1.25, 0.12), color=(0.16, 0.09, 0.05))
    add_bevel(pedestal, width=0.015, segments=3)
    set_procedural_material(pedestal, preset="walnut")
    objs.append(pedestal)

    base_z = bz + 0.115
    plate_bot = add_cylinder(name=f"{name}_BrassBasePlate", loc=(bx, by, base_z + 0.045), radius=0.46, depth=0.09, vertices=8, color=brass_color)
    add_bevel(plate_bot, width=0.012, segments=2)
    set_procedural_material(plate_bot, preset="brass", color=brass_color)
    objs.append(plate_bot)

    total_h = 1.24
    plate_top = add_cylinder(name=f"{name}_BrassTopPlate", loc=(bx, by, base_z + total_h - 0.045), radius=0.46, depth=0.09, vertices=8, color=brass_color)
    add_bevel(plate_top, width=0.012, segments=2)
    set_procedural_material(plate_top, preset="brass", color=brass_color)
    objs.append(plate_top)

    # 4 turned brass pillars connecting bottom & top plates
    pillar_r = 0.36
    for i in range(4):
        ang = math.radians(45.0 + 90.0 * i)
        px = bx + pillar_r * math.cos(ang)
        py = by + pillar_r * math.sin(ang)
        pil = add_strut(
            f"{name}_BrassPillar{i + 1}",
            p0=(px, py, base_z + 0.08),
            p1=(px, py, base_z + total_h - 0.08),
            r0=0.032,
            r1=0.032,
            vertices=24,
            color=brass_color,
            material_preset="brass",
        )
        objs.append(pil)
        for ring_z in (base_z + 0.13, base_z + total_h - 0.13):
            ring = add_torus(name=f"{name}_PillarCollar{i + 1}_{round(ring_z, 2)}", loc=(px, py, ring_z), major_radius=0.042, minor_radius=0.012, color=brass_color)
            set_procedural_material(ring, preset="brass", color=brass_color)
            objs.append(ring)

    # Dual lathed clear blown-glass bulbs meeting at narrow waist
    glass_prof = [
        (0.28, 0.08),
        (0.30, 0.18),
        (0.29, 0.32),
        (0.20, 0.47),
        (0.055, 0.58),
        (0.042, 0.62),
        (0.055, 0.66),
        (0.20, 0.77),
        (0.29, 0.92),
        (0.30, 1.06),
        (0.28, 1.16),
    ]
    bulbs = make_lathe(name=f"{name}_GlassBulbs", profile_rz=glass_prof, loc=(bx, by, base_z), segments=64, close_caps=True, material_preset="glass", color=(0.92, 0.96, 1.0))
    objs.append(bulbs)

    # Golden sand pile in bottom bulb + slender falling sand stream + upper remnant sand
    sand_col = (0.86, 0.68, 0.32)
    sand_bot = make_lathe(
        name=f"{name}_BottomSand",
        profile_rz=[(0.0, 0.09), (0.25, 0.09), (0.24, 0.22), (0.14, 0.31), (0.015, 0.37), (0.0, 0.375)],
        loc=(bx, by, base_z),
        segments=48,
        close_caps=True,
        material_preset="sand",
        color=sand_col,
    )
    objs.append(sand_bot)

    stream = add_cylinder(name=f"{name}_SandStream", loc=(bx, by, base_z + 0.50), radius=0.011, depth=0.30, vertices=16, color=sand_col, roughness=0.85)
    set_procedural_material(stream, preset="sand", color=sand_col)
    objs.append(stream)

    return {"objects": objs, "top_z": round(base_z + total_h, 4), "center": [bx, by, base_z + total_h * 0.5]}


def build_camera(name="VintageCamera", loc=(0, 0, 0)):
    """Builds a Leica-style rangefinder camera: leatherette body, brushed silver top/bottom plates, multi-ring metallic lens barrel, glass lens, dials & hot shoe."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    bot_plate = add_box(name=f"{name}_BottomPlate", loc=(bx, by, bz + 0.045), scale=(1.42, 0.44, 0.09), color=(0.82, 0.83, 0.85))
    add_bevel(bot_plate, width=0.015, segments=3)
    set_procedural_material(bot_plate, preset="silver")
    objs.append(bot_plate)

    body = add_box(name=f"{name}_LeatherBody", loc=(bx, by, bz + 0.43), scale=(1.40, 0.43, 0.70), color=(0.06, 0.06, 0.07))
    add_bevel(body, width=0.025, segments=3)
    set_procedural_material(body, preset="leather", color=(0.06, 0.06, 0.07))
    objs.append(body)

    top_plate = add_box(name=f"{name}_TopPlate", loc=(bx, by, bz + 0.84), scale=(1.42, 0.44, 0.16), color=(0.82, 0.83, 0.85))
    add_bevel(top_plate, width=0.018, segments=3)
    set_procedural_material(top_plate, preset="silver")
    objs.append(top_plate)

    # Stepped multi-ring metallic lens barrel protruding toward -Y
    lens_prof = [
        (0.32, 0.0),
        (0.34, 0.04),
        (0.31, 0.06),
        (0.32, 0.20),
        (0.29, 0.22),
        (0.30, 0.38),
        (0.26, 0.42),
        (0.26, 0.48),
        (0.22, 0.48),
        (0.22, 0.42),
    ]
    barrel = make_lathe(name=f"{name}_LensBarrel", profile_rz=lens_prof, loc=(bx + 0.04, by - 0.19, bz + 0.43), rot=(math.radians(90), 0, 0), segments=64, close_caps=False, material_preset="anodized_metal", color=(0.12, 0.12, 0.14))
    objs.append(barrel)

    trim_ring = add_torus(name=f"{name}_LensSilverRing", loc=(bx + 0.04, by - 0.39, bz + 0.43), major_radius=0.305, minor_radius=0.016, rot=(math.radians(90), 0, 0), color=(0.85, 0.86, 0.88))
    set_procedural_material(trim_ring, preset="chrome")
    objs.append(trim_ring)

    glass_el = add_sphere(name=f"{name}_LensGlass", loc=(bx + 0.04, by - 0.61, bz + 0.43), radius=0.22, scale=(1.0, 0.35, 1.0), color=(0.24, 0.52, 0.78))
    set_procedural_material(glass_el, preset="glass", color=(0.28, 0.56, 0.82))
    objs.append(glass_el)

    # Viewfinder window, hot shoe, shutter dial, ISO dial, strap lugs
    vf = add_box(name=f"{name}_Viewfinder", loc=(bx - 0.42, by - 0.22, bz + 0.84), scale=(0.20, 0.06, 0.10), color=(0.12, 0.24, 0.38))
    set_procedural_material(vf, preset="glass")
    objs.append(vf)

    hot_shoe = add_box(name=f"{name}_HotShoe", loc=(bx + 0.04, by, bz + 0.935), scale=(0.22, 0.20, 0.04), color=(0.82, 0.84, 0.86))
    set_procedural_material(hot_shoe, preset="chrome")
    objs.append(hot_shoe)

    shutter = add_cylinder(name=f"{name}_ShutterDial", loc=(bx - 0.38, by - 0.02, bz + 0.96), radius=0.11, depth=0.09, vertices=32, color=(0.76, 0.78, 0.82))
    set_procedural_material(shutter, preset="silver")
    objs.append(shutter)

    release = add_cylinder(name=f"{name}_ShutterBtn", loc=(bx - 0.56, by - 0.04, bz + 0.95), radius=0.055, depth=0.07, vertices=24, color=(0.86, 0.20, 0.16))
    set_procedural_material(release, preset="anodized_metal", color=(0.86, 0.20, 0.16))
    objs.append(release)

    iso_dial = add_cylinder(name=f"{name}_RewindKnob", loc=(bx + 0.48, by, bz + 0.96), radius=0.10, depth=0.09, vertices=24, color=(0.76, 0.78, 0.82))
    set_procedural_material(iso_dial, preset="silver")
    objs.append(iso_dial)

    for li, lx in enumerate((-0.72, 0.72), start=1):
        lug = add_torus(name=f"{name}_StrapLug{li}", loc=(bx + lx, by, bz + 0.70), major_radius=0.05, minor_radius=0.015, rot=(0, math.radians(90), 0), color=(0.82, 0.84, 0.86))
        set_procedural_material(lug, preset="chrome")
        objs.append(lug)

    return {"objects": objs, "top_z": round(bz + 1.01, 4), "center": [bx, by, bz + 0.48]}


def build_espresso_machine(name="EspressoMachine", loc=(0, 0, 0)):
    """Builds a commercial stainless steel espresso machine with pressure gauge, portafilter, drip tray, steam wand, and glazed espresso cup."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    counter = add_box(name=f"{name}_WalnutCounter", loc=(bx, by, bz + 0.04), scale=(2.2, 1.8, 0.08), color=(0.20, 0.11, 0.06))
    add_bevel(counter, width=0.015)
    set_procedural_material(counter, preset="walnut")
    objs.append(counter)

    top_c = bz + 0.075
    drip = add_box(name=f"{name}_DripTray", loc=(bx, by - 0.16, top_c + 0.06), scale=(1.05, 0.88, 0.12), color=(0.76, 0.78, 0.82))
    add_bevel(drip, width=0.012)
    set_procedural_material(drip, preset="brushed_metal")
    objs.append(drip)

    tower = add_box(name=f"{name}_BoilerBody", loc=(bx, by + 0.24, top_c + 0.62), scale=(1.02, 0.62, 1.24), color=(0.82, 0.84, 0.88))
    add_bevel(tower, width=0.025, segments=3)
    set_procedural_material(tower, preset="brushed_metal")
    objs.append(tower)

    # Recessed front group head + wooden-handle portafilter
    gh = add_cylinder(name=f"{name}_GroupHead", loc=(bx, by - 0.14, top_c + 0.82), radius=0.16, depth=0.20, vertices=36, color=(0.88, 0.90, 0.92))
    set_procedural_material(gh, preset="chrome")
    objs.append(gh)

    pf_basket = add_cylinder(name=f"{name}_PortafilterBasket", loc=(bx, by - 0.14, top_c + 0.69), radius=0.12, depth=0.10, vertices=32, color=(0.88, 0.90, 0.92))
    set_procedural_material(pf_basket, preset="chrome")
    objs.append(pf_basket)

    pf_handle = add_strut(f"{name}_PortafilterHandle", p0=(bx, by - 0.22, top_c + 0.69), p1=(bx - 0.12, by - 0.66, top_c + 0.63), r0=0.030, r1=0.042, material_preset="walnut")
    objs.append(pf_handle)

    # Pressure gauge bezel + white face + glass
    gauge_rim = add_cylinder(name=f"{name}_GaugeBezel", loc=(bx + 0.28, by - 0.08, top_c + 0.98), radius=0.10, depth=0.05, rot=(math.radians(90), 0, 0), vertices=32, color=(0.88, 0.90, 0.92))
    set_procedural_material(gauge_rim, preset="chrome")
    objs.append(gauge_rim)
    gauge_face = add_cylinder(name=f"{name}_GaugeFace", loc=(bx + 0.28, by - 0.102, top_c + 0.98), radius=0.082, depth=0.015, rot=(math.radians(90), 0, 0), vertices=32, color=(0.96, 0.95, 0.92))
    set_procedural_material(gauge_face, preset="ceramic_glaze", color=(0.96, 0.95, 0.92))
    objs.append(gauge_face)

    # Steam wand
    wand = make_tube_along_curve(
        name=f"{name}_SteamWand",
        points=[(bx - 0.34, by - 0.08, top_c + 0.92), (bx - 0.38, by - 0.26, top_c + 0.72), (bx - 0.40, by - 0.32, top_c + 0.42)],
        radius=0.018,
        material_preset="chrome",
    )
    objs.append(wand)

    # Glazed white ceramic espresso cup on drip tray
    cup_loc = (bx, by - 0.14, top_c + 0.115)
    cup = build_coffee_mug(name=f"{name}_Cup", loc=cup_loc, height=0.28, radius=0.14, color=(0.95, 0.95, 0.93), has_coaster=True)
    objs.extend(cup["objects"])

    return {"objects": objs, "top_z": round(top_c + 1.24, 4), "center": [bx, by, top_c + 0.62]}


def build_telescope(name="BrassTelescope", loc=(0, 0, 0)):
    """Builds a polished antique brass refractor telescope mounted on a 3-legged walnut wooden tripod."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    hub_z = bz + 1.18
    hub = add_cylinder(name=f"{name}_TripodHub", loc=(bx, by, hub_z), radius=0.14, depth=0.10, vertices=24, color=(0.78, 0.60, 0.24))
    set_procedural_material(hub, preset="brass")
    objs.append(hub)

    # 3 grounded walnut tripod legs with brass ferrules
    for i in range(3):
        ang = math.radians(90.0 + 120.0 * i)
        foot_x = bx + 0.66 * math.cos(ang)
        foot_y = by + 0.66 * math.sin(ang)
        top_x = bx + 0.10 * math.cos(ang)
        top_y = by + 0.10 * math.sin(ang)
        leg = add_strut(f"{name}_TripodLeg{i + 1}", p0=(foot_x, foot_y, bz + 0.02), p1=(top_x, top_y, hub_z), r0=0.032, r1=0.044, material_preset="walnut")
        objs.append(leg)
        ferrule = add_cylinder(name=f"{name}_LegTip{i + 1}", loc=(foot_x, foot_y, bz + 0.03), radius=0.038, depth=0.06, vertices=18, color=(0.78, 0.60, 0.24))
        set_procedural_material(ferrule, preset="brass")
        objs.append(ferrule)

    # Equatorial yoke + main stepped brass optical tube aimed upward toward -Y
    yoke = add_strut(f"{name}_MountStem", p0=(bx, by, hub_z + 0.04), p1=(bx, by, hub_z + 0.24), r0=0.055, r1=0.055, material_preset="brass")
    objs.append(yoke)

    tube_center = (bx, by, hub_z + 0.28)
    tube_rot = (math.radians(114.0), 0.0, 0.0)
    tube_prof = [
        (0.05, -0.78),
        (0.06, -0.72),
        (0.06, -0.52),
        (0.11, -0.48),
        (0.115, 0.05),
        (0.135, 0.10),
        (0.14, 0.68),
        (0.16, 0.72),
        (0.16, 0.90),
        (0.135, 0.90),
        (0.135, 0.74),
    ]
    tube = make_lathe(name=f"{name}_OpticalTube", profile_rz=tube_prof, loc=tube_center, rot=tube_rot, segments=48, close_caps=False, material_preset="brass")
    objs.append(tube)

    # Glass objective lens inside front dew shield
    lens_pos = (bx, by - 0.70 * math.sin(math.radians(66.0)), hub_z + 0.28 + 0.70 * math.cos(math.radians(66.0)))
    lens = add_cylinder(name=f"{name}_ObjectiveLens", loc=lens_pos, radius=0.132, depth=0.03, rot=tube_rot, vertices=36, color=(0.35, 0.68, 0.95))
    set_procedural_material(lens, preset="glass", color=(0.35, 0.68, 0.95))
    objs.append(lens)

    return {"objects": objs, "top_z": round(hub_z + 0.75, 4), "center": [bx, by, bz + 0.85]}


def build_lighthouse(name="Lighthouse", loc=(0, 0, 0)):
    """Builds a red-and-white striped coastal lighthouse on a rocky base with iron gallery, glowing beacon, and copper dome."""
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    objs = []

    rock = add_cylinder(name=f"{name}_RockBase", loc=(bx, by, bz + 0.20), radius=1.55, depth=0.40, vertices=16, color=(0.24, 0.25, 0.27))
    add_displace_noise(rock, strength=0.08, scale=1.8)
    set_procedural_material(rock, preset="stone")
    objs.append(rock)

    # Tapered striped tower bands from Z=0.35 up to 3.15
    band_colors = [(0.92, 0.92, 0.90), (0.76, 0.10, 0.08), (0.92, 0.92, 0.90), (0.76, 0.10, 0.08)]
    z_bot = bz + 0.35
    band_h = 0.70
    r_base = 0.68
    for bi, col in enumerate(band_colors):
        r0 = r_base - bi * 0.065
        r1 = r_base - (bi + 1) * 0.065
        band = add_tapered_cylinder(name=f"{name}_TowerBand{bi + 1}", loc=(bx, by, z_bot + (bi + 0.5) * band_h), radius_bottom=r0, radius_top=r1, depth=band_h + 0.02, vertices=36, color=col, roughness=0.45)
        smooth(band)
        objs.append(band)

    top_tower_z = z_bot + 4 * band_h
    gallery = add_cylinder(name=f"{name}_GalleryDeck", loc=(bx, by, top_tower_z + 0.06), radius=0.58, depth=0.12, vertices=36, color=(0.14, 0.15, 0.18))
    add_bevel(gallery, width=0.015)
    set_procedural_material(gallery, preset="iron")
    objs.append(gallery)

    rail = add_torus(name=f"{name}_GalleryRail", loc=(bx, by, top_tower_z + 0.28), major_radius=0.54, minor_radius=0.018, color=(0.14, 0.15, 0.18))
    set_procedural_material(rail, preset="iron")
    objs.append(rail)

    for pi in range(8):
        ang = 2.0 * math.pi * pi / 8.0
        px, py = bx + 0.54 * math.cos(ang), by + 0.54 * math.sin(ang)
        objs.append(add_strut(f"{name}_RailPost{pi + 1}", p0=(px, py, top_tower_z + 0.10), p1=(px, py, top_tower_z + 0.28), r0=0.016, r1=0.016, material_preset="iron"))

    lantern_glass = add_hollow_cylinder(name=f"{name}_LanternGlass", loc=(bx, by, top_tower_z + 0.34), radius=0.38, depth=0.46, wall_thickness=0.02, vertices=32, color=(0.75, 0.88, 0.98))
    set_procedural_material(lantern_glass, preset="glass")
    objs.append(lantern_glass)

    beacon = add_sphere(name=f"{name}_BeaconLight", loc=(bx, by, top_tower_z + 0.34), radius=0.18, color=(1.0, 0.85, 0.42))
    set_material(beacon, name=f"{name}_BeaconEmit", color=(1.0, 0.86, 0.44), emission=8.0)
    objs.append(beacon)

    dome = add_cone(name=f"{name}_CopperDome", loc=(bx, by, top_tower_z + 0.72), radius1=0.44, radius2=0.0, depth=0.38, color=(0.18, 0.42, 0.36))
    smooth(dome)
    set_procedural_material(dome, preset="copper", color=(0.20, 0.46, 0.38))
    objs.append(dome)

    return {"objects": objs, "top_z": round(top_tower_z + 0.92, 4), "center": [bx, by, bz + 2.0]}


def build_rocket(name="Rocket", loc=(0, 0, 0), body_color=(0.92, 0.92, 0.95), accent_color=(0.78, 0.10, 0.08)):
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    body = add_cylinder(name=f"{name}_Fuselage", loc=(bx, by, bz + 1.3), radius=0.42, depth=2.0, color=body_color, roughness=0.25, metallic=0.3)
    smooth(body)
    nose = add_cone(name=f"{name}_NoseCone", loc=(bx, by, bz + 2.75), radius1=0.42, radius2=0.0, depth=0.9, color=accent_color, roughness=0.2)
    smooth(nose)
    nozzle = add_tapered_cylinder(name=f"{name}_Nozzle", loc=(bx, by, bz + 0.18), radius_bottom=0.28, radius_top=0.18, depth=0.36, color=(0.22, 0.22, 0.25), metallic=0.85, roughness=0.35)
    window = add_sphere(name=f"{name}_Porthole", loc=(bx, by - 0.36, bz + 1.6), radius=0.16, color=(0.30, 0.72, 0.95), roughness=0.08)
    objs = [nozzle, body, nose, window]
    for i, ang in enumerate((0, 120, 240), start=1):
        rad = math.radians(ang)
        fin = add_box(name=f"{name}_Fin{i}", loc=(bx + math.cos(rad) * 0.48, by + math.sin(rad) * 0.48, bz + 0.55), scale=(0.32, 0.06, 0.65), rot=(0, 0, rad), color=accent_color, roughness=0.25)
        objs.append(fin)
    return {"objects": objs, "top_z": round(bz + 3.2, 4), "center": [bx, by, bz + 1.6]}


def build_snowman(name="Snowman", loc=(0, 0, 0), scale=1.0):
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    s = float(scale)
    ground = add_plane(name=f"{name}_Snow", loc=(bx, by, bz), size=10.0 * s, color=(0.94, 0.96, 1.0), roughness=0.85)
    b1 = add_sphere(name=f"{name}_Bottom", loc=(bx, by, bz + 0.75 * s), radius=0.75 * s, color=(0.96, 0.98, 1.0), roughness=0.75)
    b2 = add_sphere(name=f"{name}_Middle", loc=(bx, by, bz + 1.82 * s), radius=0.52 * s, color=(0.96, 0.98, 1.0), roughness=0.75)
    b3 = add_sphere(name=f"{name}_Head", loc=(bx, by, bz + 2.60 * s), radius=0.36 * s, color=(0.96, 0.98, 1.0), roughness=0.75)
    nose = add_cone(name=f"{name}_CarrotNose", loc=(bx, by - 0.42 * s, bz + 2.60 * s), radius1=0.055 * s, radius2=0.0, depth=0.28 * s, rot=(math.radians(90), 0, 0), color=(0.95, 0.40, 0.04))
    hat_b = add_cylinder(name=f"{name}_HatBrim", loc=(bx, by, bz + 2.92 * s), radius=0.38 * s, depth=0.05 * s, color=(0.08, 0.08, 0.10), roughness=0.6)
    hat_t = add_cylinder(name=f"{name}_HatTop", loc=(bx, by, bz + 3.16 * s), radius=0.25 * s, depth=0.45 * s, color=(0.08, 0.08, 0.10), roughness=0.6)
    for o in (b1, b2, b3, nose, hat_b, hat_t):
        smooth(o)
    return {"objects": [ground, b1, b2, b3, nose, hat_b, hat_t], "top_z": round(bz + 3.4 * s, 4), "center": [bx, by, bz + 1.6 * s]}


def build_vase(name="Vase", loc=(0, 0, 0), color=(0.18, 0.42, 0.56), height=0.85, radius=0.28):
    bx, by, bz = float(loc[0]), float(loc[1]), float(loc[2])
    body = add_hollow_cylinder(name=f"{name}_Body", loc=(bx, by, bz + height * 0.5), radius=radius, depth=height, wall_thickness=0.035, vertices=48, color=color, roughness=0.10)
    set_material(body, name=f"{name}_GlazeMat", color=color, roughness=0.10, coat=1.0)
    add_subsurf(body, levels=2)
    smooth(body)
    return {"objects": [body], "top_z": round(bz + height, 4), "center": [bx, by, bz + height * 0.5]}


def frame_all():
    if not bpy:
        return
    try:
        meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        heroes = [o for o in meshes if _is_hero_prop(o)] or [o for o in meshes if not _is_ground_plane(o)] or meshes
        try:
            bpy.ops.object.select_all(action="DESELECT")
            for o in heroes:
                o.select_set(True)
        except Exception:
            pass

        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for space in area.spaces:
                        if space.type == "VIEW_3D":
                            space.shading.type = "MATERIAL"
                    region = next((r for r in area.regions if r.type == "WINDOW"), None)
                    if region:
                        with bpy.context.temp_override(window=window, area=area, region=region):
                            try:
                                bpy.ops.view3d.view_selected()
                            except Exception:
                                bpy.ops.view3d.view_all(center=False)
        try:
            bpy.ops.object.select_all(action="DESELECT")
        except Exception:
            pass
    except Exception:
        pass


def scene_summary():
    if not bpy:
        return []
    out = []
    for obj in bpy.context.scene.objects:
        out.append({
            "name": obj.name,
            "type": obj.type,
            "location": [round(float(v), 3) for v in obj.location],
            "dimensions": [round(float(v), 3) for v in obj.dimensions],
        })
    return out


BLENDER_HELPERS = {
    "clear_scene": clear_scene,
    "set_material": set_material,
    "set_procedural_material": set_procedural_material,
    "set_wood_material": set_wood_material,
    "add_box": add_box,
    "add_cylinder": add_cylinder,
    "add_hollow_cylinder": add_hollow_cylinder,
    "add_tapered_cylinder": add_tapered_cylinder,
    "add_strut": add_strut,
    "add_handle_arc": add_handle_arc,
    "add_sphere": add_sphere,
    "add_cone": add_cone,
    "add_torus": add_torus,
    "add_plane": add_plane,
    "add_light": add_light,
    "add_softbox_light": add_softbox_light,
    "add_studio_lighting": add_studio_lighting,
    "add_cyclorama_backdrop": add_cyclorama_backdrop,
    "setup_render_engine": setup_render_engine,
    "add_camera": add_camera,
    "auto_frame_camera": auto_frame_camera,
    "smooth": smooth,
    "add_bevel": add_bevel,
    "add_subsurf": add_subsurf,
    "add_crease_edges": add_crease_edges,
    "make_lathe": make_lathe,
    "make_loft": make_loft,
    "make_tube_along_curve": make_tube_along_curve,
    "make_extruded_profile": make_extruded_profile,
    "make_metaball_organic": make_metaball_organic,
    "make_truncated_icosahedron": make_truncated_icosahedron,
    "make_american_football": make_american_football,
    "make_wheel_assembly": make_wheel_assembly,
    "add_wheel_assembly": make_wheel_assembly,
    "add_lathe": make_lathe,
    "add_loft": make_loft,
    "add_tube_along_curve": make_tube_along_curve,
    "add_extruded_profile": make_extruded_profile,
    "add_metaball_organic": make_metaball_organic,
    "bool_op": bool_op,
    "mirror_x": mirror_x,
    "add_solidify": add_solidify,
    "add_array": add_array,
    "add_voxel_remesh": add_voxel_remesh,
    "add_displace_noise": add_displace_noise,
    "add_weighted_normals": add_weighted_normals,
    "snap_to_ground": snap_to_ground,
    "stack_on": stack_on,
    "join_objects": join_objects,
    "make_collection": make_collection,
    "build_wooden_table": build_wooden_table,
    "build_coffee_mug": build_coffee_mug,
    "build_tree": build_tree,
    "build_house": build_house,
    "build_chair": build_chair,
    "build_desk_lamp": build_desk_lamp,
    "build_laptop": build_laptop,
    "build_car": build_car,
    "build_supercar": build_supercar,
    "build_motorcycle": build_motorcycle,
    "build_hourglass": build_hourglass,
    "build_camera": build_camera,
    "build_espresso_machine": build_espresso_machine,
    "build_telescope": build_telescope,
    "build_lighthouse": build_lighthouse,
    "build_rocket": build_rocket,
    "build_snowman": build_snowman,
    "build_vase": build_vase,
    "frame_all": frame_all,
    "scene_summary": scene_summary,
    "scene_audit": scene_audit,
}


def _render_diagnostic_views_impl(out_dir: str, resolution: int = 640, samples: int = 16) -> dict:
    if not bpy or Vector is None:
        return {"ok": False, "error": "bpy unavailable"}
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    orig_cam = scene.camera
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_path = scene.render.filepath

    # Ensure there is at least minimal lighting so renders are never unlit black
    if not any(o.type == "LIGHT" for o in scene.objects):
        add_studio_lighting()

    center, span = _hero_focus_bounds()
    dist = max(1.2, float(span) * 1.75)

    view_offsets = {
        "hero": Vector((dist * 0.85, -dist * 1.05, dist * 0.55)),
        "side": Vector((dist * 1.35, 0.0, dist * 0.15)),
        "back": Vector((-dist * 0.80, dist * 1.05, dist * 0.50)),
        "top": Vector((0.0, -dist * 0.15, dist * 1.45)),
    }

    setup_render_engine(samples=int(samples), resolution=(int(resolution), int(resolution)))
    temp_cam_data = bpy.data.cameras.new(name="MYAI_DiagCamData")
    temp_cam_data.lens = 50.0
    temp_cam_data.clip_start = max(0.005, float(span) * 0.01)
    temp_cam_data.clip_end = max(100.0, float(span) * 50.0)
    temp_cam = bpy.data.objects.new("MYAI_DiagCam", temp_cam_data)
    bpy.context.collection.objects.link(temp_cam)
    scene.camera = temp_cam

    views: dict = {}
    try:
        for vname, offset in view_offsets.items():
            cam_loc = center + offset
            temp_cam.location = cam_loc
            direction = center - cam_loc
            temp_cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
            out_path = os.path.join(out_dir, f"view_{vname}.png")
            scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            views[vname] = out_path
    finally:
        scene.camera = orig_cam
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.filepath = orig_path
        bpy.data.objects.remove(temp_cam, do_unlink=True)
        bpy.data.cameras.remove(temp_cam_data)

    return {"ok": True, "views": views, "audit": scene_audit()}


def _render_beauty_impl(out_path: str, resolution=(1280, 960), samples: int = 48) -> dict:
    if not bpy:
        return {"ok": False, "error": "bpy unavailable"}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    scene = bpy.context.scene
    if not any(o.type == "LIGHT" for o in scene.objects):
        add_studio_lighting()
    if scene.camera is None:
        auto_frame_camera(padding=1.55)
    orig_rx = scene.render.resolution_x
    orig_ry = scene.render.resolution_y
    orig_path = scene.render.filepath
    try:
        setup_render_engine(samples=int(samples), resolution=(int(resolution[0]), int(resolution[1])))
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
    finally:
        scene.render.resolution_x = orig_rx
        scene.render.resolution_y = orig_ry
        scene.render.filepath = orig_path
    return {"ok": True, "path": out_path, "audit": scene_audit()}


def _execute_request(req: dict) -> dict:
    cmd = req.get("cmd", "")
    version_str = ".".join(str(x) for x in bpy.app.version) if bpy else "unknown"

    if cmd == "ping":
        return {"ok": True, "blender_version": version_str, "objects": len(bpy.context.scene.objects) if bpy else 0}

    if cmd == "inspect":
        return {"ok": True, "blender_version": version_str, "objects": scene_summary()}

    if cmd == "audit":
        return {"ok": True, "blender_version": version_str, "objects": scene_summary(), "audit": scene_audit()}

    if cmd == "render_views":
        out_dir = req.get("out_dir") or "/tmp/myai_blender_views"
        res = int(req.get("resolution", 640))
        samples = int(req.get("samples", 16))
        try:
            r = _render_diagnostic_views_impl(out_dir=out_dir, resolution=res, samples=samples)
            r["blender_version"] = version_str
            return r
        except Exception as exc:
            return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}

    if cmd == "render_beauty":
        out_path = req.get("out_path") or "/tmp/myai_blender_beauty.png"
        resolution = req.get("resolution") or [1280, 960]
        samples = int(req.get("samples", 48))
        try:
            r = _render_beauty_impl(out_path=out_path, resolution=resolution, samples=samples)
            r["blender_version"] = version_str
            return r
        except Exception as exc:
            return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}

    if cmd == "save_blend":
        fp = req.get("filepath") or ""
        if not fp:
            return {"ok": False, "error": "Missing filepath"}
        try:
            os.makedirs(os.path.dirname(os.path.abspath(fp)), exist_ok=True)
            bpy.ops.wm.save_as_mainfile(filepath=fp, copy=True)
            return {"ok": True, "filepath": fp}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}

    if cmd == "load_blend":
        fp = req.get("filepath") or ""
        if not fp or not os.path.isfile(fp):
            return {"ok": False, "error": f"Blend file not found: {fp}"}
        try:
            bpy.ops.wm.open_mainfile(filepath=fp)
            frame_all()
            return {"ok": True, "filepath": fp, "objects": scene_summary(), "audit": scene_audit()}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}

    if cmd == "exec":
        code = req.get("code", "")
        if not code.strip():
            return {"ok": False, "error": "Empty Blender Python script"}

        stdout_buf = io.StringIO()
        ns = {
            "__name__": "__main__",
            "bpy": bpy,
            "bmesh": bmesh,
            "math": math,
            "random": random,
            "Vector": Vector,
            "Euler": Euler,
            "Matrix": Matrix,
        }
        if np is not None:
            ns["np"] = np
            ns["numpy"] = np
        ns.update(BLENDER_HELPERS)

        try:
            with redirect_stdout(stdout_buf):
                exec(compile(code, "<docai_blender>", "exec"), ns, ns)
            frame_all()
            return {
                "ok": True,
                "blender_version": version_str,
                "stdout": stdout_buf.getvalue(),
                "objects": scene_summary(),
                "audit": scene_audit(),
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "stdout": stdout_buf.getvalue(),
            }

    return {"ok": False, "error": f"Unknown Blender bridge command: {cmd}"}


def _process_queue():
    while not _CMD_QUEUE.empty():
        try:
            req, reply_holder, done_event = _CMD_QUEUE.get_nowait()
        except queue.Empty:
            break
        try:
            reply_holder["reply"] = _execute_request(req)
        except Exception as exc:
            reply_holder["reply"] = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        finally:
            done_event.set()
    return 0.15


def _socket_server_loop():
    if os.path.exists(SOCKET_PATH):
        try:
            os.remove(SOCKET_PATH)
        except OSError:
            pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCKET_PATH)
    srv.listen(8)

    try:
        bound_stat = os.stat(SOCKET_PATH)
    except OSError:
        bound_stat = None

    def _cleanup_socket():
        try:
            srv.close()
        except Exception:
            pass
        if bound_stat is not None:
            try:
                cur_stat = os.stat(SOCKET_PATH)
                if (cur_stat.st_dev, cur_stat.st_ino) == (bound_stat.st_dev, bound_stat.st_ino):
                    os.remove(SOCKET_PATH)
            except OSError:
                pass

    atexit.register(_cleanup_socket)

    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            break
        try:
            chunks = []
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                chunks.append(data)
                if b"\n" in data:
                    break
            raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
            if not raw:
                conn.close()
                continue
            req = json.loads(raw)
            reply_holder = {}
            done_event = threading.Event()
            _CMD_QUEUE.put((req, reply_holder, done_event))
            if done_event.wait(timeout=300.0):
                resp = reply_holder.get("reply", {"ok": False, "error": "No reply"})
            else:
                resp = {"ok": False, "error": "Timed out waiting for Blender main thread"}
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


def register():
    global _SERVER_STARTED
    if bpy is None:
        return
    if getattr(bpy.app, "background", False) or os.environ.get("DOCAI_BLENDER_NO_BRIDGE") == "1":
        return
    if _SERVER_STARTED or getattr(sys, "_docai_blender_bridge_started", False):
        return
    _SERVER_STARTED = True
    sys._docai_blender_bridge_started = True
    t = threading.Thread(target=_socket_server_loop, daemon=True)
    t.start()
    if not bpy.app.timers.is_registered(_process_queue):
        bpy.app.timers.register(_process_queue, first_interval=0.15, persistent=True)


def unregister():
    if bpy and bpy.app.timers.is_registered(_process_queue):
        bpy.app.timers.unregister(_process_queue)


if bpy is not None:
    register()
