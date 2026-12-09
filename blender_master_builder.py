"""
Blender 5.3 Studio Perfection Engine (Up-to-2-Hour Iterative Builder)
Orchestrates multi-stage 3D modeling inside live Blender 5.3:
  Blueprint -> Modular Script Synthesis -> Auto-Debug -> Multi-Angle EEVEE Renders ->
  2x2 Contact Sheet + Pixel Heuristics -> Multimodal Visual Critic ->
  Monotonic .blend Checkpoint Ratchet -> Progressive Refinement -> Studio Beauty Render.
"""

import ast
import json
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageStat

import blender_bridge
from llm_provider import UnifiedLLMClient, VisionUnavailableError, extract_json_object
from ollama_client import OllamaCancelledError

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECTS_ROOT = os.path.join(WORKSPACE_DIR, "blender_projects")
APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
BLENDER_MEMORY_PATH = os.path.join(APP_SUPPORT_MYAI, "blender_memory.jsonl")
_MEMORY_LOCK = threading.Lock()

EFFORT_PROFILES: Dict[str, Dict[str, Any]] = {
    "fast": {"budget_sec": 90, "max_iters": 1, "debug_retries": 2, "diag_res": 480, "diag_samples": 10, "beauty_samples": 24, "target_score": 8.4},
    "thorough": {"budget_sec": 300, "max_iters": 4, "debug_retries": 3, "diag_res": 560, "diag_samples": 12, "beauty_samples": 32, "target_score": 8.8},
    "deep": {"budget_sec": 900, "max_iters": 8, "debug_retries": 3, "diag_res": 640, "diag_samples": 16, "beauty_samples": 40, "target_score": 9.1},
    "master": {"budget_sec": 7200, "max_iters": 36, "debug_retries": 4, "diag_res": 640, "diag_samples": 16, "beauty_samples": 48, "target_score": 9.3},
}


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())).strip()


def _prompt_tokens(text: str) -> set:
    stop = {"a", "an", "the", "in", "on", "with", "and", "of", "for", "to", "build", "create", "make", "sculpt", "blender", "3d"}
    return {w for w in _norm_prompt(text).split() if len(w) > 1 and w not in stop}


def save_verified_blender_example(
    prompt: str,
    code: str,
    score: float,
    subject_type: str = "prop",
    objects_count: int = 0,
    memory_path: str = BLENDER_MEMORY_PATH,
) -> bool:
    """Stores or upgrades a verified 0-defect Blender 5.3 script in persistent few-shot memory."""
    norm = _norm_prompt(prompt)
    clean_code = (code or "").strip()
    if not norm or not clean_code:
        return False

    with _MEMORY_LOCK:
        os.makedirs(os.path.dirname(os.path.abspath(memory_path)), exist_ok=True)
        rows: List[Dict[str, Any]] = []
        if os.path.isfile(memory_path):
            try:
                with open(memory_path, "r", encoding="utf-8") as f:
                    for ln in f:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            rows.append(json.loads(ln))
                        except Exception:
                            pass
            except Exception:
                rows = []

        updated = False
        for row in rows:
            if row.get("norm_prompt") == norm:
                if float(score) >= float(row.get("score", 0.0)):
                    row["prompt"] = prompt.strip()
                    row["code"] = clean_code
                    row["score"] = round(float(score), 2)
                    row["subject_type"] = subject_type
                    row["objects_count"] = int(objects_count)
                    row["updated_at"] = datetime.now().isoformat()
                updated = True
                break

        if not updated:
            rows.append({
                "norm_prompt": norm,
                "prompt": prompt.strip(),
                "code": clean_code,
                "score": round(float(score), 2),
                "subject_type": subject_type,
                "objects_count": int(objects_count),
                "updated_at": datetime.now().isoformat(),
            })

        # Keep top 200 highest-scoring entries
        rows.sort(key=lambda r: (float(r.get("score", 0.0)), str(r.get("updated_at", ""))), reverse=True)
        rows = rows[:200]
        tmp = f"{memory_path}.tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, memory_path)
    return True


def retrieve_verified_blender_examples(
    prompt: str,
    top_k: int = 2,
    memory_path: str = BLENDER_MEMORY_PATH,
) -> List[Dict[str, Any]]:
    """Retrieves top-K closest verified 0-defect Blender 5.3 scripts by keyword overlap and score."""
    if not os.path.isfile(memory_path):
        return []
    q_toks = _prompt_tokens(prompt)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    try:
        with open(memory_path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    continue
                r_toks = _prompt_tokens(str(row.get("prompt", "")))
                overlap = len(q_toks & r_toks)
                union = max(1, len(q_toks | r_toks))
                jaccard = overlap / float(union)
                sim = jaccard * 10.0 + min(3.0, overlap * 0.75) + float(row.get("score", 7.0)) * 0.15
                if overlap > 0 or not q_toks:
                    scored.append((sim, row))
    except Exception:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    out: List[Dict[str, Any]] = []
    for idx, (_, row) in enumerate(scored[: max(1, int(top_k))]):
        code_limit = 12000 if idx == 0 else 4000
        out.append({
            "prompt": row.get("prompt", ""),
            "score": row.get("score", 0.0),
            "code": str(row.get("code", ""))[:code_limit],
        })
    return out

STAGES = ("form", "detail", "materials", "lighting_polish")
STAGE_GOALS = {
    "form": "Stage 1 (Primary Form & Proportions): Nail overall silhouette, anatomical/mechanical proportions, exact grounding on Z=0, and watertight part connections with zero floating pieces.",
    "detail": "Stage 2 (Secondary & Micro Geometry): Add rich surface details, bevels, seams, fasteners, panels, creases, handles, spokes, trims, eyes/ears/whiskers, or architectural moldings.",
    "materials": "Stage 3 (Procedural PBR Lookdev): Upgrade every mesh with rich `set_procedural_material` presets or custom BSDF node graphs, roughness/bump variation, and realistic color contrast.",
    "lighting_polish": "Stage 4 (Studio Lighting, Cyclorama & Framing): Tune 3-point lighting, AgX contrast, cyclorama backdrop, hero camera lens/angle, and final polish.",
}

BLENDER_API_REFERENCE = """Available Pre-Injected Blender 5.3 Studio Helpers (NO import needed, already in namespace: bpy, bmesh, math, random, Vector, Euler, Matrix):
- Scene & Staging:
  - clear_scene()
  - add_cyclorama_backdrop(name='StudioBackdrop', width=14.0, depth=14.0, height=7.0, curve_radius=2.5, color=(0.13,0.14,0.17), roughness=0.72)
  - add_studio_lighting(target=None, span=None, style='studio')  # style in ('studio','dramatic','daylight','warm_interior','night'); includes overhead softbox + gradient world reflections
  - add_softbox_light(name='StudioSoftbox', loc=(0,0,4.0), target=(0,0,0.6), width=5.0, length=1.4, energy=450.0, color=(1.0,0.98,0.96))
  - auto_frame_camera(padding=1.55, lens=50.0)
  - setup_render_engine(samples=32, resolution=(1280,960))
  - frame_all()
- Precision Geometry Generators (bmesh-native):
  - make_lathe(name, profile_rz=[(r,z),...], loc=(0,0,0), rot=(0,0,0), segments=64, close_caps=True, color=..., material_preset=...)
  - make_loft(name, sections=[[(x,y,z),...], ...], loc=(0,0,0), rot=(0,0,0), cap_start=True, cap_end=True, color=..., material_preset=...)  # Each station MUST advance along the loft axis (e.g. y = -2.2 + 4.4 * t) — never leave all stations at y=0!
  - make_tube_along_curve(name, points=[(x,y,z),...], radius=0.05, radii=[...], resolution=16, bevel_res=8, smooth_spline=True, loc=(0,0,0), color=..., material_preset=...)
  - make_extruded_profile(name, points_xy=[(x,y),...], depth=0.2, loc=(0,0,0), rot=(0,0,0), bevel_width=0.01, bevel_segments=3, color=..., material_preset=...)  # points_xy lies FLAT in horizontal XY plane and extrudes +Z; pass rot=(math.radians(90),0,0) to stand upright in XZ!
  - make_metaball_organic(name, blobs=[{'type':'BALL'|'CAPSULE'|'ELLIPSOID','co':(x,y,z),'radius':0.3,'size_x':1,'size_y':1,'size_z':1,'rot':(0,0,0),'p0':(x,y,z),'p1':(x,y,z),'negative':False}], resolution=0.03, threshold=0.6, loc=(0,0,0), smooth_iters=2, color=..., material_preset=...)  # Exact world dimensions (radius * size_x/y/z) voxel-fused smoothly; CAPSULE aligns to longest axis or p0->p1!
  - make_wheel_assembly(name='Wheel', loc=(x,y,r), radius=0.34, width=0.25, spokes=5, axis='X', side=1, rim_color=(0.76,0.78,0.82), caliper_color=(0.82,0.06,0.05))  # Returns ONE complete pre-textured multi-material Object (tire+rim+spokes+rotor+caliper); do NOT overwrite with set_procedural_material(). Set side=+1 on +X right side, side=-1 on -X left side!
  - make_truncated_icosahedron(name='SoccerBall', loc=(0,0,0.5), radius=0.5, seam_inset=0.014, pent_color=(0.04,0.04,0.05), hex_color=(0.94,0.94,0.91))
  - make_american_football(name='AmericanFootball', loc=(0,0,0.28), length=0.92, radius=0.28, color=(0.34,0.14,0.06))
  - add_strut(name, p0=(x0,y0,z0), p1=(x1,y1,z1), r0=0.05, r1=None, vertices=24, color=..., material_preset=...)  # Connects exact 3D points p0->p1 with zero Euler guesswork; ALWAYS use for tripod legs, chair legs, spokes, trusses, branches, and angled struts!
- Primitives:
  - add_box(name, loc, scale, rot=(0,0,0), color=..., roughness=0.4, metallic=0.0)  # scale=(width_x, depth_y, height_z) is FULL dimensions (1x1x1 cube, NOT half-extents: e.g. 1.8m wide shelf uses scale=(1.8, 0.36, 0.04), spanning loc.x ± 0.9)
  - add_cylinder(name, loc, radius, depth, rot=(0,0,0), vertices=32, color=..., roughness=0.4, metallic=0.0)
  - add_hollow_cylinder(name, loc, radius, depth, wall_thickness=0.06, rot=(0,0,0), vertices=48, color=..., roughness=0.25)
  - add_tapered_cylinder(name, loc, radius_bottom, radius_top, depth, rot=(0,0,0), vertices=32, color=..., roughness=0.5)
  - add_handle_arc(name, loc, major_radius=0.35, minor_radius=0.06, arc_deg=200.0, rot=(0,0,0), color=...)
  - add_sphere(name, loc, radius=0.5, scale=(1,1,1), segments=32, color=...)
  - add_cone(name, loc, radius1=0.5, radius2=0.0, depth=1.0, rot=(0,0,0), color=...)
  - add_torus(name, loc, major_radius=0.5, minor_radius=0.15, rot=(0,0,0), color=...)
  - add_plane(name, loc, size=10.0, rot=(0,0,0), color=...)
- Modifiers & Placement:
  - bool_op(target, cutter, operation='DIFFERENCE'|'UNION'|'INTERSECT', apply_mod=True)
  - mirror_x(obj, merge=True, clipping=True)
  - add_bevel(obj, width=0.02, segments=3), add_crease_edges(obj, angle_deg=35.0, crease=0.88), add_subsurf(obj, levels=2), add_solidify(obj, thickness=0.03), add_array(obj, count=4, offset=(1,0,0)), add_voxel_remesh(obj, voxel_size=0.02), add_displace_noise(obj, strength=0.03, scale=2.0), add_weighted_normals(obj), smooth(obj)
  - snap_to_ground(obj, z=0.0), stack_on(obj, base_obj, overlap=0.004), join_objects(objs, name), make_collection(name)
- Procedural PBR Materials:
  - set_procedural_material(obj, preset=..., color=..., secondary_color=..., scale=6.0, roughness=None, metallic=None, coat=None, bump_strength=None, emission=None)
    Presets: 'wood', 'walnut', 'oak', 'pine', 'mahogany', 'bark', 'brushed_metal', 'anodized_metal', 'steel', 'iron', 'titanium', 'chrome', 'silver', 'gold', 'brass', 'copper', 'bronze', 'ceramic_glaze', 'porcelain', 'leather', 'fabric', 'velvet', 'rubber', 'matte_plastic', 'glossy_plastic', 'glass', 'frosted_glass', 'tinted_glass', 'water', 'stone', 'marble', 'concrete', 'brick', 'foliage', 'moss', 'fur_coat', 'fur', 'feathers', 'scales', 'skin_sss', 'car_paint', 'carbon_fiber', 'snow', 'ice', 'sand', 'paper', 'emissive_neon'
  - set_material(obj, name, color, roughness, metallic, emission, coat, transmission, ior, subsurface, sheen, alpha)
  - set_wood_material(obj, name, color_dark, color_light, roughness)
"""

BLUEPRINT_SYSTEM_PROMPT = """You are a Principal 3D Technical Artist & Lookdev Supervisor for Blender 5.3.
Design a concrete, physically accurate 3D construction blueprint in JSON for the user's request.
Think carefully about real-world geometry, silhouette, proportions, sub-assemblies, and materials.
Important conventions:
- ALL subjects (characters, animals, vehicles, furniture, gadgets, architecture) MUST face `-Y` (forward is `-Y`, right is `+X`, up is `+Z`), because the studio Hero camera sits at `(+X, -Y, +Z)`.
- Blender 5.3 renders in EEVEE on polygon meshes using procedural `Principled BSDF` shaders — NEVER request Cycles-only nodes, hair particle systems, or `Principled Hair BSDF` in `perfection_checklist`.
Return strictly valid JSON with keys:
- "subject_type": "prop" | "character_animal" | "architecture" | "vehicle" | "environment" | "scene"
- "clear_first": boolean (false ONLY if user explicitly says "add to", "modify", "move", "recolor" existing scene; otherwise true)
- "real_world_dimensions": [width_x, depth_y, height_z] in Blender units (normalized ~1.0 to 6.0 units span)
- "lighting_style": "studio" | "dramatic" | "daylight" | "warm_interior" | "night"
- "use_cyclorama": boolean (true for studio props/products/characters; false for outdoor/architecture/environments)
- "components": array of objects, each with:
  {"name": str, "geometry_strategy": str, "parent_or_ground": str, "position_hint": str, "material_preset": str, "color_rgb": [r,g,b]}
- "detail_plan": array of strings listing secondary/micro details that separate an amateur blockout from a hero asset
- "perfection_checklist": array of 5-8 verifiable visual criteria that must hold across front, side, back, and top views."""

BUILDER_SYSTEM_PROMPT = f"""You are an elite Blender 5.3 Python & BMesh 3D Artist.
Write clean, self-contained, modular Python code that executes inside Blender 5.3 with zero errors and builds a studio-grade 3D model.

{BLENDER_API_REFERENCE}

CRITICAL ENGINEERING RULES:
1. Return ONLY raw executable Python code (no markdown fences unless unavoidable, no prose).
2. Center the main hero assembly at X=0, Y=0, resting flush on Z=0, and ALWAYS orient the FRONT of the subject toward `-Y` (forward is `-Y`, left/right along `±X`, up `+Z`) so the Hero camera at `(+X, -Y, +Z)` frames the face/front cleanly! NEVER leave floating disconnected sub-parts, NEVER call `snap_to_ground()` on just one piece of a multi-part assembly after placing other parts (place everything coherently from Z=0 up), and NEVER use `join_objects()` to mask disconnected floating parts; rest props naturally on `Z=0` (or on a stand/base), NEVER hovering mid-air on a hanging cable.
3. Organize your script into clear helper functions per sub-assembly (`build_body()`, `build_details()`, `setup_stage()`, `main()`) and call `main()` at the end.
4. NEVER use crude block primitives where sculpted/curved/custom geometry is warranted:
   - For soccer balls -> `make_truncated_icosahedron` (or custom bmesh geodesic panels).
   - For American footballs -> `make_american_football`.
   - For organic animals/characters/creatures -> ALWAYS face `-Y`: fuse **torso + neck + head + tapered muzzle/snout** together in ONE cohesive `make_metaball_organic` call so there is no awkward neck seam; add **glossy dark eyes with subtle catchlight highlights** facing `-Y`, a distinct **nose/beak**, **pointed/sculpted ears with contrasting inner-ear surfaces**, **contrasting chest/cheek/belly fur ruff**, **full limbs/forelegs connecting shoulders/hips smoothly down to grounded paws on Z=0** (via `make_tube_along_curve` or `add_strut` + sculpted toes — never detached ball pebbles!), and **plush curved tails** with gradual `radii` taper (e.g. `[0.10, 0.18, 0.25, 0.26, 0.22, 0.14, 0.06]`, never an abrupt sharp cone spike) with a contrasting tail tip! Use `Principled BSDF` (`set_procedural_material(..., preset='fur_coat'|'feathers'|'scales')`) — NEVER `Principled Hair BSDF` on meshes.
   - For cars/vehicles/aircraft/motorcycles -> NEVER use a coarse 5×6 loft + Subsurf (it melts into a soap-bar blob!). Always build sculpted bodies with **>= 10 longitudinal stations × >= 14 vertices per cross-section**, carve recessed **wheel arches, side air intakes, and cockpit recesses with `bool_op(..., 'DIFFERENCE')`**, call **`add_crease_edges(obj, angle_deg=32.0, crease=0.85)` BEFORE `add_subsurf(obj, levels=2)`** so fender flares and character lines stay razor-sharp, use **`make_wheel_assembly(...)`** for every wheel (never plain flat discs!), and include recessed multi-part LED headlights behind glass lenses, grille slats, stalked side mirrors, rear diffuser fins, twin exhaust tips, and seats/dashboard inside a tinted-glass cabin!
   - For hero products (cameras, watches, espresso machines, headphones) -> build **30–80 crisp parts** using `add_crease_edges` + bevels, recessed glass lenses/dials, knurled rings, buttons, fasteners, and contrasting brushed metal / matte polymer / glass PBR materials.
   - For vessels/bottles/lamps/cups/wheels/pillars -> `make_lathe` or `add_hollow_cylinder` + `make_tube_along_curve`.
   - For tripod legs, chair legs, spokes, trusses, branches, and angled struts -> ALWAYS use `add_strut(name, p0, p1, r0, r1, ...)` instead of hand-computing Euler angles!
   - For cabinets/bookshelves/furniture/weapons/gadgets -> use exact full-extent `add_box` dimensions (`scale=(W, D, H)` spans `±W/2, ±D/2, ±H/2`), `make_loft` / `make_extruded_profile` / `bool_op` + bevels + weighted normals + fasteners/trim.
5. Assign a realistic procedural or Principled BSDF material to EVERY mesh object (`set_procedural_material` or `set_material`).
6. NEVER import `os`, `subprocess`, `socket`, `urllib`, `shutil`, or touch files/network inside the Blender script. Only use `bpy`, `bmesh`, `math`, `random`, `Vector`, `Euler`, `Matrix`, and the injected helpers.
7. Never use `bpy.ops.mesh.primitive_*` inside Edit Mode or rely on active viewport selection when `bmesh` or the injected helpers work directly.
8. Finish `main()` with studio staging (`add_cyclorama_backdrop` if appropriate or ground plane), `add_studio_lighting(...)`, `auto_frame_camera(...)`, `setup_render_engine(...)`, and `frame_all()`."""

CRITIC_SYSTEM_PROMPT = """You are a merciless Principal 3D Art Director inspecting a 2x2 multi-angle Blender 5.3 render contact sheet (HERO 3/4, SIDE PROFILE, BACK 3/4, TOP-DOWN) plus a geometric scene audit.
Judge strictly against real-world reference anatomy/engineering, silhouette fidelity, surface detail, part attachment, PBR materials, and lighting.
Note: Blender 5.3 renders with EEVEE on polygon meshes using procedural `Principled BSDF` shaders — NEVER demand `Principled Hair BSDF`, hair particle systems, or Cycles-only nodes; evaluate organic coats/feathers/scales by sculpted silhouette tufts, multi-tone color contrast (e.g., fur coat + chest ruff + ear interiors + tail tip), sheen, procedural bump, and rim lighting. Front-facing subjects should face `-Y` toward HERO 3/4.
Do NOT inflate scores: a crude primitive blockout is 2.0-4.5; decent recognizable geometry with missing details or stiff proportions is 5.0-7.2; refined detailed work with minor flaws is 7.5-8.8; true showcase perfection is 9.3+.

Return strictly valid JSON with keys:
- "scores": {
    "overall": float (0-10),
    "silhouette": float (0-10),
    "proportions": float (0-10),
    "connections": float (0-10),
    "detail": float (0-10),
    "materials_lighting": float (0-10)
  }
- "visual_defects": array of specific defects observed in HERO, SIDE, BACK, or TOP views (empty if none)
- "passed_checklist": array of satisfied items from the blueprint checklist
- "missing_checklist": array of unmet items from the blueprint checklist
- "next_pass_instructions": concrete string (not viewport bpy.ops selection snippets!) giving exact geometric coordinates, full-dimension `add_box` widths, `add_strut(p0, p1)` endpoints, `make_lathe` / `make_loft` / `make_tube_along_curve` / `make_metaball_organic` structure, PBR material, and lighting fixes for the next Python build pass."""

OLLAMA_BUILDER_SYSTEM_PROMPT = """You are an elite Blender 5.3 Python & BMesh 3D Artist.
Output ONLY raw executable Python code starting with `clear_scene()` or `def` — NEVER output JSON (`{"reasoning":...}`), NEVER output markdown prose.
Already in scope (NO imports required): bpy, bmesh, math, random, Vector, Euler, Matrix.
Pre-injected Blender 5.3 helpers:
- clear_scene(), add_cyclorama_backdrop(name='StudioBackdrop', color=(0.13,0.14,0.17), roughness=0.72), add_studio_lighting(style='studio'), add_softbox_light(name, loc, target, width, length, energy, color), auto_frame_camera(padding=1.45, lens=52.0), setup_render_engine(samples=32, resolution=(1280,960)), frame_all()
- add_box(name, loc, scale, rot=(0,0,0), color=...), add_cylinder(name, loc, radius, depth, rot=(0,0,0), vertices=32, color=...), add_hollow_cylinder(name, loc, radius, depth, wall_thickness=0.06, color=...), add_tapered_cylinder(name, loc, radius_bottom, radius_top, depth, rot=(0,0,0), color=...), add_strut(name, p0, p1, r0=0.05, r1=None, color=..., material_preset=...), add_handle_arc(name, loc, major_radius=0.35, minor_radius=0.06, arc_deg=200.0, rot=(0,0,0), color=...), add_sphere(name, loc, radius=0.5, scale=(1,1,1), color=...), add_cone(name, loc, radius1=0.5, radius2=0.0, depth=1.0, rot=(0,0,0), color=...), add_torus(name, loc, major_radius=0.5, minor_radius=0.15, rot=(0,0,0), color=...), add_plane(name, loc, size=10.0, color=...)
- make_lathe(name, profile_rz=[(r,z),...], loc=(0,0,0), segments=64, color=..., material_preset=...), make_loft(name, sections=[...], material_preset=...), make_tube_along_curve(name, points=[...], radius=0.05, radii=[...], material_preset=...), make_extruded_profile(name, points_xy=[...], depth=0.2, loc=(0,0,0), rot=(0,0,0), material_preset=...), make_metaball_organic(name, blobs=[{'type':'BALL'|'ELLIPSOID'|'CAPSULE','co':(x,y,z),'radius':0.3,'size_x':1,'size_y':1,'size_z':1}], resolution=0.03, color=..., material_preset=...), make_wheel_assembly(name='Wheel', loc=(x,y,r), radius=0.34, width=0.25, spokes=5, side=1, rim_color=..., caliper_color=...), make_truncated_icosahedron(...), make_american_football(...)
- bool_op(target, cutter, operation='DIFFERENCE'), mirror_x(obj), add_bevel(obj, width=0.01, segments=3), add_crease_edges(obj, angle_deg=35.0, crease=0.88), add_subsurf(obj, levels=2), add_weighted_normals(obj), snap_to_ground(obj, z=0.0), stack_on(obj, base_obj), join_objects(objs, name)
- set_procedural_material(obj, preset='wood'|'walnut'|'ceramic_glaze'|'brass'|'gold'|'brushed_metal'|'steel'|'chrome'|'copper'|'leather'|'fabric'|'rubber'|'glass'|'stone'|'marble'|'fur_coat'|'foliage'|'car_paint'|'paper'|'emissive_neon', color=..., roughness=..., metallic=...)
- set_material(obj, name, color=(r,g,b), roughness=0.4, metallic=0.0, coat=0.0, transmission=0.0, emission=0.0)
Rules: Center at X=0, Y=0 flush on Z=0; front faces `-Y`; `add_box` scale=(W,D,H) is FULL size; use `add_strut(p0, p1)` for angled legs/struts; NEVER import os/sys/subprocess/open; call `main()` at the end."""


def _slugify(text: str, max_len: int = 28) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "scene").lower()).strip("_")
    return (s[:max_len] or "scene").strip("_")


def format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    hrs, rem = divmod(secs, 3600)
    mins, s = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {s:02d}s"
    if mins > 0:
        return f"{mins}m {s:02d}s"
    return f"{s}s"


def extract_python_code(raw: str) -> str:
    """Strips markdown fences and leading/trailing explanation prose from generated Python code."""
    txt = (raw or "").strip()
    if not txt:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", txt, flags=re.IGNORECASE)
    if blocks:
        # Prefer the longest valid python block
        blocks.sort(key=len, reverse=True)
        return blocks[0].strip()
    if "```" in txt:
        # Handle unclosed opening markdown fence (e.g. truncated or trailing fence missing)
        cleaned = re.sub(r"^[\s\S]*?```(?:python|py)?\s*\n?", "", txt, count=1, flags=re.IGNORECASE)
        cleaned = re.sub(r"```\s*$", "", cleaned)
        if cleaned.strip():
            return cleaned.strip()
    # If starts with explanatory sentence before import/def/clear_scene
    lines = txt.splitlines()
    code_start = 0
    for idx, ln in enumerate(lines[:12]):
        s = ln.strip()
        if s.startswith(("import ", "from ", "def ", "class ", "clear_scene(", "#")) or re.match(r"^[a-zA-Z_]\w*\s*=", s):
            code_start = idx
            break
    return "\n".join(lines[code_start:]).strip()


_FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "urllib", "requests", "shutil", "pathlib", "http"}
_FORBIDDEN_CALLS = {"eval", "exec", "open", "__import__", "compile"}


_BLENDER_GEOM_PREFIXES = (
    "add_box",
    "add_cylinder",
    "add_hollow_cylinder",
    "add_tapered_cylinder",
    "add_strut",
    "add_handle_arc",
    "add_sphere",
    "add_cone",
    "add_torus",
    "add_plane",
    "make_",
    "build_",
    "create_",
)


def validate_blender_script_safety(code: str) -> List[str]:
    """Parses AST and rejects syntax errors, unsafe calls, uncalled main(), or scripts without Blender geometry."""
    errors: List[str] = []
    stripped = (code or "").strip()
    if not stripped:
        return ["Empty Blender script"]
    if stripped.startswith(("{", "[")):
        return ["Script is JSON/data instead of executable Blender 5.3 Python code (output raw Python, not JSON)."]
    try:
        tree = ast.parse(stripped)
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    if not tree.body or all(isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Dict, ast.List, ast.Constant)) for stmt in tree.body):
        return ["Script contains only literal JSON/data expressions with no executable Blender commands."]

    has_geom_action = False
    defines_main = any(isinstance(stmt, ast.FunctionDef) and stmt.name == "main" for stmt in tree.body)
    calls_main = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = (alias.name or "").split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    errors.append(f"Forbidden import '{alias.name}' in Blender script")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                errors.append(f"Forbidden import from '{node.module}' in Blender script")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith(("primitive_", "create_")):
                has_geom_action = True
            elif node.attr == "new" and isinstance(node.value, ast.Attribute) and node.value.attr in ("meshes", "curves", "objects", "metaballs"):
                has_geom_action = True
            elif node.attr in ("new", "ops") and isinstance(node.value, ast.Name) and node.value.id == "bmesh":
                has_geom_action = True
            elif isinstance(node.value, ast.Attribute) and node.value.attr in ("mesh", "curve", "surface", "object"):
                has_geom_action = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                errors.append(f"Forbidden call '{node.func.id}()' in Blender script")
            if node.func.id == "main":
                calls_main = True
            if any(node.func.id.startswith(pref) for pref in _BLENDER_GEOM_PREFIXES):
                has_geom_action = True

    if not errors and not has_geom_action:
        errors.append("Script does not call any Blender 3D geometry builder (must build meshes via add_*, make_*, bpy.ops.mesh, or bmesh).")
    if not errors and defines_main and not calls_main:
        errors.append("Script defines def main() but never calls main()!")
    if not errors and not defines_main:
        build_funcs = [
            stmt.name
            for stmt in tree.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("build_")
        ]
        has_top_exec = any(
            isinstance(stmt, (ast.Expr, ast.Assign, ast.For, ast.With, ast.If))
            for stmt in tree.body
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
        )
        if build_funcs and not has_top_exec:
            errors.append(f"Script defines {build_funcs[-1]}() but never calls it!")
    return errors


def stitch_contact_sheet(view_paths: Dict[str, str], out_path: str) -> str:
    """Stitches hero, side, back, and top renders into a labeled 2x2 diagnostic contact sheet PNG."""
    order = [
        ("hero", "HERO 3/4"),
        ("side", "SIDE PROFILE"),
        ("back", "BACK 3/4"),
        ("top", "TOP-DOWN"),
    ]
    loaded: List[Tuple[str, Image.Image]] = []
    cell_w, cell_h = 512, 512
    for key, label in order:
        p = view_paths.get(key, "")
        if p and os.path.isfile(p):
            img = Image.open(p).convert("RGB")
            cell_w, cell_h = img.size
            loaded.append((label, img))
        else:
            blank = Image.new("RGB", (cell_w, cell_h), (24, 26, 32))
            loaded.append((f"{label} (missing)", blank))

    header_h = 34
    pad = 8
    tile_w = cell_w
    tile_h = cell_h + header_h
    canvas_w = tile_w * 2 + pad * 3
    canvas_h = tile_h * 2 + pad * 3

    sheet = Image.new("RGB", (canvas_w, canvas_h), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)

    positions = [
        (pad, pad),
        (pad * 2 + tile_w, pad),
        (pad, pad * 2 + tile_h),
        (pad * 2 + tile_w, pad * 2 + tile_h),
    ]
    for (label, img), (px, py) in zip(loaded, positions):
        draw.rectangle([px, py, px + tile_w, py + header_h], fill=(24, 30, 44))
        draw.text((px + 12, py + 10), label, fill=(130, 225, 250))
        sheet.paste(img, (px, py + header_h))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path, format="PNG")
    return out_path


def analyze_render_heuristics(view_paths: Dict[str, str]) -> Dict[str, Any]:
    """
    Deterministic PIL pixel diagnostics across rendered views:
    detects blank/unlit/blown-out frames, low contrast, tiny subjects, or edge clipping.
    """
    issues: List[str] = []
    view_stats: Dict[str, Any] = {}

    for vname, p in (view_paths or {}).items():
        if not p or not os.path.isfile(p):
            issues.append(f"Missing render for view '{vname}'")
            continue
        img = Image.open(p).convert("RGB")
        w, h = img.size
        stat = ImageStat.Stat(img)
        mean_luma = sum(stat.mean) / 3.0
        mean_std = sum(stat.stddev) / 3.0

        # Per-row left-to-right border interpolation so studio floor/horizon gradients cancel cleanly
        small = img.resize((96, 96))
        px = small.load()
        fg_count = 0
        total_px = 96 * 96
        for y in range(96):
            left_rgb = px[0, y]
            right_rgb = px[95, y]
            for x in range(96):
                tx = x / 95.0
                bg_r = left_rgb[0] * (1.0 - tx) + right_rgb[0] * tx
                bg_g = left_rgb[1] * (1.0 - tx) + right_rgb[1] * tx
                bg_b = left_rgb[2] * (1.0 - tx) + right_rgb[2] * tx
                r, g, b = px[x, y]
                dist = abs(r - bg_r) + abs(g - bg_g) + abs(b - bg_b)
                if dist > 26.0:
                    fg_count += 1

        fg_ratio = fg_count / float(total_px)
        view_stats[vname] = {
            "mean_luma": round(mean_luma, 1),
            "stddev": round(mean_std, 1),
            "foreground_ratio": round(fg_ratio, 3),
        }

        if mean_luma < 8.0 and mean_std < 6.0:
            issues.append(f"View '{vname}' is pitch-black/unlit (luma {mean_luma:.1f}).")
        elif mean_luma > 246.0 and mean_std < 8.0:
            issues.append(f"View '{vname}' is blown-out white/blank (luma {mean_luma:.1f}).")
        elif mean_std < 5.0:
            issues.append(f"View '{vname}' appears blank or uniform (std {mean_std:.1f}).")
        elif fg_ratio < 0.02:
            issues.append(f"Subject appears tiny or off-camera in '{vname}' (coverage {fg_ratio * 100:.1f}%).")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "views": view_stats,
    }


def _compute_composite_score(
    critic_scores: Dict[str, Any],
    audit: Dict[str, Any],
    heuristics: Dict[str, Any],
) -> Tuple[float, Dict[str, float]]:
    def _clamp(v: Any, default: float = 5.0) -> float:
        try:
            return max(0.0, min(10.0, float(v)))
        except Exception:
            return default

    breakdown = {
        "overall": _clamp(critic_scores.get("overall"), 5.0),
        "silhouette": _clamp(critic_scores.get("silhouette"), 5.0),
        "proportions": _clamp(critic_scores.get("proportions"), 5.0),
        "connections": _clamp(critic_scores.get("connections"), 5.0),
        "detail": _clamp(critic_scores.get("detail"), 5.0),
        "materials_lighting": _clamp(critic_scores.get("materials_lighting"), 5.0),
    }

    weighted = (
        breakdown["overall"] * 0.30
        + breakdown["silhouette"] * 0.18
        + breakdown["proportions"] * 0.18
        + breakdown["connections"] * 0.14
        + breakdown["detail"] * 0.10
        + breakdown["materials_lighting"] * 0.10
    )

    penalty = 0.0
    floating = audit.get("floating_objects") or []
    sinking = audit.get("sinking_objects") or []
    untextured = audit.get("untextured_objects") or []
    if floating:
        penalty += min(2.0, 0.7 * len(floating))
    if sinking:
        penalty += min(1.5, 0.5 * len(sinking))
    if untextured:
        penalty += min(1.0, 0.25 * len(untextured))
    if int(audit.get("mesh_count", 0)) == 0:
        penalty += 5.0
    for iss in (heuristics.get("issues") or []):
        low_i = iss.lower()
        if "pitch-black" in low_i or "blank" in low_i or "blown-out" in low_i:
            penalty += 2.5
        elif "tiny" in low_i:
            penalty += 1.0
        else:
            penalty += 0.35

    final_score = round(max(0.0, min(10.0, weighted - penalty)), 2)
    return final_score, breakdown


class BlenderMasterBuilder:
    """
    Runs the multi-stage, up-to-2-hour Blender 5.3 build -> render -> visual-critique -> ratchet loop.
    """

    def __init__(self, llm: UnifiedLLMClient):
        self.llm = llm
        self._last_project_dir: str = ""
        self._last_best_script: str = ""
        self._last_prompt: str = ""

    @staticmethod
    def _meaningful_scene_names(existing_objs: List[Dict[str, Any]]) -> List[str]:
        ignore_prefixes = (
            "camera",
            "studio",
            "keylight",
            "filllight",
            "rimlight",
            "backlight",
            "light",
            "sun",
            "area",
        )
        names: List[str] = []
        for obj in existing_objs or []:
            nm = str(obj.get("name") or "").strip()
            if not nm:
                continue
            low = nm.lower()
            if low.startswith(ignore_prefixes):
                continue
            names.append(nm)
        return names

    def _is_iterative_followup(self, user_message: str, existing_objs: List[Dict[str, Any]]) -> bool:
        if not self._meaningful_scene_names(existing_objs):
            return False
        low = (user_message or "").lower().strip()
        if not low:
            return False
        fresh_phrases = (
            "start over",
            "from scratch",
            "clear scene",
            "new scene",
            "brand new",
            "reset scene",
        )
        if any(p in low for p in fresh_phrases):
            return False
        followup_phrases = (
            "on top of",
            "work on",
            "build on",
            "keep the",
            "keep this",
            "this car",
            "the car",
            "this model",
            "the model",
            "this scene",
            "the scene",
            "current",
            "existing",
            "refine",
            "improve",
            "upgrade",
            "modify",
            "edit ",
            "polish",
            "continue",
            "next pass",
            "add to",
            "make it",
            "make the",
            "change the",
            "wider",
            "bigger",
            "smaller",
            "darker",
            "brighter",
            "recolor",
            "repaint",
            "more detail",
            "fix the",
            "tweak",
            "same car",
            "same model",
        )
        return any(p in low for p in followup_phrases)

    def _find_prior_build_script(self, existing_objs: List[Dict[str, Any]]) -> Tuple[str, str, str]:
        live_names = self._meaningful_scene_names(existing_objs)
        if self._last_best_script:
            if not live_names or any(nm in self._last_best_script for nm in live_names):
                return self._last_best_script, self._last_prompt, self._last_project_dir

        best_candidate: Optional[Tuple[int, str, str, str]] = None
        newest_candidate: Optional[Tuple[str, str, str]] = None
        if os.path.isdir(PROJECTS_ROOT):
            try:
                dirs = sorted(
                    (
                        os.path.join(PROJECTS_ROOT, d)
                        for d in os.listdir(PROJECTS_ROOT)
                        if os.path.isdir(os.path.join(PROJECTS_ROOT, d))
                    ),
                    reverse=True,
                )
            except Exception:
                dirs = []
            for dpath in dirs:
                script_p = os.path.join(dpath, "best_script.py")
                if not os.path.isfile(script_p):
                    continue
                try:
                    with open(script_p, "r", encoding="utf-8", errors="replace") as f:
                        code = f.read(60000).strip()
                except Exception:
                    continue
                if not code:
                    continue
                prior_prompt = ""
                report_p = os.path.join(dpath, "build_report.json")
                if os.path.isfile(report_p):
                    try:
                        with open(report_p, "r", encoding="utf-8", errors="replace") as rf:
                            prior_prompt = str(json.load(rf).get("prompt") or "")
                    except Exception:
                        pass
                if newest_candidate is None:
                    newest_candidate = (code, prior_prompt, dpath)
                overlap = sum(1 for nm in live_names if nm in code) if live_names else 0
                if overlap >= 2:
                    return code, prior_prompt, dpath
                if overlap > 0 and (best_candidate is None or overlap > best_candidate[0]):
                    best_candidate = (overlap, code, prior_prompt, dpath)

        if best_candidate is not None:
            return best_candidate[1], best_candidate[2], best_candidate[3]
        if self._last_best_script:
            return self._last_best_script, self._last_prompt, self._last_project_dir
        if live_names and newest_candidate is not None:
            return newest_candidate
        return ("", "", "")

    def _create_project_dir(self, user_message: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _slugify(user_message)
        proj_dir = os.path.join(PROJECTS_ROOT, f"{ts}_{slug}")
        os.makedirs(proj_dir, exist_ok=True)
        return proj_dir

    def _exec_scene(
        self,
        code: str,
        headless_mode: bool = False,
        auto_launch: bool = True,
        render_views_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        if headless_mode:
            return blender_bridge.run_headless_blender_command(code, render_views_dir=render_views_dir)
        return blender_bridge.execute_in_blender(code, auto_launch=auto_launch)

    def _render_views(self, out_dir: str, resolution: int, samples: int, code: str = "", headless_mode: bool = False) -> Dict[str, Any]:
        if headless_mode:
            res = blender_bridge.run_headless_blender_command(code, render_views_dir=out_dir)
            if isinstance(res.get("render_views"), dict):
                return res["render_views"]
            return res
        return blender_bridge.render_diagnostic_views(out_dir=out_dir, resolution=resolution, samples=samples)

    def _render_beauty(
        self,
        out_path: str,
        resolution: List[int],
        samples: int,
        code: str = "",
        headless_mode: bool = False,
        save_blend_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        if headless_mode:
            res = blender_bridge.run_headless_blender_command(
                code, beauty_path=out_path, save_blend_path=save_blend_path,
            )
            if isinstance(res.get("render_beauty"), dict):
                return res["render_beauty"]
            return res
        return blender_bridge.render_beauty_shot(out_path=out_path, resolution=resolution, samples=samples)

    def _save_blend(self, filepath: str, code: str = "", headless_mode: bool = False) -> Dict[str, Any]:
        if headless_mode:
            # Skip intermediate headless saves; final.blend is saved together with beauty render
            return {"ok": True}
        return blender_bridge.save_blend_checkpoint(filepath)

    def _load_blend(self, filepath: str, best_code: str = "", headless_mode: bool = False) -> Dict[str, Any]:
        if headless_mode:
            return {"ok": True}
        res = blender_bridge.load_blend_checkpoint(filepath)
        if not res.get("ok") and best_code:
            return blender_bridge.execute_in_blender(best_code, auto_launch=False)
        return res

    def _generate_and_verify_code(
        self,
        system_prompt: str,
        user_prompt: str,
        max_debug_retries: int,
        preferred_ollama_model: str,
        cancel_event: Optional[threading.Event],
        headless_mode: bool = False,
        auto_launch: bool = True,
        render_views_dir: Optional[str] = None,
        code_clip: int = 24000,
    ) -> Tuple[Optional[str], Dict[str, Any], List[str]]:
        """Generates Blender Python, checks AST safety, executes, and runs traceback auto-debug loop."""
        notes: List[str] = []
        is_local_ollama = self.llm.get_public_status(preferred_ollama_model=preferred_ollama_model).get("active_provider", "ollama") == "ollama"
        raw_code = self.llm.generate_text(
            system=system_prompt,
            user_prompt=user_prompt,
            role="builder",
            temperature=0.15,
            max_tokens=2400 if is_local_ollama else 12288,
            num_ctx=4096 if is_local_ollama else 8192,
            preferred_ollama_model=preferred_ollama_model,
            cancel_event=cancel_event,
        )
        code = extract_python_code(raw_code)
        last_res: Dict[str, Any] = {"ok": False, "error": "Empty code generated"}

        for attempt in range(max_debug_retries + 1):
            if cancel_event and cancel_event.is_set():
                raise OllamaCancelledError("Cancelled")

            safety_errs = validate_blender_script_safety(code)
            if safety_errs and any("never calls main()" in e for e in safety_errs):
                code = code.rstrip() + "\n\nmain()\n"
                safety_errs = validate_blender_script_safety(code)
            if not safety_errs:
                last_res = self._exec_scene(
                    code,
                    headless_mode=headless_mode,
                    auto_launch=auto_launch and attempt == 0,
                    render_views_dir=render_views_dir,
                )
                if last_res.get("ok"):
                    return code, last_res, notes
                err_msg = (last_res.get("traceback") or last_res.get("error") or "Unknown Blender runtime error").strip()
            else:
                err_msg = "Static check errors:\n- " + "\n- ".join(safety_errs)
                last_res = {"ok": False, "error": err_msg}

            notes.append(f"Debug retry {attempt + 1}: {err_msg.splitlines()[-1][:140]}")
            if attempt >= max_debug_retries or last_res.get("blender_not_installed"):
                break

            repair_prompt = (
                f"The Blender 5.3 script failed with:\n{err_msg[-2200:]}\n\n"
                f"Failing Script:\n```python\n{code[:code_clip]}\n```\n\n"
                "Fix the exact error completely. Output ONLY raw executable Python code starting with clear_scene() or def (never JSON)."
            )
            raw_code = self.llm.generate_text(
                system=system_prompt,
                user_prompt=repair_prompt,
                role="builder",
                temperature=0.05,
                max_tokens=2400 if is_local_ollama else 12288,
                num_ctx=4096 if is_local_ollama else 8192,
                preferred_ollama_model=preferred_ollama_model,
                cancel_event=cancel_event,
            )
            code = extract_python_code(raw_code)

        return code, last_res, notes

    def _run_critic_pass(
        self,
        user_message: str,
        blueprint: Dict[str, Any],
        stage: str,
        contact_path: str,
        audit: Dict[str, Any],
        heuristics: Dict[str, Any],
        code: str,
        preferred_ollama_model: str,
        high_precision_vision: bool,
        cancel_event: Optional[threading.Event],
    ) -> Tuple[Dict[str, Any], bool]:
        """Returns (critic_dict, used_vision_bool)."""
        compact_audit = {
            "mesh_count": audit.get("mesh_count", 0),
            "total_vertices": audit.get("total_vertices", 0),
            "total_polygons": audit.get("total_polygons", 0),
            "subject_center": audit.get("subject_center"),
            "subject_size": audit.get("subject_size"),
            "floating_objects": audit.get("floating_objects", []),
            "sinking_objects": audit.get("sinking_objects", []),
            "untextured_objects": audit.get("untextured_objects", []),
            "issues": audit.get("issues", []),
            "objects": [
                {"name": o.get("name"), "center": o.get("center"), "dimensions": o.get("dimensions"), "mats": o.get("materials", 0)}
                for o in (audit.get("objects") or [])[:30]
            ],
        }

        if self.llm.has_vision(preferred_ollama_model=preferred_ollama_model):
            critic_prompt = (
                f"User Request: {user_message}\n\n"
                f"Current Refinement Stage: {STAGE_GOALS.get(stage, stage)}\n\n"
                f"Blueprint Checklist:\n{json.dumps(blueprint.get('perfection_checklist', []), indent=2)}\n\n"
                f"Blender 5.3 Geometry Audit:\n{json.dumps(compact_audit, indent=2)}\n\n"
                f"Pixel Render Heuristics:\n{json.dumps(heuristics, indent=2)}\n\n"
                "Inspect all 4 quadrants of the attached 2x2 contact sheet carefully (HERO 3/4, SIDE PROFILE, BACK 3/4, TOP-DOWN). "
                "Identify any missing features, primitive-looking parts, gaps/floating pieces, wrong proportions, weak materials, or lighting issues."
            )
            try:
                res = self.llm.analyze_images_json(
                    system=CRITIC_SYSTEM_PROMPT,
                    user_prompt=critic_prompt,
                    image_paths=[contact_path],
                    temperature=0.1,
                    max_tokens=4096,
                    high_precision=high_precision_vision,
                    preferred_ollama_model=preferred_ollama_model,
                    cancel_event=cancel_event,
                )
                return res, True
            except VisionUnavailableError:
                pass

        # Text-only offline critic fallback (no vision model configured/installed)
        text_prompt = (
            f"User Request: {user_message}\n\n"
            f"Current Refinement Stage: {STAGE_GOALS.get(stage, stage)}\n\n"
            f"Blueprint:\n{json.dumps(blueprint, indent=2)[:1200]}\n\n"
            f"Geometry Audit:\n{json.dumps(compact_audit, indent=2)[:1800]}\n\n"
            f"Pixel Render Heuristics:\n{json.dumps(heuristics, indent=2)[:800]}\n\n"
            f"Current Script (excerpt):\n```python\n{code[:2200]}\n```\n\n"
            "Note: No vision model is active, so critique strictly from geometry audit, pixel coverage heuristics, and code quality. "
            "Return the exact Critic JSON structure (`scores`, `visual_defects`, `passed_checklist`, `missing_checklist`, `next_pass_instructions`)."
        )
        critic_schema = {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "object",
                    "properties": {
                        "overall": {"type": "number"},
                        "silhouette": {"type": "number"},
                        "proportions": {"type": "number"},
                        "connections": {"type": "number"},
                        "detail": {"type": "number"},
                        "materials_lighting": {"type": "number"},
                    },
                    "required": ["overall", "silhouette", "proportions", "connections", "detail", "materials_lighting"],
                },
                "visual_defects": {"type": "array", "items": {"type": "string"}},
                "passed_checklist": {"type": "array", "items": {"type": "string"}},
                "missing_checklist": {"type": "array", "items": {"type": "string"}},
                "next_pass_instructions": {"type": "string"},
            },
            "required": ["scores", "visual_defects", "passed_checklist", "missing_checklist", "next_pass_instructions"],
        }
        res = self.llm.generate_json(
            system=CRITIC_SYSTEM_PROMPT,
            user_prompt=text_prompt,
            json_schema=critic_schema,
            role="builder",
            temperature=0.1,
            max_tokens=1200,
            num_ctx=4096,
            preferred_ollama_model=preferred_ollama_model,
            cancel_event=cancel_event,
        )
        return res, False

    def build_scene(
        self,
        user_message: str,
        effort: str = "master",
        time_budget_sec: Optional[float] = None,
        auto_apply: bool = True,
        preferred_ollama_model: str = "myai:latest",
        cancel_event: Optional[threading.Event] = None,
        headless_mode: bool = False,
        max_iters_override: Optional[int] = None,
        early_stop_score: Optional[float] = None,
        skip_final_beauty: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        t_start = time.monotonic()
        eff = (effort or "master").strip().lower()
        if eff not in EFFORT_PROFILES:
            eff = "master"
        prof = dict(EFFORT_PROFILES[eff])
        cfg = self.llm.load_config()

        if time_budget_sec is not None:
            budget_sec = max(30.0, min(7200.0, float(time_budget_sec)))
        elif eff == "master":
            budget_sec = float(cfg.get("blender_budget_minutes", 120)) * 60.0
        else:
            budget_sec = float(prof["budget_sec"])

        max_iters = max(1, int(max_iters_override)) if max_iters_override is not None else int(prof["max_iters"])
        target_score = float(cfg.get("target_quality_score", prof["target_score"])) if eff == "master" else float(prof["target_score"])
        beauty_res = list(cfg.get("render_resolution", [1280, 960]))
        diag_res = int(prof["diag_res"])
        diag_samples = int(prof["diag_samples"])
        beauty_samples = int(prof["beauty_samples"])
        debug_retries = int(prof["debug_retries"])

        thinking_steps: List[str] = []

        def emit_status(msg: str) -> Dict[str, Any]:
            thinking_steps.append(msg)
            return {"event": "status", "message": msg}

        if cancel_event and cancel_event.is_set():
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return

        proj_dir = self._create_project_dir(user_message)
        status_info = self.llm.get_public_status(preferred_ollama_model=preferred_ollama_model)
        prov_label = f"{status_info['active_provider']} ({status_info['builder_model']})"
        vision_label = status_info["vision_model"] if status_info["vision_available"] else "3D Geometry Audit (local)"

        yield emit_status(
            f"Starting {eff.upper()} Blender 5.3 studio build (budget {format_duration(budget_sec)}) • "
            f"Builder: {prov_label} • Critic: {vision_label}"
        )

        # Stage 0: Inspect current scene
        existing_objs: List[Dict[str, Any]] = []
        if not headless_mode and blender_bridge.is_blender_connected():
            existing_objs = blender_bridge.get_blender_scene()

        is_followup = self._is_iterative_followup(user_message, existing_objs)
        prior_code, prior_prompt, prior_dir = ("", "", "")
        if is_followup:
            prior_code, prior_prompt, prior_dir = self._find_prior_build_script(existing_objs)
            if prior_code:
                yield emit_status(
                    f"Working on top of existing Blender build ({os.path.basename(prior_dir) or 'current scene'}) — preserving prior geometry & applying upgrades..."
                )

        # Stage 1: Master 3D Blueprint
        yield emit_status("Designing architectural 3D blueprint & perfection checklist...")
        try:
            bp_prompt = (
                f"User Request: {user_message}\n"
                f"Existing Blender Scene Objects ({len(existing_objs)}): {json.dumps(existing_objs[:15])}\n"
                f"Target Effort: {eff} (budget {format_duration(budget_sec)}). Create the comprehensive blueprint JSON."
            )
            if prior_code:
                bp_prompt += (
                    f"\nIMPORTANT — ITERATIVE UPGRADE MODE: The user wants to work ON TOP OF the existing build ('{prior_prompt}'). "
                    "Keep ALL existing components and proportions unless explicitly changed, and include the user's new additions/upgrades in the blueprint. "
                    "Set clear_first=true because the upgraded full script will rebuild cleanly without duplicate meshes."
                )
            blueprint = self.llm.generate_json(
                system=BLUEPRINT_SYSTEM_PROMPT,
                user_prompt=bp_prompt,
                role="builder",
                temperature=0.15,
                max_tokens=4096,
                num_ctx=8192,
                preferred_ollama_model=preferred_ollama_model,
                cancel_event=cancel_event,
            )
        except OllamaCancelledError:
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return
        except Exception as exc:
            blueprint = {
                "subject_type": "prop",
                "clear_first": True,
                "real_world_dimensions": [1.5, 1.5, 1.5],
                "lighting_style": "studio",
                "use_cyclorama": True,
                "components": [{"name": "HeroAsset", "geometry_strategy": "bmesh", "parent_or_ground": "ground Z=0", "material_preset": "matte_plastic", "color_rgb": [0.7, 0.7, 0.7]}],
                "detail_plan": ["Clean bevels, surface details, procedural PBR materials"],
                "perfection_checklist": ["Accurate silhouette from all 4 angles", "Grounded on Z=0 with zero floating parts", "Rich procedural PBR materials"],
                "_blueprint_fallback_note": str(exc),
            }

        blueprint_path = os.path.join(proj_dir, "blueprint.json")
        with open(blueprint_path, "w", encoding="utf-8") as f:
            json.dump(blueprint, f, indent=2)

        # Stage 2: Initial Modular Script Generation & Execution
        yield emit_status("Synthesizing initial modular Blender 5.3 Python build...")
        is_ollama = status_info["active_provider"] == "ollama"
        builder_sys = OLLAMA_BUILDER_SYSTEM_PROMPT if is_ollama else BUILDER_SYSTEM_PROMPT
        code_clip = 6000 if is_ollama else 24000
        verified_examples = retrieve_verified_blender_examples(user_message, top_k=1 if is_ollama else 2)
        examples_block = ""
        if verified_examples:
            ex_parts = ["Closest Verified Zero-Defect Blender 5.3 Reference Scripts (adapt idioms/structure cleanly):"]
            for ex in verified_examples:
                ex_code = str(ex.get("code", ""))[:2400] if is_ollama else ex.get("code", "")
                ex_parts.append(f"- Reference ({ex.get('score', 0)}/10): {ex.get('prompt')}\n```python\n{ex_code}\n```")
            examples_block = "\n".join(ex_parts) + "\n\n"

        bp_text = json.dumps(blueprint, indent=2)
        if is_ollama:
            bp_text = bp_text[:1200]
        prior_block = ""
        if prior_code:
            prior_block = (
                f"EXISTING VERIFIED SCRIPT TO WORK ON TOP OF (original prompt: {prior_prompt}):\n"
                f"```python\n{prior_code[:code_clip]}\n```\n\n"
                "CRITICAL UPGRADE RULES:\n"
                "- Start from the EXACT script above and PRESERVE every existing component, material, and proportion unless the user asked to modify it.\n"
                "- Apply the user's requested improvements/additions cleanly ON TOP OF this code.\n"
                "- Keep `clear_scene()` at the start of the upgraded full script so no duplicate overlapping meshes are left behind.\n\n"
            )
        init_prompt = (
            f"User Request: {user_message}\n\n"
            f"{prior_block}"
            f"Master 3D Blueprint:\n{bp_text}\n\n"
            f"Existing Scene Objects: {json.dumps(existing_objs[:15])}\n\n"
            f"{examples_block}"
            "Write the complete modular Blender 5.3 Python script implementing every component, procedural material, "
            "and studio lighting/camera staging. Start with `clear_scene()` if `clear_first` is true."
        )
        if not auto_apply:
            raw_code = self.llm.generate_text(
                system=builder_sys,
                user_prompt=init_prompt,
                role="builder",
                temperature=0.15,
                max_tokens=12288,
                num_ctx=8192,
                preferred_ollama_model=preferred_ollama_model,
                cancel_event=cancel_event,
            )
            current_code = extract_python_code(raw_code)
            if not current_code:
                yield {"event": "done", "kind": "error", "error": "Builder returned an empty script.", "thinking_steps": thinking_steps}
                return
            yield {
                "event": "done",
                "kind": "computer_pending",
                "tool_category": "blender",
                "explanation": f"Prepared Blender 5.3 build script for: {user_message}",
                "steps": [{"tool": "blender_script", "code": current_code}],
                "code_preview": current_code,
                "is_destructive": False,
                "warning": "",
                "thinking_steps": thinking_steps,
            }
            return

        init_views_dir = os.path.join(proj_dir, "iter_01_views") if headless_mode else None
        try:
            current_code, exec_res, dbg_notes = self._generate_and_verify_code(
                system_prompt=builder_sys,
                user_prompt=init_prompt,
                max_debug_retries=debug_retries,
                preferred_ollama_model=preferred_ollama_model,
                cancel_event=cancel_event,
                headless_mode=headless_mode,
                auto_launch=True,
                render_views_dir=init_views_dir,
                code_clip=code_clip,
            )
            thinking_steps.extend(dbg_notes)
        except OllamaCancelledError:
            yield {"event": "done", "kind": "cancelled", "message": "Stopped by user.", "thinking_steps": thinking_steps}
            return
        except Exception as exc:
            yield {"event": "done", "kind": "error", "error": f"Failed to synthesize initial Blender script: {exc}", "thinking_steps": thinking_steps}
            return

        if not current_code:
            yield {"event": "done", "kind": "error", "error": "Builder returned an empty script.", "thinking_steps": thinking_steps}
            return

        if not exec_res.get("ok"):
            yield {
                "event": "done",
                "kind": "error",
                "error": exec_res.get("error", "Blender execution failed"),
                "script_path": exec_res.get("script_path", ""),
                "code_preview": current_code,
                "thinking_steps": thinking_steps,
            }
            return

        # Stage 3: Iterative Render -> Critique -> Ratchet Loop
        best_score = -1.0
        best_breakdown: Dict[str, float] = {}
        best_code = current_code
        best_audit = exec_res.get("audit") or {}
        best_blend_path = os.path.join(proj_dir, "best.blend")
        best_script_path = os.path.join(proj_dir, "best_script.py")
        best_contact_path = os.path.join(proj_dir, "best_contact.png")

        pre_rendered_views: Dict[int, Dict[str, Any]] = {}
        if headless_mode and isinstance(exec_res.get("render_views"), dict):
            pre_rendered_views[1] = exec_res["render_views"]

        with open(best_script_path, "w", encoding="utf-8") as f:
            f.write(best_code)
        self._save_blend(best_blend_path, code=best_code, headless_mode=headless_mode)

        stage_idx = 0
        consecutive_pass_gate = 0
        no_improve_streak = 0
        blind_streak = 0
        consecutive_refine_fails = 0
        iters_done = 0
        reserve_sec = 45.0 if budget_sec > 180.0 else 15.0
        regression_warning = ""

        for iteration in range(1, max_iters + 1):
            elapsed = time.monotonic() - t_start
            if iteration > 1 and iteration not in pre_rendered_views and (budget_sec - elapsed) <= reserve_sec:
                thinking_steps.append(f"Stopping refinement cleanly near budget ({format_duration(elapsed)}).")
                break
            if cancel_event and cancel_event.is_set():
                break

            iters_done = iteration
            stage = STAGES[min(stage_idx, len(STAGES) - 1)]
            iter_tag = f"iter_{iteration:02d}"
            iter_py = os.path.join(proj_dir, f"{iter_tag}.py")
            with open(iter_py, "w", encoding="utf-8") as f:
                f.write(current_code)

            yield emit_status(f"Pass {iteration}/{max_iters} [{stage}]: Rendering 4 diagnostic views in EEVEE...")
            views_dir = os.path.join(proj_dir, f"{iter_tag}_views")
            if iteration in pre_rendered_views:
                rv = pre_rendered_views.pop(iteration)
            else:
                rv = self._render_views(
                    out_dir=views_dir,
                    resolution=diag_res,
                    samples=diag_samples,
                    code=current_code,
                    headless_mode=headless_mode,
                )

            contact_path = os.path.join(proj_dir, f"{iter_tag}_contact.png")
            heuristics: Dict[str, Any] = {"ok": True, "issues": [], "views": {}}
            if rv.get("ok") and rv.get("views"):
                stitch_contact_sheet(rv["views"], contact_path)
                heuristics = analyze_render_heuristics(rv["views"])
                audit = rv.get("audit") or exec_res.get("audit") or {}
            else:
                audit = exec_res.get("audit") or {}

            # Emit live HUD preview as soon as contact sheet is rendered
            yield {
                "event": "blender_progress",
                "phase": stage,
                "iteration": iteration,
                "max_iterations": max_iters,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
                "budget_sec": round(budget_sec, 1),
                "score": best_score if best_score >= 0 else None,
                "best_score": best_score if best_score >= 0 else None,
                "preview_image": contact_path if os.path.isfile(contact_path) else "",
                "summary": f"Pass {iteration}/{max_iters} ({stage}) — Inspecting 4-angle render...",
            }

            if cancel_event and cancel_event.is_set():
                break

            yield emit_status(f"Pass {iteration}/{max_iters} [{stage}]: Critic evaluating geometry & renders...")
            try:
                critic, used_vision = self._run_critic_pass(
                    user_message=user_message,
                    blueprint=blueprint,
                    stage=stage,
                    contact_path=contact_path,
                    audit=audit,
                    heuristics=heuristics,
                    code=current_code,
                    preferred_ollama_model=preferred_ollama_model,
                    high_precision_vision=(eff == "master" and stage in ("materials", "lighting_polish")),
                    cancel_event=cancel_event,
                )
            except OllamaCancelledError:
                break
            except Exception as exc:
                critic = {
                    "scores": {"overall": 2.5, "silhouette": 2.5, "proportions": 2.5, "connections": 2.5, "detail": 2.5, "materials_lighting": 2.5},
                    "visual_defects": [f"Critic pass error: {exc}"],
                    "passed_checklist": [],
                    "missing_checklist": blueprint.get("perfection_checklist", []),
                    "next_pass_instructions": "Fix any geometry/material gaps and refine surface detail.",
                }
                used_vision = False

            crit_path = os.path.join(proj_dir, f"{iter_tag}_critique.json")
            with open(crit_path, "w", encoding="utf-8") as f:
                json.dump({"critic": critic, "audit": audit, "heuristics": heuristics, "used_vision": used_vision}, f, indent=2)

            score, breakdown = _compute_composite_score(critic.get("scores") or {}, audit, heuristics)
            defects = list(critic.get("visual_defects") or []) + list(heuristics.get("issues") or []) + list(audit.get("issues") or [])

            # Monotonic checkpoint ratchet
            improved = score > best_score + 0.05
            if score >= best_score:
                if score > best_score + 0.15:
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1
                best_score = score
                best_breakdown = breakdown
                best_code = current_code
                best_audit = audit
                with open(best_script_path, "w", encoding="utf-8") as f:
                    f.write(best_code)
                self._save_blend(best_blend_path, code=best_code, headless_mode=headless_mode)
                if os.path.isfile(contact_path):
                    Image.open(contact_path).save(best_contact_path)
                regression_warning = ""
            else:
                no_improve_streak += 1
                if score < best_score - 0.35:
                    yield emit_status(
                        f"Pass {iteration}: Score dipped ({score:.2f} < best {best_score:.2f}); rolling back to best checkpoint."
                    )
                    self._load_blend(best_blend_path, best_code=best_code, headless_mode=headless_mode)
                    current_code = best_code
                    regression_warning = (
                        f"WARNING: Your previous edit degraded quality from {best_score:.2f} to {score:.2f} "
                        f"and was rolled back. Keep the strengths of the current checkpoint and fix ONLY the remaining defects."
                    )

            yield {
                "event": "blender_progress",
                "phase": stage,
                "iteration": iteration,
                "max_iterations": max_iters,
                "elapsed_sec": round(time.monotonic() - t_start, 1),
                "budget_sec": round(budget_sec, 1),
                "score": score,
                "best_score": best_score,
                "preview_image": best_contact_path if os.path.isfile(best_contact_path) else contact_path,
                "summary": f"Pass {iteration}/{max_iters} [{stage}] • Score {score:.2f}/10 (Best {best_score:.2f})",
            }

            if not used_vision:
                blind_streak = 0 if improved else (blind_streak + 1)
                if blind_streak >= 2:
                    thinking_steps.append(
                        "Text-only mode plateaued (add a Gemini/Claude/OpenAI API key or Ollama vision model for full visual inspection)."
                    )
                    break

            # Perfection Gate check
            min_sub = min(breakdown.values()) if breakdown else 0.0
            no_critical_audit = not (audit.get("floating_objects") or audit.get("sinking_objects") or int(audit.get("mesh_count", 0)) == 0)
            meets_gate = score >= target_score and min_sub >= 9.0 and no_critical_audit and heuristics.get("ok", True)
            if meets_gate:
                consecutive_pass_gate += 1
            else:
                consecutive_pass_gate = 0

            if (score >= 9.6 and meets_gate) or consecutive_pass_gate >= 2:
                thinking_steps.append(f"Perfection gate achieved at pass {iteration} (score {score:.2f}/10).")
                break

            if (
                early_stop_score is not None
                and score >= float(early_stop_score)
                and no_critical_audit
                and heuristics.get("ok", True)
                and not (audit.get("issues") or [])
            ):
                thinking_steps.append(f"Early-stop quality bar ({float(early_stop_score):.1f}/10) cleared at pass {iteration} ({score:.2f}/10).")
                break

            if iteration >= max_iters:
                break

            # Stage progression logic
            stage_metric_map = {
                "form": min(breakdown["silhouette"], breakdown["proportions"], breakdown["connections"]),
                "detail": breakdown["detail"],
                "materials": breakdown["materials_lighting"],
                "lighting_polish": breakdown["overall"],
            }
            if stage_idx < len(STAGES) - 1 and (stage_metric_map[stage] >= 8.7 or no_improve_streak >= 3):
                stage_idx += 1
                no_improve_streak = 0
                stage = STAGES[stage_idx]
            elif no_improve_streak >= 4 and best_score >= 8.8 and stage_idx == len(STAGES) - 1:
                thinking_steps.append(f"Converged at polished quality {best_score:.2f}/10.")
                break

            # Check remaining time before launching another refinement pass
            if (budget_sec - (time.monotonic() - t_start)) <= reserve_sec:
                break

            next_goal = STAGE_GOALS.get(STAGES[stage_idx], "")
            raw_inst = critic.get("next_pass_instructions")
            if isinstance(raw_inst, list):
                instructions = "\n".join(f"- {x}" for x in raw_inst if str(x).strip()) or "Refine geometry details, proportions, and PBR materials."
            else:
                instructions = str(raw_inst or "Refine geometry details, proportions, and PBR materials.")
            defect_txt = "\n".join(f"- {d}" for d in defects[:12]) if defects else "- No major defects reported; push realism and micro-detail higher."
            checklist_missing = "\n".join(f"- {m}" for m in (critic.get("missing_checklist") or [])[:8])

            if best_score < 6.8 and (stage == "form" or best_score < 5.8):
                upgrade_directive = (
                    "STRUCTURAL REBUILD DIRECTIVE: The previous pass scored below 6.8/10 due to coarse geometry, soft soap-bar curves, "
                    "or missing crisp CAD sub-assemblies. Cleanly UPGRADE/REBUILD the primary form with exact connected coordinates: "
                    "for vehicles/hard-surface shells use >=10 longitudinal stations x >=14 cross-section vertices, carve recessed "
                    "wheel arches/intakes with `bool_op(..., 'DIFFERENCE')`, apply `add_crease_edges(obj, 32.0, 0.85)` BEFORE `add_subsurf`, "
                    "use `make_wheel_assembly(...)` for wheels, `add_strut(p0, p1)` for struts, and full multi-part CAD detail."
                )
            else:
                upgrade_directive = (
                    "Apply targeted, surgical upgrades (do NOT lose existing good geometry; enrich, fix defects, "
                    "improve curves/bmesh/PBR/lighting)."
                )

            yield emit_status(f"Pass {iteration}/{max_iters} -> {iteration + 1}: Upgrading {STAGES[stage_idx]}...")
            refine_prompt = (
                f"User Request: {user_message}\n\n"
                f"Active Focus: {next_goal}\n"
                f"Current Best Score: {best_score:.2f}/10\n"
                f"{regression_warning}\n\n"
                f"Observed Defects & Audit Issues:\n{defect_txt}\n\n"
                f"Missing Perfection Checklist Items:\n{checklist_missing or '- None'}\n\n"
                f"Art Director Action Plan:\n{instructions}\n\n"
                f"Current Best Working Blender 5.3 Script:\n```python\n{best_code[:code_clip]}\n```\n\n"
                f"{upgrade_directive} Output ONLY the full updated executable Python script."
            )
            next_views_dir = os.path.join(proj_dir, f"iter_{iteration + 1:02d}_views") if headless_mode else None
            try:
                new_code = ""
                exec_res = {}
                last_refine_err = ""
                for refine_try in range(2):
                    try_prompt = refine_prompt
                    if refine_try > 0 and last_refine_err:
                        try_prompt = (
                            f"{refine_prompt}\n\n"
                            f"PREVIOUS REFINEMENT ATTEMPT FAILED ({last_refine_err}). "
                            "Make real, clean code changes to the script and ensure zero syntax/runtime errors."
                        )
                    new_code, exec_res, dbg_notes = self._generate_and_verify_code(
                        system_prompt=builder_sys,
                        user_prompt=try_prompt,
                        max_debug_retries=max(2, debug_retries - 1),
                        preferred_ollama_model=preferred_ollama_model,
                        cancel_event=cancel_event,
                        headless_mode=headless_mode,
                        auto_launch=False,
                        render_views_dir=next_views_dir,
                        code_clip=code_clip,
                    )
                    thinking_steps.extend(dbg_notes)
                    if new_code and exec_res.get("ok") and new_code.strip() != best_code.strip():
                        break
                    last_refine_err = (
                        exec_res.get("error")
                        or ("Refinement returned identical script without changes" if new_code and new_code.strip() == best_code.strip() else "Empty or invalid refinement script")
                    )

                if new_code and exec_res.get("ok") and new_code.strip() != best_code.strip():
                    consecutive_refine_fails = 0
                    current_code = new_code
                    if headless_mode and isinstance(exec_res.get("render_views"), dict):
                        pre_rendered_views[iteration + 1] = exec_res["render_views"]
                else:
                    consecutive_refine_fails += 1
                    regression_warning = (
                        f"WARNING: Previous refinement attempt failed ({last_refine_err}). "
                        "Make concrete geometric/material edits to fix remaining defects."
                    )
                    self._load_blend(best_blend_path, best_code=best_code, headless_mode=headless_mode)
                    current_code = best_code
                    if consecutive_refine_fails >= 2:
                        thinking_steps.append(
                            f"Stopping early after {consecutive_refine_fails} failed/identical refinement passes (preserving best {best_score:.2f}/10 checkpoint)."
                        )
                        break
            except OllamaCancelledError:
                break
            except Exception as exc:
                consecutive_refine_fails += 1
                thinking_steps.append(f"Refinement pass {iteration + 1} skipped ({exc}); keeping best checkpoint.")
                self._load_blend(best_blend_path, best_code=best_code, headless_mode=headless_mode)
                current_code = best_code
                if consecutive_refine_fails >= 2:
                    break

        # Cancelled mid-loop: restore best checkpoint cleanly
        if cancel_event and cancel_event.is_set():
            self._load_blend(best_blend_path, best_code=best_code, headless_mode=headless_mode)
            yield {
                "event": "done",
                "kind": "cancelled",
                "message": f"Stopped by user (best checkpoint {best_score:.2f}/10 preserved in {proj_dir}).",
                "thinking_steps": thinking_steps,
            }
            return

        # Stage 4: Restore absolute best checkpoint + High-Res Studio Beauty Render
        final_blend_path = os.path.join(proj_dir, "final.blend")
        beauty_path = os.path.join(proj_dir, "final_beauty.png")
        if skip_final_beauty:
            rb: Dict[str, Any] = {}
        elif headless_mode:
            yield emit_status(f"Rendering final high-resolution studio beauty shot ({beauty_res[0]}x{beauty_res[1]})...")
            rb = self._render_beauty(
                out_path=beauty_path,
                resolution=beauty_res,
                samples=beauty_samples,
                code=best_code,
                headless_mode=True,
                save_blend_path=final_blend_path,
            )
        else:
            yield emit_status(f"Rendering final high-resolution studio beauty shot ({beauty_res[0]}x{beauty_res[1]})...")
            self._load_blend(best_blend_path, best_code=best_code, headless_mode=False)
            self._save_blend(final_blend_path, code=best_code, headless_mode=False)
            rb = self._render_beauty(
                out_path=beauty_path,
                resolution=beauty_res,
                samples=beauty_samples,
                code=best_code,
                headless_mode=False,
            )
        final_audit = rb.get("audit") or best_audit
        final_objs = final_audit.get("objects") or exec_res.get("objects") or []
        saved_script = blender_bridge._save_script_copy(best_code)

        elapsed_total = round(time.monotonic() - t_start, 2)
        report = {
            "prompt": user_message,
            "effort": eff,
            "budget_sec": budget_sec,
            "elapsed_sec": elapsed_total,
            "iterations_completed": iters_done,
            "best_score": best_score,
            "score_breakdown": best_breakdown,
            "provider": status_info["active_provider"],
            "builder_model": status_info["builder_model"],
            "vision_model": status_info["vision_model"],
            "actual_model_used": getattr(self.llm, "last_model_used", "") or status_info["builder_model"],
            "project_dir": proj_dir,
            "final_blend": final_blend_path,
            "final_beauty": beauty_path if os.path.isfile(beauty_path) else "",
            "best_contact_sheet": best_contact_path if os.path.isfile(best_contact_path) else "",
            "script_path": saved_script,
            "audit_issues": final_audit.get("issues", []),
        }
        with open(os.path.join(proj_dir, "build_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        try:
            with open(os.path.join(proj_dir, "best_script.py"), "w", encoding="utf-8") as sf:
                sf.write(best_code)
        except Exception:
            pass
        self._last_project_dir = proj_dir
        self._last_best_script = best_code
        self._last_prompt = user_message

        if best_score >= 7.2 and not (final_audit.get("issues") or []):
            try:
                save_verified_blender_example(
                    prompt=user_message,
                    code=best_code,
                    score=best_score,
                    subject_type=str(blueprint.get("subject_type") or "prop"),
                    objects_count=len(final_objs),
                )
            except Exception:
                pass

        score_txt = f"{best_score:.2f}/10" if best_score >= 0 else "N/A"
        summary = (
            f"Built in Blender 5.3 across {iters_done} inspection pass(es) in {format_duration(elapsed_total)} "
            f"(Quality Score: {score_txt}, {len(final_objs)} object(s))."
        )
        explanation = (
            f"Completed {eff.upper()} 3D studio build for: {user_message}\n"
            f"• Quality Score: {score_txt}\n"
            f"• Passes: {iters_done} | Time: {format_duration(elapsed_total)}\n"
            f"• Saved `.blend` & renders in: {proj_dir}"
        )

        yield {
            "event": "done",
            "kind": "blender_done",
            "explanation": explanation,
            "summary": summary,
            "code_preview": best_code,
            "script_path": saved_script,
            "blend_path": final_blend_path,
            "preview_image": beauty_path if os.path.isfile(beauty_path) else (best_contact_path if os.path.isfile(best_contact_path) else ""),
            "contact_sheet_path": best_contact_path if os.path.isfile(best_contact_path) else "",
            "project_dir": proj_dir,
            "quality_score": best_score if best_score >= 0 else None,
            "score_breakdown": best_breakdown,
            "iterations_completed": iters_done,
            "objects": [{"name": o.get("name", ""), "type": o.get("type", "MESH")} for o in final_objs],
            "audit": final_audit,
            "blender_version": rb.get("blender_version") or exec_res.get("blender_version", "5.3.0"),
            "thinking_steps": thinking_steps,
        }
