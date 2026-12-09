#!/usr/bin/env python3
"""
Dedicated Blender 5.3 Heavy 3D Modelling Dataset Builder (Round 2: Clean, Concise, Zero-Noise).
Writes exclusively to ~/Library/Application Support/MYAI/training/blender_data/

Features:
  - Compact NATIVE_BLENDER_SYSTEM_PROMPT (<= 240 tokens)
  - 34 concise, complete Heavy 3D Masterpieces (all <= 780 code tokens, zero subassembly noise)
  - 16 Blueprint JSON examples
  - 14 Iterative Upgrade pairs
  - 18 Targeted Auto-Debug Repairs covering exact Round 1 failure modes
  - Full headless Blender 5.3 verification (--verify-blender) of ALL masterpieces, upgrades, and debug fixes
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from blender_master_builder import BLUEPRINT_SYSTEM_PROMPT, validate_blender_script_safety

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
BLENDER_MEMORY_PATH = os.path.join(APP_SUPPORT_MYAI, "blender_memory.jsonl")
BLENDER_DATA_DIR = os.path.join(APP_SUPPORT_MYAI, "training", "blender_data")
TRAIN_PY = os.path.join(APP_SUPPORT_MYAI, "train_venv", "bin", "python")
BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"

MAX_SEQ_TOKENS = 1532

NATIVE_BLENDER_SYSTEM_PROMPT = """You are MY AI 3D, a Blender 5.3 Heavy 3D Artist.
Output ONLY raw Python starting with `clear_scene()` or `def` (no JSON/markdown).
In scope: bpy, bmesh, math, random, Vector, Euler, Matrix. NEVER import os/sys/subprocess/socket/urllib/shutil.
Helpers: clear_scene(), add_cyclorama_backdrop(), add_studio_lighting(style='studio'), auto_frame_camera(), setup_render_engine(), frame_all(), make_lathe(name,profile_rz,...), make_loft(name,sections,...), make_tube_along_curve(name,points,radius,radii,...), make_extruded_profile(name,points_xy,depth,...), make_metaball_organic(name,blobs,resolution,...), make_wheel_assembly(name,loc,radius,width,spokes,axis,side,...), add_strut(name,p0,p1,r0,r1,...), add_box [FULL W,D,H], add_cylinder, add_hollow_cylinder, add_tapered_cylinder, add_sphere, add_cone [no vertices], add_torus [major_radius,minor_radius], add_plane, bool_op, add_bevel, add_crease_edges, add_subsurf, add_displace_noise, add_weighted_normals, set_procedural_material(obj,preset=...,color=...,emission=...), set_material(...)
Rules: Center (0,0,Z>=0); face -Y; 3D (x,y,z) points in make_tube_along_curve; pass object handle to set_procedural_material; build_*()+main(); end with main()."""


# ==============================================================================
# 34 Concise, Complete Heavy 3D Masterpieces (Vehicles, Products, Arch, Organic)
# ==============================================================================

MASTERPIECES: List[Dict[str, Any]] = [
    # --- VEHICLES & AEROSPACE (7) ---
    {
        "id": "supercar",
        "prompts": [
            "Build a metallic crimson mid-engine supercar with sculpted aerodynamic body, wheel arches, alloy wheels, rear wing, and studio lighting in Blender",
            "Model a sleek red sports supercar with lofted body, carbon aero kit, and four detailed wheels in Blender",
        ],
        "code": """def build_supercar():
    st = [(-2.2, .74, .14, .32), (-1.5, .92, .15, .56), (-.4, .95, .16, 1.04), (.5, .96, .16, 1.00), (1.4, .98, .18, .82), (2.2, .84, .24, .64)]
    secs = [[(0, y, zb), (hw, y, zb + .06), (hw, y, (zb + zt) * .5), (hw * .35, y, zt), (0, y, zt + .02), (-hw * .35, y, zt), (-hw, y, (zb + zt) * .5), (-hw, y, zb + .06)] for y, hw, zb, zt in st]
    body = make_loft("Supercar_Body", sections=secs, material_preset="car_paint", color=(.72, .03, .05))
    for wx, wy in ((-.86, -1.35), (.86, -1.35), (-.88, 1.38), (.88, 1.38)):
        bool_op(body, add_cylinder(f"Arch_{wx}_{wy}", loc=(wx, wy, .34), radius=.40, depth=.44, rot=(0, math.radians(90), 0)), operation="DIFFERENCE", apply_mod=True)
    add_crease_edges(body, angle_deg=32, crease=.85)
    add_subsurf(body, levels=2)
    set_procedural_material(add_sphere("Cabin_Glass", loc=(0, -.05, .82), radius=.56, scale=(1.05, 1.6, .42)), preset="glass", color=(.08, .10, .14))
    for nm, lc, sc in (("Splitter", (0, -2.05, .13), (1.74, .46, .04)), ("Diffuser", (0, 2.12, .18), (1.64, .30, .14)), ("Rear_Wing", (0, 2.10, .96), (1.76, .28, .035))):
        set_procedural_material(add_box(nm, loc=lc, scale=sc), preset="carbon_fiber")
    for sx in (-.42, .42):
        add_strut(f"Pylon_{sx}", p0=(sx, 2.02, .68), p1=(sx, 2.10, .95), r0=.025, r1=.02, material_preset="anodized_metal")
        set_procedural_material(add_hollow_cylinder(f"Ex_{sx}", loc=(sx * .8, 2.24, .26), radius=.055, depth=.14, wall_thickness=.012, rot=(math.radians(90), 0, 0)), preset="chrome")
        set_procedural_material(add_box(f"HL_{sx}", loc=(sx * 1.35, -1.96, .38), scale=(.24, .12, .06)), preset="emissive_neon", color=(.95, .98, 1), emission=6)
        set_procedural_material(add_box(f"TL_{sx}", loc=(sx * 1.25, 2.24, .56), scale=(.28, .06, .05)), preset="emissive_neon", color=(1, .08, .05), emission=5)
    for nm, wx, wy, sd in (("FL", -.86, -1.35, -1), ("FR", .86, -1.35, 1), ("RL", -.88, 1.38, -1), ("RR", .88, 1.38, 1)):
        make_wheel_assembly(f"W_{nm}", loc=(wx, wy, .34), radius=.34, width=.26, spokes=5, axis="X", side=sd)

def main():
    clear_scene()
    build_supercar()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.11, .12, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "f1_racecar",
        "prompts": [
            "Build a Formula 1 open-wheel race car with sculpted monocoque, front and rear wings, cockpit halo, and 4 alloy wheels in Blender",
            "Create a detailed F1 racing car with wishbone suspension, halo, and carbon wings in Blender",
        ],
        "code": """def build_f1():
    st = [(-2.35, .14, .16, .26), (-1.5, .25, .11, .46), (-.4, .35, .08, .64), (.5, .36, .08, .92), (1.4, .26, .12, .76), (2.25, .14, .18, .38)]
    secs = [[(0, y, zb), (hw, y, zb), (hw, y, zt), (0, y, zt + .02), (-hw, y, zt), (-hw, y, zb)] for y, hw, zb, zt in st]
    hull = make_loft("F1_Monocoque", sections=secs, material_preset="car_paint", color=(.06, .18, .72))
    add_crease_edges(hull, angle_deg=35, crease=.85)
    add_subsurf(hull, levels=2)
    set_procedural_material(add_box("Floor", loc=(0, .15, .09), scale=(1.40, 3.1, .04)), preset="carbon_fiber")
    set_procedural_material(add_box("Front_Wing", loc=(0, -2.35, .14), scale=(1.86, .44, .03)), preset="carbon_fiber")
    set_procedural_material(add_box("Rear_Wing", loc=(0, 2.25, .92), scale=(1.04, .34, .03), rot=(math.radians(-10), 0, 0)), preset="carbon_fiber")
    for sx in (-1, 1):
        pod = add_box(f"Pod_{sx}", loc=(sx * .46, .35, .34), scale=(.40, 1.50, .34))
        add_bevel(pod, width=.05, segments=3)
        set_procedural_material(pod, preset="car_paint", color=(.06, .18, .72))
        set_procedural_material(add_box(f"FWE_{sx}", loc=(sx * .90, -2.30, .24), scale=(.03, .48, .22)), preset="car_paint", color=(.88, .14, .08))
        set_procedural_material(add_box(f"RWE_{sx}", loc=(sx * .48, 2.25, .62), scale=(.03, .42, .66)), preset="carbon_fiber")
    make_tube_along_curve("Halo", points=[(-.26, .10, .64), (-.22, -.35, .74), (0, -.52, .76), (.22, -.35, .74), (.26, .10, .64)], radius=.028, material_preset="titanium")
    add_strut("Halo_Post", p0=(0, -.52, .76), p1=(0, -.66, .58), r0=.022, r1=.026, material_preset="titanium")
    set_procedural_material(add_sphere("Helmet", loc=(0, .05, .68), radius=.14), preset="glossy_plastic", color=(.95, .76, .12))
    for tag, wx, wy, sd in (("FL", -.82, -1.62, -1), ("FR", .82, -1.62, 1), ("RL", -.84, 1.56, -1), ("RR", .84, 1.56, 1)):
        make_wheel_assembly(f"W_{tag}", loc=(wx, wy, .34), radius=.34, width=.32, spokes=6, axis="X", side=sd, rim_color=(.15, .16, .18), caliper_color=(.92, .72, .08))
        add_strut(f"WB_{tag}", p0=(sd * .24, wy, .36), p1=(wx, wy, .34), r0=.02, r1=.018, material_preset="carbon_fiber")

def main():
    clear_scene()
    build_f1()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "cafe_racer_motorcycle",
        "prompts": [
            "Build a sleek electric cafe racer motorcycle with spoked wheels, sculpted tank, front forks, and LED headlight in Blender",
            "Create a 3D sport motorcycle with tubular frame, suspension struts, and leather seat in Blender",
        ],
        "code": """def build_bike():
    make_wheel_assembly("Front_Wheel", loc=(0, -.78, .32), radius=.32, width=.14, spokes=7, axis="X", side=1)
    make_wheel_assembly("Rear_Wheel", loc=(0, .78, .32), radius=.32, width=.19, spokes=7, axis="X", side=1)
    for sx in (-.11, .11):
        add_strut(f"Fork_{sx}", p0=(sx, -.78, .32), p1=(sx * .9, -.44, .92), r0=.024, r1=.028, material_preset="gold")
        add_strut(f"Swing_{sx}", p0=(sx * 1.1, .78, .32), p1=(sx * 1.2, .18, .38), r0=.022, r1=.026, material_preset="anodized_metal")
        add_strut(f"Shock_{sx}", p0=(sx * 1.15, .62, .36), p1=(sx, .38, .72), r0=.024, r1=.024, material_preset="chrome")
    make_tube_along_curve("Frame", points=[(0, -.46, .86), (0, -.18, .72), (0, .25, .74), (0, .56, .76), (0, .18, .38), (0, -.25, .36), (0, -.46, .86)], radius=.024, material_preset="anodized_metal")
    eng = add_box("Battery_Core", loc=(0, -.04, .46), scale=(.30, .48, .34))
    add_bevel(eng, width=.03, segments=3)
    set_procedural_material(eng, preset="brushed_metal", color=(.24, .26, .29))
    tank = make_loft("Fuel_Tank", sections=[[(-.08, -.42, .78), (.08, -.42, .78), (.10, -.42, .92), (-.10, -.42, .92)], [(-.18, -.18, .74), (.18, -.18, .74), (.16, -.18, .98), (-.16, -.18, .98)], [(-.14, .12, .74), (.14, .12, .74), (.12, .12, .90), (-.12, .12, .90)]], material_preset="car_paint", color=(.76, .04, .06))
    add_subsurf(tank, levels=2)
    seat = add_box("Seat", loc=(0, .38, .80), scale=(.24, .52, .10), rot=(math.radians(4), 0, 0))
    add_bevel(seat, width=.04, segments=3)
    set_procedural_material(seat, preset="leather", color=(.18, .09, .05))
    make_tube_along_curve("Bars", points=[(-.34, -.40, .86), (-.16, -.45, .92), (0, -.45, .93), (.16, -.45, .92), (.34, -.40, .86)], radius=.016, material_preset="chrome")
    set_procedural_material(add_cylinder("Lamp_Body", loc=(0, -.58, .82), radius=.11, depth=.12, rot=(math.radians(90), 0, 0)), preset="anodized_metal")
    set_procedural_material(add_cylinder("Lamp_LED", loc=(0, -.64, .82), radius=.095, depth=.02, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.98, .98, 1), emission=6)
    add_strut("Kickstand", p0=(-.12, .15, .24), p1=(-.22, .24, 0), r0=.014, r1=.012, material_preset="steel")

def main():
    clear_scene()
    build_bike()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "scifi_starfighter",
        "prompts": [
            "Build a twin-engine sci-fi starfighter spacecraft with swept wings, glass cockpit canopy, ion thrusters, and landing skids in Blender",
            "Model a futuristic space fighter jet on landing struts with glowing thrusters in Blender",
        ],
        "code": """def build_hull():
    st = [(-2.2, .08, .42, .50), (-1.2, .28, .34, .72), (0, .44, .30, .90), (1.2, .40, .34, .84), (2.0, .26, .38, .70)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .5), (0, y, zt), (-hw, y, (zb + zt) * .5)] for y, hw, zb, zt in st]
    hull = make_loft("Starfighter_Hull", sections=secs, material_preset="titanium", color=(.56, .59, .64))
    add_crease_edges(hull, angle_deg=30, crease=.88)
    add_subsurf(hull, levels=2)
    set_procedural_material(add_sphere("Canopy", loc=(0, -.35, .84), radius=.44, scale=(.56, 1.4, .42)), preset="glass", color=(.15, .42, .68))

def build_wings_and_gear():
    for sx in (-1, 1):
        make_extruded_profile(f"Wing_{sx}", points_xy=[(sx * .36, -.3), (sx * 1.95, .85), (sx * 1.95, 1.45), (sx * .38, 1.15)], depth=.06, loc=(0, 0, .52), bevel_width=.012, material_preset="anodized_metal", color=(.20, .23, .28))
        set_procedural_material(add_tapered_cylinder(f"Cannon_{sx}", loc=(sx * 1.90, .65, .55), radius_bottom=.045, radius_top=.025, depth=1.1, rot=(math.radians(90), 0, 0)), preset="steel")
        make_lathe(f"Thruster_{sx}", profile_rz=[(.12, -.7), (.24, -.4), (.26, .4), (.18, .75)], loc=(sx * .56, 1.15, .58), rot=(math.radians(90), 0, 0), material_preset="brushed_metal")
        set_procedural_material(add_cylinder(f"IonGlow_{sx}", loc=(sx * .56, 1.88, .58), radius=.14, depth=.04, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.15, .78, 1), emission=7)
        add_strut(f"Rear_Strut_{sx}", p0=(sx * .50, .75, .48), p1=(sx * .65, .75, .02), r0=.035, r1=.028, material_preset="steel")
        set_procedural_material(add_box(f"Rear_Skid_{sx}", loc=(sx * .65, .75, .02), scale=(.22, .42, .04)), preset="anodized_metal")
    add_strut("Front_Strut", p0=(0, -1.05, .40), p1=(0, -1.05, .02), r0=.032, r1=.025, material_preset="steel")
    set_procedural_material(add_box("Front_Skid", loc=(0, -1.05, .02), scale=(.24, .38, .04)), preset="anodized_metal")

def main():
    clear_scene()
    build_hull()
    build_wings_and_gear()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.09, .10, .14))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.4, lens=48)
    frame_all()

main()""",
    },
    {
        "id": "jet_turbofan",
        "prompts": [
            "Build a high-bypass jet turbofan engine on a steel test stand with spinner cone, 18 arrayed fan blades, and exhaust nozzle in Blender",
            "Create a 3D aerospace jet turbine engine with intake cowling and cradle stand in Blender",
        ],
        "code": """def build_turbine():
    make_lathe("Intake_Cowling", profile_rz=[(.52, -.95), (.66, -.85), (.72, -.3), (.68, .35), (.52, .75), (.54, -.75), (.50, -.92)], loc=(0, 0, .92), rot=(math.radians(90), 0, 0), segments=56, close_caps=False, material_preset="car_paint", color=(.14, .30, .56))
    set_procedural_material(add_torus("Intake_Lip", loc=(0, -.92, .92), major_radius=.53, minor_radius=.04, rot=(math.radians(90), 0, 0)), preset="chrome")
    make_lathe("Nozzle", profile_rz=[(.34, .65), (.46, .65), (.36, 1.25), (.30, 1.25)], loc=(0, 0, .92), rot=(math.radians(90), 0, 0), segments=48, close_caps=False, material_preset="titanium")
    set_procedural_material(add_cylinder("Core", loc=(0, .15, .92), radius=.34, depth=1.55, rot=(math.radians(90), 0, 0)), preset="brushed_metal")
    set_procedural_material(add_cylinder("Fan_Hub", loc=(0, -.48, .92), radius=.18, depth=.22, rot=(math.radians(90), 0, 0)), preset="anodized_metal")
    set_procedural_material(add_cone("Spinner", loc=(0, -.72, .92), radius1=.18, radius2=.01, depth=.30, rot=(math.radians(-90), 0, 0)), preset="anodized_metal", color=(.1, .11, .13))
    for i in range(18):
        a = 2 * math.pi * i / 18
        set_procedural_material(add_box(f"Blade_{i}", loc=(math.cos(a) * .33, -.48, .92 + math.sin(a) * .33), scale=(.34, .11, .014), rot=(math.radians(32), -a, 0)), preset="titanium")

def build_stand():
    base = add_box("Stand_Base", loc=(0, 0, .04), scale=(1.55, 1.85, .08))
    add_bevel(base, width=.015, segments=2)
    set_procedural_material(base, preset="iron")
    for sx in (-.54, .54):
        for sy in (-.42, .48):
            add_strut(f"Leg_{sx}_{sy}", p0=(sx, sy, .08), p1=(sx * .85, sy * .7, .42), r0=.045, r1=.04, material_preset="steel")
    set_procedural_material(add_torus("Mount_Ring", loc=(0, 0, .92), major_radius=.73, minor_radius=.035, rot=(math.radians(90), 0, 0)), preset="brass")

def main():
    clear_scene()
    build_turbine()
    build_stand()
    add_cyclorama_backdrop(width=14, depth=14, height=7, color=(.12, .14, .18))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "offroad_jeep",
        "prompts": [
            "Build a matte olive off-road 4x4 jeep with sculpted body, roll cage, spare tire, bullbar, and four alloy wheels in Blender",
            "Create a heavy 3D rugged off-road SUV jeep with windshield, roof rack, and 4x4 tires in Blender",
        ],
        "code": """def build_jeep_body():
    chassis = add_box("Jeep_Chassis", loc=(0, 0, .58), scale=(1.56, 3.30, .48))
    add_bevel(chassis, width=.05, segments=3)
    set_procedural_material(chassis, preset="matte_plastic", color=(.22, .27, .16))
    hood = add_box("Jeep_Hood", loc=(0, -1.05, .88), scale=(1.44, 1.10, .28))
    add_bevel(hood, width=.04, segments=3)
    set_procedural_material(hood, preset="matte_plastic", color=(.22, .27, .16))
    cab = add_box("Windshield_Frame", loc=(0, -.42, 1.28), scale=(1.40, .08, .54), rot=(math.radians(14), 0, 0))
    set_procedural_material(cab, preset="anodized_metal")
    set_procedural_material(add_box("Windshield_Glass", loc=(0, -.43, 1.28), scale=(1.26, .04, .42), rot=(math.radians(14), 0, 0)), preset="glass")
    for sx in (-.64, .64):
        add_strut(f"RollBar_{sx}", p0=(sx, -.36, 1.52), p1=(sx, 1.38, 1.50), r0=.032, r1=.032, material_preset="iron")
        add_strut(f"RollPost_{sx}", p0=(sx, 1.38, 1.50), p1=(sx, 1.48, .82), r0=.032, r1=.032, material_preset="iron")
        set_procedural_material(add_cylinder(f"HL_{sx}", loc=(sx * .7, -1.64, .78), radius=.10, depth=.08, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(1, .96, .85), emission=5)
    add_strut("Bullbar_Top", p0=(-.68, -1.76, .76), p1=(.68, -1.76, .76), r0=.03, r1=.03, material_preset="iron")
    for sx in (-.48, .48):
        add_strut(f"BullPost_{sx}", p0=(sx, -1.64, .56), p1=(sx, -1.76, .76), r0=.028, r1=.028, material_preset="iron")

def build_wheels():
    for nm, wx, wy, sd in (("FL", -.82, -1.08, -1), ("FR", .82, -1.08, 1), ("RL", -.82, 1.08, -1), ("RR", .82, 1.08, 1)):
        make_wheel_assembly(f"Wheel_{nm}", loc=(wx, wy, .40), radius=.40, width=.28, spokes=6, axis="X", side=sd, rim_color=(.18, .19, .21))
    make_wheel_assembly("Spare_Wheel", loc=(0, 1.76, .82), radius=.36, width=.24, spokes=6, axis="Y", side=1, rim_color=(.18, .19, .21))

def main():
    clear_scene()
    build_jeep_body()
    build_wheels()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.12, .13, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "helicopter",
        "prompts": [
            "Build a detailed rescue helicopter with sculpted fuselage, glass cockpit, landing skids, main rotor blades, and tail rotor in Blender",
            "Create a heavy 3D twin-skid helicopter with lofted cabin and 4-blade rotor in Blender",
        ],
        "code": """def build_fuselage():
    st = [(-1.85, .16, .48, .72), (-1.2, .48, .38, 1.24), (-.2, .56, .34, 1.46), (.8, .44, .42, 1.38), (1.5, .20, .68, 1.12)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .5), (0, y, zt), (-hw, y, (zb + zt) * .5)] for y, hw, zb, zt in st]
    body = make_loft("Heli_Fuselage", sections=secs, material_preset="car_paint", color=(.84, .18, .06))
    add_subsurf(body, levels=2)
    set_procedural_material(add_sphere("Nose_Glass", loc=(0, -1.18, .86), radius=.46, scale=(.96, 1.15, .78)), preset="glass", color=(.12, .22, .32))
    add_strut("Tail_Boom", p0=(0, 1.35, .92), p1=(0, 3.25, 1.04), r0=.16, r1=.08, material_preset="car_paint", color=(.84, .18, .06))
    make_extruded_profile("Tail_Fin", points_xy=[(0, 0), (.48, 0), (.64, .56), (.32, .56)], depth=.05, loc=(-.025, 2.85, 1.02), rot=(0, math.radians(-90), math.radians(90)), bevel_width=.01, material_preset="car_paint", color=(.84, .18, .06))

def build_skids_and_rotors():
    for sx in (-.52, .52):
        add_strut(f"Skid_{sx}", p0=(sx, -1.15, .04), p1=(sx, 1.15, .04), r0=.035, r1=.035, material_preset="steel")
        for sy in (-.55, .55):
            add_strut(f"SkidStrut_{sx}_{sy}", p0=(sx, sy, .04), p1=(sx * .65, sy, .44), r0=.026, r1=.026, material_preset="steel")
    set_procedural_material(add_cylinder("Rotor_Mast", loc=(0, 0, 1.56), radius=.10, depth=.34), preset="anodized_metal")
    for i in range(4):
        a = math.radians(i * 90 + 20)
        set_procedural_material(add_box(f"Main_Blade_{i}", loc=(math.cos(a) * 1.1, math.sin(a) * 1.1, 1.72), scale=(2.1, .14, .02), rot=(0, 0, a)), preset="carbon_fiber")
    set_procedural_material(add_cylinder("Tail_Hub", loc=(.12, 3.22, 1.38), radius=.05, depth=.10, rot=(0, math.radians(90), 0)), preset="steel")
    for i in range(2):
        set_procedural_material(add_box(f"Tail_Blade_{i}", loc=(.15, 3.22, 1.38), scale=(.02, .08, .66), rot=(math.radians(i * 90), 0, 0)), preset="carbon_fiber")

def main():
    clear_scene()
    build_fuselage()
    build_skids_and_rotors()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.12, .14, .18))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=46)
    frame_all()

main()""",
    },
    # --- HARD-SURFACE PRODUCTS & MACHINERY (9) ---
    {
        "id": "rangefinder_camera",
        "prompts": [
            "Build a retro rangefinder camera with brushed metal top plate, leatherette body, stepped glass lens, viewfinder, and top dials in Blender",
            "Model a vintage 35mm film camera with multi-ring lens barrel and dials in Blender",
        ],
        "code": """def build_body():
    body = add_box("Camera_Body", loc=(0, 0, .42), scale=(1.44, .44, .72))
    add_bevel(body, width=.035, segments=4)
    set_procedural_material(body, preset="leather", color=(.09, .09, .10))
    for nm, z, h in (("Top_Plate", .83, .18), ("Bot_Plate", .04, .08)):
        pl = add_box(nm, loc=(0, 0, z), scale=(1.44, .44, h))
        add_bevel(pl, width=.02, segments=3)
        set_procedural_material(pl, preset="brushed_metal", color=(.78, .80, .83))
    for sx in (-.74, .74):
        set_procedural_material(add_torus(f"Lug_{sx}", loc=(sx, 0, .70), major_radius=.045, minor_radius=.012, rot=(math.radians(90), 0, 0)), preset="chrome")

def build_lens_and_dials():
    make_lathe("Lens_Barrel", profile_rz=[(.34, 0), (.37, .02), (.37, .16), (.34, .34), (.36, .48), (.30, .50), (.28, 0)], loc=(-.08, -.22, .40), rot=(math.radians(90), 0, 0), segments=56, close_caps=False, material_preset="anodized_metal")
    set_procedural_material(add_hollow_cylinder("Focus_Ring", loc=(-.08, -.44, .40), radius=.38, depth=.12, wall_thickness=.02, rot=(math.radians(90), 0, 0)), preset="chrome")
    set_procedural_material(add_sphere("Lens_Glass", loc=(-.08, -.60, .40), radius=.27, scale=(1, .25, 1)), preset="glass", color=(.72, .88, .98))
    set_procedural_material(add_box("VF_Frame", loc=(-.38, -.21, .83), scale=(.24, .06, .12)), preset="anodized_metal")
    set_procedural_material(add_box("VF_Glass", loc=(-.38, -.23, .83), scale=(.18, .02, .08)), preset="glass")
    for dx, r, h, nm in ((-.46, .11, .08, "Rewind"), (.32, .12, .07, "Shutter"), (.56, .09, .06, "Advance")):
        d = add_cylinder(nm, loc=(dx, 0, .95), radius=r, depth=h)
        add_bevel(d, width=.008, segments=2)
        set_procedural_material(d, preset="chrome")
    set_procedural_material(add_cylinder("Shutter_Btn", loc=(.56, -.06, 1.00), radius=.038, depth=.04), preset="brass")

def main():
    clear_scene()
    build_body()
    build_lens_and_dials()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .15, .18))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "luxury_wristwatch",
        "prompts": [
            "Build a luxury mechanical wristwatch with steel bezel, dial hands, hour markers, winding crown, and leather strap in Blender",
            "Create a detailed 3D chronograph watch with sapphire glass and gold hands in Blender",
        ],
        "code": """def build_case_and_dial():
    make_lathe("Watch_Case", profile_rz=[(0, .08), (.52, .08), (.58, .16), (.58, .25), (.50, .30), (.48, .20), (0, .20)], segments=56, material_preset="steel")
    bezel = add_hollow_cylinder("Bezel", loc=(0, 0, .31), radius=.55, depth=.05, wall_thickness=.07, vertices=56)
    add_bevel(bezel, width=.008, segments=2)
    set_procedural_material(bezel, preset="chrome")
    for sx in (-.28, .28):
        for sy in (-.58, .58):
            lug = add_box(f"Lug_{sx}_{sy}", loc=(sx, sy, .18), scale=(.09, .22, .12), rot=(math.radians(10 if sy < 0 else -10), 0, 0))
            add_bevel(lug, width=.012, segments=2)
            set_procedural_material(lug, preset="steel")
    set_procedural_material(add_cylinder("Crown", loc=(.62, 0, .20), radius=.055, depth=.09, rot=(0, math.radians(90), 0)), preset="gold")
    set_procedural_material(add_cylinder("Dial", loc=(0, 0, .22), radius=.47, depth=.02, vertices=56), preset="anodized_metal", color=(.05, .10, .22))
    for i in range(12):
        a = math.radians(i * 30)
        set_procedural_material(add_box(f"Idx_{i}", loc=(math.sin(a) * .40, math.cos(a) * .40, .24), scale=(.022, .07, .015), rot=(0, 0, -a)), preset="gold")
    set_procedural_material(add_box("Hr_Hand", loc=(.09, .09, .255), scale=(.03, .24, .012), rot=(0, 0, math.radians(-45))), preset="gold")
    set_procedural_material(add_box("Min_Hand", loc=(-.10, .15, .268), scale=(.022, .36, .010), rot=(0, 0, math.radians(32))), preset="gold")
    set_procedural_material(add_cylinder("Crystal", loc=(0, 0, .32), radius=.47, depth=.018, vertices=56), preset="glass")

def build_strap():
    for sgn, nm in ((-1, "Strap_Low"), (1, "Strap_Up")):
        st = add_box(nm, loc=(0, sgn * 1.06, .09), scale=(.44, .96, .06), rot=(math.radians(8 * sgn), 0, 0))
        add_bevel(st, width=.015, segments=3)
        set_procedural_material(st, preset="leather", color=(.24, .11, .05))
    set_procedural_material(add_box("Buckle", loc=(0, 1.56, .05), scale=(.48, .08, .08)), preset="steel")

def main():
    clear_scene()
    build_case_and_dial()
    build_strap()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.11, .12, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=60)
    frame_all()

main()""",
    },
    {
        "id": "robotic_arm",
        "prompts": [
            "Build an articulated 6-axis industrial robotic arm on a bolted baseplate with servo drums, gripper claws, and hydraulic cable in Blender",
            "Create a 3D factory robot arm using add_strut and make_tube_along_curve in Blender",
        ],
        "code": """def build_base():
    plate = add_box("Base_Plate", loc=(0, 0, .04), scale=(1.1, 1.1, .08))
    add_bevel(plate, width=.015, segments=2)
    set_procedural_material(plate, preset="iron")
    for sx in (-.42, .42):
        for sy in (-.42, .42):
            set_procedural_material(add_cylinder(f"Bolt_{sx}_{sy}", loc=(sx, sy, .09), radius=.035, depth=.04, vertices=6), preset="steel")
    make_lathe("Turret", profile_rz=[(.36, .08), (.34, .24), (.28, .38), (0, .44)], segments=48, material_preset="anodized_metal")
    set_procedural_material(add_cylinder("Shoulder", loc=(0, 0, .56), radius=.18, depth=.38, rot=(0, math.radians(90), 0)), preset="car_paint", color=(.90, .44, .05))

def build_arm():
    for sx in (-.12, .12):
        add_strut(f"Lower_{sx}", p0=(sx, 0, .56), p1=(sx, .34, 1.38), r0=.09, r1=.075, material_preset="car_paint", color=(.90, .44, .05))
    set_procedural_material(add_cylinder("Elbow", loc=(0, .34, 1.38), radius=.14, depth=.34, rot=(0, math.radians(90), 0)), preset="anodized_metal")
    add_strut("Forearm", p0=(0, .34, 1.38), p1=(0, -.58, 1.62), r0=.085, r1=.065, material_preset="car_paint", color=(.90, .44, .05))
    set_procedural_material(add_sphere("Wrist", loc=(0, -.58, 1.62), radius=.08), preset="steel")
    add_strut("Flange", p0=(0, -.58, 1.62), p1=(0, -.82, 1.54), r0=.065, r1=.055, material_preset="anodized_metal")
    for sx in (-1, 1):
        add_strut(f"ClawA_{sx}", p0=(sx * .04, -.82, 1.54), p1=(sx * .11, -.96, 1.50), r0=.022, r1=.018, material_preset="steel")
        add_strut(f"ClawB_{sx}", p0=(sx * .11, -.96, 1.50), p1=(sx * .05, -1.12, 1.44), r0=.018, r1=.010, material_preset="chrome")
    make_tube_along_curve("Cable", points=[(-.20, 0, .42), (-.24, .25, .95), (-.18, .36, 1.48), (-.12, -.58, 1.64)], radius=.022, material_preset="rubber")

def main():
    clear_scene()
    build_base()
    build_arm()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.13, .14, .17))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "espresso_machine",
        "prompts": [
            "Build a vintage chrome espresso machine with group head, walnut portafilter, steam wand, pressure gauge, and ceramic cup in Blender",
            "Create a 3D Italian espresso coffee maker with drip tray and cup in Blender",
        ],
        "code": """def build_machine():
    base = add_box("Drip_Base", loc=(0, -.10, .06), scale=(.92, .96, .12))
    add_bevel(base, width=.015, segments=2)
    set_procedural_material(base, preset="chrome")
    set_procedural_material(add_box("Drip_Grid", loc=(0, -.34, .125), scale=(.82, .36, .015)), preset="brushed_metal")
    tower = add_box("Main_Body", loc=(0, .10, .56), scale=(.90, .56, .88))
    add_bevel(tower, width=.03, segments=3)
    set_procedural_material(tower, preset="car_paint", color=(.68, .06, .06))
    make_tube_along_curve("Cup_Rail", points=[(-.40, -.14, 1.04), (-.40, .34, 1.04), (.40, .34, 1.04), (.40, -.14, 1.04)], radius=.014, material_preset="chrome")
    set_procedural_material(add_box("Group_Neck", loc=(0, -.22, .68), scale=(.24, .24, .16)), preset="chrome")
    make_lathe("Group_Bell", profile_rz=[(0, 0), (.14, 0), (.14, .09), (.10, .14), (0, .14)], loc=(0, -.34, .54), segments=48, material_preset="chrome")
    set_procedural_material(add_cylinder("Basket", loc=(0, -.34, .50), radius=.11, depth=.07), preset="brass")
    add_strut("Handle", p0=(0, -.44, .50), p1=(0, -.78, .46), r0=.025, r1=.038, material_preset="walnut")
    make_tube_along_curve("Steam_Wand", points=[(.28, -.18, .68), (.34, -.32, .54), (.36, -.40, .36)], radius=.014, material_preset="chrome")
    set_procedural_material(add_cylinder("Knob", loc=(.28, -.22, .80), radius=.055, depth=.06, rot=(math.radians(90), 0, 0)), preset="walnut")
    set_procedural_material(add_cylinder("Gauge", loc=(-.26, -.19, .78), radius=.085, depth=.04, rot=(math.radians(90), 0, 0)), preset="porcelain")
    make_lathe("Cup", profile_rz=[(0, 0), (.07, 0), (.10, .14), (.085, .14), (.06, .02), (0, .02)], loc=(0, -.34, .13), segments=36, material_preset="ceramic_glaze", color=(.94, .94, .92))

def main():
    clear_scene()
    build_machine()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "studio_headphones",
        "prompts": [
            "Build studio over-ear headphones with padded leather headband, aluminum yokes, ear cushions, and walnut stand in Blender",
            "Create a 3D pair of audiophile headphones resting on a wooden stand in Blender",
        ],
        "code": """def build_stand():
    make_lathe("Stand_Base", profile_rz=[(0, 0), (.34, 0), (.35, .03), (.31, .05), (0, .05)], segments=48, material_preset="walnut")
    add_strut("Stand_Pillar", p0=(0, .08, .05), p1=(0, .08, 1.05), r0=.032, r1=.026, material_preset="brushed_metal")
    cr = add_box("Cradle", loc=(0, .08, 1.08), scale=(.24, .18, .05))
    add_bevel(cr, width=.02, segments=3)
    set_procedural_material(cr, preset="walnut")

def build_headphones():
    make_tube_along_curve("Headband", points=[(-.34, .08, .72), (-.32, .08, .98), (0, .08, 1.18), (.32, .08, .98), (.34, .08, .72)], radius=.042, radii=[.028, .038, .048, .038, .028], material_preset="leather", color=(.08, .08, .09))
    for sx in (-1, 1):
        add_strut(f"Slider_{sx}", p0=(sx * .34, .08, .74), p1=(sx * .34, .08, .58), r0=.016, r1=.016, material_preset="chrome")
        add_strut(f"YokeF_{sx}", p0=(sx * .34, .08, .58), p1=(sx * .32, -.04, .45), r0=.012, r1=.012, material_preset="brushed_metal")
        add_strut(f"YokeB_{sx}", p0=(sx * .34, .08, .58), p1=(sx * .32, .20, .45), r0=.012, r1=.012, material_preset="brushed_metal")
        set_procedural_material(add_torus(f"Pad_{sx}", loc=(sx * .24, .08, .45), major_radius=.14, minor_radius=.05, rot=(0, math.radians(90), 0)), preset="leather", color=(.06, .06, .07))
        cup = add_cylinder(f"Cup_{sx}", loc=(sx * .31, .08, .45), radius=.17, depth=.09, rot=(0, math.radians(90), 0), vertices=36)
        add_bevel(cup, width=.02, segments=3)
        set_procedural_material(cup, preset="anodized_metal", color=(.14, .15, .18))
        set_procedural_material(add_torus(f"Ring_{sx}", loc=(sx * .355, .08, .45), major_radius=.13, minor_radius=.01, rot=(0, math.radians(90), 0)), preset="copper")

def main():
    clear_scene()
    build_stand()
    build_headphones()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "brass_telescope",
        "prompts": [
            "Build a steampunk brass refractor telescope on an articulated mahogany tripod with spreader tray and finder scope in Blender",
            "Create a 3D brass astronomical telescope on a three-legged tripod in Blender",
        ],
        "code": """def build_tripod():
    set_procedural_material(add_cylinder("Head", loc=(0, 0, 1.12), radius=.12, depth=.10), preset="brass")
    for i in range(3):
        a = math.radians(i * 120 + 30)
        p_foot = (math.cos(a) * .62, math.sin(a) * .62, 0)
        add_strut(f"Leg_{i}", p0=(math.cos(a) * .10, math.sin(a) * .10, 1.10), p1=p_foot, r0=.036, r1=.020, material_preset="mahogany")
        add_strut(f"Brace_{i}", p0=(0, 0, .48), p1=(math.cos(a) * .42, math.sin(a) * .42, .42), r0=.012, r1=.012, material_preset="brass")
        set_procedural_material(add_cone(f"Foot_{i}", loc=(p_foot[0], p_foot[1], .04), radius1=.025, radius2=.012, depth=.08, rot=(math.radians(180), 0, 0)), preset="brass")
    set_procedural_material(add_cylinder("Tray", loc=(0, 0, .48), radius=.16, depth=.025), preset="brass")

def build_tube():
    set_procedural_material(add_box("Yoke", loc=(0, 0, 1.24), scale=(.24, .12, .18)), preset="brass")
    make_lathe("Optical_Tube", profile_rz=[(.05, 0), (.08, .25), (.10, .90), (.12, .94), (.12, 1.55), (.14, 1.60), (.14, 1.85), (.11, 1.85), (.04, .02)], loc=(0, .72, 1.18), rot=(math.radians(72), 0, 0), segments=48, close_caps=False, material_preset="brass")
    set_procedural_material(add_sphere("Lens", loc=(0, -.92, 1.72), radius=.11, scale=(1, .35, 1)), preset="glass", color=(.72, .88, .98))
    set_procedural_material(add_cylinder("Finder", loc=(.14, .15, 1.44), radius=.032, depth=.48, rot=(math.radians(72), 0, 0)), preset="brass")
    add_strut("Finder_Mount", p0=(0, .15, 1.36), p1=(.14, .15, 1.44), r0=.015, r1=.015, material_preset="iron")

def main():
    clear_scene()
    build_tripod()
    build_tube()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "mechanical_keyboard",
        "prompts": [
            "Build a mechanical keyboard with anodized aluminum case, brass plate, sculpted keycaps, rotary knob, and coiled cable in Blender",
            "Create a custom 3D mechanical keyboard with keycaps and aviator cable in Blender",
        ],
        "code": """def build_keyboard():
    case = add_box("Alu_Case", loc=(0, 0, .08), scale=(1.68, .64, .14), rot=(math.radians(6), 0, 0))
    add_bevel(case, width=.018, segments=3)
    set_procedural_material(case, preset="anodized_metal", color=(.14, .16, .20))
    set_procedural_material(add_box("Plate", loc=(0, 0, .125), scale=(1.58, .56, .02), rot=(math.radians(6), 0, 0)), preset="brass")
    knob = add_cylinder("Knob", loc=(.74, .20, .18), radius=.045, depth=.06, rot=(math.radians(6), 0, 0))
    add_bevel(knob, width=.005, segments=2)
    set_procedural_material(knob, preset="gold")
    rows = [(-.20, (.20, .22, .26)), (-.10, (.88, .87, .84)), (0, (.88, .87, .84)), (.10, (.88, .87, .84)), (.20, (.82, .24, .12))]
    for r_i, (ry, col) in enumerate(rows):
        for c_i in range(13):
            if r_i == 0 and 4 <= c_i <= 7:
                continue
            cap = add_box(f"Key_{r_i}_{c_i}", loc=(-.66 + c_i * .11, ry, .16 + ry * .105), scale=(.09, .085, .045), rot=(math.radians(6), 0, 0))
            add_bevel(cap, width=.008, segments=2)
            set_procedural_material(cap, preset="matte_plastic", color=col)
    sp = add_box("Spacebar", loc=(-.055, -.20, .14), scale=(.44, .085, .045), rot=(math.radians(6), 0, 0))
    add_bevel(sp, width=.008, segments=2)
    set_procedural_material(sp, preset="matte_plastic", color=(.82, .24, .12))
    make_tube_along_curve("Cable", points=[(-.52, .32, .10), (-.52, .48, .03), (0, .50, .03), (.35, .62, .03)], radius=.016, material_preset="fabric", color=(.18, .42, .62))

def main():
    clear_scene()
    build_keyboard()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "acoustic_guitar",
        "prompts": [
            "Build an acoustic wooden guitar on an A-frame stand with sculpted figure-8 body, sound hole, bridge, fretboard, and tuning pegs in Blender",
            "Create a 3D acoustic guitar resting on a stand in Blender",
        ],
        "code": """def build_stand_and_guitar():
    for sx in (-.24, .24):
        add_strut(f"StandLeg_{sx}", p0=(sx, .14, 0), p1=(0, .04, .56), r0=.016, r1=.016, material_preset="iron")
        add_strut(f"StandArm_{sx}", p0=(sx * .8, .10, .22), p1=(sx * .8, -.22, .24), r0=.016, r1=.016, material_preset="rubber")
    add_strut("StandBack", p0=(0, .04, .56), p1=(0, .32, 0), r0=.016, r1=.016, material_preset="iron")
    pts = [(0, -.44), (.24, -.42), (.36, -.24), (.20, -.02), (.28, .18), (.18, .38), (0, .42), (-.18, .38), (-.28, .18), (-.20, -.02), (-.36, -.24), (-.24, -.42)]
    make_extruded_profile("Guitar_Body", points_xy=pts, depth=.18, loc=(0, -.04, .62), rot=(math.radians(90), 0, 0), bevel_width=.015, material_preset="oak")
    set_procedural_material(add_cylinder("Sound_Hole", loc=(0, -.05, .72), radius=.10, depth=.02, rot=(math.radians(90), 0, 0)), preset="iron", color=(.04, .03, .03))
    set_procedural_material(add_box("Bridge", loc=(0, -.05, .46), scale=(.24, .03, .06)), preset="walnut")
    set_procedural_material(add_box("Neck", loc=(0, .02, 1.32), scale=(.08, .04, .64)), preset="mahogany")
    set_procedural_material(add_box("Fretboard", loc=(0, -.01, 1.24), scale=(.078, .015, .76)), preset="walnut")
    set_procedural_material(add_box("Headstock", loc=(0, .05, 1.72), scale=(.11, .03, .20), rot=(math.radians(-12), 0, 0)), preset="mahogany")
    for i in range(3):
        for sx in (-.08, .08):
            set_procedural_material(add_cylinder(f"Peg_{sx}_{i}", loc=(sx, .05, 1.65 + i * .06), radius=.012, depth=.05, rot=(0, math.radians(90), 0)), preset="chrome")

def main():
    clear_scene()
    build_stand_and_guitar()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.13, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "brass_compass",
        "prompts": [
            "Build a classic brass desk compass with open hinged lid, dial rose, needle, glass lens, and thumb ring on dark walnut in Blender",
            "Create a 3D nautical brass pocket compass with open cover and needle in Blender",
        ],
        "code": """def build_compass():
    make_lathe("Brass_Body", profile_rz=[(0, 0), (.42, 0), (.44, .04), (.44, .14), (.38, .18), (.36, .06), (0, .06)], segments=48, material_preset="brass")
    set_procedural_material(add_cylinder("Compass_Dial", loc=(0, 0, .08), radius=.35, depth=.02, vertices=48), preset="paper")
    set_procedural_material(add_box("Needle_N", loc=(0, -.12, .11), scale=(.04, .24, .01)), preset="car_paint", color=(.78, .06, .06))
    set_procedural_material(add_box("Needle_S", loc=(0, .12, .11), scale=(.04, .24, .01)), preset="steel")
    set_procedural_material(add_cylinder("Center_Pin", loc=(0, 0, .12), radius=.025, depth=.03), preset="gold")
    set_procedural_material(add_cylinder("Glass_Lens", loc=(0, 0, .16), radius=.36, depth=.015, vertices=48), preset="glass")
    set_procedural_material(add_cylinder("Hinge", loc=(0, .44, .16), radius=.03, depth=.16, rot=(0, math.radians(90), 0)), preset="brass")
    lid = add_hollow_cylinder("Open_Lid", loc=(0, .58, .54), radius=.40, depth=.05, wall_thickness=.36, rot=(math.radians(75), 0, 0), vertices=48)
    set_procedural_material(lid, preset="brass")
    set_procedural_material(add_torus("Thumb_Ring", loc=(0, .48, .16), major_radius=.09, minor_radius=.016, rot=(math.radians(15), 0, 0)), preset="brass")

def main():
    clear_scene()
    build_compass()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .11, .10))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    # --- ARCHITECTURE & STRUCTURES (7) ---
    {
        "id": "japanese_pagoda",
        "prompts": [
            "Build a multi-tiered Japanese pagoda temple with stepped stone plinth, crimson corner columns, swept eaves, and gilded spire in Blender",
            "Create a 3D 3-story Japanese pagoda temple on a stone base in Blender",
        ],
        "code": """def build_pagoda():
    for i, (w, h, z) in enumerate(((2.6, .18, .09), (2.2, .16, .26)), start=1):
        s = add_box(f"Plinth_{i}", loc=(0, 0, z), scale=(w, w, h))
        add_bevel(s, width=.02, segments=2)
        set_procedural_material(s, preset="stone")
    z = .34
    for ti, (w, h) in enumerate(((1.46, .68), (1.16, .56), (.88, .48)), start=1):
        set_procedural_material(add_box(f"Core_{ti}", loc=(0, 0, z + h * .5), scale=(w, w, h)), preset="paper", color=(.86, .82, .72))
        hw = w * .52
        for sx in (-hw, hw):
            for sy in (-hw, hw):
                set_procedural_material(add_cylinder(f"Col_{ti}_{sx}_{sy}", loc=(sx, sy, z + h * .5), radius=.05, depth=h), preset="car_paint", color=(.64, .09, .07))
        rw, ez = w * 1.48, z + h
        secs = [
            [(-rw * .55, -rw * .55, ez + .04), (rw * .55, -rw * .55, ez + .04), (rw * .55, rw * .55, ez + .04), (-rw * .55, rw * .55, ez + .04)],
            [(-rw * .45, -rw * .45, ez + .12), (rw * .45, -rw * .45, ez + .12), (rw * .45, rw * .45, ez + .12), (-rw * .45, rw * .45, ez + .12)],
            [(-w * .36, -w * .36, ez + .36), (w * .36, -w * .36, ez + .36), (w * .36, w * .36, ez + .36), (-w * .36, w * .36, ez + .36)],
        ]
        roof = make_loft(f"Roof_{ti}", sections=secs, material_preset="anodized_metal", color=(.14, .16, .20))
        add_bevel(roof, width=.015, segments=2)
        z = ez + .36
    make_lathe("Spire", profile_rz=[(.12, 0), (.10, .10), (.05, .24), (.06, .34), (.01, .78)], loc=(0, 0, z), segments=24, material_preset="gold")

def main():
    clear_scene()
    build_pagoda()
    add_plane("Ground", loc=(0, 0, 0), size=16, color=(.24, .26, .22))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "castle_watchtower",
        "prompts": [
            "Build a medieval stone castle watchtower with crenellated battlements, arched timber gate carved with bool_op, and conical slate roof in Blender",
            "Create a 3D stone fortress tower with parapet merlons and wooden door in Blender",
        ],
        "code": """def build_tower():
    tower = make_lathe("Watchtower", profile_rz=[(0, 0), (1.08, 0), (.98, .35), (.88, 2.35), (.98, 2.55), (.98, 2.75), (0, 2.75)], segments=32, material_preset="stone")
    bool_op(tower, add_box("Arch_Cut", loc=(0, -.88, .44), scale=(.56, .55, .88)), operation="DIFFERENCE", apply_mod=True)
    door = add_box("Timber_Gate", loc=(0, -.78, .42), scale=(.54, .12, .84))
    add_bevel(door, width=.01, segments=2)
    set_procedural_material(door, preset="oak")
    for idx in range(3):
        set_procedural_material(add_box(f"Strap_{idx}", loc=(0, -.85, .18 + idx * .24), scale=(.52, .03, .04)), preset="iron")
    for i in range(10):
        a = 2 * math.pi * i / 10
        m = add_box(f"Merlon_{i}", loc=(math.cos(a) * .91, math.sin(a) * .91, 2.90), scale=(.30, .18, .30), rot=(0, 0, a + math.radians(90)))
        add_bevel(m, width=.015, segments=2)
        set_procedural_material(m, preset="stone")
    set_procedural_material(add_cone("Slate_Roof", loc=(0, 0, 3.30), radius1=.92, radius2=.04, depth=1.10), preset="anodized_metal", color=(.16, .20, .26))
    set_procedural_material(add_sphere("Finial", loc=(0, 0, 3.88), radius=.06), preset="brass")

def main():
    clear_scene()
    build_tower()
    add_plane("Ground", loc=(0, 0, 0), size=16, color=(.24, .28, .18))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "coastal_lighthouse",
        "prompts": [
            "Build a coastal red-and-white striped lighthouse on rocks with gallery railing, glass lantern room, and glowing Fresnel beacon in Blender",
            "Create a 3D striped coastal lighthouse with glowing beacon on rocky ground in Blender",
        ],
        "code": """def build_lighthouse():
    rock = add_cylinder("Rock", loc=(0, 0, .18), radius=1.25, depth=.36, vertices=16)
    add_displace_noise(rock, strength=.14, scale=2.2)
    set_procedural_material(rock, preset="stone", color=(.32, .33, .34))
    for i, (z0, z1, r0, r1, col) in enumerate(((0.32, .90, .62, .56, (.92, .92, .9)), (.90, 1.48, .56, .50, (.76, .1, .08)), (1.48, 2.04, .50, .44, (.92, .92, .9)), (2.04, 2.58, .44, .39, (.76, .1, .08))), start=1):
        make_lathe(f"Band_{i}", profile_rz=[(0, z0), (r0, z0), (r1, z1), (0, z1)], segments=40, material_preset="brick", color=col)
    set_procedural_material(add_box("Door", loc=(0, -.58, .58), scale=(.28, .10, .50)), preset="oak")
    make_lathe("Gallery", profile_rz=[(0, 2.58), (.56, 2.64), (.58, 2.72), (0, 2.72)], segments=40, material_preset="concrete")
    set_procedural_material(add_torus("Rail", loc=(0, 0, 2.94), major_radius=.54, minor_radius=.018), preset="iron")
    for i in range(12):
        a = 2 * math.pi * i / 12
        add_strut(f"Post_{i}", p0=(math.cos(a) * .54, math.sin(a) * .54, 2.72), p1=(math.cos(a) * .54, math.sin(a) * .54, 2.94), r0=.012, r1=.012, material_preset="iron")
    set_procedural_material(add_hollow_cylinder("Lantern_Glass", loc=(0, 0, 2.92), radius=.34, depth=.40, wall_thickness=.02), preset="glass")
    set_procedural_material(add_sphere("Beacon", loc=(0, 0, 2.92), radius=.14), preset="emissive_neon", color=(1, .88, .45), emission=8)
    set_procedural_material(add_cone("Dome", loc=(0, 0, 3.26), radius1=.40, radius2=.02, depth=.32), preset="copper")

def main():
    clear_scene()
    build_lighthouse()
    add_plane("Sea", loc=(0, 0, 0), size=18, color=(.08, .22, .34))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "suspension_bridge",
        "prompts": [
            "Build a steel suspension bridge span with twin H-frame pylons, roadway deck, parabolic main cables, and vertical suspender struts in Blender",
            "Create a 3D suspension bridge with cables and deck over water in Blender",
        ],
        "code": """def build_bridge():
    deck = add_box("Bridge_Deck", loc=(0, 0, .56), scale=(.95, 5.2, .12))
    add_bevel(deck, width=.015, segments=2)
    set_procedural_material(deck, preset="concrete")
    set_procedural_material(add_box("Road", loc=(0, 0, .625), scale=(.82, 5.18, .015)), preset="rubber", color=(.12, .12, .13))
    for py in (-1.25, 1.25):
        for sx in (-.42, .42):
            leg = add_box(f"Pylon_{py}_{sx}", loc=(sx, py, .92), scale=(.12, .16, 1.84))
            add_bevel(leg, width=.012, segments=2)
            set_procedural_material(leg, preset="car_paint", color=(.78, .24, .08))
        for cz in (.44, 1.22, 1.74):
            set_procedural_material(add_box(f"Brace_{py}_{cz}", loc=(0, py, cz), scale=(.86, .12, .10)), preset="car_paint", color=(.78, .24, .08))
    ys = [-2.55 + 5.1 * (i / 12) for i in range(13)]
    for sx in (-.42, .42):
        pts = [(sx, y, .72 + 1.12 * ((y / 1.25) ** 2) if abs(y) <= 1.25 else 1.84 - 1.2 * (abs(y) - 1.25) / 1.3) for y in ys]
        make_tube_along_curve(f"MainCable_{sx}", points=pts, radius=.024, material_preset="steel")
        for idx, (_, y, z) in enumerate(pts):
            if .68 < z < 1.80:
                add_strut(f"Susp_{sx}_{idx}", p0=(sx, y, z), p1=(sx, y, .60), r0=.008, r1=.008, material_preset="steel")

def main():
    clear_scene()
    build_bridge()
    add_plane("River", loc=(0, 0, 0), size=18, color=(.08, .26, .36))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.35, lens=42)
    frame_all()

main()""",
    },
    {
        "id": "gothic_chandelier",
        "prompts": [
            "Build an ornate bronze chandelier on a marble pedestal with 8 curved scroll arms, drip cups, and glowing wax candles in Blender",
            "Create a 3D bronze candelabra chandelier with glowing candle flames in Blender",
        ],
        "code": """def build_chandelier():
    make_lathe("Marble_Plinth", profile_rz=[(0, 0), (.58, 0), (.58, .08), (.48, .14), (.48, .38), (0, .38)], segments=48, material_preset="marble")
    make_lathe("Bronze_Column", profile_rz=[(0, .38), (.20, .38), (.14, .48), (.06, .62), (.12, .78), (.07, .96), (.15, 1.12), (.05, 1.35), (0, 1.42)], segments=48, material_preset="bronze")
    for i in range(8):
        a = 2 * math.pi * i / 8
        ca, sa = math.cos(a), math.sin(a)
        make_tube_along_curve(f"Arm_{i}", points=[(ca * .1, sa * .1, .82), (ca * .34, sa * .34, .74), (ca * .56, sa * .56, .88), (ca * .64, sa * .64, 1.04)], radius=.02, radii=[.026, .022, .018, .016], material_preset="bronze")
        cx, cy = ca * .64, sa * .64
        make_lathe(f"Cup_{i}", profile_rz=[(0, 1.03), (.06, 1.04), (.08, 1.07), (0, 1.07)], loc=(cx, cy, 0), segments=24, material_preset="brass")
        set_procedural_material(add_cylinder(f"Candle_{i}", loc=(cx, cy, 1.17), radius=.026, depth=.20), preset="porcelain")
        set_procedural_material(add_sphere(f"Flame_{i}", loc=(cx, cy, 1.30), radius=.025, scale=(.6, .6, 1.5)), preset="emissive_neon", color=(1, .68, .18), emission=8)

def main():
    clear_scene()
    build_chandelier()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.08, .09, .11))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "forest_cabin",
        "prompts": [
            "Build a cozy wooden forest cabin with timber deck, pitched roof, stone chimney, glowing windows, porch posts, and pine trees in Blender",
            "Create a 3D log cabin cottage with warm glowing windows and pine trees in Blender",
        ],
        "code": """def build_cabin_scene():
    set_procedural_material(add_box("Deck", loc=(0, -.20, .08), scale=(2.4, 2.6, .16)), preset="oak")
    set_procedural_material(add_box("Walls", loc=(0, .15, .76), scale=(2.1, 1.8, 1.2)), preset="walnut")
    make_extruded_profile("Roof", points_xy=[(-1.3, 0), (1.3, 0), (0, .92)], depth=2.3, loc=(0, 1.15, 1.32), rot=(math.radians(90), 0, 0), bevel_width=.02, material_preset="anodized_metal", color=(.18, .20, .24))
    ch = add_box("Chimney", loc=(.72, .55, 1.32), scale=(.38, .38, 2.36))
    add_bevel(ch, width=.02, segments=2)
    set_procedural_material(ch, preset="stone")
    set_procedural_material(add_box("Door", loc=(0, -.76, .60), scale=(.44, .06, .86)), preset="mahogany")
    for sx in (-.64, .64):
        set_procedural_material(add_box(f"Win_{sx}", loc=(sx, -.76, .84), scale=(.38, .05, .38)), preset="emissive_neon", color=(1, .72, .28), emission=4.5)
    for sx in (-.98, .98):
        add_strut(f"Post_{sx}", p0=(sx, -1.35, .16), p1=(sx, -1.35, 1.34), r0=.045, r1=.045, material_preset="oak")
    for idx, (tx, ty, h) in enumerate(((-2.2, -.5, 2.4), (2.1, .8, 2.8), (-1.9, 1.8, 2.6))):
        add_strut(f"Trunk_{idx}", p0=(tx, ty, 0), p1=(tx, ty, h * .45), r0=.08, r1=.05, material_preset="bark")
        for tier in range(3):
            set_procedural_material(add_cone(f"Pine_{idx}_{tier}", loc=(tx, ty, h * (.42 + tier * .22)), radius1=.58 - tier * .14, radius2=.02, depth=h * .36), preset="foliage", color=(.07, .26, .10))

def main():
    clear_scene()
    build_cabin_scene()
    add_plane("Ground", loc=(0, 0, 0), size=18, color=(.14, .22, .11))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.40, lens=42)
    frame_all()

main()""",
    },
    {
        "id": "roman_arch_temple",
        "prompts": [
            "Build a classical Roman marble temple facade with stepped plinth, 6 fluted columns, triangular pediment, and recessed doorway in Blender",
            "Create a 3D Greek marble temple portico with columns and pediment roof in Blender",
        ],
        "code": """def build_temple():
    for i, (w, d, h, z) in enumerate(((3.4, 2.8, .16, .08), (3.0, 2.4, .16, .24)), start=1):
        st = add_box(f"Step_{i}", loc=(0, 0, z), scale=(w, d, h))
        add_bevel(st, width=.02, segments=2)
        set_procedural_material(st, preset="marble")
    cella = add_box("Cella_Wall", loc=(0, .35, 1.12), scale=(2.1, 1.4, 1.6))
    set_procedural_material(cella, preset="marble")
    bool_op(cella, add_box("Portal_Cut", loc=(0, -.32, .88), scale=(.72, .45, 1.12)), operation="DIFFERENCE", apply_mod=True)
    set_procedural_material(add_box("Bronze_Door", loc=(0, -.20, .86), scale=(.68, .08, 1.08)), preset="bronze")
    for sx in (-1.2, -.4, .4, 1.2):
        make_lathe(f"Col_{sx}", profile_rz=[(.16, .32), (.16, .40), (.12, .44), (.10, 1.80), (.15, 1.86), (.15, 1.92), (0, 1.92)], loc=(sx, -.88, 0), segments=24, material_preset="marble")
    set_procedural_material(add_box("Architrave", loc=(0, -.05, 2.02), scale=(3.0, 2.35, .20)), preset="marble")
    make_extruded_profile("Pediment", points_xy=[(-1.55, 0), (1.55, 0), (0, .62)], depth=2.4, loc=(0, 1.15, 2.12), rot=(math.radians(90), 0, 0), bevel_width=.02, material_preset="marble")

def main():
    clear_scene()
    build_temple()
    add_plane("Ground", loc=(0, 0, 0), size=16, color=(.34, .33, .30))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.40, lens=45)
    frame_all()

main()""",
    },
    # --- ORGANIC SCULPTING, SIEGE/WEAPONS & LUXURY PROPS (11) ---
    {
        "id": "seated_fox",
        "prompts": [
            "Sculpt a seated stylized fox facing forward with fused body and head, pointed ears, glossy eyes, grounded paws, and bushy curled tail in Blender",
            "Create a 3D sitting fox character with fur PBR materials in Blender",
        ],
        "code": """def build_fox():
    blobs = [
        {"type": "ELLIPSOID", "co": (0, .12, .28), "radius": .28, "size_x": .85, "size_y": 1.05, "size_z": 1.1},
        {"type": "ELLIPSOID", "co": (0, .02, .56), "radius": .22, "size_x": .8, "size_y": .85, "size_z": .95},
        {"type": "CAPSULE", "p0": (0, .02, .64), "p1": (0, -.08, .84), "radius": .14},
        {"type": "ELLIPSOID", "co": (0, -.10, .92), "radius": .20, "size_x": 1.05, "size_y": .95, "size_z": .88},
        {"type": "CAPSULE", "p0": (0, -.18, .90), "p1": (0, -.40, .85), "radius": .085},
    ]
    make_metaball_organic("Fox_Body", blobs=blobs, resolution=.026, smooth_iters=3, material_preset="fur_coat", color=(.76, .28, .06))
    set_procedural_material(add_sphere("Ruff", loc=(0, -.12, .60), radius=.19, scale=(.9, .72, 1.25)), preset="fur_coat", color=(.94, .92, .88))
    for sx in (-1, 1):
        set_procedural_material(add_cone(f"Ear_{sx}", loc=(sx * .13, -.06, 1.12), radius1=.075, radius2=.012, depth=.22, rot=(math.radians(12), math.radians(-sx * 16), 0)), preset="fur_coat", color=(.14, .09, .07))
        set_material(add_sphere(f"Eye_{sx}", loc=(sx * .085, -.25, .96), radius=.03), f"Eye_{sx}", color=(.03, .03, .04), roughness=.04, coat=1.0)
        add_strut(f"Leg_{sx}", p0=(sx * .11, -.06, .50), p1=(sx * .09, -.14, .05), r0=.062, r1=.044, material_preset="fur_coat", color=(.76, .28, .06))
        set_procedural_material(add_sphere(f"Paw_{sx}", loc=(sx * .09, -.16, .045), radius=.055, scale=(.95, 1.25, .75)), preset="fur_coat", color=(.12, .08, .07))
    set_material(add_sphere("Nose", loc=(0, -.43, .85), radius=.032), "Nose", color=(.04, .04, .04), roughness=.18, coat=.5)
    make_tube_along_curve("Tail", points=[(0, .30, .14), (.24, .42, .14), (.44, .22, .18), (.42, -.08, .22), (.26, -.24, .24)], radius=.11, radii=[.06, .12, .15, .13, .07], material_preset="fur_coat", color=(.76, .28, .06))
    set_procedural_material(add_sphere("Tail_Tip", loc=(.24, -.26, .24), radius=.078, scale=(1.1, 1.3, .9)), preset="fur_coat", color=(.95, .94, .90))

def main():
    clear_scene()
    build_fox()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.13, .15, .17))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "dragon_bust",
        "prompts": [
            "Sculpt a stylized dragon head bust on a stone plinth with swept curved horns, snout, glowing amber eyes, and dorsal crest spikes in Blender",
            "Create a 3D dragon bust sculpture on a stone pedestal in Blender",
        ],
        "code": """def build_dragon():
    make_lathe("Stone_Plinth", profile_rz=[(0, 0), (.46, 0), (.46, .10), (.38, .18), (.38, .42), (0, .42)], segments=32, material_preset="stone")
    blobs = [
        {"type": "CAPSULE", "p0": (0, .18, .42), "p1": (0, .06, .88), "radius": .22},
        {"type": "ELLIPSOID", "co": (0, -.04, .98), "radius": .24, "size_x": .95, "size_y": 1.15, "size_z": .85},
        {"type": "CAPSULE", "p0": (0, -.14, .96), "p1": (0, -.62, .86), "radius": .13},
        {"type": "ELLIPSOID", "co": (0, -.34, .80), "radius": .15, "size_x": .85, "size_y": 1.45, "size_z": .55},
    ]
    make_metaball_organic("Dragon_Head", blobs=blobs, resolution=.025, smooth_iters=3, material_preset="scales", color=(.12, .34, .20))
    for sx in (-1, 1):
        make_tube_along_curve(f"Horn_{sx}", points=[(sx * .13, .04, 1.10), (sx * .24, .26, 1.28), (sx * .30, .52, 1.42), (sx * .24, .72, 1.56)], radius=.06, radii=[.075, .055, .032, .008], material_preset="stone", color=(.24, .20, .16))
        make_tube_along_curve(f"Spine_{sx}", points=[(sx * .18, -.02, .88), (sx * .28, .18, .86), (sx * .32, .36, .90)], radius=.035, radii=[.045, .028, .008], material_preset="stone", color=(.24, .20, .16))
        set_procedural_material(add_sphere(f"Eye_{sx}", loc=(sx * .14, -.26, 1.00), radius=.042), preset="emissive_neon", color=(1, .62, .08), emission=3.5)
    for i in range(5):
        t = i / 4
        set_procedural_material(add_cone(f"Crest_{i}", loc=(0, .08 + t * .16, 1.14 - t * .44), radius1=.05, radius2=.006, depth=.16, rot=(math.radians(55), 0, 0)), preset="copper")

def main():
    clear_scene()
    build_dragon()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.10, .11, .14))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "seated_penguin",
        "prompts": [
            "Sculpt a cute stylized penguin with fused body, white belly, curved flippers, orange beak, and glossy eyes on a snow mound in Blender",
            "Create a 3D stylized penguin character standing on snow in Blender",
        ],
        "code": """def build_penguin():
    mound = add_cylinder("Snow_Base", loc=(0, 0, .06), radius=.68, depth=.12, vertices=32)
    add_displace_noise(mound, strength=.03, scale=3.0)
    set_procedural_material(mound, preset="snow")
    blobs = [
        {"type": "ELLIPSOID", "co": (0, 0, .42), "radius": .32, "size_x": .95, "size_y": .90, "size_z": 1.15},
        {"type": "ELLIPSOID", "co": (0, -.02, .82), "radius": .22, "size_x": .96, "size_y": .94, "size_z": .92},
    ]
    make_metaball_organic("Penguin_Body", blobs=blobs, resolution=.025, smooth_iters=3, material_preset="feathers", color=(.07, .09, .14))
    set_procedural_material(add_sphere("White_Belly", loc=(0, -.12, .44), radius=.26, scale=(.86, .75, 1.18)), preset="feathers", color=(.94, .95, .97))
    set_procedural_material(add_cone("Beak", loc=(0, -.25, .80), radius1=.06, radius2=.008, depth=.16, rot=(math.radians(-98), 0, 0)), preset="glossy_plastic", color=(.94, .48, .06))
    for sx in (-1, 1):
        set_material(add_sphere(f"Eye_{sx}", loc=(sx * .09, -.19, .86), radius=.032), f"Eye_{sx}", color=(.02, .02, .03), roughness=.03, coat=1.0)
        add_strut(f"Flipper_{sx}", p0=(sx * .26, 0, .62), p1=(sx * .42, -.04, .28), r0=.07, r1=.035, material_preset="feathers", color=(.07, .09, .14))
        set_procedural_material(add_sphere(f"Foot_{sx}", loc=(sx * .13, -.14, .10), radius=.08, scale=(.8, 1.35, .42)), preset="glossy_plastic", color=(.94, .48, .06))

def main():
    clear_scene()
    build_penguin()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .18, .24))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "bonsai_oak",
        "prompts": [
            "Build a detailed bonsai oak tree in a glazed ceramic pot with twisted trunk, branching boughs, moss soil, and layered foliage canopy in Blender",
            "Create a 3D miniature bonsai tree in a ceramic planter in Blender",
        ],
        "code": """def build_bonsai():
    make_lathe("Pot", profile_rz=[(0, 0), (.48, 0), (.56, .06), (.62, .26), (.66, .30), (.58, .30), (.54, .24), (0, .24)], segments=48, material_preset="ceramic_glaze", color=(.16, .32, .48))
    set_procedural_material(add_cylinder("Moss", loc=(0, 0, .26), radius=.54, depth=.06), preset="moss")
    make_tube_along_curve("Trunk", points=[(0, 0, .26), (-.12, -.06, .48), (.14, .06, .78), (.04, -.04, 1.06)], radius=.09, radii=[.14, .10, .075, .045], material_preset="bark")
    branches = [
        ("L", [(-.04, 0, .68), (-.34, -.10, .84), (-.56, -.12, .94)], [.055, .036, .018], (-.58, -.12, .98), (.36, .28, .14)),
        ("R", [(.10, .04, .82), (.38, .12, .92), (.58, .08, .98)], [.050, .032, .016], (.60, .08, 1.02), (.34, .26, .13)),
        ("T", [(.04, -.04, 1.04), (.02, -.08, 1.24)], [.042, .020], (.02, -.06, 1.28), (.44, .36, .18)),
    ]
    for nm, pts, rads, cloc, csc in branches:
        make_tube_along_curve(f"Branch_{nm}", points=pts, radius=.04, radii=rads, material_preset="bark")
        pad = add_sphere(f"Canopy_{nm}", loc=cloc, radius=1.0, scale=csc, segments=24)
        add_displace_noise(pad, strength=.05, scale=4.0)
        set_procedural_material(pad, preset="foliage", color=(.10, .38, .12))

def main():
    clear_scene()
    build_bonsai()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .15, .17))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "medieval_longsword",
        "prompts": [
            "Build a medieval steel longsword on a walnut display stand with diamond lofted blade, brass crossguard, leather grip, and pommel in Blender",
            "Create a 3D knight broadsword resting on a wooden stand in Blender",
        ],
        "code": """def build_sword():
    base = add_box("Display_Base", loc=(0, 0, .04), scale=(.68, .34, .08))
    add_bevel(base, width=.015, segments=2)
    set_procedural_material(base, preset="walnut")
    add_strut("Cradle", p0=(0, 0, .08), p1=(0, 0, .24), r0=.06, r1=.05, material_preset="walnut")
    make_lathe("Pommel", profile_rz=[(0, .20), (.045, .22), (.075, .27), (.045, .33), (0, .34)], segments=32, material_preset="brass")
    set_procedural_material(add_tapered_cylinder("Grip", loc=(0, 0, .50), radius_bottom=.03, radius_top=.036, depth=.34), preset="leather", color=(.18, .08, .04))
    make_extruded_profile("Crossguard", points_xy=[(-.24, -.02), (.24, -.02), (.28, .03), (.06, .04), (-.06, .04), (-.28, .03)], depth=.05, loc=(0, -.025, .68), bevel_width=.008, material_preset="brass")
    blade = make_loft("Blade", sections=[[(0, -.018, .72), (.065, 0, .72), (0, .018, .72), (-.065, 0, .72)], [(0, -.014, 1.35), (.052, 0, 1.35), (0, .014, 1.35), (-.052, 0, 1.35)], [(0, -.009, 1.85), (.034, 0, 1.85), (0, .009, 1.85), (-.034, 0, 1.85)], [(0, -.002, 2.08), (.004, 0, 2.08), (0, .002, 2.08), (-.004, 0, 2.08)]], material_preset="steel")
    add_weighted_normals(blade)

def main():
    clear_scene()
    build_sword()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "siege_ballista",
        "prompts": [
            "Build a medieval heavy timber siege ballista crossbow on a wheeled frame with torsion arms, bowstring, and iron bolt in Blender",
            "Create a 3D ancient Roman ballista siege engine on timber struts in Blender",
        ],
        "code": """def build_ballista():
    set_procedural_material(add_box("Base_Frame", loc=(0, 0, .14), scale=(1.1, 1.8, .12)), preset="oak")
    for wx, wy, sd in ((-.62, -.65, -1), (.62, -.65, 1), (-.62, .65, -1), (.62, .65, 1)):
        make_wheel_assembly(f"Wheel_{wx}_{wy}", loc=(wx, wy, .22), radius=.22, width=.12, spokes=6, axis="X", side=sd, rim_color=(.32, .18, .08), caliper_color=(.28, .28, .30))
    for sx in (-.34, .34):
        add_strut(f"AFrame_F_{sx}", p0=(sx, -.45, .20), p1=(sx * .6, -.10, .82), r0=.045, r1=.04, material_preset="oak")
        add_strut(f"AFrame_B_{sx}", p0=(sx, .55, .20), p1=(sx * .6, -.10, .82), r0=.045, r1=.04, material_preset="oak")
    set_procedural_material(add_box("Track_Beam", loc=(0, .10, .84), scale=(.22, 1.90, .12), rot=(math.radians(-8), 0, 0)), preset="walnut")
    for sx in (-1, 1):
        set_procedural_material(add_cylinder(f"Torsion_{sx}", loc=(sx * .36, -.78, .72), radius=.11, depth=.44), preset="iron")
        add_strut(f"Bow_Arm_{sx}", p0=(sx * .36, -.78, .72), p1=(sx * 1.15, -.38, .78), r0=.045, r1=.025, material_preset="oak")
    make_tube_along_curve("Bowstring", points=[(-1.15, -.38, .78), (0, .28, .88), (1.15, -.38, .78)], radius=.012, material_preset="fabric")
    add_strut("Iron_Bolt", p0=(0, .28, .91), p1=(0, -.95, .74), r0=.016, r1=.005, material_preset="steel")

def main():
    clear_scene()
    build_ballista()
    add_plane("Ground", loc=(0, 0, 0), size=16, color=(.26, .24, .18))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=48)
    frame_all()

main()""",
    },
    {
        "id": "brass_hourglass",
        "prompts": [
            "Build a vintage brass and glass hourglass timer on a walnut pedestal with 4 turned pillars and interior sand cones in Blender",
            "Create a 3D antique sandglass hourglass on a wooden stand in Blender",
        ],
        "code": """def build_hourglass():
    for z_off, nm in ((0, "Bottom_Base"), (1.16, "Top_Cap")):
        make_lathe(nm, profile_rz=[(0, z_off), (.42, z_off), (.44, z_off + .04), (.38, z_off + .09), (0, z_off + .09)], segments=48, material_preset="walnut")
    for i in range(4):
        a = math.radians(45 + i * 90)
        make_lathe(f"Pillar_{i}", profile_rz=[(0, .09), (.032, .09), (.022, .24), (.034, .62), (.022, 1.00), (.032, 1.16), (0, 1.16)], loc=(math.cos(a) * .31, math.sin(a) * .31, 0), segments=24, material_preset="brass")
    make_lathe("Glass_Ampoule", profile_rz=[(0, .09), (.24, .09), (.25, .14), (.23, .34), (.12, .54), (.035, .625), (.12, .71), (.23, .91), (.25, 1.11), (.24, 1.16), (0, 1.16)], segments=48, material_preset="glass")
    set_procedural_material(add_cone("Sand_Bot", loc=(0, 0, .24), radius1=.20, radius2=.01, depth=.26), preset="sand")
    set_procedural_material(add_cone("Sand_Top", loc=(0, 0, .84), radius1=.015, radius2=.17, depth=.22), preset="sand")
    set_procedural_material(add_cylinder("Sand_Stream", loc=(0, 0, .54), radius=.008, depth=.46), preset="sand")

def main():
    clear_scene()
    build_hourglass()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.11, .12, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "pirate_treasure_chest",
        "prompts": [
            "Build a wooden pirate treasure chest with curved barrel lid, iron straps, brass lockplate, and side ring handles in Blender",
            "Create a 3D wooden treasure chest with forged iron bands and lock in Blender",
        ],
        "code": """def build_chest():
    body = add_box("Chest_Base", loc=(0, 0, .26), scale=(1.24, .74, .52))
    add_bevel(body, width=.02, segments=2)
    set_procedural_material(body, preset="walnut")
    lid = add_cylinder("Chest_Lid", loc=(0, 0, .52), radius=.37, depth=1.24, rot=(0, math.radians(90), 0))
    set_procedural_material(lid, preset="walnut")
    bool_op(lid, add_box("Lid_Cut", loc=(0, 0, .34), scale=(1.32, .82, .36)), operation="DIFFERENCE", apply_mod=True)
    for sx in (-.54, -.18, .18, .54):
        set_procedural_material(add_box(f"Band_{sx}", loc=(sx, 0, .26), scale=(.06, .78, .54)), preset="iron")
        set_procedural_material(add_torus(f"Arch_{sx}", loc=(sx, 0, .52), major_radius=.38, minor_radius=.022, rot=(0, math.radians(90), 0)), preset="iron")
    lock = add_box("Lockplate", loc=(0, -.39, .48), scale=(.20, .04, .22))
    add_bevel(lock, width=.01, segments=2)
    set_procedural_material(lock, preset="brass")
    set_procedural_material(add_box("Hasp", loc=(0, -.41, .56), scale=(.07, .03, .14)), preset="brass")
    for sx in (-.64, .64):
        set_procedural_material(add_torus(f"Handle_{sx}", loc=(sx, 0, .34), major_radius=.08, minor_radius=.016, rot=(0, math.radians(90), 0)), preset="iron")

def main():
    clear_scene()
    build_chest()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "golden_chalice",
        "prompts": [
            "Build an ornate golden chalice goblet on a marble plinth with lathed stem, flared bowl, and bezel-set ruby gemstones in Blender",
            "Create a 3D royal gold goblet chalice with gemstones in Blender",
        ],
        "code": """def build_chalice():
    plinth = add_box("Marble_Base", loc=(0, 0, .04), scale=(.64, .64, .08))
    add_bevel(plinth, width=.015, segments=2)
    set_procedural_material(plinth, preset="marble")
    prof = [(0, .08), (.24, .08), (.26, .12), (.18, .16), (.08, .24), (.05, .36), (.11, .46), (.05, .56), (.08, .64), (.22, .78), (.28, 1.04), (.30, 1.08), (.26, 1.08), (.24, 1.02), (.18, .80), (0, .70)]
    make_lathe("Golden_Chalice", profile_rz=prof, segments=56, close_caps=True, material_preset="gold")
    for i in range(6):
        a = 2 * math.pi * i / 6
        gx, gy = math.cos(a) * .11, math.sin(a) * .11
        set_procedural_material(add_torus(f"Bezel_{i}", loc=(gx, gy, .46), major_radius=.025, minor_radius=.007, rot=(math.radians(90), 0, a + math.radians(90))), preset="gold")
        set_material(add_sphere(f"Ruby_{i}", loc=(gx * 1.08, gy * 1.08, .46), radius=.022), f"Ruby_{i}", color=(.82, .03, .08), roughness=.04, transmission=.65, ior=1.77, coat=1.0)

def main():
    clear_scene()
    build_chalice()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.10, .11, .14))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "bioluminescent_mushrooms",
        "prompts": [
            "Build a glowing bioluminescent forest mushroom cluster on a mossy stone mound with curved tapered stems and domed gills in Blender",
            "Create a 3D fantasy glowing mushroom cluster on mossy rock in Blender",
        ],
        "code": """def build_mushrooms():
    rock = add_cylinder("Moss_Rock", loc=(0, 0, .16), radius=.92, depth=.32, vertices=24)
    add_displace_noise(rock, strength=.10, scale=2.5)
    set_procedural_material(rock, preset="moss", color=(.14, .32, .10))
    specs = [((0, 0), (.02, -.04, 1.15), .42, (.14, .65, 1)), ((-.36, -.18), (-.48, -.28, .78), .28, (.20, .82, .92)), ((.34, .14), (.44, .20, .84), .30, (.26, .52, 1)), ((.18, -.32), (.24, -.44, .54), .19, (.18, .88, .78))]
    for i, ((bx, by), (tx, ty, tz), r, col) in enumerate(specs, start=1):
        make_tube_along_curve(f"Stem_{i}", points=[(bx, by, .24), ((bx + tx) * .5 + .04, (by + ty) * .5 - .04, tz * .55), (tx, ty, tz)], radius=r * .18, radii=[r * .24, r * .16, r * .13], material_preset="porcelain")
        cap = make_lathe(f"Cap_{i}", profile_rz=[(0, tz + r * .52), (r * .48, tz + r * .44), (r * .92, tz + r * .16), (r, tz), (r * .72, tz - r * .04), (0, tz + r * .02)], loc=(tx, ty, 0), segments=32)
        set_procedural_material(cap, preset="emissive_neon", color=col, emission=2.8)
        set_procedural_material(add_cone(f"Gills_{i}", loc=(tx, ty, tz - r * .02), radius1=r * .86, radius2=r * .14, depth=r * .10), preset="emissive_neon", color=(.55, .92, 1), emission=4.5)

def main():
    clear_scene()
    build_mushrooms()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.05, .07, .10))
    add_studio_lighting(style="night")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "midcentury_chair_lamp",
        "prompts": [
            "Build a mid-century velvet lounge armchair and articulated brass floor reading lamp on a walnut floor in Blender",
            "Create a 3D mid-century armchair with splayed legs and brass reading lamp in Blender",
        ],
        "code": """def build_room_props():
    seat = add_box("Chair_Seat", loc=(-.22, 0, .42), scale=(.76, .74, .16))
    add_bevel(seat, width=.04, segments=3)
    set_procedural_material(seat, preset="velvet", color=(.14, .34, .36))
    back = add_box("Chair_Back", loc=(-.22, .32, .78), scale=(.76, .16, .66), rot=(math.radians(12), 0, 0))
    add_bevel(back, width=.04, segments=3)
    set_procedural_material(back, preset="velvet", color=(.14, .34, .36))
    for sx in (-.34, .34):
        arm = add_box(f"Arm_{sx}", loc=(-.22 + sx, .02, .58), scale=(.10, .68, .24))
        add_bevel(arm, width=.03, segments=3)
        set_procedural_material(arm, preset="velvet", color=(.14, .34, .36))
        for sy in (-.30, .30):
            add_strut(f"Leg_{sx}_{sy}", p0=(-.22 + sx * .9, sy * .9, .36), p1=(-.22 + sx * 1.12, sy * 1.12, 0), r0=.026, r1=.016, material_preset="walnut")
    make_lathe("Lamp_Base", profile_rz=[(0, 0), (.22, 0), (.22, .03), (.16, .05), (0, .05)], loc=(.56, .12, 0), segments=36, material_preset="brass")
    add_strut("Lamp_Pole", p0=(.56, .12, .05), p1=(.56, .12, 1.38), r0=.018, r1=.016, material_preset="brass")
    add_strut("Lamp_Boom", p0=(.56, .12, 1.38), p1=(.24, -.06, 1.54), r0=.014, r1=.012, material_preset="brass")
    set_procedural_material(add_cone("Shade", loc=(.20, -.08, 1.46), radius1=.16, radius2=.05, depth=.22, rot=(math.radians(22), math.radians(-18), 0)), preset="anodized_metal", color=(.14, .16, .18))
    set_procedural_material(add_sphere("Bulb", loc=(.18, -.09, 1.41), radius=.05), preset="emissive_neon", color=(1, .85, .55), emission=6)

def main():
    clear_scene()
    build_room_props()
    add_plane("Walnut_Floor", loc=(0, 0, 0), size=12, color=(.22, .13, .07))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=48)
    frame_all()

main()""",
    },
    {
        "id": "ceramic_vase_stems",
        "prompts": [
            "Build a glazed cobalt blue ceramic vase with curved botanical stems and blossoms on a walnut pedestal in Blender",
            "Create a 3D ceramic flower vase with curved stems on a wooden stand in Blender",
        ],
        "code": """def build_vase():
    make_lathe("Pedestal", profile_rz=[(0, 0), (.42, 0), (.42, .08), (.36, .12), (0, .12)], segments=48, material_preset="walnut")
    make_lathe("Vase", profile_rz=[(0, .12), (.18, .12), (.32, .38), (.28, .64), (.12, .84), (.16, .98), (.13, .98), (.09, .82), (0, .20)], segments=56, material_preset="ceramic_glaze", color=(.12, .28, .58))
    stems = [
        [(0, 0, .28), (-.08, -.04, .92), (-.24, -.12, 1.32), (-.34, -.16, 1.46)],
        [(0, 0, .28), (.06, .04, .96), (.22, .10, 1.38), (.30, .14, 1.54)],
        [(0, 0, .28), (.02, -.06, 1.02), (.04, -.14, 1.48), (.02, -.18, 1.66)],
    ]
    for i, pts in enumerate(stems, start=1):
        make_tube_along_curve(f"Stem_{i}", points=pts, radius=.014, radii=[.018, .014, .010, .007], material_preset="foliage")
        tx, ty, tz = pts[-1]
        set_procedural_material(add_sphere(f"Blossom_{i}", loc=(tx, ty, tz), radius=.065, scale=(1.1, 1.1, .8)), preset="ceramic_glaze", color=(.92, .84, .86))

def main():
    clear_scene()
    build_vase()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "oil_lantern",
        "prompts": [
            "Build a vintage brass oil lantern with glass globe, glowing warm flame, wire guard cage, and bail handle in Blender",
            "Create a 3D antique brass storm lantern with glass globe and flame in Blender",
        ],
        "code": """def build_lantern():
    make_lathe("Tank", profile_rz=[(0, 0), (.24, 0), (.26, .04), (.26, .16), (.18, .22), (0, .22)], segments=48, material_preset="brass")
    make_lathe("Globe", profile_rz=[(.16, .22), (.24, .34), (.25, .52), (.18, .66), (.15, .68)], segments=48, close_caps=False, material_preset="glass")
    set_procedural_material(add_sphere("Flame", loc=(0, 0, .40), radius=.055, scale=(.65, .65, 1.65)), preset="emissive_neon", color=(1, .65, .14), emission=8)
    make_lathe("Hood", profile_rz=[(0, .68), (.22, .68), (.20, .78), (.12, .88), (.14, .92), (0, .94)], segments=48, material_preset="brass")
    for i in range(4):
        a = math.radians(45 + i * 90)
        ca, sa = math.cos(a), math.sin(a)
        make_tube_along_curve(f"Guard_{i}", points=[(ca * .25, sa * .25, .18), (ca * .30, sa * .30, .45), (ca * .22, sa * .22, .72)], radius=.010, material_preset="iron")
    make_tube_along_curve("Bail_Handle", points=[(-.22, 0, .78), (-.26, 0, 1.06), (0, 0, 1.22), (.26, 0, 1.06), (.22, 0, .78)], radius=.012, material_preset="brass")

def main():
    clear_scene()
    build_lantern()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.08, .09, .12))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "wine_bottle_glass",
        "prompts": [
            "Build a crystal wine bottle and fluted wine glass on a marble countertop in Blender",
            "Create a 3D dark glass wine bottle with cork and wine goblet on marble in Blender",
        ],
        "code": """def build_wine_set():
    slab = add_box("Marble_Slab", loc=(0, 0, .04), scale=(1.2, .8, .08))
    add_bevel(slab, width=.015, segments=2)
    set_procedural_material(slab, preset="marble")
    make_lathe("Wine_Bottle", profile_rz=[(0, .08), (.18, .08), (.19, .12), (.19, .62), (.16, .76), (.06, .88), (.06, 1.08), (.07, 1.10), (.05, 1.10), (0, 1.04)], loc=(-.22, 0, 0), segments=48, material_preset="glass", color=(.08, .22, .10))
    set_procedural_material(add_cylinder("Cork", loc=(-.22, 0, 1.12), radius=.048, depth=.08), preset="oak")
    set_procedural_material(add_hollow_cylinder("Label", loc=(-.22, 0, .38), radius=.193, depth=.28, wall_thickness=.004), preset="paper")
    make_lathe("Wine_Glass", profile_rz=[(0, .08), (.14, .08), (.14, .095), (.02, .11), (.015, .36), (.03, .40), (.15, .52), (.14, .74), (.13, .74), (.14, .54), (0, .41)], loc=(.24, -.06, 0), segments=48, material_preset="glass")

def main():
    clear_scene()
    build_wine_set()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "rocket_ship",
        "prompts": [
            "Build a retro sci-fi rocket ship on a steel launchpad with porthole window, 4 swept fins, and exhaust nozzle in Blender",
            "Create a 3D space rocket standing on its fins on a launchpad in Blender",
        ],
        "code": """def build_rocket():
    pad = add_box("Launchpad", loc=(0, 0, .05), scale=(1.6, 1.6, .10))
    add_bevel(pad, width=.02, segments=2)
    set_procedural_material(pad, preset="iron")
    make_lathe("Rocket_Hull", profile_rz=[(0, .28), (.14, .28), (.26, .42), (.34, .90), (.32, 1.45), (.18, 1.88), (0, 2.15)], segments=48, material_preset="car_paint", color=(.90, .90, .92))
    make_lathe("Nozzle", profile_rz=[(.10, .12), (.18, .12), (.12, .30), (0, .30)], segments=32, material_preset="titanium")
    set_procedural_material(add_sphere("Exhaust_Glow", loc=(0, 0, .14), radius=.11), preset="emissive_neon", color=(1, .58, .12), emission=7)
    set_procedural_material(add_torus("Porthole_Rim", loc=(0, -.33, 1.24), major_radius=.11, minor_radius=.02, rot=(math.radians(90), 0, 0)), preset="brass")
    set_procedural_material(add_sphere("Porthole_Glass", loc=(0, -.32, 1.24), radius=.095, scale=(1, .35, 1)), preset="glass", color=(.25, .65, .92))
    for i in range(4):
        a = math.radians(i * 90 + 45)
        make_extruded_profile(f"Fin_{i}", points_xy=[(.26, .36), (.58, .10), (.58, .44), (.32, .84)], depth=.04, loc=(0, 0, 0), rot=(math.radians(90), 0, a), bevel_width=.008, material_preset="car_paint", color=(.78, .10, .08))

def main():
    clear_scene()
    build_rocket()
    add_cyclorama_backdrop(width=14, depth=14, height=6, color=(.10, .11, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "astronaut_helmet",
        "prompts": [
            "Build a futuristic sci-fi astronaut helmet on a display stand with curved gold reflective visor, side comms pods, and chin vents in Blender",
            "Create a 3D space helmet with gold visor and neck ring in Blender",
        ],
        "code": """def build_helmet():
    make_lathe("Stand", profile_rz=[(0, 0), (.38, 0), (.38, .06), (.12, .12), (.10, .34), (0, .36)], segments=40, material_preset="anodized_metal")
    shell = add_sphere("Helmet_Shell", loc=(0, .04, .68), radius=.44, scale=(.96, 1.08, 1.02))
    set_procedural_material(shell, preset="glossy_plastic", color=(.92, .93, .95))
    set_procedural_material(add_torus("Neck_Ring", loc=(0, .04, .34), major_radius=.32, minor_radius=.045), preset="anodized_metal")
    set_procedural_material(add_sphere("Gold_Visor", loc=(0, -.08, .70), radius=.39, scale=(.92, .98, .82)), preset="gold")
    for sx in (-.42, .42):
        pod = add_cylinder(f"Comms_{sx}", loc=(sx, .06, .66), radius=.11, depth=.08, rot=(0, math.radians(90), 0))
        add_bevel(pod, width=.015, segments=2)
        set_procedural_material(pod, preset="anodized_metal")
        set_procedural_material(add_sphere(f"LED_{sx}", loc=(sx * 1.06, -.01, .66), radius=.018), preset="emissive_neon", color=(.15, .85, 1), emission=5)
    set_procedural_material(add_box("Chin_Guard", loc=(0, -.36, .46), scale=(.28, .18, .12)), preset="anodized_metal")

def main():
    clear_scene()
    build_helmet()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.11, .12, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "courtyard_fountain",
        "prompts": [
            "Build a sunlit stone courtyard fountain with octagonal pool rim, tiered lathed basins, central finial, and clear water in Blender",
            "Create a 3D tiered stone water fountain on a paved courtyard in Blender",
        ],
        "code": """def build_fountain():
    make_lathe("Pool_Rim", profile_rz=[(1.25, 0), (1.42, 0), (1.45, .32), (1.28, .36), (1.22, .32), (1.20, .06), (0, .06)], segments=32, material_preset="stone")
    set_procedural_material(add_cylinder("Pool_Water", loc=(0, 0, .24), radius=1.22, depth=.04, vertices=32), preset="water")
    make_lathe("Tier_Column", profile_rz=[(0, .06), (.34, .06), (.22, .22), (.16, .88), (.68, 1.04), (.70, 1.12), (.58, 1.12), (.14, .98), (.12, 1.56), (.38, 1.68), (.40, 1.74), (.10, 1.66), (.05, 1.98), (0, 2.08)], segments=40, material_preset="marble")
    set_procedural_material(add_cylinder("Upper_Water", loc=(0, 0, 1.06), radius=.60, depth=.03, vertices=32), preset="water")

def main():
    clear_scene()
    build_fountain()
    add_plane("Courtyard", loc=(0, 0, 0), size=16, color=(.34, .32, .28))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "library_bookshelf",
        "prompts": [
            "Build a cozy walnut library bookshelf filled with colorful beveled hardcover books and brass bookends in Blender",
            "Create a 3D wooden bookcase with rows of hardcover books in Blender",
        ],
        "code": """def build_bookshelf():
    set_procedural_material(add_box("Back_Panel", loc=(0, .18, 1.10), scale=(1.76, .04, 2.20)), preset="walnut")
    for sx in (-.86, .86):
        set_procedural_material(add_box(f"Side_{sx}", loc=(sx, 0, 1.10), scale=(.06, .40, 2.20)), preset="walnut")
    cols = ((.68, .12, .12), (.14, .32, .56), (.16, .42, .22), (.72, .52, .14), (.38, .16, .44))
    for s_i, sz in enumerate((.08, .58, 1.08, 1.58, 2.16)):
        sh = add_box(f"Shelf_{s_i}", loc=(0, 0, sz), scale=(1.78, .40, .05))
        add_bevel(sh, width=.008, segments=2)
        set_procedural_material(sh, preset="walnut")
        if s_i < 4:
            for b_i in range(12):
                bh = .32 + ((b_i * 7 + s_i * 3) % 5) * .022
                bk = add_box(f"Book_{s_i}_{b_i}", loc=(-.68 + b_i * .12, -.02, sz + .025 + bh * .5), scale=(.095, .28, bh))
                add_bevel(bk, width=.006, segments=2)
                set_procedural_material(bk, preset="leather", color=cols[(b_i + s_i) % len(cols)])

def main():
    clear_scene()
    build_bookshelf()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .13, .12))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.40, lens=48)
    frame_all()

main()""",
    },
    {
        "id": "studio_desk_laptop",
        "prompts": [
            "Build a modern studio desk with open metallic laptop, articulated desk lamp, and ceramic coffee mug in Blender",
            "Create a 3D walnut computer desk with open laptop, lamp, and mug in Blender",
        ],
        "code": """def build_desk_setup():
    top = add_box("Desk_Top", loc=(0, 0, .74), scale=(2.0, 1.0, .06))
    add_bevel(top, width=.015, segments=2)
    set_procedural_material(top, preset="walnut")
    for sx in (-.88, .88):
        for sy in (-.40, .40):
            add_strut(f"DeskLeg_{sx}_{sy}", p0=(sx, sy, .72), p1=(sx, sy, 0), r0=.035, r1=.028, material_preset="anodized_metal")
    base = add_box("Laptop_Base", loc=(0, -.04, .78), scale=(.56, .38, .02))
    add_bevel(base, width=.005, segments=2)
    set_procedural_material(base, preset="brushed_metal")
    lid = add_box("Laptop_Lid", loc=(0, .16, .95), scale=(.56, .016, .36), rot=(math.radians(-18), 0, 0))
    set_procedural_material(lid, preset="brushed_metal")
    set_procedural_material(add_box("Screen", loc=(0, .15, .95), scale=(.52, .008, .32), rot=(math.radians(-18), 0, 0)), preset="emissive_neon", color=(.25, .62, .95), emission=1.6)
    make_lathe("Mug", profile_rz=[(0, .77), (.07, .77), (.075, .93), (.065, .93), (.06, .79), (0, .79)], loc=(.52, -.16, 0), segments=32, material_preset="ceramic_glaze", color=(.75, .10, .10))
    set_procedural_material(add_cylinder("LampBase", loc=(-.68, .18, .78), radius=.11, depth=.03), preset="brass")
    add_strut("LampArm1", p0=(-.68, .18, .79), p1=(-.76, .14, 1.12), r0=.014, r1=.014, material_preset="brass")
    add_strut("LampArm2", p0=(-.76, .14, 1.12), p1=(-.48, -.02, 1.24), r0=.012, r1=.012, material_preset="brass")
    set_procedural_material(add_cone("LampShade", loc=(-.46, -.04, 1.20), radius1=.10, radius2=.03, depth=.14, rot=(math.radians(25), math.radians(-20), 0)), preset="anodized_metal")

def main():
    clear_scene()
    build_desk_setup()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.40, lens=48)
    frame_all()

main()""",
    },
    {
        "id": "soccer_ball",
        "prompts": [
            "Build a 32-panel leather soccer ball on a studio cyclorama in Blender",
            "Create a 3D geodesic leather football soccer ball in Blender",
        ],
        "code": """def build_ball():
    make_truncated_icosahedron("Soccer_Ball", loc=(0, 0, .50), radius=.50)

def main():
    clear_scene()
    build_ball()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .15, .17))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    # --- ROUND 3 EXPANSION: AEROSPACE (+5) ---
    {
        "id": "propeller_seaplane",
        "prompts": [
            "Build a vintage float seaplane aircraft with twin pontoons, high monoplane wing, radial propeller, and cockpit in Blender",
            "Create a 3D yellow propeller seaplane resting on dual floats in Blender",
        ],
        "code": """def build_seaplane():
    st = [(-1.9, .18, .54, .96), (-1.2, .30, .52, 1.18), (-.2, .32, .50, 1.24), (.8, .26, .56, 1.06), (1.9, .08, .70, .92)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .5), (0, y, zt), (-hw, y, (zb + zt) * .5)] for y, hw, zb, zt in st]
    fus = make_loft("Fuselage", sections=secs, material_preset="car_paint", color=(.86, .62, .08))
    add_crease_edges(fus, angle_deg=35, crease=.82)
    add_subsurf(fus, levels=1)
    set_procedural_material(add_sphere("Canopy", loc=(0, -.45, 1.18), radius=.28, scale=(.88, 1.45, .65)), preset="glass")
    wing = add_box("Main_Wing", loc=(0, -.30, 1.32), scale=(3.6, .68, .08))
    add_bevel(wing, width=.02, segments=2)
    set_procedural_material(wing, preset="car_paint", color=(.86, .62, .08))
    set_procedural_material(add_box("H_Tail", loc=(0, 1.78, .88), scale=(1.15, .32, .05)), preset="car_paint", color=(.78, .12, .10))
    set_procedural_material(add_box("V_Tail", loc=(0, 1.78, 1.10), scale=(.05, .36, .46)), preset="car_paint", color=(.78, .12, .10))
    set_procedural_material(add_cylinder("Cowling", loc=(0, -1.92, .76), radius=.22, depth=.18, rot=(math.radians(90), 0, 0)), preset="anodized_metal")
    set_procedural_material(add_cone("Spinner", loc=(0, -2.06, .76), radius1=.09, radius2=.01, depth=.16, rot=(math.radians(-90), 0, 0)), preset="chrome")
    for a in (0, 120, 240):
        set_procedural_material(add_box(f"Blade_{a}", loc=(0, -2.02, .76), scale=(.06, .02, .86), rot=(0, math.radians(a), 0)), preset="walnut")
    for sx in (-.52, .52):
        p_sec = [[(sx, y, .02), (sx + .14, y, .14), (sx, y, .28), (sx - .14, y, .14)] for y in (-1.35, -.4, .6, 1.3)]
        pf = make_loft(f"Float_{sx}", sections=p_sec, material_preset="steel")
        add_bevel(pf, width=.02, segments=2)
        for py in (-.85, .35):
            add_strut(f"FS_{sx}_{py}", p0=(sx, py, .24), p1=(sx * .38, py, .60), r0=.022, r1=.022, material_preset="anodized_metal")
        add_strut(f"WS_{sx}", p0=(sx * .45, -.30, .68), p1=(sx * 1.9, -.30, 1.30), r0=.02, r1=.018, material_preset="steel")

def main():
    clear_scene()
    build_seaplane()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "cargo_airliner",
        "prompts": [
            "Build a twin-engine commercial cargo airliner jet with swept wings, turbofan nacelles, and tricycle landing gear in Blender",
            "Model a 3D widebody airliner jet on landing gear with wing engines in Blender",
        ],
        "code": """def build_airliner():
    st = [(-2.3, .12, .44, .66), (-1.7, .34, .34, .98), (0, .38, .32, 1.02), (1.5, .28, .38, .98), (2.3, .08, .64, .88)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .5), (0, y, zt), (-hw, y, (zb + zt) * .5)] for y, hw, zb, zt in st]
    fus = make_loft("Airliner_Fuselage", sections=secs, material_preset="porcelain")
    add_crease_edges(fus, angle_deg=35, crease=.8)
    add_subsurf(fus, levels=1)
    set_procedural_material(add_box("Windshield", loc=(0, -1.96, .74), scale=(.38, .22, .12), rot=(math.radians(22), 0, 0)), preset="glass")
    set_procedural_material(add_box("V_Tail", loc=(0, 2.08, 1.18), scale=(.06, .54, .78), rot=(math.radians(22), 0, 0)), preset="car_paint", color=(.08, .22, .62))
    for sx in (-1, 1):
        w = add_box(f"Wing_{sx}", loc=(sx * 1.15, .05, .54), scale=(1.95, .64, .06), rot=(0, 0, sx * math.radians(-18)))
        add_bevel(w, width=.015, segments=2)
        set_procedural_material(w, preset="steel")
        set_procedural_material(add_box(f"HT_{sx}", loc=(sx * .46, 2.15, .78), scale=(.84, .28, .04), rot=(0, 0, sx * math.radians(-20))), preset="steel")
        add_strut(f"Pylon_{sx}", p0=(sx * .85, -.05, .54), p1=(sx * .85, -.22, .38), r0=.04, r1=.04, material_preset="anodized_metal")
        set_procedural_material(add_hollow_cylinder(f"Nacelle_{sx}", loc=(sx * .85, -.24, .36), radius=.17, depth=.52, wall_thickness=.03, rot=(math.radians(90), 0, 0)), preset="anodized_metal")
        set_procedural_material(add_cone(f"Fan_{sx}", loc=(sx * .85, -.42, .36), radius1=.12, radius2=.02, depth=.16, rot=(math.radians(-90), 0, 0)), preset="chrome")
        add_strut(f"Gear_{sx}", p0=(sx * .36, .18, .40), p1=(sx * .36, .18, .12), r0=.03, r1=.025, material_preset="steel")
        make_wheel_assembly(f"Wheel_{sx}", loc=(sx * .40, .18, .12), radius=.12, width=.08, spokes=4, axis="X", side=sx)
    add_strut("Nose_Gear", p0=(0, -1.55, .42), p1=(0, -1.55, .10), r0=.025, r1=.02, material_preset="steel")
    make_wheel_assembly("Nose_Wheel", loc=(0, -1.55, .10), radius=.10, width=.07, spokes=4, axis="X", side=1)

def main():
    clear_scene()
    build_airliner()
    add_cyclorama_backdrop(width=18, depth=18, height=7, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "space_shuttle",
        "prompts": [
            "Build a space shuttle launch stack with winged orbiter, external orange fuel tank, twin rocket boosters, and launchpad in Blender",
            "Create a 3D space shuttle orbiter mounted on external tank and SRBs in Blender",
        ],
        "code": """def build_shuttle():
    pad = add_box("Launchpad", loc=(0, 0, .08), scale=(2.2, 2.2, .16))
    add_bevel(pad, width=.03, segments=3)
    set_procedural_material(pad, preset="concrete")
    make_lathe("ET_Tank", profile_rz=[(0, .25), (.36, .28), (.36, 2.2), (.26, 2.7), (0, 3.05)], loc=(0, .15, 0), segments=48, material_preset="car_paint", color=(.76, .30, .06))
    for sx in (-.56, .56):
        make_lathe(f"SRB_{sx}", profile_rz=[(0, .16), (.16, .16), (.12, .45), (.12, 2.35), (0, 2.68)], loc=(sx, .15, 0), segments=32, material_preset="porcelain")
        add_strut(f"SRB_Tie_{sx}", p0=(sx * .78, .15, 1.4), p1=(0, .15, 1.4), r0=.04, r1=.04, material_preset="steel")
    st = [(-1.3, .22, .64), (-.5, .24, .70), (.3, .26, .82), (1.0, .20, .86), (1.45, .06, .92)]
    secs = [[(0, -.32 - hw, .72 - y * .5), (hw, -.32, .72 - y * .5)] for y, hw, _ in st]
    orb = add_box("Orbiter_Fus", loc=(0, -.38, 1.25), scale=(.38, .36, 1.45))
    add_bevel(orb, width=.06, segments=3)
    set_procedural_material(orb, preset="porcelain")
    set_procedural_material(add_cone("Orbiter_Nose", loc=(0, -.38, 2.15), radius1=.18, radius2=.02, depth=.38), preset="carbon_fiber")
    set_procedural_material(add_box("Delta_Wing", loc=(0, -.26, .98), scale=(1.56, .05, .82)), preset="porcelain")
    set_procedural_material(add_box("Tail_Fin", loc=(0, -.58, .88), scale=(.04, .34, .44)), preset="porcelain")
    for nx in (-.09, .09, 0):
        nz = .50 if nx else .60
        set_procedural_material(add_cone(f"Noz_{nx}", loc=(nx, -.38, nz), radius1=.08, radius2=.04, depth=.16), preset="anodized_metal")
    add_strut("Orb_Strut1", p0=(0, -.20, 1.5), p1=(0, .12, 1.5), r0=.045, r1=.045, material_preset="steel")
    add_strut("Orb_Strut2", p0=(0, -.20, .85), p1=(0, .12, .85), r0=.045, r1=.045, material_preset="steel")

def main():
    clear_scene()
    build_shuttle()
    add_cyclorama_backdrop(width=14, depth=14, height=7, color=(.10, .12, .16))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "mars_lander",
        "prompts": [
            "Build a robotic Mars lander spacecraft with octagonal gold-foil deck, four landing legs, high-gain dish antenna, and solar panels in Blender",
            "Create a 3D planetary lander probe with dish antenna and solar wings in Blender",
        ],
        "code": """def build_lander():
    body = add_cylinder("Deck", loc=(0, 0, .58), radius=.56, depth=.32, vertices=8)
    add_bevel(body, width=.025, segments=2)
    set_procedural_material(body, preset="gold", color=(.86, .64, .16))
    make_lathe("Heatshield", profile_rz=[(0, .38), (.42, .42), (.54, .50), (0, .50)], segments=32, material_preset="anodized_metal")
    for k in range(4):
        ang = math.radians(45 + k * 90)
        cx, cy = math.cos(ang), math.sin(ang)
        add_strut(f"Leg_{k}", p0=(cx * .48, cy * .48, .52), p1=(cx * .94, cy * .94, .03), r0=.035, r1=.025, material_preset="titanium")
        add_strut(f"Brace_{k}", p0=(cx * .44, cy * .44, .70), p1=(cx * .74, cy * .74, .24), r0=.02, r1=.018, material_preset="titanium")
        set_procedural_material(add_cylinder(f"Foot_{k}", loc=(cx * .94, cy * .94, .02), radius=.11, depth=.04, vertices=24), preset="steel")
    for sx in (-1, 1):
        add_strut(f"WingArm_{sx}", p0=(sx * .52, 0, .62), p1=(sx * .90, 0, .64), r0=.025, r1=.025, material_preset="steel")
        set_procedural_material(add_cylinder(f"Solar_{sx}", loc=(sx * 1.15, 0, .65), radius=.42, depth=.03, vertices=24), preset="anodized_metal", color=(.06, .16, .42))
    add_strut("Dish_Mast", p0=(0, .12, .74), p1=(0, .14, 1.04), r0=.028, r1=.022, material_preset="steel")
    make_lathe("Dish", profile_rz=[(0, 0), (.15, .02), (.32, .12), (.29, .14), (0, .03)], loc=(0, .14, 1.04), rot=(math.radians(-35), 0, 0), segments=36, material_preset="porcelain")
    add_strut("Cam_Mast", p0=(0, -.26, .74), p1=(0, -.30, 1.15), r0=.024, r1=.020, material_preset="steel")
    set_procedural_material(add_box("Cam_Head", loc=(0, -.32, 1.18), scale=(.20, .14, .10)), preset="emissive_neon", color=(.2, .85, 1), emission=2.5)

def main():
    clear_scene()
    build_lander()
    add_cyclorama_backdrop(width=14, depth=14, height=6, color=(.16, .11, .09))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "quadcopter_drone",
        "prompts": [
            "Build a sleek camera quadcopter drone with carbon frame, four ducted rotor arms, gimbal camera, and landing skids in Blender",
            "Create a 3D multirotor camera drone with 4 motors and landing gear in Blender",
        ],
        "code": """def build_drone():
    st = [(-.62, .18, .26, .42), (-.2, .26, .22, .48), (.35, .24, .24, .46), (.68, .12, .28, .40)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .5), (0, y, zt), (-hw, y, (zb + zt) * .5)] for y, hw, zb, zt in st]
    hull = make_loft("Drone_Body", sections=secs, material_preset="matte_plastic", color=(.14, .16, .19))
    add_crease_edges(hull, angle_deg=35, crease=.8)
    add_subsurf(hull, levels=1)
    set_procedural_material(add_sphere("Gimbal_Cam", loc=(0, -.44, .24), radius=.11), preset="anodized_metal")
    set_procedural_material(add_cylinder("Lens", loc=(0, -.54, .24), radius=.06, depth=.05, rot=(math.radians(90), 0, 0)), preset="glass")
    for sx in (-1, 1):
        for sy in (-1, 1):
            mx, my = sx * .68, sy * .62
            add_strut(f"Arm_{sx}_{sy}", p0=(sx * .18, sy * .22, .34), p1=(mx, my, .42), r0=.035, r1=.025, material_preset="carbon_fiber")
            make_lathe(f"Motor_{sx}_{sy}", profile_rz=[(0, 0), (.07, 0), (.07, .09), (0, .09)], loc=(mx, my, .40), segments=24, material_preset="anodized_metal")
            set_procedural_material(add_torus(f"Guard_{sx}_{sy}", loc=(mx, my, .48), major_radius=.24, minor_radius=.02), preset="carbon_fiber")
            set_procedural_material(add_box(f"Prop_{sx}_{sy}", loc=(mx, my, .50), scale=(.42, .05, .012), rot=(0, 0, math.radians(45 * sx * sy))), preset="glossy_plastic", color=(.92, .35, .06))
        make_tube_along_curve(f"Skid_{sx}", points=[(sx * .22, -.38, .26), (sx * .34, -.46, .02), (sx * .34, .46, .02), (sx * .22, .38, .26)], radius=.02, material_preset="carbon_fiber")

def main():
    clear_scene()
    build_drone()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    # --- ROBOTS & SCI-FI (+6) ---
    {
        "id": "service_android",
        "prompts": [
            "Build a futuristic humanoid service robot android with articulated limbs, chest core, and glowing visor on a stand in Blender",
            "Model a sleek white and titanium humanoid robot android standing upright in Blender",
        ],
        "code": """def build_android():
    for sx in (-.18, .18):
        foot = add_box(f"Foot_{sx}", loc=(sx, -.04, .05), scale=(.15, .28, .10))
        add_bevel(foot, width=.02, segments=2)
        set_procedural_material(foot, preset="anodized_metal")
        add_strut(f"Shin_{sx}", p0=(sx, 0, .10), p1=(sx, 0, .54), r0=.06, r1=.075, material_preset="porcelain")
        set_procedural_material(add_sphere(f"Knee_{sx}", loc=(sx, 0, .54), radius=.07), preset="titanium")
        add_strut(f"Thigh_{sx}", p0=(sx, 0, .54), p1=(sx, 0, .96), r0=.07, r1=.09, material_preset="porcelain")
    pelvis = add_box("Pelvis", loc=(0, 0, .98), scale=(.42, .24, .16))
    add_bevel(pelvis, width=.03, segments=3)
    set_procedural_material(pelvis, preset="anodized_metal")
    torso = add_box("Torso", loc=(0, 0, 1.32), scale=(.48, .28, .48))
    add_bevel(torso, width=.06, segments=3)
    set_procedural_material(torso, preset="porcelain")
    set_procedural_material(add_cylinder("Core", loc=(0, -.14, 1.36), radius=.06, depth=.04, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.15, .85, 1), emission=5)
    add_strut("Neck", p0=(0, 0, 1.54), p1=(0, 0, 1.66), r0=.065, r1=.055, material_preset="titanium")
    head = add_sphere("Head", loc=(0, -.02, 1.80), radius=.16, scale=(.88, 1.0, 1.1))
    set_procedural_material(head, preset="porcelain")
    set_procedural_material(add_box("Visor", loc=(0, -.13, 1.80), scale=(.22, .10, .07)), preset="emissive_neon", color=(.12, .85, 1), emission=4)
    for sx in (-1, 1):
        set_procedural_material(add_sphere(f"Sh_{sx}", loc=(sx * .31, 0, 1.48), radius=.08), preset="titanium")
        add_strut(f"UA_{sx}", p0=(sx * .31, 0, 1.48), p1=(sx * .36, -.04, 1.18), r0=.055, r1=.048, material_preset="porcelain")
        add_strut(f"FA_{sx}", p0=(sx * .36, -.04, 1.18), p1=(sx * .34, -.16, .92), r0=.048, r1=.038, material_preset="anodized_metal")

def main():
    clear_scene()
    build_android()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.11, .12, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "tracked_mars_rover",
        "prompts": [
            "Build a six-wheeled planetary Mars exploration rover with rocker-bogie suspension, solar deck, and camera mast in Blender",
            "Create a 3D NASA-style science rover with 6 wheels, robotic arm, and stereo camera mast in Blender",
        ],
        "code": """def build_mars_rover():
    chassis = add_box("Warm_Box", loc=(0, .05, .44), scale=(.76, 1.15, .28))
    add_bevel(chassis, width=.03, segments=3)
    set_procedural_material(chassis, preset="gold", color=(.86, .66, .20))
    set_procedural_material(add_box("Top_Deck", loc=(0, .05, .59), scale=(.84, 1.22, .04)), preset="porcelain")
    for sx, sd in ((-.54, -1), (.54, 1)):
        for wy in (-.66, 0, .66):
            make_wheel_assembly(f"W_{sd}_{wy}", loc=(sx, wy, .20), radius=.20, width=.15, spokes=5, axis="X", side=sd, rim_color=(.72, .74, .78), caliper_color=(.82, .52, .12))
            add_strut(f"Bogie_{sd}_{wy}", p0=(sd * .36, wy * .5, .44), p1=(sx * .92, wy, .20), r0=.026, r1=.022, material_preset="titanium")
    add_strut("Mast", p0=(-.18, -.42, .60), p1=(-.18, -.46, 1.14), r0=.035, r1=.028, material_preset="porcelain")
    head = add_box("ChemCam_Head", loc=(-.18, -.48, 1.20), scale=(.26, .16, .12))
    add_bevel(head, width=.015, segments=2)
    set_procedural_material(head, preset="porcelain")
    set_procedural_material(add_cylinder("Eye", loc=(-.18, -.56, 1.20), radius=.04, depth=.04, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.2, .85, 1), emission=4)
    make_tube_along_curve("Sample_Arm", points=[(.12, -.52, .44), (.18, -.82, .46), (.05, -.96, .34)], radius=.028, material_preset="steel")
    set_procedural_material(add_cylinder("Turret", loc=(.05, -1.0, .32), radius=.09, depth=.08), preset="anodized_metal")
    set_procedural_material(add_cylinder("RTG", loc=(0, .74, .54), radius=.12, depth=.38, rot=(math.radians(-65), 0, 0)), preset="anodized_metal")

def main():
    clear_scene()
    build_mars_rover()
    add_cyclorama_backdrop(width=14, depth=14, height=6, color=(.18, .12, .09))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "hexapod_spider_bot",
        "prompts": [
            "Build an armored six-legged sci-fi hexapod spider mech robot with glowing optic dome and dorsal cannons in Blender",
            "Create a 3D mechanical hexapod spider bot with six articulated legs in Blender",
        ],
        "code": """def build_hexapod():
    hull = make_lathe("Core_Hull", profile_rz=[(0, .34), (.48, .36), (.56, .48), (.42, .62), (0, .64)], segments=6, material_preset="anodized_metal")
    add_bevel(hull, width=.025, segments=2)
    set_procedural_material(add_cylinder("Optic_Visor", loc=(0, -.46, .50), radius=.11, depth=.10, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(1, .28, .08), emission=6)
    for k in range(6):
        ang = math.radians(30 + k * 60)
        cx, cy = math.cos(ang), math.sin(ang)
        p_hip = (cx * .50, cy * .50, .48)
        p_knee = (cx * .86, cy * .86, .74)
        p_foot = (cx * 1.12, cy * 1.12, .04)
        add_strut(f"Femur_{k}", p0=p_hip, p1=p_knee, r0=.05, r1=.04, material_preset="car_paint", color=(.76, .24, .06))
        set_procedural_material(add_sphere(f"Knee_{k}", loc=p_knee, radius=.065), preset="titanium")
        add_strut(f"Tibia_{k}", p0=p_knee, p1=p_foot, r0=.045, r1=.022, material_preset="steel")
        set_procedural_material(add_cylinder(f"Pad_{k}", loc=p_foot, radius=.07, depth=.08), preset="rubber")
    for sx in (-.20, .20):
        set_procedural_material(add_box(f"Mount_{sx}", loc=(sx, .05, .68), scale=(.14, .32, .12)), preset="steel")
        make_lathe(f"Barrel_{sx}", profile_rz=[(.045, 0), (.045, .52), (.032, .52), (.032, .62)], loc=(sx, -.08, .70), rot=(math.radians(90), 0, 0), segments=20, material_preset="titanium")

def main():
    clear_scene()
    build_hexapod()
    add_cyclorama_backdrop(width=14, depth=14, height=6, color=(.11, .12, .15))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "hover_tank",
        "prompts": [
            "Build a futuristic sci-fi hover tank with lofted armored hull, rotating turret, railgun barrel, and glowing repulsor pads in Blender",
            "Create a 3D heavy sci-fi anti-gravity hover tank in Blender",
        ],
        "code": """def build_hover_tank():
    st = [(-1.9, .62, .14, .42), (-1.2, .94, .12, .58), (0, .98, .12, .64), (1.3, .92, .14, .60), (1.95, .72, .20, .52)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .45), (hw * .75, y, zt), (0, y, zt + .03), (-hw * .75, y, zt), (-hw, y, (zb + zt) * .45)] for y, hw, zb, zt in st]
    hull = make_loft("Hull", sections=secs, material_preset="anodized_metal", color=(.22, .26, .24))
    add_crease_edges(hull, angle_deg=32, crease=.85)
    add_subsurf(hull, levels=1)
    for sx in (-.68, .68):
        for sy in (-1.0, .95):
            set_procedural_material(add_cylinder(f"Repulsor_{sx}_{sy}", loc=(sx, sy, .08), radius=.24, depth=.16), preset="emissive_neon", color=(.12, .82, 1), emission=4)
    turret = add_cylinder("Turret", loc=(0, .18, .76), radius=.52, depth=.32, vertices=8)
    add_bevel(turret, width=.04, segments=2)
    set_procedural_material(turret, preset="anodized_metal", color=(.26, .30, .28))
    set_procedural_material(add_box("Barrel_Shroud", loc=(0, -.74, .78), scale=(.16, 1.25, .14)), preset="steel")
    set_procedural_material(add_box("Rail_Core", loc=(0, -.82, .78), scale=(.06, 1.38, .05)), preset="emissive_neon", color=(.2, .85, 1), emission=5)
    set_procedural_material(add_box("Sensor", loc=(.24, -.16, .96), scale=(.14, .18, .10)), preset="emissive_neon", color=(1, .35, .1), emission=4)

def main():
    clear_scene()
    build_hover_tank()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.11, .12, .15))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "plasma_turret",
        "prompts": [
            "Build a heavy automated defense plasma turret with octagonal steel pedestal, armored yoke, and twin glowing cannon barrels in Blender",
            "Create a 3D sci-fi twin-barrel sentry turret on a heavy pedestal in Blender",
        ],
        "code": """def build_turret():
    make_lathe("Pedestal", profile_rz=[(0, 0), (.78, 0), (.74, .14), (.46, .22), (.42, .68), (.52, .74), (0, .74)], segments=8, material_preset="iron")
    head = add_box("Turret_Head", loc=(0, .06, .94), scale=(.62, .74, .42))
    add_bevel(head, width=.04, segments=3)
    set_procedural_material(head, preset="anodized_metal", color=(.24, .27, .32))
    set_procedural_material(add_box("Ammo_Pod", loc=(0, .48, .92), scale=(.44, .26, .34)), preset="steel")
    set_procedural_material(add_sphere("Optic", loc=(0, -.32, 1.02), radius=.09), preset="emissive_neon", color=(1, .2, .1), emission=5)
    for sx in (-.22, .22):
        make_lathe(f"Barrel_{sx}", profile_rz=[(.065, 0), (.065, .36), (.05, .38), (.05, .94), (.065, .96), (.065, 1.06), (.035, 1.06)], loc=(sx, -.26, .92), rot=(math.radians(90), 0, 0), segments=24, material_preset="titanium")
        set_procedural_material(add_cylinder(f"Coil_{sx}", loc=(sx, -.82, .92), radius=.07, depth=.24, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.15, .85, 1), emission=4)
    for k in range(4):
        ang = math.radians(45 + k * 90)
        add_strut(f"Anchor_{k}", p0=(math.cos(ang) * .44, math.sin(ang) * .44, .34), p1=(math.cos(ang) * .72, math.sin(ang) * .72, .08), r0=.04, r1=.05, material_preset="steel")

def main():
    clear_scene()
    build_turret()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.11, .12, .15))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "orbital_satellite",
        "prompts": [
            "Build an orbital communication satellite mounted on a dark steel display stand with gold-foil bus, twin solar arrays, and parabolic dish in Blender",
            "Create a 3D gold-foil spacecraft satellite with parabolic dish and solar wings in Blender",
        ],
        "code": """def build_satellite():
    make_lathe("Display_Stand", profile_rz=[(0, 0), (.52, 0), (.50, .08), (.09, .14), (.07, .62), (0, .62)], segments=32, material_preset="anodized_metal")
    bus = add_cylinder("Gold_Bus", loc=(0, 0, .96), radius=.34, depth=.68, vertices=6)
    add_bevel(bus, width=.02, segments=2)
    set_procedural_material(bus, preset="gold", color=(.88, .66, .16))
    make_lathe("Dish", profile_rz=[(0, 0), (.18, .03), (.38, .15), (.35, .17), (0, .03)], loc=(0, -.36, .96), rot=(math.radians(82), 0, 0), segments=40, material_preset="porcelain")
    add_strut("Feed_Horn", p0=(0, -.36, .96), p1=(0, -.64, .99), r0=.025, r1=.04, material_preset="steel")
    for sx in (-1, 1):
        add_strut(f"Boom_{sx}", p0=(sx * .32, 0, .96), p1=(sx * .52, 0, .96), r0=.025, r1=.025, material_preset="steel")
        wing = add_box(f"SolarWing_{sx}", loc=(sx * 1.18, 0, .96), scale=(1.28, .48, .025), rot=(math.radians(-18), 0, 0))
        add_bevel(wing, width=.006, segments=2)
        set_procedural_material(wing, preset="anodized_metal", color=(.05, .16, .48))
    make_lathe("Thruster", profile_rz=[(.08, 0), (.14, -.16), (.12, -.16)], loc=(0, .36, .96), rot=(math.radians(-90), 0, 0), segments=24, material_preset="titanium")

def main():
    clear_scene()
    build_satellite()
    add_cyclorama_backdrop(width=14, depth=14, height=6, color=(.08, .10, .14))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    # --- TIMEPIECES & PRECISION BRASS (+5) ---
    {
        "id": "antique_mantel_clock",
        "prompts": [
            "Build an antique walnut cathedral mantel clock with brass bun feet, Roman porcelain dial, hands, glass cover, and pendulum window in Blender",
            "Create a 3D vintage wooden mantel clock with brass bezel and glass dial in Blender",
        ],
        "code": """def build_mantel_clock():
    plinth = add_box("Base", loc=(0, 0, .10), scale=(1.10, .44, .12))
    add_bevel(plinth, width=.02, segments=2)
    set_procedural_material(plinth, preset="walnut")
    for sx in (-.44, .44):
        for sy in (-.15, .15):
            set_procedural_material(add_sphere(f"Foot_{sx}_{sy}", loc=(sx, sy, .04), radius=.05), preset="brass")
    pts = [(-.46, .14), (.46, .14), (.46, .76), (.26, 1.06), (0, 1.16), (-.26, 1.06), (-.46, .76)]
    arch = make_extruded_profile("Clock_Arch", points_xy=pts, depth=.34, loc=(0, .17, 0), rot=(math.radians(90), 0, 0), bevel_width=.02, bevel_segments=3, material_preset="walnut")
    set_procedural_material(add_torus("Bezel", loc=(0, -.18, .72), major_radius=.26, minor_radius=.025, rot=(math.radians(90), 0, 0)), preset="brass")
    set_procedural_material(add_cylinder("Dial", loc=(0, -.16, .72), radius=.24, depth=.03, rot=(math.radians(90), 0, 0)), preset="porcelain")
    for k in range(12):
        a = math.radians(k * 30)
        set_procedural_material(add_box(f"Tick_{k}", loc=(math.sin(a) * .19, -.18, .72 + math.cos(a) * .19), scale=(.015, .01, .035), rot=(0, a, 0)), preset="brass")
    add_strut("Hour", p0=(0, -.19, .72), p1=(.09, -.19, .80), r0=.01, r1=.005, material_preset="anodized_metal")
    add_strut("Min", p0=(0, -.19, .72), p1=(-.06, -.19, .90), r0=.008, r1=.004, material_preset="anodized_metal")
    set_procedural_material(add_cylinder("Crystal", loc=(0, -.20, .72), radius=.24, depth=.012, rot=(math.radians(90), 0, 0)), preset="glass")

def main():
    clear_scene()
    build_mantel_clock()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .13, .12))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "brass_astrolabe",
        "prompts": [
            "Build an ornate antique brass astrolabe astronomical instrument on a walnut display stand in Blender",
            "Create a 3D brass celestial astrolabe with gimbal rings and star pointer alidade in Blender",
        ],
        "code": """def build_astrolabe():
    make_lathe("Stand", profile_rz=[(0, 0), (.36, 0), (.34, .08), (.16, .14), (.12, .22), (0, .22)], segments=48, material_preset="walnut")
    add_strut("Cradle_Post", p0=(0, 0, .20), p1=(0, 0, .38), r0=.04, r1=.035, material_preset="brass")
    set_procedural_material(add_torus("Mater_Rim", loc=(0, 0, .82), major_radius=.46, minor_radius=.038, rot=(math.radians(90), 0, 0)), preset="brass")
    set_procedural_material(add_cylinder("Tympan_Plate", loc=(0, .02, .82), radius=.43, depth=.025, rot=(math.radians(90), 0, 0)), preset="copper")
    set_procedural_material(add_torus("Rete_Ecliptic", loc=(.05, -.02, .88), major_radius=.24, minor_radius=.016, rot=(math.radians(90), 0, 0)), preset="gold")
    add_strut("Alidade", p0=(-.38, -.03, .62), p1=(.38, -.03, 1.02), r0=.018, r1=.018, material_preset="brass")
    set_procedural_material(add_torus("Throne_Ring", loc=(0, 0, 1.34), major_radius=.08, minor_radius=.015, rot=(math.radians(90), 0, 0)), preset="gold")
    set_procedural_material(add_sphere("Axis_Pin", loc=(0, -.02, .82), radius=.038), preset="brass")

def main():
    clear_scene()
    build_astrolabe()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .12, .14))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "brass_microscope",
        "prompts": [
            "Build a vintage brass compound monocular laboratory microscope with curved arm, stage, mirror, and three objective lenses in Blender",
            "Create a 3D antique brass and cast-iron compound microscope in Blender",
        ],
        "code": """def build_microscope():
    base = add_box("Base_Plate", loc=(0, 0, .05), scale=(.62, .78, .10))
    add_bevel(base, width=.025, segments=3)
    set_procedural_material(base, preset="iron")
    add_strut("Pillar", p0=(0, .18, .08), p1=(0, .18, .38), r0=.065, r1=.055, material_preset="iron")
    make_tube_along_curve("C_Arm", points=[(0, .18, .34), (0, .28, .66), (0, .16, .94), (0, -.04, .98)], radius=.048, material_preset="brass")
    stage = add_box("Stage", loc=(0, -.06, .52), scale=(.42, .42, .035))
    add_bevel(stage, width=.008, segments=2)
    set_procedural_material(stage, preset="anodized_metal")
    set_procedural_material(add_cylinder("Mirror", loc=(0, -.06, .28), radius=.10, depth=.02, rot=(math.radians(28), 0, 0)), preset="chrome")
    add_strut("MirrorFork", p0=(0, .12, .26), p1=(0, -.06, .26), r0=.018, r1=.015, material_preset="brass")
    make_lathe("Optical_Tube", profile_rz=[(.065, 0), (.065, .42), (.048, .44), (.048, .56), (.072, .56), (.072, .60)], loc=(0, -.06, .66), segments=32, material_preset="brass")
    set_procedural_material(add_cylinder("Nosepiece", loc=(0, -.06, .65), radius=.08, depth=.04), preset="anodized_metal")
    for k in range(3):
        a = math.radians(k * 120)
        set_procedural_material(add_cylinder(f"Obj_{k}", loc=(math.sin(a) * .05, -.06 - math.cos(a) * .05, .58), radius=.022, depth=.08), preset="chrome")
    set_procedural_material(add_cylinder("Knob_X", loc=(0, .24, .82), radius=.055, depth=.24, rot=(0, math.radians(90), 0)), preset="brass")

def main():
    clear_scene()
    build_microscope()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "vintage_gramophone",
        "prompts": [
            "Build a vintage mahogany tabletop gramophone phonograph with spinning vinyl record and flared brass morning-glory horn in Blender",
            "Create a 3D antique brass-horn gramophone record player in Blender",
        ],
        "code": """def build_gramophone():
    cab = add_box("Cabinet", loc=(0, 0, .24), scale=(.86, .86, .38))
    add_bevel(cab, width=.025, segments=3)
    set_procedural_material(cab, preset="mahogany")
    for sx in (-.36, .36):
        for sy in (-.36, .36):
            set_procedural_material(add_sphere(f"Foot_{sx}_{sy}", loc=(sx, sy, .04), radius=.05), preset="brass")
    set_procedural_material(add_cylinder("Platter", loc=(0, -.04, .44), radius=.34, depth=.03, vertices=48), preset="brass")
    set_procedural_material(add_cylinder("Vinyl", loc=(0, -.04, .46), radius=.31, depth=.012, vertices=48), preset="rubber")
    set_procedural_material(add_cylinder("Label", loc=(0, -.04, .468), radius=.09, depth=.014, vertices=32), preset="car_paint", color=(.78, .12, .08))
    add_strut("BackBracket", p0=(0, .32, .42), p1=(0, .32, .74), r0=.035, r1=.03, material_preset="brass")
    make_tube_along_curve("Tonearm", points=[(0, .32, .68), (.16, .16, .52), (.12, -.08, .48)], radius=.018, material_preset="brass")
    make_lathe("Brass_Horn", profile_rz=[(.04, 0), (.07, .24), (.16, .48), (.36, .66), (.42, .69), (.39, .64)], loc=(0, .32, .74), rot=(math.radians(64), 0, 0), segments=48, material_preset="brass")
    make_tube_along_curve("Crank", points=[(.42, 0, .24), (.54, 0, .24), (.54, -.12, .24)], radius=.015, material_preset="brass")

def main():
    clear_scene()
    build_gramophone()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .12, .11))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "brass_sextant",
        "prompts": [
            "Build a nautical brass marine sextant navigation instrument on a wooden display stand with index arm, arc, and sighting scope in Blender",
            "Create a 3D vintage brass sextant on a walnut plinth in Blender",
        ],
        "code": """def build_sextant():
    make_lathe("Plinth", profile_rz=[(0, 0), (.42, 0), (.40, .09), (.20, .14), (0, .14)], segments=48, material_preset="walnut")
    add_strut("MountPost", p0=(0, 0, .12), p1=(0, 0, .36), r0=.045, r1=.035, material_preset="brass")
    pts = [(math.sin(math.radians(a)) * .48, 0, .78 - math.cos(math.radians(a)) * .48) for a in range(-32, 33, 8)]
    make_tube_along_curve("Scale_Arc", points=pts, radius=.032, material_preset="brass")
    pivot = (0, 0, .78)
    for ang in (-30, 0, 30):
        r = math.radians(ang)
        add_strut(f"Frame_{ang}", p0=pivot, p1=(math.sin(r) * .48, 0, .78 - math.cos(r) * .48), r0=.02, r1=.018, material_preset="brass")
    add_strut("Index_Arm", p0=pivot, p1=(.16, -.03, .31), r0=.022, r1=.018, material_preset="copper")
    set_procedural_material(add_cylinder("Index_Mirror", loc=(0, -.02, .80), radius=.07, depth=.04, rot=(0, math.radians(25), 0)), preset="chrome")
    make_lathe("Sight_Scope", profile_rz=[(.045, 0), (.045, .36), (.058, .38), (.058, .44)], loc=(-.24, -.04, .56), rot=(0, math.radians(-85), 0), segments=28, material_preset="brass")
    set_procedural_material(add_cylinder("Scope_Glass", loc=(-.24, -.04, .56), radius=.048, depth=.02, rot=(0, math.radians(90), 0)), preset="glass")

def main():
    clear_scene()
    build_sextant()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .15))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    # --- ARCHITECTURE (+5) ---
    {
        "id": "stone_gatehouse_arch",
        "prompts": [
            "Build a medieval stone castle gatehouse with twin crenelated towers, arched portal, iron portcullis, and peaked roofs in Blender",
            "Create a 3D fortified stone castle gatehouse archway with twin turrets in Blender",
        ],
        "code": """def build_gatehouse():
    base = add_box("Cobbled_Plinth", loc=(0, 0, .08), scale=(3.4, 2.0, .16))
    add_bevel(base, width=.02, segments=2)
    set_procedural_material(base, preset="stone", color=(.34, .34, .32))
    wall = add_box("Gate_Wall", loc=(0, 0, .96), scale=(1.6, 1.0, 1.65))
    add_bevel(wall, width=.03, segments=2)
    set_procedural_material(wall, preset="stone")
    cut = add_cylinder("ArchCut", loc=(0, 0, .55), radius=.48, depth=1.3, rot=(math.radians(90), 0, 0))
    bool_op(wall, cut, operation="DIFFERENCE", apply_mod=True)
    for k in range(5):
        add_strut(f"Grate_{k}", p0=(-.36 + k * .18, -.1, .16), p1=(-.36 + k * .18, -.1, 1.02), r0=.025, r1=.025, material_preset="iron")
    for sx in (-1.05, 1.05):
        make_lathe(f"Tower_{sx}", profile_rz=[(0, .15), (.56, .15), (.50, 2.15), (.58, 2.28), (0, 2.28)], loc=(sx, 0, 0), segments=24, material_preset="stone")
        set_procedural_material(add_cone(f"Roof_{sx}", loc=(sx, 0, 2.68), radius1=.62, radius2=.02, depth=.85, vertices=24), preset="anodized_metal", color=(.16, .20, .26))
        for m in range(6):
            a = math.radians(m * 60)
            set_procedural_material(add_box(f"Merlon_{sx}_{m}", loc=(sx + math.cos(a) * .50, math.sin(a) * .50, 2.38), scale=(.22, .16, .22), rot=(0, 0, a)), preset="stone")

def main():
    clear_scene()
    build_gatehouse()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.16, .19, .23))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "alpine_windmill",
        "prompts": [
            "Build a charming wooden alpine tower windmill with stone base, rotating cap, and four timber lattice sails in Blender",
            "Create a 3D traditional European stone-and-timber windmill with 4 rotating blades in Blender",
        ],
        "code": """def build_windmill():
    set_procedural_material(add_cylinder("Ground_Mound", loc=(0, 0, .08), radius=1.35, depth=.16, vertices=32), preset="moss")
    make_lathe("Stone_Base", profile_rz=[(0, .14), (.78, .14), (.66, 1.25), (0, 1.25)], segments=8, material_preset="stone")
    make_lathe("Timber_Upper", profile_rz=[(0, 1.24), (.64, 1.24), (.52, 2.35), (0, 2.35)], segments=8, material_preset="oak")
    set_procedural_material(add_cone("Cupola_Roof", loc=(0, 0, 2.68), radius1=.62, radius2=.04, depth=.70, vertices=16), preset="anodized_metal", color=(.18, .22, .26))
    set_procedural_material(add_box("Door", loc=(0, -.70, .52), scale=(.38, .12, .74)), preset="walnut")
    add_strut("Windshaft", p0=(0, -.32, 2.18), p1=(0, -.86, 2.18), r0=.07, r1=.06, material_preset="oak")
    set_procedural_material(add_cylinder("Hub", loc=(0, -.84, 2.18), radius=.11, depth=.14, rot=(math.radians(90), 0, 0)), preset="iron")
    for k in range(4):
        ang = math.radians(45 + k * 90)
        ex, ez = math.cos(ang) * 1.35, 2.18 + math.sin(ang) * 1.35
        add_strut(f"SailSpar_{k}", p0=(0, -.84, 2.18), p1=(ex, -.84, ez), r0=.035, r1=.022, material_preset="walnut")
        set_procedural_material(add_box(f"SailCanvas_{k}", loc=(math.cos(ang) * .78, -.86, 2.18 + math.sin(ang) * .78), scale=(.96, .02, .26), rot=(0, -ang, 0)), preset="paper")

def main():
    clear_scene()
    build_windmill()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.18, .21, .26))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "victorian_clocktower",
        "prompts": [
            "Build a Victorian brick clock tower with stepped stone base, four glowing clock dials, belfry gallery, and copper spire in Blender",
            "Create a 3D tall brick and stone Victorian clocktower with 4 clock faces and spire in Blender",
        ],
        "code": """def build_clocktower():
    p1 = add_box("Plinth1", loc=(0, 0, .14), scale=(1.56, 1.56, .28))
    add_bevel(p1, width=.03, segments=2)
    set_procedural_material(p1, preset="stone")
    shaft = add_box("Brick_Shaft", loc=(0, 0, 1.18), scale=(1.10, 1.10, 1.84))
    add_bevel(shaft, width=.04, segments=2)
    set_procedural_material(shaft, preset="brick", color=(.52, .20, .14))
    belfry = add_box("Clock_Stage", loc=(0, 0, 2.38), scale=(1.18, 1.18, .62))
    add_bevel(belfry, width=.03, segments=2)
    set_procedural_material(belfry, preset="stone")
    for k in range(4):
        ang = math.radians(k * 90)
        dx, dy = math.sin(ang) * .60, -math.cos(ang) * .60
        set_procedural_material(add_cylinder(f"Face_{k}", loc=(dx, dy, 2.38), radius=.25, depth=.05, rot=(math.radians(90), 0, ang)), preset="emissive_neon", color=(1, .94, .78), emission=2.0)
        set_procedural_material(add_torus(f"Rim_{k}", loc=(dx, dy, 2.38), major_radius=.25, minor_radius=.025, rot=(math.radians(90), 0, ang)), preset="gold")
    set_procedural_material(add_cone("Copper_Spire", loc=(0, 0, 3.28), radius1=.66, radius2=.02, depth=1.18, vertices=4, rot=(0, 0, math.radians(45))), preset="copper", color=(.22, .48, .38))
    add_strut("Finial", p0=(0, 0, 3.84), p1=(0, 0, 4.18), r0=.03, r1=.01, material_preset="gold")

def main():
    clear_scene()
    build_clocktower()
    add_cyclorama_backdrop(width=18, depth=18, height=9, color=(.16, .19, .24))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "stone_bridge_arch",
        "prompts": [
            "Build an arched stone footbridge spanning a calm stream with stone parapets and four wrought-iron lanterns in Blender",
            "Create a 3D vaulted stone arch bridge over water with glowing iron streetlamps in Blender",
        ],
        "code": """def build_stone_bridge():
    water = add_box("River_Water", loc=(0, 0, .05), scale=(4.4, 2.6, .10))
    set_procedural_material(water, preset="water")
    span = add_box("Arch_Span", loc=(0, 0, .54), scale=(3.6, 1.5, .94))
    add_bevel(span, width=.03, segments=2)
    set_procedural_material(span, preset="stone")
    arch = add_cylinder("Arch_Cutter", loc=(0, 0, .14), radius=.92, depth=1.8, rot=(math.radians(90), 0, 0), vertices=40)
    bool_op(span, arch, operation="DIFFERENCE", apply_mod=True)
    for sy in (-.68, .68):
        p = add_box(f"Parapet_{sy}", loc=(0, sy, 1.10), scale=(3.6, .14, .22))
        add_bevel(p, width=.02, segments=2)
        set_procedural_material(p, preset="stone", color=(.44, .43, .40))
        for sx in (-1.2, 1.2):
            add_strut(f"Post_{sx}_{sy}", p0=(sx, sy, 1.18), p1=(sx, sy, 1.72), r0=.035, r1=.025, material_preset="iron")
            set_procedural_material(add_sphere(f"Bulb_{sx}_{sy}", loc=(sx, sy, 1.76), radius=.065), preset="emissive_neon", color=(1, .82, .45), emission=5)

def main():
    clear_scene()
    build_stone_bridge()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.16, .20, .24))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "medieval_chapel_spire",
        "prompts": [
            "Build a medieval stone village chapel with steep slate roof, flying buttresses, glowing stained glass window, and bell spire in Blender",
            "Create a 3D stone countryside chapel with bell steeple and stained-glass window in Blender",
        ],
        "code": """def build_chapel():
    plinth = add_box("Stone_Plinth", loc=(0, 0, .09), scale=(2.2, 3.2, .18))
    add_bevel(plinth, width=.02, segments=2)
    set_procedural_material(plinth, preset="stone", color=(.34, .33, .31))
    nave = add_box("Nave", loc=(0, .15, .78), scale=(1.55, 2.4, 1.24))
    add_bevel(nave, width=.03, segments=2)
    set_procedural_material(nave, preset="stone")
    pts = [(-.88, 1.38), (0, 2.15), (.88, 1.38)]
    roof = make_extruded_profile("Roof", points_xy=pts, depth=2.55, loc=(0, 1.42, 0), rot=(math.radians(90), 0, 0), bevel_width=.02, bevel_segments=2, material_preset="anodized_metal", color=(.16, .19, .24))
    set_procedural_material(add_box("Door", loc=(0, -1.06, .54), scale=(.46, .12, .74)), preset="walnut")
    set_procedural_material(add_cylinder("Window", loc=(0, -1.07, 1.20), radius=.22, depth=.08, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.96, .72, .25), emission=3.5)
    for sx in (-.92, .92):
        for sy in (-.5, .7):
            add_strut(f"Buttress_{sx}_{sy}", p0=(sx * 1.1, sy, .18), p1=(sx * .82, sy, 1.26), r0=.08, r1=.06, material_preset="stone")
    make_lathe("Bell_Base", profile_rz=[(0, 1.85), (.30, 1.85), (.28, 2.38), (0, 2.38)], loc=(0, -.65, 0), segments=8, material_preset="stone")
    set_procedural_material(add_cone("Steeple", loc=(0, -.65, 2.86), radius1=.34, radius2=.02, depth=.96, vertices=8), preset="copper", color=(.24, .46, .38))

def main():
    clear_scene()
    build_chapel()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.16, .19, .24))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    # --- HEAVY VEHICLES (+5) ---
    {
        "id": "armored_apc_truck",
        "prompts": [
            "Build a 6x6 armored tactical APC military carrier truck with sloped steel hull, 6 alloy wheels, and roof gun turret in Blender",
            "Create a 3D six-wheeled armored military APC vehicle in Blender",
        ],
        "code": """def build_apc():
    st = [(-2.05, .86, .36, .88), (-1.45, .96, .32, 1.48), (.2, .98, .32, 1.54), (1.95, .92, .38, 1.48)]
    secs = [[(0, y, zb), (hw, y, zb + .25), (hw * .78, y, zt), (0, y, zt), (-hw * .78, y, zt), (-hw, y, zb + .25)] for y, hw, zb, zt in st]
    hull = make_loft("APC_Hull", sections=secs, material_preset="anodized_metal", color=(.24, .28, .21))
    add_crease_edges(hull, angle_deg=32, crease=.85)
    add_subsurf(hull, levels=1)
    set_procedural_material(add_box("Windshield", loc=(0, -1.60, 1.24), scale=(1.22, .16, .26), rot=(math.radians(28), 0, 0)), preset="glass")
    set_procedural_material(add_box("Bumper", loc=(0, -2.08, .44), scale=(1.78, .22, .22)), preset="steel")
    set_procedural_material(add_cylinder("Turret", loc=(0, .10, 1.66), radius=.44, depth=.28, vertices=12), preset="anodized_metal", color=(.22, .26, .20))
    add_strut("Cannon", p0=(0, -.30, 1.68), p1=(0, -1.24, 1.72), r0=.045, r1=.032, material_preset="titanium")
    for sx, sd in ((-.92, -1), (.92, 1)):
        for wy in (-1.36, .18, 1.44):
            make_wheel_assembly(f"W_{sd}_{wy}", loc=(sx, wy, .44), radius=.44, width=.32, spokes=6, axis="X", side=sd, rim_color=(.24, .26, .22), caliper_color=(.75, .35, .10))
        set_procedural_material(add_box(f"HL_{sx}", loc=(sx * .65, -2.04, .72), scale=(.22, .08, .12)), preset="emissive_neon", color=(1, .96, .82), emission=5)

def main():
    clear_scene()
    build_apc()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.14, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "steam_locomotive",
        "prompts": [
            "Build a classic iron-and-brass steam train locomotive with cylindrical boiler, smokestack, cowcatcher, cab, and six flanged wheels on rails in Blender",
            "Create a 3D vintage black and brass steam engine locomotive in Blender",
        ],
        "code": """def build_locomotive():
    tie_bed = add_box("Track_Bed", loc=(0, 0, .05), scale=(1.7, 4.6, .10))
    set_procedural_material(tie_bed, preset="stone", color=(.24, .23, .22))
    for sx in (-.52, .52):
        set_procedural_material(add_box(f"Rail_{sx}", loc=(sx, 0, .14), scale=(.08, 4.5, .08)), preset="steel")
    set_procedural_material(add_box("Chassis", loc=(0, .1, .50), scale=(1.12, 3.5, .26)), preset="iron")
    make_lathe("Boiler", profile_rz=[(0, 0), (.46, 0), (.46, 2.2), (.36, 2.3), (0, 2.3)], loc=(0, .75, .96), rot=(math.radians(90), 0, 0), segments=32, material_preset="iron")
    cab = add_box("Cab", loc=(0, 1.32, 1.24), scale=(1.22, 1.05, 1.24))
    add_bevel(cab, width=.03, segments=2)
    set_procedural_material(cab, preset="car_paint", color=(.56, .08, .08))
    make_lathe("Smokestack", profile_rz=[(.16, 0), (.12, .25), (.20, .58), (.17, .58), (.10, .25)], loc=(0, -1.16, 1.40), segments=28, material_preset="brass")
    set_procedural_material(add_sphere("Steam_Dome", loc=(0, -.36, 1.42), radius=.22), preset="brass")
    set_procedural_material(add_cylinder("Headlamp", loc=(0, -1.62, 1.18), radius=.14, depth=.16, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(1, .88, .55), emission=5)
    for k in range(5):
        add_strut(f"Cow_{k}", p0=(0, -1.96, .20), p1=(-.48 + k * .24, -1.62, .48), r0=.024, r1=.024, material_preset="iron")
    for sx, sd in ((-.58, -1), (.58, 1)):
        for wy in (-1.05, .05, 1.15):
            make_wheel_assembly(f"DW_{sd}_{wy}", loc=(sx, wy, .36), radius=.28, width=.12, spokes=6, axis="X", side=sd, rim_color=(.68, .12, .10), caliper_color=(.82, .62, .20))

def main():
    clear_scene()
    build_locomotive()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.12, .13, .16))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "mining_dump_truck",
        "prompts": [
            "Build a giant yellow heavy mining haul dump truck with ribbed cargo bed, hydraulic rams, ladder grille, and four oversized tires in Blender",
            "Create a 3D heavy construction Caterpillar-style haul dump truck in Blender",
        ],
        "code": """def build_dump_truck():
    ch = add_box("Chassis", loc=(0, .1, .76), scale=(1.5, 3.1, .44))
    add_bevel(ch, width=.04, segments=2)
    set_procedural_material(ch, preset="iron")
    cab = add_box("Operator_Cab", loc=(-.52, -1.16, 1.56), scale=(.88, .88, .78))
    add_bevel(cab, width=.04, segments=2)
    set_procedural_material(cab, preset="car_paint", color=(.92, .68, .06))
    set_procedural_material(add_box("Cab_Glass", loc=(-.52, -1.58, 1.62), scale=(.76, .08, .44)), preset="glass")
    set_procedural_material(add_box("Deck_Front", loc=(.32, -1.24, 1.18), scale=(1.10, .82, .24)), preset="car_paint", color=(.92, .68, .06))
    bed = add_box("Dump_Bed", loc=(0, .38, 1.44), scale=(2.18, 2.55, .96), rot=(math.radians(-12), 0, 0))
    add_bevel(bed, width=.05, segments=3)
    set_procedural_material(bed, preset="car_paint", color=(.92, .68, .06))
    set_procedural_material(add_box("Canopy_Lip", loc=(0, -.92, 1.98), scale=(2.16, .74, .12)), preset="car_paint", color=(.92, .68, .06))
    for sx in (-.62, .62):
        add_strut(f"Hydro_{sx}", p0=(sx, .15, .74), p1=(sx, .35, 1.15), r0=.065, r1=.05, material_preset="chrome")
        set_procedural_material(add_box(f"HL_{sx}", loc=(sx, -1.66, 1.12), scale=(.22, .10, .12)), preset="emissive_neon", color=(1, .95, .8), emission=5)
    for sx, sd in ((-.92, -1), (.92, 1)):
        for wy in (-1.04, 1.04):
            make_wheel_assembly(f"HT_{sd}_{wy}", loc=(sx, wy, .52), radius=.52, width=.42, spokes=6, axis="X", side=sd, rim_color=(.92, .68, .06), caliper_color=(.2, .2, .2))

def main():
    clear_scene()
    build_dump_truck()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.14, .13, .12))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "fire_engine_truck",
        "prompts": [
            "Build a detailed red fire engine ladder truck with boxy rescue cab, side lockers, glowing lightbar, and turntable aluminum ladder in Blender",
            "Create a 3D emergency red fire truck with extendable roof ladder in Blender",
        ],
        "code": """def build_fire_truck():
    cab = add_box("Fire_Cab", loc=(0, -1.34, .92), scale=(1.72, 1.12, 1.14))
    add_bevel(cab, width=.06, segments=3)
    set_procedural_material(cab, preset="car_paint", color=(.78, .04, .05))
    body = add_box("Locker_Body", loc=(0, .54, .92), scale=(1.76, 2.52, 1.12))
    add_bevel(body, width=.04, segments=2)
    set_procedural_material(body, preset="car_paint", color=(.78, .04, .05))
    set_procedural_material(add_box("Windshield", loc=(0, -1.90, 1.06), scale=(1.54, .08, .44)), preset="glass")
    set_procedural_material(add_box("Bumper", loc=(0, -1.94, .38), scale=(1.82, .22, .20)), preset="chrome")
    for sx in (-.45, .45):
        col = (1, .1, .08) if sx < 0 else (.12, .45, 1)
        set_procedural_material(add_box(f"Siren_{sx}", loc=(sx, -1.42, 1.54), scale=(.44, .22, .12)), preset="emissive_neon", color=col, emission=6)
        set_procedural_material(add_box(f"HL_{sx}", loc=(sx * 1.45, -1.92, .62), scale=(.22, .08, .12)), preset="emissive_neon", color=(1, .98, .88), emission=5)
    set_procedural_material(add_cylinder("Turntable", loc=(0, .82, 1.54), radius=.36, depth=.16), preset="steel")
    for sx in (-.20, .20):
        add_strut(f"L_Rail_{sx}", p0=(sx, .86, 1.62), p1=(sx, -1.56, 2.08), r0=.032, r1=.028, material_preset="chrome")
    for k in range(7):
        t = k / 6.0
        add_strut(f"Rung_{k}", p0=(-.20, .80 - t * 2.26, 1.63 + t * .42), p1=(.20, .80 - t * 2.26, 1.63 + t * .42), r0=.016, r1=.016, material_preset="steel")
    for sx, sd in ((-.84, -1), (.84, 1)):
        for wy in (-1.22, 1.02):
            make_wheel_assembly(f"W_{sd}_{wy}", loc=(sx, wy, .36), radius=.36, width=.24, spokes=6, axis="X", side=sd, rim_color=(.84, .86, .90), caliper_color=(.78, .04, .05))

def main():
    clear_scene()
    build_fire_truck()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "luxury_yacht",
        "prompts": [
            "Build a sleek luxury motor yacht on a display cradle with sculpted white V-hull, teak aft deck, tinted cabin glass, and radar arch in Blender",
            "Create a 3D modern luxury cruiser yacht on wooden boat cradle in Blender",
        ],
        "code": """def build_yacht():
    for cy in (-1.0, .9):
        set_procedural_material(add_box(f"Cradle_{cy}", loc=(0, cy, .12), scale=(1.1, .16, .24)), preset="walnut")
    st = [(-2.4, .08, .44, .82), (-1.4, .56, .24, .80), (0, .82, .20, .78), (1.3, .80, .22, .76), (2.25, .66, .28, .74)]
    secs = [[(0, y, zb), (hw, y, (zb + zt) * .55), (hw * .9, y, zt), (0, y, zt), (-hw * .9, y, zt), (-hw, y, (zb + zt) * .55)] for y, hw, zb, zt in st]
    hull = make_loft("Yacht_Hull", sections=secs, material_preset="car_paint", color=(.92, .93, .95))
    add_crease_edges(hull, angle_deg=32, crease=.85)
    add_subsurf(hull, levels=1)
    set_procedural_material(add_box("Teak_Deck", loc=(0, .45, .77), scale=(1.28, 2.8, .04)), preset="oak")
    cabin = add_box("Superstructure", loc=(0, .12, 1.02), scale=(1.12, 1.95, .44))
    add_bevel(cabin, width=.06, segments=3)
    set_procedural_material(cabin, preset="porcelain")
    set_procedural_material(add_box("Wrap_Glass", loc=(0, -.04, 1.04), scale=(1.16, 1.72, .22)), preset="glass")
    set_procedural_material(add_box("Flybridge", loc=(0, .42, 1.28), scale=(.94, 1.25, .12)), preset="porcelain")
    make_tube_along_curve("Radar_Arch", points=[(-.46, .75, 1.28), (-.36, .88, 1.74), (.36, .88, 1.74), (.46, .75, 1.28)], radius=.04, material_preset="porcelain")
    set_procedural_material(add_cylinder("Radar", loc=(0, .88, 1.80), radius=.14, depth=.08), preset="porcelain")

def main():
    clear_scene()
    build_yacht()
    add_cyclorama_backdrop(width=18, depth=18, height=8, color=(.10, .14, .19))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    # --- ORGANIC CREATURES (+5) ---
    {
        "id": "perched_eagle",
        "prompts": [
            "Sculpt a majestic perched bald eagle with dark feathered body, white head, hooked gold beak, folded wings, and wooden branch base in Blender",
            "Create a 3D perched bald eagle bird of prey on a gnarled wood perch in Blender",
        ],
        "code": """def build_eagle():
    make_lathe("Rock_Base", profile_rz=[(0, 0), (.48, 0), (.42, .12), (.26, .20), (0, .20)], segments=24, material_preset="stone")
    add_strut("Branch_Post", p0=(0, .06, .18), p1=(0, .02, .42), r0=.07, r1=.055, material_preset="bark")
    add_strut("Perch_Limb", p0=(-.52, -.02, .38), p1=(.52, .02, .46), r0=.05, r1=.06, material_preset="bark")
    blobs = [
        {"type": "CAPSULE", "p0": (0, .10, .48), "p1": (0, -.04, .92), "radius": .21},
        {"type": "BALL", "co": (0, -.05, .96), "radius": .14},
    ]
    make_metaball_organic("Eagle_Body", blobs=blobs, resolution=.025, smooth_iters=3, material_preset="feathers", color=(.16, .11, .08))
    head = add_sphere("White_Head", loc=(0, -.06, 1.02), radius=.14, scale=(.92, 1.05, 1.05))
    set_procedural_material(head, preset="feathers", color=(.94, .92, .88))
    set_procedural_material(add_cone("Beak", loc=(0, -.23, .99), radius1=.045, radius2=.008, depth=.13, rot=(math.radians(102), 0, 0)), preset="gold", color=(.92, .68, .12))
    for sx in (-1, 1):
        set_procedural_material(add_sphere(f"Wing_{sx}", loc=(sx * .20, .06, .66), radius=.22, scale=(.38, .92, 1.28), rot=(math.radians(16), sx * math.radians(-10), 0)), preset="feathers", color=(.14, .10, .07))
        set_procedural_material(add_sphere(f"Eye_{sx}", loc=(sx * .08, -.16, 1.05), radius=.025), preset="glossy_plastic", color=(.95, .75, .12))
        add_strut(f"Talon_{sx}", p0=(sx * .09, -.02, .46), p1=(sx * .09, -.05, .40), r0=.026, r1=.022, material_preset="gold")
    set_procedural_material(add_box("Tail_Fan", loc=(0, .24, .34), scale=(.22, .05, .34), rot=(math.radians(-38), 0, 0)), preset="feathers", color=(.92, .90, .86))

def main():
    clear_scene()
    build_eagle()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.12, .13, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "sitting_cat",
        "prompts": [
            "Sculpt a sleek sitting tabby cat with pointed ears, glossy green eyes, forelegs, paws, and curled upright tail in Blender",
            "Create a 3D seated cat figurine facing forward with upright ears and curved tail in Blender",
        ],
        "code": """def build_cat():
    blobs = [
        {"type": "ELLIPSOID", "co": (0, .08, .22), "radius": .22, "size_x": .9, "size_y": 1.15, "size_z": .98},
        {"type": "CAPSULE", "p0": (0, .04, .28), "p1": (0, -.04, .58), "radius": .14},
        {"type": "BALL", "co": (0, -.06, .68), "radius": .155},
        {"type": "ELLIPSOID", "co": (0, -.18, .64), "radius": .065, "size_x": 1.1, "size_y": 1.0, "size_z": .8},
    ]
    make_metaball_organic("Cat_Body", blobs=blobs, resolution=.022, smooth_iters=3, material_preset="fur_coat", color=(.62, .44, .28))
    set_procedural_material(add_sphere("Nose", loc=(0, -.24, .65), radius=.022), preset="glossy_plastic", color=(.88, .44, .48))
    for sx in (-1, 1):
        set_procedural_material(add_cone(f"Ear_{sx}", loc=(sx * .10, -.04, .85), radius1=.06, radius2=.008, depth=.16, rot=(math.radians(-10), sx * math.radians(-18), 0)), preset="fur_coat", color=(.52, .36, .22))
        set_procedural_material(add_sphere(f"Eye_{sx}", loc=(sx * .065, -.18, .70), radius=.026), preset="glossy_plastic", color=(.18, .72, .24))
        add_strut(f"Leg_{sx}", p0=(sx * .08, -.08, .40), p1=(sx * .09, -.15, .04), r0=.045, r1=.036, material_preset="fur_coat", color=(.62, .44, .28))
        set_procedural_material(add_sphere(f"Paw_{sx}", loc=(sx * .09, -.17, .04), radius=.048, scale=(.9, 1.2, .7)), preset="fur_coat", color=(.92, .88, .82))
    make_tube_along_curve("Cat_Tail", points=[(0, .24, .10), (.20, .34, .18), (.26, .26, .48), (.18, .20, .64)], radius=.038, radii=[.045, .04, .034, .026], material_preset="fur_coat", color=(.52, .36, .22))

def main():
    clear_scene()
    build_cat()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.14, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=55)
    frame_all()

main()""",
    },
    {
        "id": "african_elephant",
        "prompts": [
            "Sculpt a standing African elephant with curved trunk, twin ivory tusks, large flared ears, and four stout legs in Blender",
            "Create a 3D African elephant sculpture on rocky base in Blender",
        ],
        "code": """def build_elephant():
    blobs = [
        {"type": "ELLIPSOID", "co": (0, .10, .74), "radius": .38, "size_x": .82, "size_y": 1.38, "size_z": .92},
        {"type": "CAPSULE", "p0": (0, -.20, .76), "p1": (0, -.46, .84), "radius": .25},
        {"type": "BALL", "co": (0, -.52, .86), "radius": .24},
    ]
    make_metaball_organic("Elephant", blobs=blobs, resolution=.03, smooth_iters=3, material_preset="leather", color=(.34, .34, .36))
    for sx in (-.20, .20):
        for sy in (-.22, .42):
            add_strut(f"Leg_{sx}_{sy}", p0=(sx, sy, .66), p1=(sx, sy, .04), r0=.12, r1=.10, material_preset="leather", color=(.34, .34, .36))
            set_procedural_material(add_cylinder(f"Foot_{sx}_{sy}", loc=(sx, sy, .04), radius=.11, depth=.08), preset="leather", color=(.28, .28, .30))
        set_procedural_material(add_sphere(f"Ear_{sx}", loc=(sx * 1.9, -.42, .88), radius=.28, scale=(.18, 1.0, 1.18), rot=(0, 0, sx * math.radians(-28))), preset="leather", color=(.30, .30, .32))
        make_tube_along_curve(f"Tusk_{sx}", points=[(sx * .55, -.64, .74), (sx * .68, -.94, .68), (sx * .62, -1.10, .86)], radius=.032, radii=[.036, .026, .01], material_preset="porcelain")
        set_procedural_material(add_sphere(f"Eye_{sx}", loc=(sx * .85, -.64, .92), radius=.028), preset="glossy_plastic", color=(.04, .04, .05))
    make_tube_along_curve("Trunk", points=[(0, -.70, .80), (0, -.84, .56), (0, -.80, .34), (0, -.96, .30)], radius=.07, radii=[.10, .07, .048, .036], material_preset="leather", color=(.34, .34, .36))
    make_tube_along_curve("Tail", points=[(0, .60, .74), (0, .68, .48), (0, .68, .34)], radius=.02, material_preset="leather", color=(.28, .28, .30))

def main():
    clear_scene()
    build_elephant()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .13, .12))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "sea_turtle",
        "prompts": [
            "Sculpt a sea turtle gliding over sandy seafloor with domed patterned carapace, sculpted head, and four paddle flippers in Blender",
            "Create a 3D green sea turtle sculpture on a sandy seabed plinth in Blender",
        ],
        "code": """def build_turtle():
    make_lathe("Sand_Plinth", profile_rz=[(0, 0), (.85, 0), (.80, .08), (0, .09)], segments=32, material_preset="sand")
    add_strut("MountPin", p0=(0, 0, .08), p1=(0, 0, .28), r0=.04, r1=.035, material_preset="steel")
    shell = add_sphere("Carapace", loc=(0, .04, .36), radius=.44, scale=(.86, 1.18, .48))
    add_bevel(shell, width=.015, segments=2)
    set_procedural_material(shell, preset="scales", color=(.16, .34, .18))
    belly = add_sphere("Plastron", loc=(0, .04, .28), radius=.38, scale=(.82, 1.12, .22))
    set_procedural_material(belly, preset="oak", color=(.68, .58, .34))
    blobs = [
        {"type": "CAPSULE", "p0": (0, -.32, .34), "p1": (0, -.52, .38), "radius": .09},
        {"type": "BALL", "co": (0, -.58, .39), "radius": .115},
    ]
    make_metaball_organic("Head_Neck", blobs=blobs, resolution=.02, smooth_iters=3, material_preset="scales", color=(.20, .38, .20))
    for sx in (-1, 1):
        set_procedural_material(add_sphere(f"Eye_{sx}", loc=(sx * .07, -.65, .42), radius=.022), preset="glossy_plastic", color=(.03, .03, .04))
        set_procedural_material(add_sphere(f"FFlip_{sx}", loc=(sx * .52, -.22, .32), radius=.30, scale=(1.15, .42, .12), rot=(0, sx * math.radians(10), sx * math.radians(-26))), preset="scales", color=(.22, .40, .22))
        set_procedural_material(add_sphere(f"RFlip_{sx}", loc=(sx * .34, .48, .28), radius=.18, scale=(.62, 1.05, .10), rot=(0, 0, sx * math.radians(24))), preset="scales", color=(.20, .38, .20))

def main():
    clear_scene()
    build_turtle()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.09, .15, .20))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "stag_deer",
        "prompts": [
            "Sculpt a proud standing forest stag deer with muscular neck, four slender legs, and branching antlers in Blender",
            "Create a 3D standing buck deer with antlers on mossy ground in Blender",
        ],
        "code": """def build_stag():
    make_lathe("Moss_Mound", profile_rz=[(0, 0), (.78, 0), (.72, .08), (0, .09)], segments=28, material_preset="moss")
    blobs = [
        {"type": "ELLIPSOID", "co": (0, .08, .66), "radius": .24, "size_x": .72, "size_y": 1.65, "size_z": .88},
        {"type": "CAPSULE", "p0": (0, -.24, .70), "p1": (0, -.42, 1.08), "radius": .12},
        {"type": "BALL", "co": (0, -.46, 1.14), "radius": .12},
        {"type": "ELLIPSOID", "co": (0, -.58, 1.11), "radius": .06, "size_x": .75, "size_y": 1.4, "size_z": .75},
    ]
    make_metaball_organic("Stag_Body", blobs=blobs, resolution=.024, smooth_iters=3, material_preset="fur_coat", color=(.48, .28, .14))
    set_procedural_material(add_sphere("Nose", loc=(0, -.67, 1.11), radius=.024), preset="rubber")
    for sx in (-.12, .12):
        for sy in (-.22, .36):
            add_strut(f"Leg_{sx}_{sy}", p0=(sx, sy, .60), p1=(sx, sy, .08), r0=.042, r1=.024, material_preset="fur_coat", color=(.44, .25, .12))
    for sx in (-1, 1):
        set_procedural_material(add_cone(f"Ear_{sx}", loc=(sx * .11, -.40, 1.24), radius1=.04, radius2=.008, depth=.14, rot=(math.radians(20), sx * math.radians(48), 0)), preset="fur_coat", color=(.48, .28, .14))
        set_procedural_material(add_sphere(f"Eye_{sx}", loc=(sx * .065, -.54, 1.17), radius=.02), preset="glossy_plastic", color=(.04, .03, .02))
        make_tube_along_curve(f"Antler_{sx}", points=[(sx * .06, -.44, 1.22), (sx * .22, -.42, 1.44), (sx * .28, -.36, 1.66)], radius=.02, radii=[.024, .016, .008], material_preset="oak")
        add_strut(f"Tine_{sx}", p0=(sx * .22, -.42, 1.44), p1=(sx * .16, -.58, 1.56), r0=.014, r1=.005, material_preset="oak")

def main():
    clear_scene()
    build_stag()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.12, .15, .14))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    # --- INSTRUMENTS & FURNITURE (+4) ---
    {
        "id": "upright_piano",
        "prompts": [
            "Build a polished mahogany upright piano with white and black keyboard, music desk, brass pedals, and padded bench in Blender",
            "Create a 3D classic upright console piano with bench and brass pedals in Blender",
        ],
        "code": """def build_upright_piano():
    body = add_box("Cabinet", loc=(0, .10, .64), scale=(1.52, .52, 1.24))
    add_bevel(body, width=.025, segments=3)
    set_procedural_material(body, preset="mahogany")
    kb = add_box("Keybed", loc=(0, -.26, .68), scale=(1.46, .34, .10))
    add_bevel(kb, width=.015, segments=2)
    set_procedural_material(kb, preset="mahogany")
    for sx in (-.64, .64):
        add_strut(f"Leg_{sx}", p0=(sx, -.36, .66), p1=(sx, -.36, 0), r0=.045, r1=.032, material_preset="mahogany")
        add_strut(f"Toe_{sx}", p0=(sx, .10, .06), p1=(sx, -.36, .06), r0=.05, r1=.04, material_preset="mahogany")
    set_procedural_material(add_box("White_Keys", loc=(0, -.28, .74), scale=(1.32, .22, .03)), preset="porcelain")
    for k in range(14):
        if k % 7 not in (2, 6):
            set_procedural_material(add_box(f"BK_{k}", loc=(-.58 + k * .09, -.23, .76), scale=(.038, .13, .03)), preset="glossy_plastic", color=(.03, .03, .04))
    for px in (-.10, 0, .10):
        add_strut(f"Pedal_{px}", p0=(px, -.14, .06), p1=(px, -.26, .04), r0=.018, r1=.014, material_preset="brass")
    set_procedural_material(add_box("Bench_Seat", loc=(0, -.76, .48), scale=(.76, .34, .08)), preset="leather")
    for sx in (-.32, .32):
        for sy in (-.88, -.64):
            add_strut(f"BLeg_{sx}_{sy}", p0=(sx, sy, .46), p1=(sx, sy, 0), r0=.025, r1=.018, material_preset="mahogany")

def main():
    clear_scene()
    build_upright_piano()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .13, .12))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "concert_cello",
        "prompts": [
            "Build a glossy wooden concert cello on an upright display stand with curved figure-8 soundbox, scroll neck, strings, and bow in Blender",
            "Create a 3D spruce-and-maple concert cello stringed instrument on a stand in Blender",
        ],
        "code": """def build_cello():
    make_lathe("Display_Stand", profile_rz=[(0, 0), (.38, 0), (.36, .06), (.08, .10), (0, .10)], segments=36, material_preset="anodized_metal")
    add_strut("Endpin", p0=(0, 0, .08), p1=(0, 0, .40), r0=.016, r1=.014, material_preset="chrome")
    blobs = [
        {"type": "ELLIPSOID", "co": (0, 0, .64), "radius": .28, "size_x": 1.0, "size_y": .34, "size_z": .88},
        {"type": "ELLIPSOID", "co": (0, 0, 1.00), "radius": .22, "size_x": .96, "size_y": .34, "size_z": .82},
    ]
    make_metaball_organic("Cello_Body", blobs=blobs, resolution=.022, smooth_iters=3, material_preset="mahogany", color=(.44, .16, .04))
    add_strut("Neck", p0=(0, -.03, 1.16), p1=(0, -.04, 1.62), r0=.032, r1=.024, material_preset="maple")
    set_procedural_material(add_box("Fingerboard", loc=(0, -.09, 1.24), scale=(.06, .025, .64)), preset="glossy_plastic", color=(.03, .03, .04))
    set_procedural_material(add_box("Bridge", loc=(0, -.10, .74), scale=(.12, .02, .06)), preset="oak")
    make_tube_along_curve("Scroll", points=[(0, -.04, 1.60), (0, -.08, 1.72), (0, -.02, 1.76), (0, -.05, 1.70)], radius=.026, material_preset="mahogany")
    for sx in (-.018, -.006, .006, .018):
        add_strut(f"Str_{sx}", p0=(sx, -.10, .48), p1=(sx * .6, -.10, 1.62), r0=.003, r1=.003, material_preset="steel")
        set_procedural_material(add_cylinder(f"Peg_{sx}", loc=((.05 if sx > 0 else -.05), -.04, 1.64 + sx * 1.4), radius=.012, depth=.07, rot=(0, math.radians(90), 0)), preset="ebony" if False else "glossy_plastic", color=(.03, .03, .04))
    add_strut("Bow", p0=(.18, -.14, .46), p1=(.22, -.14, 1.38), r0=.008, r1=.006, material_preset="oak")

def main():
    clear_scene()
    build_cello()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .13, .12))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "wingback_armchair",
        "prompts": [
            "Build a tufted velvet mid-century wingback armchair with curved armrests, high winged backrest, and walnut tapered legs in Blender",
            "Create a 3D dark teal velvet wingback reading armchair on walnut legs in Blender",
        ],
        "code": """def build_armchair():
    for sx in (-.34, .34):
        for sy in (-.32, .32):
            add_strut(f"Leg_{sx}_{sy}", p0=(sx * .9, sy * .9, .32), p1=(sx, sy, 0), r0=.035, r1=.02, material_preset="walnut")
    frame = add_box("Seat_Base", loc=(0, 0, .36), scale=(.84, .82, .16))
    add_bevel(frame, width=.04, segments=3)
    set_procedural_material(frame, preset="velvet", color=(.08, .28, .32))
    cush = add_box("Cushion", loc=(0, -.02, .48), scale=(.66, .68, .14))
    add_bevel(cush, width=.05, segments=3)
    set_procedural_material(cush, preset="velvet", color=(.10, .34, .38))
    back = add_box("Backrest", loc=(0, .34, .82), scale=(.80, .16, .82), rot=(math.radians(8), 0, 0))
    add_bevel(back, width=.05, segments=3)
    set_procedural_material(back, preset="velvet", color=(.08, .28, .32))
    for sx in (-1, 1):
        arm = add_box(f"Arm_{sx}", loc=(sx * .38, .02, .56), scale=(.14, .78, .30))
        add_bevel(arm, width=.05, segments=3)
        set_procedural_material(arm, preset="velvet", color=(.08, .28, .32))
        wing = add_box(f"Wing_{sx}", loc=(sx * .38, .24, .96), scale=(.12, .30, .48), rot=(0, 0, sx * math.radians(-16)))
        add_bevel(wing, width=.04, segments=3)
        set_procedural_material(wing, preset="velvet", color=(.08, .28, .32))

def main():
    clear_scene()
    build_armchair()
    add_cyclorama_backdrop(width=10, depth=10, height=5, color=(.15, .14, .13))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "grandfather_clock",
        "prompts": [
            "Build an ornate tall mahogany grandfather floor clock with brass pendulum, porcelain dial face, glass door, and scrolled hood in Blender",
            "Create a 3D antique tall wooden grandfather longcase clock in Blender",
        ],
        "code": """def build_grandfather_clock():
    base = add_box("Base_Plinth", loc=(0, 0, .24), scale=(.72, .46, .48))
    add_bevel(base, width=.03, segments=3)
    set_procedural_material(base, preset="mahogany")
    waist = add_box("Waist", loc=(0, 0, .98), scale=(.56, .38, 1.04))
    add_bevel(waist, width=.02, segments=2)
    set_procedural_material(waist, preset="mahogany")
    set_procedural_material(add_box("Door_Glass", loc=(0, -.19, .98), scale=(.38, .02, .84)), preset="glass")
    add_strut("Pendulum_Rod", p0=(0, -.12, 1.46), p1=(0, -.12, .72), r0=.01, r1=.01, material_preset="brass")
    set_procedural_material(add_cylinder("Pendulum_Bob", loc=(0, -.12, .72), radius=.11, depth=.03, rot=(math.radians(90), 0, 0)), preset="gold")
    hood = add_box("Clock_Hood", loc=(0, 0, 1.78), scale=(.66, .44, .56))
    add_bevel(hood, width=.03, segments=3)
    set_procedural_material(hood, preset="mahogany")
    set_procedural_material(add_torus("Bezel", loc=(0, -.22, 1.78), major_radius=.20, minor_radius=.02, rot=(math.radians(90), 0, 0)), preset="brass")
    set_procedural_material(add_cylinder("Dial", loc=(0, -.20, 1.78), radius=.19, depth=.03, rot=(math.radians(90), 0, 0)), preset="porcelain")
    add_strut("H_Hand", p0=(0, -.23, 1.78), p1=(.07, -.23, 1.84), r0=.008, r1=.004, material_preset="anodized_metal")
    add_strut("M_Hand", p0=(0, -.23, 1.78), p1=(-.04, -.23, 1.92), r0=.006, r1=.003, material_preset="anodized_metal")
    make_lathe("Finial", profile_rz=[(0, 2.04), (.06, 2.06), (.02, 2.18), (.05, 2.24), (0, 2.30)], segments=24, material_preset="brass")

def main():
    clear_scene()
    build_grandfather_clock()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .13, .12))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    # --- MEDIEVAL SIEGE & PROPS (+2) ---
    {
        "id": "medieval_catapult_mangonel",
        "prompts": [
            "Build a heavy medieval timber mangonel siege catapult on four spoked wooden wheels with torsion arm, throwing cup, and stone payload in Blender",
            "Create a 3D oak and iron medieval wheeled siege catapult with stone projectile in Blender",
        ],
        "code": """def build_mangonel():
    for sx in (-.46, .46):
        set_procedural_material(add_box(f"Rail_{sx}", loc=(sx, 0, .28), scale=(.14, 1.9, .14)), preset="oak")
        make_wheel_assembly(f"Wheel_{sx}_F", loc=(sx * 1.24, -.64, .28), radius=.28, width=.12, spokes=6, axis="X", side=(-1 if sx < 0 else 1), rim_color=(.34, .20, .09), caliper_color=(.24, .24, .26))
        make_wheel_assembly(f"Wheel_{sx}_R", loc=(sx * 1.24, .64, .28), radius=.28, width=.12, spokes=6, axis="X", side=(-1 if sx < 0 else 1), rim_color=(.34, .20, .09), caliper_color=(.24, .24, .26))
        add_strut(f"Up_{sx}", p0=(sx, -.12, .32), p1=(sx, -.12, 1.02), r0=.065, r1=.06, material_preset="oak")
        add_strut(f"Brace_{sx}", p0=(sx, .52, .32), p1=(sx, -.12, .96), r0=.05, r1=.05, material_preset="oak")
    add_strut("Crossbar", p0=(-.52, -.12, .96), p1=(.52, -.12, .96), r0=.07, r1=.07, material_preset="oak")
    set_procedural_material(add_cylinder("Torsion_Drum", loc=(0, -.12, .34), radius=.10, depth=.96, rot=(0, math.radians(90), 0)), preset="paper", color=(.62, .52, .36))
    add_strut("Arm", p0=(0, -.12, .34), p1=(0, .62, 1.24), r0=.055, r1=.04, material_preset="walnut")
    make_lathe("Spoon", profile_rz=[(0, 0), (.18, .04), (.22, .16), (.18, .16), (0, .04)], loc=(0, .66, 1.22), rot=(math.radians(38), 0, 0), segments=28, material_preset="iron")
    set_procedural_material(add_sphere("Boulder", loc=(0, .64, 1.32), radius=.14), preset="stone")

def main():
    clear_scene()
    build_mangonel()
    add_cyclorama_backdrop(width=14, depth=14, height=6, color=(.15, .14, .12))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=48)
    frame_all()

main()""",
    },
    {
        "id": "naval_cannon_carriage",
        "prompts": [
            "Build an antique bronze naval ship cannon mounted on a stepped oak truck carriage with iron wheels and stacked cannonballs on wooden decking in Blender",
            "Create a 3D historical bronze naval cannon on wooden carriage with cannonballs in Blender",
        ],
        "code": """def build_cannon():
    deck = add_box("Ship_Deck", loc=(0, 0, .04), scale=(2.2, 2.4, .08))
    add_bevel(deck, width=.02, segments=2)
    set_procedural_material(deck, preset="oak")
    for sx in (-.28, .28):
        side = add_box(f"Cheek_{sx}", loc=(sx, .12, .36), scale=(.10, 1.05, .36))
        add_bevel(side, width=.02, segments=2)
        set_procedural_material(side, preset="walnut")
        for wy in (-.28, .48):
            set_procedural_material(add_cylinder(f"TruckW_{sx}_{wy}", loc=(sx * 1.45, wy, .20), radius=.14, depth=.08, rot=(0, math.radians(90), 0)), preset="iron")
    make_lathe("Bronze_Barrel", profile_rz=[(0, -.08), (.07, 0), (.17, .06), (.18, .48), (.13, 1.15), (.16, 1.25), (.11, 1.25)], loc=(0, .42, .56), rot=(math.radians(90), 0, 0), segments=36, material_preset="bronze")
    add_strut("Trunnion", p0=(-.35, .10, .54), p1=(.35, .10, .54), r0=.045, r1=.045, material_preset="bronze")
    for sx, sy, sz in ((-.58, -.35, .17), (-.76, -.35, .17), (-.67, -.20, .17), (-.67, -.30, .30)):
        set_procedural_material(add_sphere(f"Ball_{sx}_{sy}_{sz}", loc=(sx, sy, sz), radius=.095), preset="iron")

def main():
    clear_scene()
    build_cannon()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.14, .13, .12))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    # --- ROUND 4 TARGETED MASTERPIECES (+6) ---
    {
        "id": "mining_exosuit",
        "prompts": [
            "Build an industrial bipedal mining exosuit mech robot on a steel baseplate with articulated legs, armored cockpit, claw arms, and floodlights in Blender",
            "Create a 3D heavy yellow industrial bipedal loader mech robot standing on metal platform in Blender",
        ],
        "code": """def build_exosuit():
    pad = add_box("Base_Plate", loc=(0, 0, .06), scale=(1.5, 1.3, .12))
    add_bevel(pad, width=.025, segments=2)
    set_procedural_material(pad, preset="steel")
    for sx in (-.34, .34):
        foot = add_box(f"Boot_{sx}", loc=(sx, -.04, .18), scale=(.26, .42, .16))
        add_bevel(foot, width=.02, segments=2)
        set_procedural_material(foot, preset="anodized_metal")
        add_strut(f"Shin_{sx}", p0=(sx, .02, .22), p1=(sx, -.06, .66), r0=.09, r1=.10, material_preset="car_paint", color=(.88, .58, .06))
        set_procedural_material(add_sphere(f"Knee_{sx}", loc=(sx, -.06, .66), radius=.11), preset="titanium")
        add_strut(f"Thigh_{sx}", p0=(sx, -.06, .66), p1=(sx * .85, 0, 1.08), r0=.10, r1=.12, material_preset="anodized_metal")
    pelvis = add_box("Pelvis", loc=(0, 0, 1.10), scale=(.76, .44, .22))
    add_bevel(pelvis, width=.03, segments=2)
    set_procedural_material(pelvis, preset="iron")
    torso = add_box("Torso", loc=(0, 0, 1.48), scale=(.84, .62, .58))
    add_bevel(torso, width=.05, segments=3)
    set_procedural_material(torso, preset="car_paint", color=(.88, .58, .06))
    set_procedural_material(add_box("Visor", loc=(0, -.30, 1.54), scale=(.48, .12, .24)), preset="emissive_neon", color=(1, .84, .35), emission=3.5)
    for sx in (-.52, .52):
        add_strut(f"Shoulder_{sx}", p0=(sx * .7, 0, 1.62), p1=(sx, 0, 1.62), r0=.08, r1=.08, material_preset="titanium")
        add_strut(f"UpperArm_{sx}", p0=(sx, 0, 1.62), p1=(sx * 1.08, -.16, 1.24), r0=.07, r1=.06, material_preset="car_paint", color=(.88, .58, .06))
        add_strut(f"ForeArm_{sx}", p0=(sx * 1.08, -.16, 1.24), p1=(sx * .95, -.42, 1.08), r0=.06, r1=.05, material_preset="steel")

def main():
    clear_scene()
    build_exosuit()
    add_cyclorama_backdrop(width=14, depth=14, height=7, color=(.12, .13, .15))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "armored_sentinel_bot",
        "prompts": [
            "Build an armored bipedal combat sentinel robot on a concrete pad with double-jointed legs, twin shoulder missile pods, and visor in Blender",
            "Create a 3D dark steel bipedal tactical robot with twin shoulder pods on a baseplate in Blender",
        ],
        "code": """def build_sentinel():
    base = add_cylinder("Ground_Pad", loc=(0, 0, .06), radius=.92, depth=.12, vertices=8)
    add_bevel(base, width=.02, segments=2)
    set_procedural_material(base, preset="concrete")
    for sx in (-.32, .32):
        foot = add_box(f"Foot_{sx}", loc=(sx, -.02, .18), scale=(.24, .38, .14))
        add_bevel(foot, width=.02, segments=2)
        set_procedural_material(foot, preset="steel")
        add_strut(f"LegL_{sx}", p0=(sx, .02, .22), p1=(sx, .08, .66), r0=.085, r1=.095, material_preset="anodized_metal")
        add_strut(f"LegU_{sx}", p0=(sx, .08, .66), p1=(sx * .82, -.04, 1.08), r0=.095, r1=.11, material_preset="steel")
    hip = add_box("Hip_Block", loc=(0, -.02, 1.12), scale=(.72, .42, .22))
    add_bevel(hip, width=.03, segments=2)
    set_procedural_material(hip, preset="anodized_metal")
    st = [(0, .44, 1.20, 1.72), (-.26, .48, 1.24, 1.76), (-.42, .36, 1.28, 1.70)]
    hull = add_box("Armored_Hull", loc=(0, -.06, 1.48), scale=(.78, .68, .54))
    add_crease_edges(hull, angle_deg=32, crease=.85)
    add_subsurf(hull, levels=1)
    set_procedural_material(hull, preset="anodized_metal", color=(.18, .22, .26))
    set_procedural_material(add_box("Optic_Strip", loc=(0, -.40, 1.54), scale=(.42, .08, .10)), preset="emissive_neon", color=(.15, .86, 1), emission=5)
    for sx in (-.48, .48):
        add_strut(f"PodArm_{sx}", p0=(sx * .65, 0, 1.70), p1=(sx, 0, 1.82), r0=.05, r1=.05, material_preset="titanium")
        pod = add_box(f"Pod_{sx}", loc=(sx, -.08, 1.86), scale=(.26, .48, .24))
        add_bevel(pod, width=.02, segments=2)
        set_procedural_material(pod, preset="steel")
        make_lathe(f"Barrel_{sx}", profile_rz=[(.04, 0), (.04, .34), (.03, .38)], loc=(sx, -.32, 1.86), rot=(math.radians(90), 0, 0), segments=20, material_preset="titanium")

def main():
    clear_scene()
    build_sentinel()
    add_cyclorama_backdrop(width=14, depth=14, height=7, color=(.11, .12, .15))
    add_studio_lighting(style="dramatic")
    auto_frame_camera(padding=1.45, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "stone_bell_belfry",
        "prompts": [
            "Build a Romanesque stone bell tower belfry facade with twin spires, arched recessed portal, circular rose window, and steep pitched roof in Blender",
            "Create a 3D carved stone cathedral belfry facade with twin towers and rose window in Blender",
        ],
        "code": """def build_belfry():
    plinth = add_box("Stone_Plinth", loc=(0, 0, .09), scale=(3.4, 2.2, .18))
    add_bevel(plinth, width=.02, segments=2)
    set_procedural_material(plinth, preset="stone", color=(.34, .33, .31))
    hall = add_box("Center_Facade", loc=(0, .1, 1.08), scale=(1.7, 1.35, 1.84))
    add_bevel(hall, width=.03, segments=2)
    set_procedural_material(hall, preset="stone")
    arch = add_cylinder("PortalCut", loc=(0, -.36, .62), radius=.44, depth=.80, rot=(math.radians(90), 0, 0))
    bool_op(hall, arch, operation="DIFFERENCE", apply_mod=True)
    set_procedural_material(add_box("Oak_Doors", loc=(0, -.36, .62), scale=(.74, .12, .94)), preset="walnut")
    set_procedural_material(add_torus("Rose_Frame", loc=(0, -.58, 1.48), major_radius=.28, minor_radius=.03, rot=(math.radians(90), 0, 0)), preset="stone")
    set_procedural_material(add_cylinder("Rose_Glass", loc=(0, -.56, 1.48), radius=.26, depth=.04, rot=(math.radians(90), 0, 0)), preset="emissive_neon", color=(.95, .62, .22), emission=3)
    pts = [(-.88, 1.98), (0, 2.65), (.88, 1.98)]
    make_extruded_profile("Pitched_Roof", points_xy=pts, depth=1.35, loc=(0, .78, 0), rot=(math.radians(90), 0, 0), bevel_width=.02, bevel_segments=2, material_preset="anodized_metal", color=(.16, .19, .24))
    for sx in (-1.05, 1.05):
        make_lathe(f"Belfry_{sx}", profile_rz=[(0, .16), (.48, .16), (.44, 2.35), (.52, 2.45), (0, 2.45)], loc=(sx, 0, 0), segments=8, material_preset="stone")
        set_procedural_material(add_cone(f"Spire_{sx}", loc=(sx, 0, 2.98), radius1=.54, radius2=.02, depth=1.10, vertices=8), preset="copper", color=(.22, .45, .36))

def main():
    clear_scene()
    build_belfry()
    add_cyclorama_backdrop(width=18, depth=18, height=9, color=(.16, .19, .24))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=45)
    frame_all()

main()""",
    },
    {
        "id": "offroad_rescue_rig",
        "prompts": [
            "Build a rugged 6x6 overland rescue truck with sculpted cab, roof cargo rack, front bullbar, spare tire, and alloy wheels in Blender",
            "Create a 3D olive-and-steel overland rescue rig truck with cargo rack and bullbar in Blender",
        ],
        "code": """def build_rescue_rig():
    st = [(-2.0, .76, .34, .82), (-1.4, .92, .32, 1.38), (-.2, .94, .32, 1.44), (1.9, .90, .36, 1.40)]
    secs = [[(0, y, zb), (hw, y, zb + .15), (hw * .82, y, zt), (0, y, zt), (-hw * .82, y, zt), (-hw, y, zb + .15)] for y, hw, zb, zt in st]
    hull = make_loft("Rig_Body", sections=secs, material_preset="car_paint", color=(.20, .32, .22))
    add_crease_edges(hull, angle_deg=32, crease=.85)
    add_subsurf(hull, levels=1)
    set_procedural_material(add_box("Windshield", loc=(0, -1.35, 1.18), scale=(1.42, .16, .32), rot=(math.radians(24), 0, 0)), preset="glass")
    set_procedural_material(add_box("Bumper", loc=(0, -2.02, .44), scale=(1.76, .22, .20)), preset="steel")
    make_tube_along_curve("Bullbar", points=[(-.72, -2.06, .48), (-.62, -2.20, .82), (.62, -2.20, .82), (.72, -2.06, .48)], radius=.035, material_preset="steel")
    set_procedural_material(add_box("Cargo_Rack", loc=(0, .45, 1.48), scale=(1.52, 2.2, .08)), preset="anodized_metal")
    for sx in (-.68, .68):
        for sy in (-.55, .45, 1.45):
            add_strut(f"RackPost_{sx}_{sy}", p0=(sx, sy, 1.38), p1=(sx, sy, 1.48), r0=.025, r1=.025, material_preset="steel")
    make_wheel_assembly("Spare_Tire", loc=(0, 1.98, .92), radius=.36, width=.24, spokes=5, axis="Y", side=1, rim_color=(.24, .26, .24), caliper_color=(.8, .3, .1))
    for sx, sd in ((-.90, -1), (.90, 1)):
        for wy in (-1.34, .20, 1.38):
            make_wheel_assembly(f"W_{sd}_{wy}", loc=(sx, wy, .40), radius=.40, width=.28, spokes=6, axis="X", side=sd, rim_color=(.22, .24, .24), caliper_color=(.8, .3, .1))
        set_procedural_material(add_box(f"HL_{sx}", loc=(sx * .65, -2.00, .70), scale=(.22, .08, .12)), preset="emissive_neon", color=(1, .96, .84), emission=5)

def main():
    clear_scene()
    build_rescue_rig()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.14, .14, .16))
    add_studio_lighting(style="studio")
    auto_frame_camera(padding=1.4, lens=50)
    frame_all()

main()""",
    },
    {
        "id": "brass_orrery_clockwork",
        "prompts": [
            "Build an ornate steampunk brass solar orrery clockwork mechanism on a turned walnut plinth with exposed meshing gears and glowing sun core in Blender",
            "Create a 3D antique brass planetary clockwork gear assembly on walnut base in Blender",
        ],
        "code": """def build_orrery():
    make_lathe("Walnut_Plinth", profile_rz=[(0, 0), (.68, 0), (.64, .10), (.54, .16), (.56, .22), (0, .22)], segments=48, material_preset="walnut")
    add_strut("Center_Spindle", p0=(0, 0, .20), p1=(0, 0, .82), r0=.045, r1=.035, material_preset="brass")
    set_procedural_material(add_sphere("Sun_Orb", loc=(0, 0, .86), radius=.14), preset="emissive_neon", color=(1, .68, .15), emission=5)
    for k, (r, z, col) in enumerate(((.48, .28, "brass"), (.34, .34, "copper"), (.22, .40, "gold"))):
        set_procedural_material(add_cylinder(f"GearWheel_{k}", loc=(0, 0, z), radius=r, depth=.04, vertices=32), preset=col)
        set_procedural_material(add_torus(f"GearRim_{k}", loc=(0, 0, z + .02), major_radius=r, minor_radius=.02), preset="brass")
    for k, (ang, r, pr, z, pcol) in enumerate(((20, .34, .045, .64, "copper"), (140, .48, .06, .74, "ceramic_glaze"), (260, .60, .055, .82, "gold"))):
        rad = math.radians(ang)
        px, py = math.cos(rad) * r, math.sin(rad) * r
        add_strut(f"ArmH_{k}", p0=(0, 0, .42 + k * .04), p1=(px, py, .42 + k * .04), r0=.018, r1=.015, material_preset="brass")
        add_strut(f"ArmV_{k}", p0=(px, py, .42 + k * .04), p1=(px, py, z), r0=.015, r1=.012, material_preset="brass")
        set_procedural_material(add_sphere(f"Planet_{k}", loc=(px, py, z), radius=pr), preset=pcol)

def main():
    clear_scene()
    build_orrery()
    add_cyclorama_backdrop(width=12, depth=12, height=6, color=(.12, .12, .14))
    add_studio_lighting(style="warm_interior")
    auto_frame_camera(padding=1.45, lens=52)
    frame_all()

main()""",
    },
    {
        "id": "timber_siege_tower",
        "prompts": [
            "Build a medieval heavy oak timber siege engine frame with braced A-trusses, iron winch drum, counterweight chest, and sling beam on stone slabs in Blender",
            "Create a 3D historical oak-and-iron siege counterweight engine on rocky base in Blender",
        ],
        "code": """def build_siege_engine():
    slab = add_box("Stone_Pad", loc=(0, 0, .05), scale=(2.4, 3.0, .10))
    add_bevel(slab, width=.02, segments=2)
    set_procedural_material(slab, preset="stone")
    for sx in (-.68, .68):
        set_procedural_material(add_box(f"Sill_{sx}", loc=(sx, 0, .16), scale=(.16, 2.4, .14)), preset="oak")
        add_strut(f"Post_{sx}", p0=(sx, -.12, .20), p1=(sx * .65, -.12, 1.42), r0=.07, r1=.06, material_preset="oak")
        add_strut(f"ForeBrace_{sx}", p0=(sx, -.98, .20), p1=(sx * .68, -.12, 1.32), r0=.055, r1=.05, material_preset="oak")
        add_strut(f"AftBrace_{sx}", p0=(sx, .98, .20), p1=(sx * .68, -.12, 1.32), r0=.055, r1=.05, material_preset="oak")
    add_strut("Axle_Beam", p0=(-.54, -.12, 1.36), p1=(.54, -.12, 1.36), r0=.065, r1=.065, material_preset="iron")
    add_strut("Throw_Beam", p0=(0, -.58, 1.66), p1=(0, .96, .68), r0=.06, r1=.045, material_preset="walnut")
    add_strut("CW_Strap", p0=(0, -.56, 1.66), p1=(0, -.56, 1.04), r0=.03, r1=.03, material_preset="iron")
    cw = add_box("Counterweight_Box", loc=(0, -.56, .88), scale=(.56, .48, .44))
    add_bevel(cw, width=.025, segments=2)
    set_procedural_material(cw, preset="oak", color=(.28, .16, .08))
    make_tube_along_curve("Sling_Cord", points=[(0, .96, .68), (.10, 1.10, .42), (0, .86, .22)], radius=.022, material_preset="paper", color=(.65, .54, .38))
    set_procedural_material(add_sphere("Stone_Ammo", loc=(0, .86, .24), radius=.14), preset="stone")

def main():
    clear_scene()
    build_siege_engine()
    add_cyclorama_backdrop(width=16, depth=16, height=7, color=(.14, .14, .16))
    add_studio_lighting(style="daylight")
    auto_frame_camera(padding=1.45, lens=48)
    frame_all()

main()""",
    },
]


# ==============================================================================
# 28 Strictly Non-Eval Blueprint JSON Examples (all >=4 comps, >=5 checklist)
# ==============================================================================

BLUEPRINT_EXAMPLES: List[Tuple[str, Dict[str, Any]]] = [
    ("User Request: Build a metallic crimson mid-engine supercar in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.96, 4.5, 1.18], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Supercar_Body", "geometry_strategy": "make_loft + bool_op wheel arches + add_crease_edges + add_subsurf", "parent_or_ground": "above Z=0.14", "position_hint": "centered, front -Y", "material_preset": "car_paint", "color_rgb": [0.72, 0.03, 0.05]}, {"name": "Wheels", "geometry_strategy": "4x make_wheel_assembly", "parent_or_ground": "ground Z=0", "position_hint": "X=+-0.87, Y=+-1.36", "material_preset": "rubber", "color_rgb": [0.04, 0.04, 0.05]}, {"name": "Cabin_Glass", "geometry_strategy": "ellipsoid dome", "parent_or_ground": "on body", "position_hint": "(0,-0.05,0.82)", "material_preset": "glass", "color_rgb": [0.08, 0.1, 0.14]}, {"name": "Aero_Kit", "geometry_strategy": "splitter, diffuser, rear wing + add_strut pylons", "parent_or_ground": "front/rear", "position_hint": "Y=-2.05/+2.10", "material_preset": "carbon_fiber", "color_rgb": [0.06, 0.06, 0.07]}], "detail_plan": ["Carved wheel arches", "Sharp fender creases", "LED lights and twin exhausts"], "perfection_checklist": ["Front faces -Y", "All 4 wheels rest flush on Z=0", "Wing pylons connect rear deck to wing", "Zero floating parts", "All meshes use PBR materials"]}),
    ("User Request: Sculpt a stylized sitting fox with bushy curled tail in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "character_animal", "clear_first": True, "real_world_dimensions": [0.85, 0.9, 1.24], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Fox_Body", "geometry_strategy": "make_metaball_organic torso, neck, head, muzzle", "parent_or_ground": "ground Z=0", "position_hint": "front -Y", "material_preset": "fur_coat", "color_rgb": [0.76, 0.28, 0.06]}, {"name": "Forelegs_Paws", "geometry_strategy": "add_strut + paw spheres", "parent_or_ground": "Z=0", "position_hint": "X=+-0.09, Y=-0.14", "material_preset": "fur_coat", "color_rgb": [0.12, 0.08, 0.07]}, {"name": "Ears_Eyes_Nose", "geometry_strategy": "cones + glossy eye spheres", "parent_or_ground": "head", "position_hint": "facing -Y", "material_preset": "fur_coat", "color_rgb": [0.14, 0.09, 0.07]}, {"name": "Plush_Tail", "geometry_strategy": "make_tube_along_curve + white tip", "parent_or_ground": "Z=0.14", "position_hint": "curls +Y to -Y", "material_preset": "fur_coat", "color_rgb": [0.76, 0.28, 0.06]}], "detail_plan": ["Seamless metaball head/neck", "Cream ruff and tail tip"], "perfection_checklist": ["Faces -Y", "Body and paws grounded on Z=0", "Smooth tapered tail", "Contrasting chest ruff and ear interiors", "Zero floating sub-parts"]}),
    ("User Request: Build a medieval stone castle watchtower with battlements in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "architecture", "clear_first": True, "real_world_dimensions": [2.2, 2.2, 3.9], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Watchtower", "geometry_strategy": "make_lathe stone tower + bool_op arched gate", "parent_or_ground": "Z=0", "position_hint": "(0,0,0)", "material_preset": "stone", "color_rgb": [0.42, 0.41, 0.39]}, {"name": "Timber_Gate", "geometry_strategy": "beveled oak door + iron straps", "parent_or_ground": "inside -Y arch", "position_hint": "(0,-0.78,0.42)", "material_preset": "oak", "color_rgb": [0.36, 0.21, 0.09]}, {"name": "Battlements", "geometry_strategy": "10 radial beveled stone merlons", "parent_or_ground": "Z=2.75", "position_hint": "radius 0.91", "material_preset": "stone", "color_rgb": [0.42, 0.41, 0.39]}, {"name": "Slate_Roof", "geometry_strategy": "cone + brass finial", "parent_or_ground": "Z=2.75", "position_hint": "(0,0,3.3)", "material_preset": "anodized_metal", "color_rgb": [0.16, 0.2, 0.26]}], "detail_plan": ["Battered stone base", "Recessed bool_op gate"], "perfection_checklist": ["Tower grounded at Z=0", "Timber door faces -Y", "Zero floating merlons", "Slate roof sits flush on parapet", "Procedural stone/oak/metal PBR"]}),
    ("User Request: Build a retro rangefinder camera with glass lens in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [1.5, 0.85, 1.05], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Camera_Body", "geometry_strategy": "beveled leatherette body + brushed metal plates", "parent_or_ground": "Z=0", "position_hint": "lens -Y", "material_preset": "leather", "color_rgb": [0.09, 0.09, 0.1]}, {"name": "Lens_Barrel", "geometry_strategy": "make_lathe barrel + chrome ring + glass optic", "parent_or_ground": "front -Y", "position_hint": "(-0.08,-0.22,0.4)", "material_preset": "anodized_metal", "color_rgb": [0.16, 0.18, 0.22]}, {"name": "Top_Dials", "geometry_strategy": "3 chrome dials + brass shutter button", "parent_or_ground": "top plate", "position_hint": "Z=0.95", "material_preset": "chrome", "color_rgb": [0.88, 0.9, 0.92]}, {"name": "Viewfinder", "geometry_strategy": "recessed frame + glass", "parent_or_ground": "top plate", "position_hint": "(-0.38,-0.22,0.83)", "material_preset": "glass", "color_rgb": [0.85, 0.92, 0.98]}], "detail_plan": ["Leather vs metal contrast", "Stepped lens barrel"], "perfection_checklist": ["Lens points -Y", "Body rests flush on Z=0", "Top dials attached cleanly", "Glass optic inside barrel", "Leather/chrome/glass PBR"]}),
    ("User Request: Build an articulated industrial robotic arm in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [1.1, 1.6, 1.7], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Base_Turret", "geometry_strategy": "bolted plate + make_lathe turret", "parent_or_ground": "Z=0", "position_hint": "(0,0,0)", "material_preset": "iron", "color_rgb": [0.28, 0.3, 0.33]}, {"name": "Arm_Links", "geometry_strategy": "twin add_strut lower arms + elbow drum + forearm", "parent_or_ground": "Z=0.56", "position_hint": "reaches -Y", "material_preset": "car_paint", "color_rgb": [0.9, 0.44, 0.05]}, {"name": "Gripper", "geometry_strategy": "sphere wrist + 4x add_strut claws", "parent_or_ground": "forearm tip", "position_hint": "(0,-0.82,1.54)", "material_preset": "steel", "color_rgb": [0.65, 0.68, 0.72]}, {"name": "Hydraulic_Cable", "geometry_strategy": "make_tube_along_curve", "parent_or_ground": "turret to wrist", "position_hint": "side X=-0.2", "material_preset": "rubber", "color_rgb": [0.05, 0.05, 0.06]}], "detail_plan": ["Hex bolts", "Twin-spar arm", "Articulated claws"], "perfection_checklist": ["Base plate rests on Z=0", "Arm reaches toward -Y", "All shoulder/elbow joints connected", "Zero floating cables", "Painted orange/steel PBR"]}),
    ("User Request: Build a Formula 1 race car in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.9, 4.7, 1.0], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Monocoque", "geometry_strategy": "make_loft + add_crease_edges + add_subsurf", "parent_or_ground": "Z=0.09", "position_hint": "nose -Y", "material_preset": "car_paint", "color_rgb": [0.06, 0.18, 0.72]}, {"name": "Wings", "geometry_strategy": "carbon front/rear wings + endplates", "parent_or_ground": "nose/rear", "position_hint": "Y=-2.35/+2.25", "material_preset": "carbon_fiber", "color_rgb": [0.06, 0.06, 0.07]}, {"name": "Halo", "geometry_strategy": "make_tube_along_curve + center add_strut", "parent_or_ground": "cockpit", "position_hint": "Z=0.7", "material_preset": "titanium", "color_rgb": [0.55, 0.57, 0.6]}, {"name": "Wheels", "geometry_strategy": "4x make_wheel_assembly + add_strut wishbones", "parent_or_ground": "Z=0", "position_hint": "X=+-0.83", "material_preset": "rubber", "color_rgb": [0.04, 0.04, 0.05]}], "detail_plan": ["Titanium halo", "Double wishbone struts"], "perfection_checklist": ["Nose points -Y", "All 4 wheels touch Z=0", "Front/rear wings attached cleanly", "Wishbones connect hull to wheels", "Carbon/titanium/car_paint PBR"]}),
    ("User Request: Build a luxury mechanical wristwatch in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [1.3, 3.2, 0.35], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Watch_Case", "geometry_strategy": "make_lathe case + hollow chrome bezel + crown + lugs", "parent_or_ground": "Z=0", "position_hint": "(0,0,0)", "material_preset": "steel", "color_rgb": [0.65, 0.68, 0.72]}, {"name": "Dial_And_Hands", "geometry_strategy": "dial + 12 gold indices + hands + bezel", "parent_or_ground": "Z=0.22", "position_hint": "(0,0,0.24)", "material_preset": "gold", "color_rgb": [0.88, 0.68, 0.22]}, {"name": "Sapphire_Crystal", "geometry_strategy": "thin beveled glass lens", "parent_or_ground": "top of bezel", "position_hint": "(0,0,0.28)", "material_preset": "glass", "color_rgb": [0.94, 0.97, 1.0]}, {"name": "Leather_Strap", "geometry_strategy": "beveled straps + buckle", "parent_or_ground": "lugs", "position_hint": "Y=+-1.06", "material_preset": "leather", "color_rgb": [0.24, 0.11, 0.05]}], "detail_plan": ["12 gold indices", "Sapphire crystal"], "perfection_checklist": ["Case and strap grounded on Z=0", "Lugs connect strap to case", "Crown attached on side", "12 indices aligned on dial", "Clean steel/gold/leather PBR"]}),
    ("User Request: Build a multi-tiered Japanese pagoda temple in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "architecture", "clear_first": True, "real_world_dimensions": [2.6, 2.6, 3.5], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Stone_Plinth", "geometry_strategy": "2 stepped stone boxes", "parent_or_ground": "Z=0", "position_hint": "(0,0,0)", "material_preset": "stone", "color_rgb": [0.45, 0.45, 0.43]}, {"name": "Red_Columns", "geometry_strategy": "12 vertical corner timber pillars across 3 tiers", "parent_or_ground": "Z=0.34", "position_hint": "corners", "material_preset": "car_paint", "color_rgb": [0.68, 0.10, 0.08]}, {"name": "Curved_Eaves", "geometry_strategy": "3x make_loft swept upturned roofs", "parent_or_ground": "Z=1.0..2.8", "position_hint": "stacked concentric", "material_preset": "anodized_metal", "color_rgb": [0.16, 0.18, 0.22]}, {"name": "Gold_Spire", "geometry_strategy": "make_lathe bronze/gold finial", "parent_or_ground": "top roof", "position_hint": "(0,0,3.0)", "material_preset": "gold", "color_rgb": [0.88, 0.68, 0.22]}], "detail_plan": ["Swept lofted eaves", "Crimson corner columns"], "perfection_checklist": ["Plinth rests on Z=0", "Tiers aligned vertically", "Spire attached to top roof", "Zero floating eaves", "Stone/wood/gold PBR"]}),
    ("User Request: Build a coastal striped lighthouse in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "architecture", "clear_first": True, "real_world_dimensions": [2.5, 2.5, 3.5], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Rock_Base", "geometry_strategy": "cylinder + add_displace_noise", "parent_or_ground": "Z=0", "position_hint": "(0,0,0.18)", "material_preset": "stone", "color_rgb": [0.32, 0.33, 0.34]}, {"name": "Striped_Tower", "geometry_strategy": "4 stacked make_lathe bands", "parent_or_ground": "Z=0.32", "position_hint": "centered", "material_preset": "brick", "color_rgb": [0.76, 0.1, 0.08]}, {"name": "Lantern_Gallery", "geometry_strategy": "walkway + 12 add_strut railing posts", "parent_or_ground": "Z=2.58", "position_hint": "top rim", "material_preset": "iron", "color_rgb": [0.18, 0.20, 0.22]}, {"name": "Beacon_Dome", "geometry_strategy": "glass cylinder + emissive beacon + copper dome", "parent_or_ground": "gallery", "position_hint": "Z=2.9", "material_preset": "glass", "color_rgb": [0.94, 0.97, 1.0]}], "detail_plan": ["12 rail struts", "Glowing Fresnel beacon"], "perfection_checklist": ["Grounded on rock base Z=0", "Zero floating gallery posts", "Alternating red/white stripes", "Door faces -Y", "Stone/glass/copper PBR"]}),
    ("User Request: Build a medieval timber mangonel siege catapult in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [1.4, 2.0, 1.5], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Timber_Frame", "geometry_strategy": "beveled oak rails + A-frame add_strut trusses", "parent_or_ground": "Z=0.28", "position_hint": "centered, aim -Y", "material_preset": "oak", "color_rgb": [0.34, 0.2, 0.09]}, {"name": "Throwing_Arm", "geometry_strategy": "torsion drum + walnut arm add_strut + crossbar", "parent_or_ground": "frame", "position_hint": "Z=0.34..1.24", "material_preset": "walnut", "color_rgb": [0.24, 0.13, 0.06]}, {"name": "Cup_And_Boulder", "geometry_strategy": "make_lathe iron spoon + stone sphere projectile", "parent_or_ground": "arm tip", "position_hint": "(0,0.64,1.32)", "material_preset": "iron", "color_rgb": [0.28, 0.30, 0.33]}, {"name": "Wheels", "geometry_strategy": "4x make_wheel_assembly", "parent_or_ground": "Z=0", "position_hint": "X=+-0.57, Y=+-0.64", "material_preset": "oak", "color_rgb": [0.34, 0.2, 0.09]}], "detail_plan": ["Connected A-frame trusses", "Rope torsion drum and boulder"], "perfection_checklist": ["All 4 wheels touch Z=0", "Aimed toward -Y", "All frame struts connected", "Boulder rests inside spoon", "Oak/walnut/iron PBR"]}),
    ("User Request: Build a vintage float seaplane aircraft in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [3.6, 3.9, 1.4], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Fuselage", "geometry_strategy": "make_loft + add_crease_edges + canopy glass + radial cowling", "parent_or_ground": "Z=0.50", "position_hint": "nose -Y", "material_preset": "car_paint", "color_rgb": [0.86, 0.62, 0.08]}, {"name": "Main_Wing_And_Tail", "geometry_strategy": "beveled monoplane wing + add_strut braces + empennage", "parent_or_ground": "fuselage top", "position_hint": "Z=1.32", "material_preset": "car_paint", "color_rgb": [0.86, 0.62, 0.08]}, {"name": "Propeller_Assembly", "geometry_strategy": "anodized cowling + chrome spinner + 3 walnut blades", "parent_or_ground": "nose -Y", "position_hint": "Y=-2.02", "material_preset": "walnut", "color_rgb": [0.22, 0.11, 0.05]}, {"name": "Twin_Pontoons", "geometry_strategy": "2x make_loft beveled floats + 4x add_strut pylons", "parent_or_ground": "Z=0.02", "position_hint": "X=+-0.52", "material_preset": "steel", "color_rgb": [0.62, 0.65, 0.70]}], "detail_plan": ["3-blade walnut propeller", "Stepped float pontoons"], "perfection_checklist": ["Nose faces -Y", "Both pontoons rest on Z=0", "All wing/float struts connected", "Zero floating blades", "Car_paint/steel/walnut PBR"]}),
    ("User Request: Build an antique walnut cathedral mantel clock in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [1.1, 0.44, 1.16], "lighting_style": "warm_interior", "use_cyclorama": True, "components": [{"name": "Clock_Case", "geometry_strategy": "walnut plinth + upright make_extruded_profile arch", "parent_or_ground": "Z=0.10", "position_hint": "dial -Y", "material_preset": "walnut", "color_rgb": [0.20, 0.10, 0.04]}, {"name": "Brass_Feet", "geometry_strategy": "4x flattened spheres at corners", "parent_or_ground": "Z=0", "position_hint": "X=+-0.44, Y=+-0.15", "material_preset": "brass", "color_rgb": [0.82, 0.64, 0.22]}, {"name": "Dial_And_Bezel", "geometry_strategy": "brass add_torus bezel + porcelain dial + 12 gold ticks + glass cover", "parent_or_ground": "front -Y", "position_hint": "(0,-0.18,0.72)", "material_preset": "porcelain", "color_rgb": [0.95, 0.94, 0.90]}, {"name": "Hands", "geometry_strategy": "hour/minute add_strut pointers", "parent_or_ground": "dial", "position_hint": "Y=-0.19", "material_preset": "anodized_metal", "color_rgb": [0.16, 0.18, 0.22]}], "detail_plan": ["Turned brass bun feet", "Porcelain face with 12 indices"], "perfection_checklist": ["Dial faces -Y", "All 4 bun feet touch Z=0", "Hands attached at dial center", "Zero floating bezel", "Walnut/brass/porcelain PBR"]}),
    ("User Request: Build a six-wheeled planetary Mars exploration rover in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.24, 1.9, 1.26], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Warm_Box_Chassis", "geometry_strategy": "beveled gold-foil body + porcelain top deck + RTG fins", "parent_or_ground": "Z=0.44", "position_hint": "front -Y", "material_preset": "gold", "color_rgb": [0.86, 0.66, 0.20]}, {"name": "Rocker_Bogie_Wheels", "geometry_strategy": "6x make_wheel_assembly + add_strut suspension", "parent_or_ground": "Z=0", "position_hint": "X=+-0.54", "material_preset": "titanium", "color_rgb": [0.55, 0.57, 0.60]}, {"name": "Camera_Mast", "geometry_strategy": "add_strut mast + beveled ChemCam head + emissive optic", "parent_or_ground": "deck front", "position_hint": "(-0.18,-0.46,1.20)", "material_preset": "porcelain", "color_rgb": [0.93, 0.92, 0.89]}, {"name": "Sample_Arm", "geometry_strategy": "make_tube_along_curve articulated arm + tool turret", "parent_or_ground": "front chassis", "position_hint": "Y=-0.52..-1.0", "material_preset": "steel", "color_rgb": [0.64, 0.66, 0.70]}], "detail_plan": ["6 articulated bogie wheels", "Glowing ChemCam optic"], "perfection_checklist": ["Faces -Y", "All 6 wheels touch Z=0", "Bogie struts connect wheels to deck", "Mast and arm attached", "Gold/porcelain/titanium PBR"]}),
    ("User Request: Build a polished mahogany upright piano with bench in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [1.52, 1.10, 1.26], "lighting_style": "warm_interior", "use_cyclorama": True, "components": [{"name": "Mahogany_Cabinet", "geometry_strategy": "beveled cabinet + console keybed + add_strut front legs", "parent_or_ground": "Z=0", "position_hint": "keyboard -Y", "material_preset": "mahogany", "color_rgb": [0.24, 0.09, 0.05]}, {"name": "Keyboard", "geometry_strategy": "white keybed slab + alternating black sharp keys", "parent_or_ground": "keybed", "position_hint": "Y=-0.28, Z=0.74", "material_preset": "porcelain", "color_rgb": [0.95, 0.94, 0.90]}, {"name": "Brass_Pedals", "geometry_strategy": "3x add_strut floor pedals", "parent_or_ground": "cabinet base", "position_hint": "Y=-0.20, Z=0.05", "material_preset": "brass", "color_rgb": [0.82, 0.64, 0.22]}, {"name": "Piano_Bench", "geometry_strategy": "leather cushion + 4 tapered mahogany legs", "parent_or_ground": "Z=0", "position_hint": "Y=-0.76", "material_preset": "leather", "color_rgb": [0.22, 0.11, 0.06]}], "detail_plan": ["Sharp contrasting ivory and ebony keys", "Brass lyre pedals"], "perfection_checklist": ["Keyboard faces -Y", "Cabinet and bench legs touch Z=0", "Keys aligned flush on keybed", "Zero floating pedals", "Clean mahogany/leather PBR"]}),
    ("User Request: Sculpt a perched bald eagle on a wooden branch in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "character_animal", "clear_first": True, "real_world_dimensions": [1.04, 0.6, 1.16], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Wooden_Perch", "geometry_strategy": "make_lathe stone mound + gnarled bark post and branch", "parent_or_ground": "Z=0", "position_hint": "Z=0.42", "material_preset": "bark", "color_rgb": [0.24, 0.16, 0.09]}, {"name": "Eagle_Body_Head", "geometry_strategy": "make_metaball_organic torso/neck + white feathered head", "parent_or_ground": "perched at Z=0.42", "position_hint": "faces -Y", "material_preset": "feathers", "color_rgb": [0.16, 0.11, 0.08]}, {"name": "Beak_And_Eyes", "geometry_strategy": "hooked gold cone beak + glossy amber eye spheres", "parent_or_ground": "head front", "position_hint": "Y=-0.23, Z=1.0", "material_preset": "gold", "color_rgb": [0.92, 0.68, 0.12]}, {"name": "Wings_Tail_Talons", "geometry_strategy": "folded wing shells + white tail fan + gripping talon struts", "parent_or_ground": "body and perch", "position_hint": "sides/back", "material_preset": "feathers", "color_rgb": [0.14, 0.10, 0.07]}], "detail_plan": ["Contrast dark body and white head", "Hooked beak and gripping talons"], "perfection_checklist": ["Faces -Y", "Stone mound on Z=0", "Talons connect body to branch", "Zero sinking or floating", "Feathers/bark/gold PBR"]}),
    ("User Request: Build a medieval stone castle gatehouse arch in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "architecture", "clear_first": True, "real_world_dimensions": [3.4, 2.0, 3.1], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Cobbled_Plinth", "geometry_strategy": "beveled stone ground foundation", "parent_or_ground": "Z=0", "position_hint": "(0,0,0.08)", "material_preset": "stone", "color_rgb": [0.34, 0.34, 0.32]}, {"name": "Gate_Wall", "geometry_strategy": "beveled stone wall + bool_op arched passage", "parent_or_ground": "Z=0.16", "position_hint": "portal -Y", "material_preset": "stone", "color_rgb": [0.42, 0.41, 0.39]}, {"name": "Portcullis", "geometry_strategy": "5 vertical iron grate add_strut bars", "parent_or_ground": "inside arch", "position_hint": "Y=-0.1", "material_preset": "iron", "color_rgb": [0.22, 0.23, 0.26]}, {"name": "Twin_Turrets", "geometry_strategy": "2x make_lathe drum towers + 12 merlons + slate cones", "parent_or_ground": "Z=0.15", "position_hint": "X=+-1.05", "material_preset": "stone", "color_rgb": [0.42, 0.41, 0.39]}], "detail_plan": ["Recessed arch bool_op", "Iron portcullis grate bars"], "perfection_checklist": ["Plinth rests on Z=0", "Arch portal faces -Y", "Zero floating merlons", "Roofs seated on towers", "Stone/iron/slate PBR"]}),
    ("User Request: Build a 6x6 armored tactical APC military carrier in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.96, 4.1, 1.80], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "APC_Hull", "geometry_strategy": "make_loft sloped armor + add_crease_edges + add_subsurf + armored glass", "parent_or_ground": "Z=0.32", "position_hint": "front -Y", "material_preset": "anodized_metal", "color_rgb": [0.24, 0.28, 0.21]}, {"name": "Bumper_And_Lights", "geometry_strategy": "steel front bumper + twin emissive LED headlights", "parent_or_ground": "front hull", "position_hint": "Y=-2.06", "material_preset": "steel", "color_rgb": [0.45, 0.48, 0.52]}, {"name": "Six_Wheels", "geometry_strategy": "6x make_wheel_assembly", "parent_or_ground": "Z=0", "position_hint": "X=+-0.92, Y=-1.36/0.18/1.44", "material_preset": "rubber", "color_rgb": [0.04, 0.04, 0.05]}, {"name": "Roof_Turret", "geometry_strategy": "octagonal cylinder + titanium barrel add_strut", "parent_or_ground": "hull top", "position_hint": "Z=1.66", "material_preset": "titanium", "color_rgb": [0.55, 0.57, 0.60]}], "detail_plan": ["Sloped military armor facets", "6 rugged bogie wheels"], "perfection_checklist": ["Faces -Y", "All 6 wheels touch Z=0", "Turret attached to roof", "Headlights recessed cleanly", "Military metal/glass/rubber PBR"]}),
    ("User Request: Build an iron and brass steam locomotive on rails in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.7, 4.6, 2.0], "lighting_style": "dramatic", "use_cyclorama": True, "components": [{"name": "Track_And_Chassis", "geometry_strategy": "stone track bed + twin steel rails + iron frame + cowcatcher", "parent_or_ground": "Z=0", "position_hint": "front -Y", "material_preset": "iron", "color_rgb": [0.28, 0.30, 0.33]}, {"name": "Boiler_And_Stack", "geometry_strategy": "horizontal make_lathe boiler + brass smokestack + dome + headlamp", "parent_or_ground": "chassis", "position_hint": "Z=0.96..1.98", "material_preset": "iron", "color_rgb": [0.28, 0.30, 0.33]}, {"name": "Crimson_Cab", "geometry_strategy": "beveled cab housing with roof", "parent_or_ground": "rear chassis", "position_hint": "Y=1.32, Z=1.24", "material_preset": "car_paint", "color_rgb": [0.56, 0.08, 0.08]}, {"name": "Drive_Wheels", "geometry_strategy": "6x make_wheel_assembly", "parent_or_ground": "on rails", "position_hint": "X=+-0.58", "material_preset": "car_paint", "color_rgb": [0.68, 0.12, 0.10]}], "detail_plan": ["Flared brass smokestack", "Iron cowcatcher grate"], "perfection_checklist": ["Cowcatcher faces -Y", "Rails rest on Z=0", "Wheels contact rail tops", "Smokestack seated on boiler", "Iron/brass/crimson PBR"]}),
    ("User Request: Build a giant yellow heavy mining haul dump truck in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [2.2, 3.6, 2.1], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Heavy_Chassis", "geometry_strategy": "beveled iron frame + front deck", "parent_or_ground": "Z=0.52", "position_hint": "centered", "material_preset": "iron", "color_rgb": [0.22, 0.24, 0.26]}, {"name": "Operator_Cab", "geometry_strategy": "offset beveled yellow cab + glass + headlights", "parent_or_ground": "front deck", "position_hint": "X=-0.52, Y=-1.16", "material_preset": "car_paint", "color_rgb": [0.92, 0.68, 0.06]}, {"name": "Dump_Bed", "geometry_strategy": "angled beveled cargo bed + cab canopy lip + hydraulic add_strut rams", "parent_or_ground": "chassis", "position_hint": "Y=0.38, Z=1.44", "material_preset": "car_paint", "color_rgb": [0.92, 0.68, 0.06]}, {"name": "Oversized_Tires", "geometry_strategy": "4x make_wheel_assembly radius 0.52", "parent_or_ground": "Z=0", "position_hint": "X=+-0.92, Y=+-1.04", "material_preset": "rubber", "color_rgb": [0.04, 0.04, 0.05]}], "detail_plan": ["Tilted ribbed haul bed", "Chrome hydraulic lift rams"], "perfection_checklist": ["Front deck faces -Y", "All 4 oversized tires rest on Z=0", "Hydraulic rams connect chassis to bed", "Zero floating cab", "Yellow/iron/chrome PBR"]}),
    ("User Request: Build a detailed red fire engine ladder truck in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.85, 4.1, 2.1], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Cab_And_Lockers", "geometry_strategy": "beveled red rescue cab + equipment locker body + chrome bumper", "parent_or_ground": "Z=0.36", "position_hint": "front -Y", "material_preset": "car_paint", "color_rgb": [0.78, 0.04, 0.05]}, {"name": "Emergency_Lights", "geometry_strategy": "emissive red/blue roof lightbar + LED headlights + windshield", "parent_or_ground": "cab", "position_hint": "Y=-1.42..-1.92", "material_preset": "emissive_neon", "color_rgb": [1.0, 0.15, 0.12]}, {"name": "Turntable_Ladder", "geometry_strategy": "steel turntable + twin chrome rail add_strut + 7 rungs", "parent_or_ground": "rear locker roof", "position_hint": "Z=1.54..2.08", "material_preset": "chrome", "color_rgb": [0.88, 0.90, 0.92]}, {"name": "Wheels", "geometry_strategy": "4x make_wheel_assembly", "parent_or_ground": "Z=0", "position_hint": "X=+-0.84, Y=-1.22/1.02", "material_preset": "rubber", "color_rgb": [0.04, 0.04, 0.05]}], "detail_plan": ["Red and blue emissive lightbars", "Turntable ladder with rungs"], "perfection_checklist": ["Cab faces -Y", "All 4 wheels rest on Z=0", "Ladder rungs connect both rails", "Zero floating beacons", "Car_paint/chrome/emissive PBR"]}),
    ("User Request: Build a sleek luxury motor yacht on a display cradle in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [1.7, 4.7, 1.9], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Display_Cradle", "geometry_strategy": "2x walnut boat chocks", "parent_or_ground": "Z=0", "position_hint": "Y=-1.0/0.9", "material_preset": "walnut", "color_rgb": [0.22, 0.11, 0.05]}, {"name": "Sculpted_Hull", "geometry_strategy": "make_loft V-hull + add_crease_edges + add_subsurf + teak deck", "parent_or_ground": "on cradle", "position_hint": "bow -Y", "material_preset": "car_paint", "color_rgb": [0.92, 0.93, 0.95]}, {"name": "Cabin_Glass", "geometry_strategy": "beveled white superstructure + wrap-around tinted glass", "parent_or_ground": "deck", "position_hint": "Z=1.02", "material_preset": "glass", "color_rgb": [0.12, 0.16, 0.22]}, {"name": "Flybridge_Radar", "geometry_strategy": "upper deck + make_tube_along_curve radar arch + radome", "parent_or_ground": "cabin roof", "position_hint": "Z=1.28..1.80", "material_preset": "porcelain", "color_rgb": [0.94, 0.94, 0.95]}], "detail_plan": ["Creased planing chine hull", "Teak aft deck and curved radar arch"], "perfection_checklist": ["Bow points -Y", "Cradle chocks rest on Z=0", "Hull supported by cradle", "Radar arch connected cleanly", "Glossy white/teak/glass PBR"]}),
    ("User Request: Build a futuristic humanoid service robot android on stand in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "character_animal", "clear_first": True, "real_world_dimensions": [0.85, 0.5, 1.95], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Boots_And_Legs", "geometry_strategy": "beveled feet + add_strut shins/thighs + knee spheres", "parent_or_ground": "Z=0", "position_hint": "X=+-0.18", "material_preset": "porcelain", "color_rgb": [0.93, 0.92, 0.89]}, {"name": "Pelvis_Torso", "geometry_strategy": "beveled anodized pelvis + sculpted porcelain chest + glowing core", "parent_or_ground": "Z=0.98..1.54", "position_hint": "chest -Y", "material_preset": "porcelain", "color_rgb": [0.93, 0.92, 0.89]}, {"name": "Articulated_Arms", "geometry_strategy": "titanium shoulder spheres + twin upper/forearm add_strut links", "parent_or_ground": "torso sides", "position_hint": "X=+-0.31", "material_preset": "titanium", "color_rgb": [0.55, 0.57, 0.60]}, {"name": "Head_Visor", "geometry_strategy": "titanium neck + rounded head + emissive cyan visor", "parent_or_ground": "Z=1.66..1.95", "position_hint": "visor -Y", "material_preset": "emissive_neon", "color_rgb": [0.12, 0.85, 1.0]}], "detail_plan": ["Glowing chest core and visor", "Articulated titanium joints"], "perfection_checklist": ["Front faces -Y", "Both feet rest flush on Z=0", "All limb joints connected", "Zero floating parts", "Porcelain/titanium/emissive PBR"]}),
    ("User Request: Build an armored six-legged hexapod spider robot in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "character_animal", "clear_first": True, "real_world_dimensions": [2.2, 2.2, 0.85], "lighting_style": "dramatic", "use_cyclorama": True, "components": [{"name": "Hex_Core_Hull", "geometry_strategy": "make_lathe 6-sided hull + bevel + orange/red optic visor", "parent_or_ground": "supported above Z=0.34", "position_hint": "optic -Y", "material_preset": "anodized_metal", "color_rgb": [0.22, 0.24, 0.28]}, {"name": "Femur_Legs", "geometry_strategy": "6 radial angled femur add_strut links + titanium knee spheres", "parent_or_ground": "hull sides", "position_hint": "60deg spacing", "material_preset": "car_paint", "color_rgb": [0.76, 0.24, 0.06]}, {"name": "Tibia_And_Pads", "geometry_strategy": "6 vertical tibia struts + rubber circular foot pads", "parent_or_ground": "Z=0", "position_hint": "radius 1.12", "material_preset": "rubber", "color_rgb": [0.05, 0.05, 0.06]}, {"name": "Dorsal_Cannons", "geometry_strategy": "twin steel mounts + make_lathe titanium barrels", "parent_or_ground": "hull top", "position_hint": "X=+-0.20, Z=0.70", "material_preset": "titanium", "color_rgb": [0.55, 0.57, 0.60]}], "detail_plan": ["6 articulated 2-segment legs", "Twin dorsal cannons"], "perfection_checklist": ["Optic visor faces -Y", "All 6 rubber foot pads rest on Z=0", "Femurs/tibia meet cleanly at knees", "Zero floating cannons", "Metal/rubber/emissive PBR"]}),
    ("User Request: Build a futuristic sci-fi anti-gravity hover tank in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "vehicle", "clear_first": True, "real_world_dimensions": [2.0, 3.9, 1.05], "lighting_style": "dramatic", "use_cyclorama": True, "components": [{"name": "Armored_Hull", "geometry_strategy": "make_loft sloped tank hull + add_crease_edges + add_subsurf", "parent_or_ground": "above Z=0.12", "position_hint": "front -Y", "material_preset": "anodized_metal", "color_rgb": [0.22, 0.26, 0.24]}, {"name": "Repulsor_Pads", "geometry_strategy": "4 corner underside glowing cyan hover emitters", "parent_or_ground": "Z=0", "position_hint": "X=+-0.68, Y=+-1.0", "material_preset": "emissive_neon", "color_rgb": [0.12, 0.82, 1.0]}, {"name": "Turret_Dome", "geometry_strategy": "beveled octagonal cylinder + sensor pod", "parent_or_ground": "hull top", "position_hint": "Y=0.18, Z=0.76", "material_preset": "anodized_metal", "color_rgb": [0.26, 0.30, 0.28]}, {"name": "Railgun_Barrel", "geometry_strategy": "steel barrel shroud + glowing inner cyan rail core", "parent_or_ground": "turret front", "position_hint": "Y=-0.82, Z=0.78", "material_preset": "steel", "color_rgb": [0.62, 0.65, 0.70]}], "detail_plan": ["Creased stealth armor plates", "Glowing repulsors and rail core"], "perfection_checklist": ["Barrel points -Y", "Repulsor pads touch Z=0", "Turret seats cleanly on hull", "Zero floating parts", "Metal/emissive PBR"]}),
    ("User Request: Build a vintage brass compound microscope in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [0.65, 0.8, 1.3], "lighting_style": "studio", "use_cyclorama": True, "components": [{"name": "Iron_Stand", "geometry_strategy": "beveled cast-iron base plate + pillar add_strut + mirror fork", "parent_or_ground": "Z=0", "position_hint": "(0,0,0)", "material_preset": "iron", "color_rgb": [0.24, 0.25, 0.28]}, {"name": "Curved_Brass_Arm", "geometry_strategy": "make_tube_along_curve C-arm + anodized stage + brass focus knob", "parent_or_ground": "pillar", "position_hint": "Z=0.34..0.98", "material_preset": "brass", "color_rgb": [0.80, 0.60, 0.20]}, {"name": "Optical_Tube", "geometry_strategy": "vertical make_lathe brass barrel + eyepiece", "parent_or_ground": "top of C-arm", "position_hint": "(0,-0.06,0.66)", "material_preset": "brass", "color_rgb": [0.80, 0.60, 0.20]}, {"name": "Turret_And_Objectives", "geometry_strategy": "revolving nosepiece + 3 chrome objective cylinders", "parent_or_ground": "lower tube", "position_hint": "Z=0.58..0.65", "material_preset": "chrome", "color_rgb": [0.88, 0.90, 0.92]}], "detail_plan": ["3 chrome objective lenses", "Tilted illumination mirror"], "perfection_checklist": ["Stage faces -Y", "Cast-iron base rests flush on Z=0", "C-arm connects pillar to optical tube", "Zero floating lenses", "Iron/brass/chrome PBR"]}),
    ("User Request: Build a vintage mahogany gramophone with brass horn in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "prop", "clear_first": True, "real_world_dimensions": [0.9, 1.0, 1.25], "lighting_style": "warm_interior", "use_cyclorama": True, "components": [{"name": "Mahogany_Cabinet", "geometry_strategy": "beveled wooden box + 4 brass bun feet + side crank handle", "parent_or_ground": "Z=0", "position_hint": "(0,0,0.24)", "material_preset": "mahogany", "color_rgb": [0.24, 0.09, 0.05]}, {"name": "Turntable_Vinyl", "geometry_strategy": "brass platter + black rubber record + crimson center label", "parent_or_ground": "cabinet top", "position_hint": "Z=0.44..0.47", "material_preset": "rubber", "color_rgb": [0.05, 0.05, 0.06]}, {"name": "Tonearm", "geometry_strategy": "rear brass bracket strut + make_tube_along_curve S-tonearm", "parent_or_ground": "cabinet back", "position_hint": "Y=0.32", "material_preset": "brass", "color_rgb": [0.80, 0.60, 0.20]}, {"name": "Morning_Glory_Horn", "geometry_strategy": "flared make_lathe brass horn angled toward -Y", "parent_or_ground": "bracket", "position_hint": "(0,0.32,0.74)", "material_preset": "brass", "color_rgb": [0.82, 0.62, 0.22]}], "detail_plan": ["Vinyl record and label", "Curved brass horn and crank"], "perfection_checklist": ["Horn opens toward -Y", "Bun feet touch Z=0", "Bracket attaches horn to cabinet", "Zero floating tonearm", "Mahogany/brass/rubber PBR"]}),
    ("User Request: Build a wooden alpine tower windmill with four sails in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "architecture", "clear_first": True, "real_world_dimensions": [2.7, 2.7, 3.6], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Mound_And_Stone_Base", "geometry_strategy": "mossy ground cylinder + octagonal make_lathe stone wall + walnut door", "parent_or_ground": "Z=0", "position_hint": "(0,0,0..1.25)", "material_preset": "stone", "color_rgb": [0.42, 0.41, 0.39]}, {"name": "Timber_Tower_Cap", "geometry_strategy": "octagonal oak upper body + conical anodized slate roof", "parent_or_ground": "Z=1.24", "position_hint": "Z=1.24..3.0", "material_preset": "oak", "color_rgb": [0.38, 0.22, 0.10]}, {"name": "Windshaft_Hub", "geometry_strategy": "oak shaft add_strut + iron rotor hub protruding -Y", "parent_or_ground": "upper front", "position_hint": "Y=-0.84, Z=2.18", "material_preset": "iron", "color_rgb": [0.24, 0.25, 0.28]}, {"name": "Four_Sails", "geometry_strategy": "4 radial walnut spars via add_strut + angled paper canvas sails", "parent_or_ground": "hub", "position_hint": "X-Z plane at Y=-0.85", "material_preset": "paper", "color_rgb": [0.90, 0.87, 0.80]}], "detail_plan": ["Octagonal stone/timber taper", "4 symmetrical sail frames"], "perfection_checklist": ["Door and sails face -Y", "Mound rests on Z=0", "All 4 sail canvases attached to spars", "Windshaft connected to tower", "Stone/oak/paper PBR"]}),
    ("User Request: Build a Victorian brick clock tower with four dials in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.", {"subject_type": "architecture", "clear_first": True, "real_world_dimensions": [1.56, 1.56, 4.2], "lighting_style": "daylight", "use_cyclorama": False, "components": [{"name": "Stone_Plinth_And_Shaft", "geometry_strategy": "beveled stone plinth + tall beveled brick tower shaft", "parent_or_ground": "Z=0", "position_hint": "Z=0..2.1", "material_preset": "brick", "color_rgb": [0.52, 0.20, 0.14]}, {"name": "Belfry_Stage", "geometry_strategy": "beveled stone clock stage box", "parent_or_ground": "Z=2.1", "position_hint": "Z=2.38", "material_preset": "stone", "color_rgb": [0.44, 0.43, 0.41]}, {"name": "Four_Clock_Dials", "geometry_strategy": "4 glowing warm clock discs + gold add_torus bezels", "parent_or_ground": "belfry faces", "position_hint": "Z=2.38 on 4 sides", "material_preset": "emissive_neon", "color_rgb": [1.0, 0.94, 0.78]}, {"name": "Copper_Spire", "geometry_strategy": "steep 4-sided oxidized copper spire cone + gold finial", "parent_or_ground": "Z=2.7", "position_hint": "Z=3.28..4.18", "material_preset": "copper", "color_rgb": [0.22, 0.48, 0.38]}], "detail_plan": ["4 glowing clock faces", "Patina copper spire and finial"], "perfection_checklist": ["Plinth rests flush on Z=0", "Front clock faces -Y", "All bezels and dials touch belfry", "Finial attached to spire tip", "Brick/stone/copper PBR"]}),
]


# ==============================================================================
# 30 Concise Iterative Upgrade Pairs (Basic -> Heavy 3D, all <= 1532 tokens)
# ==============================================================================

UPGRADE_SPEC: List[Tuple[str, str, str, str]] = [
    ("castle_watchtower", "Stage 2: Upgrade plain cylinder tower into a medieval watchtower with bool_op gate, merlons, and stone/oak/slate PBR.", "- Plain cylinder lacks battlements and gate cutout", """def main():\n    clear_scene()\n    add_cylinder("T", loc=(0, 0, 1.35), radius=.9, depth=2.7)\n    add_cone("R", loc=(0, 0, 3.25), radius1=.95, radius2=0, depth=1.1)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("suspension_bridge", "Stage 2: Upgrade flat deck box into a suspension bridge with H-pylons, parabolic cables, and vertical suspender struts.", "- Missing pylons, parabolic cables, and suspenders", """def main():\n    clear_scene()\n    add_box("Deck", loc=(0, 0, .56), scale=(.9, 5, .12))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("gothic_chandelier", "Stage 2: Upgrade single post into an ornate bronze chandelier on marble plinth with 8 scroll arms and glowing candles.", "- Single cylinder lacks arms, candles, and marble base", """def main():\n    clear_scene()\n    add_cylinder("P", loc=(0, 0, .7), radius=.1, depth=1.4)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("bonsai_oak", "Stage 2: Upgrade cylinder tree into a bonsai oak in a glazed ceramic pot with curved trunk, branches, moss, and foliage pads.", "- Straight cylinder trunk and plain sphere", """def main():\n    clear_scene()\n    add_cylinder("T", loc=(0, 0, .5), radius=.08, depth=1)\n    add_sphere("L", loc=(0, 0, 1.1), radius=.4)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("medieval_longsword", "Stage 2: Upgrade box sword into a steel longsword on a walnut stand with lathed pommel, brass guard, and diamond lofted blade.", "- Flat box blade and missing display stand", """def main():\n    clear_scene()\n    add_box("B", loc=(0, 0, 1.3), scale=(.1, .02, 1.2))\n    add_box("G", loc=(0, 0, .7), scale=(.4, .04, .04))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("brass_hourglass", "Stage 2: Upgrade opaque cones into a brass and glass hourglass on walnut bases with 4 turned pillars and interior sand.", "- Opaque cones instead of transparent glass ampoule", """def main():\n    clear_scene()\n    add_cone("B", loc=(0, 0, .3), radius1=.25, radius2=.02, depth=.5)\n    add_cone("T", loc=(0, 0, .8), radius1=.02, radius2=.25, depth=.5)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("pirate_treasure_chest", "Stage 2: Upgrade plain box into a wooden treasure chest with curved barrel lid, iron bands, brass lockplate, and ring handles.", "- Flat box lid lacks barrel curve, bands, and lock", """def main():\n    clear_scene()\n    add_box("C", loc=(0, 0, .3), scale=(1.2, .7, .6))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("golden_chalice", "Stage 2: Upgrade plain cone cup into a golden chalice goblet on a marble plinth with turned stem and 6 ruby gemstones.", "- Plain cone lacks turned stem and ruby bezels", """def main():\n    clear_scene()\n    add_cone("C", loc=(0, 0, .6), radius1=.08, radius2=.28, depth=.6)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("forest_cabin", "Stage 2: Upgrade plain cabin box into a wooden forest cabin with deck, pitched roof, stone chimney, glowing windows, and pine trees.", "- Missing roof, chimney, porch posts, and pines", """def main():\n    clear_scene()\n    add_box("Cabin", loc=(0, 0, .6), scale=(2, 1.8, 1.2))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("bioluminescent_mushrooms", "Stage 2: Upgrade cylinder/sphere into a bioluminescent mushroom cluster on mossy rock with curved stems and glowing gills.", "- Rigid vertical cylinder and unlit sphere", """def main():\n    clear_scene()\n    add_cylinder("S", loc=(0, 0, .4), radius=.08, depth=.8)\n    add_sphere("C", loc=(0, 0, .85), radius=.35)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("seated_penguin", "Stage 2: Upgrade plain spheres into a fused metaball penguin on snow with white belly, beak, flippers, and glossy eyes.", "- Disconnected spheres lack flippers, beak, and snow base", """def main():\n    clear_scene()\n    add_sphere("B", loc=(0, 0, .4), radius=.3)\n    add_sphere("H", loc=(0, 0, .8), radius=.2)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("brass_compass", "Stage 2: Upgrade flat cylinder into a brass desk compass with open hinged lid, dial, needle, glass lens, and thumb ring.", "- Plain flat disc lacks hinged lid, dial, and needle", """def main():\n    clear_scene()\n    add_cylinder("C", loc=(0, 0, .1), radius=.4, depth=.2)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("roman_arch_temple", "Stage 2: Upgrade box into a Roman marble temple with stepped plinth, 4 fluted columns, bool_op portal, bronze door, and triangular pediment.", "- Plain box lacks columns, pediment, and doorway cutout", """def main():\n    clear_scene()\n    add_box("T", loc=(0, 0, .8), scale=(2, 1.5, 1.6))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("rocket_ship", "Stage 2: Upgrade cone into a retro rocket ship on a steel launchpad with lathed hull, nozzle, exhaust glow, porthole, and 4 swept fins.", "- Single cone lacks fins, porthole, nozzle, and launchpad", """def main():\n    clear_scene()\n    add_cone("R", loc=(0, 0, 1.0), radius1=.35, radius2=0, depth=1.8)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("tracked_mars_rover", "Stage 2: Upgrade primitive rover into a 6-wheel Mars science rover with make_wheel_assembly bogies, suspension struts, camera mast, and robotic arm.", "- Plain box and cylinders lack suspension struts, mast, and PBR materials", """def main():\n    clear_scene()\n    add_box("R", loc=(0, 0, .44), scale=(.8, 1.2, .3))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("armored_apc_truck", "Stage 2: Upgrade box vehicle into a 6x6 armored APC carrier with lofted sloped hull, roof gun turret, and 6 alloy wheels.", "- Box body lacks sloped armor, turret, and wheel assemblies", """def main():\n    clear_scene()\n    add_box("Body", loc=(0, 0, .6), scale=(1.8, 3.6, .8))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("offroad_jeep", "Stage 2: Upgrade primitive truck into an off-road 4x4 jeep with bullbar, spare tire, roll cage, and 4 make_wheel_assembly wheels.", "- Missing roll cage, bullbar, headlights, and wheel assemblies", """def main():\n    clear_scene()\n    add_box("Jeep", loc=(0, 0, .6), scale=(1.6, 3.2, .7))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("propeller_seaplane", "Stage 2: Upgrade wing box into a float seaplane with pontoons, radial propeller, and struts.", "- Missing floats, prop, struts", """def main():\n    clear_scene()\n    add_box("Fus", loc=(0, 0, .8), scale=(.6, 3.2, .6))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("upright_piano", "Stage 2: Upgrade plain cabinet box into a mahogany upright piano with white/black keys, brass pedals, console legs, and leather bench.", "- Plain cabinet lacks keybed, ivory keys, pedals, and bench", """def main():\n    clear_scene()\n    add_box("P", loc=(0, 0, .6), scale=(1.5, .5, 1.2))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("perched_eagle", "Stage 2: Upgrade spheres into a perched bald eagle with metaball body, white head, gold hooked beak, wings, and bark branch perch.", "- Plain spheres lack wings, beak, talons, and perch branch", """def main():\n    clear_scene()\n    add_sphere("B", loc=(0, 0, .6), radius=.3)\n    add_sphere("H", loc=(0, 0, 1.0), radius=.15)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("stone_gatehouse_arch", "Stage 2: Upgrade wall block into a medieval stone castle gatehouse with bool_op arched portal, portcullis grate, and twin crenelated towers.", "- Plain wall block lacks gate cutout, twin towers, and merlons", """def main():\n    clear_scene()\n    add_box("W", loc=(0, 0, .9), scale=(2.4, 1.0, 1.8))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("antique_mantel_clock", "Stage 2: Upgrade box into a walnut arched mantel clock with extruded arch profile, brass bezel, porcelain dial, hands, and glass crystal.", "- Plain cube lacks curved case, brass bezel, dial, and hands", """def main():\n    clear_scene()\n    add_box("C", loc=(0, 0, .5), scale=(1.0, .4, 1.0))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("mining_exosuit", "Stage 2: Upgrade blocky bot into a heavy yellow mining exosuit mech on steel baseplate with articulated legs, claw arms, and floodlight visor.", "- Plain blocks look crude and disconnected", """def main():\n    clear_scene()\n    add_box("Body", loc=(0, 0, 1.2), scale=(.8, .6, .8))\n    for sx in (-.35, .35):\n        add_cylinder(f"L_{sx}", loc=(sx, 0, .4), radius=.1, depth=.8)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("armored_sentinel_bot", "Stage 2: Upgrade primitive robot into an armored bipedal combat sentinel on baseplate with double-jointed legs and shoulder pods.", "- Disconnected boxes and cylinders lack shoulder pods and baseplate", """def main():\n    clear_scene()\n    add_box("Torso", loc=(0, 0, 1.3), scale=(.8, .6, .6))\n    for sx in (-.32, .32):\n        add_box(f"L_{sx}", loc=(sx, 0, .5), scale=(.2, .2, 1.0))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("offroad_rescue_rig", "Stage 2: Upgrade crude truck into a 6x6 overland rescue truck with lofted cab, bullbar, roof cargo rack, spare wheel, and make_wheel_assembly.", "- Boxy cab and cylinder wheels look primitive", """def main():\n    clear_scene()\n    add_box("Cab", loc=(0, 0, .6), scale=(1.6, 3.6, .9))\n    for wx in (-.85, .85):\n        for wy in (-1.2, 1.2):\n            add_cylinder(f"W_{wx}_{wy}", loc=(wx, wy, .35), radius=.35, depth=.2, rot=(0, math.radians(90), 0))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("stone_bell_belfry", "Stage 2: Upgrade plain chapel block into a stone bell belfry facade with twin towers, bool_op portal, rose window, and pitched roof.", "- Plain boxes lack towers, recessed portal, and rose window", """def main():\n    clear_scene()\n    add_box("Facade", loc=(0, 0, 1.0), scale=(2.8, 1.4, 2.0))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("brass_orrery_clockwork", "Stage 2: Upgrade plain discs into a brass solar orrery on walnut plinth with meshing gears, planet arms, and glowing sun orb.", "- Plain discs lack clockwork gears, planet arms, and PBR", """def main():\n    clear_scene()\n    add_cylinder("Base", loc=(0, 0, .1), radius=.6, depth=.2)\n    add_sphere("Sun", loc=(0, 0, .7), radius=.2)\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("timber_siege_tower", "Stage 2: Upgrade bare frame into an oak counterweight siege engine on stone pad with A-trusses, winch axle, sling, and boulder.", "- Missing A-frame braces, counterweight chest, and sling", """def main():\n    clear_scene()\n    for sx in (-.6, .6):\n        add_box(f"Beam_{sx}", loc=(sx, 0, .2), scale=(.2, 2.2, .2))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("fire_engine_truck", "Stage 2: Upgrade red box truck into an emergency fire engine with beveled cab, lightbars, turntable ladder, and 4 alloy wheels.", "- Plain boxes lack emergency lightbars, ladder rungs, and wheels", """def main():\n    clear_scene()\n    add_box("Truck", loc=(0, 0, .8), scale=(1.7, 3.6, 1.0))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
    ("mining_dump_truck", "Stage 2: Upgrade yellow box into a heavy mining dump truck with angled cargo bed, hydraulic rams, offset cab, and 4 giant tires.", "- Plain box lacks angled bed, hydraulic struts, and wheels", """def main():\n    clear_scene()\n    add_box("Dump", loc=(0, 0, 1.0), scale=(2.0, 3.4, 1.2))\n    add_studio_lighting()\n    frame_all()\n\nmain()"""),
]


# ==============================================================================
# 32 Targeted Auto-Debug Repairs
# ==============================================================================

DEBUG_REPAIRS: List[Dict[str, str]] = [
    {
        "err": "TypeError: add_torus() got an unexpected keyword argument 'radius'",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Base", loc=(0, 0, .04), radius=.28, depth=.08)\n    add_torus("Ring", loc=(0, 0, .5), radius=.22, minor_radius=.03)\n    add_cone("Shade", loc=(0, 0, 1.3), radius1=.25, radius2=.08, depth=.26)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Base", loc=(0, 0, .04), radius=.28, depth=.08), preset="brass")\n    add_strut("Stem", p0=(0, 0, .08), p1=(0, 0, 1.18), r0=.025, r1=.020, material_preset="brass")\n    set_procedural_material(add_torus("Ring", loc=(0, 0, .50), major_radius=.14, minor_radius=.02, rot=(math.radians(90), 0, 0)), preset="brass")\n    set_procedural_material(add_cone("Shade", loc=(0, 0, 1.28), radius1=.25, radius2=.08, depth=.26), preset="anodized_metal")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="warm_interior")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "IndexError: tuple index out of range in make_tube_along_curve (points must be 3D (x,y,z) tuples, not 2D)",
        "bad": """def main():\n    clear_scene()\n    make_tube_along_curve("Cab", points=[(0, 0), (1, 0), (1, .5)], radius=.3, material_preset="car_paint")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    make_tube_along_curve("RollCage", points=[(-.5, -.4, .6), (-.5, -.4, 1.2), (.5, -.4, 1.2), (.5, -.4, .6)], radius=.035, material_preset="iron")\n    set_procedural_material(add_box("Cab", loc=(0, 0, .35), scale=(1.1, 1.6, .55)), preset="car_paint", color=(.14, .32, .52))\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "AttributeError: 'str' object has no attribute 'data' — pass the object returned by add_box/make_lathe, not its string name",
        "bad": """def main():\n    clear_scene()\n    add_box("Body", loc=(0, 0, .5), scale=(1, 1, 1))\n    set_procedural_material("Body", preset="steel")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    body = add_box("Body", loc=(0, 0, .5), scale=(1, 1, 1))\n    add_bevel(body, width=.03, segments=3)\n    set_procedural_material(body, preset="steel")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "NameError: name 'make_tower' is not defined (use valid studio helpers: make_lathe, make_loft, add_box, add_cylinder, add_cone)",
        "bad": """def main():\n    clear_scene()\n    make_tower("Spire", loc=(0, 0, 0), height=3)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    make_lathe("Spire_Tower", profile_rz=[(0, 0), (.6, 0), (.5, 2.2), (.58, 2.4), (0, 2.4)], segments=32, material_preset="stone")\n    set_procedural_material(add_cone("Roof", loc=(0, 0, 2.95), radius1=.58, radius2=.02, depth=1.1), preset="anodized_metal")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="daylight")\n    auto_frame_camera(padding=1.45, lens=45)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "NameError: name 'add_tube_along_curve' is not defined (exact helper name is make_tube_along_curve)",
        "bad": """def main():\n    clear_scene()\n    add_tube_along_curve("Pipe", points=[(0, 0, 0), (0, 0, 1)], radius=.04)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    make_tube_along_curve("Pipe", points=[(0, 0, 0), (0, .2, .5), (0, 0, 1.0)], radius=.04, material_preset="brass")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: float() argument must be a string or a real number, not 'tuple' (radius/depth/width must be scalar floats, not tuples)",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Leg", loc=(0, 0, .5), radius=(.1, .1), depth=1.0)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Leg", loc=(0, 0, .5), radius=.10, depth=1.0), preset="steel")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: add_cone() got an unexpected keyword argument 'vertices'",
        "bad": """def main():\n    clear_scene()\n    set_procedural_material(add_cone("Pine", loc=(0, 0, .5), radius1=.5, radius2=.02, depth=1.0, vertices=24), preset="foliage")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    add_strut("Trunk", p0=(0, 0, 0), p1=(0, 0, .55), r0=.08, r1=.05, material_preset="bark")\n    for i in range(3):\n        set_procedural_material(add_cone(f"Pine_{i}", loc=(0, 0, .55 + i * .28), radius1=.52 - i * .12, radius2=.02, depth=.45), preset="foliage")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="daylight")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Geometry Audit issues:\n- Object sinks below ground: Owl_Body",
        "bad": """def main():\n    clear_scene()\n    set_procedural_material(add_sphere("Owl_Body", loc=(0, 0, 0), radius=.45), preset="feathers")\n    add_cyclorama_backdrop()\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Perch", loc=(0, 0, .06), radius=.42, depth=.12), preset="oak")\n    set_procedural_material(add_sphere("Owl_Body", loc=(0, 0, .54), radius=.42, scale=(.9, .9, 1.15)), preset="feathers")\n    set_procedural_material(add_cone("Beak", loc=(0, -.40, .68), radius1=.05, radius2=.01, depth=.12, rot=(math.radians(-90), 0, 0)), preset="gold")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Geometry Audit issues:\n- Floating disconnected object: Lamp_Shade\n- Objects missing materials: Base_Disc",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Base_Disc", loc=(0, 0, .03), radius=.25, depth=.06)\n    set_procedural_material(add_cone("Lamp_Shade", loc=(0, 0, 1.4), radius1=.22, radius2=.08, depth=.26), preset="brass")\n    add_cyclorama_backdrop()\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Base_Disc", loc=(0, 0, .03), radius=.25, depth=.06), preset="brass")\n    add_strut("Stem", p0=(0, 0, .06), p1=(0, 0, 1.32), r0=.022, r1=.018, material_preset="brass")\n    set_procedural_material(add_cone("Lamp_Shade", loc=(0, 0, 1.40), radius1=.24, radius2=.08, depth=.26), preset="brass")\n    set_procedural_material(add_sphere("Bulb", loc=(0, 0, 1.32), radius=.055), preset="emissive_neon", color=(1, .86, .55), emission=6)\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="warm_interior")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "ValueError: make_loft() sections are collapsed/coplanar (zero span along loft axis)",
        "bad": """def main():\n    clear_scene()\n    make_loft("Hull", sections=[[(-.5, 0, .2), (.5, 0, .2), (.5, 0, .6), (-.5, 0, .6)], [(-.4, 0, .3), (.4, 0, .3), (.4, 0, .8), (-.4, 0, .8)]], material_preset="car_paint")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    secs = [[(-.5, -1.6, .16), (.5, -1.6, .16), (.45, -1.6, .55), (-.45, -1.6, .55)], [(-.75, 0, .16), (.75, 0, .16), (.65, 0, .85), (-.65, 0, .85)], [(-.68, 1.6, .18), (.68, 1.6, .18), (.58, 1.6, .72), (-.58, 1.6, .72)]]\n    hull = make_loft("Hull", sections=secs, material_preset="car_paint", color=(.72, .04, .06))\n    add_crease_edges(hull, angle_deg=32, crease=.85)\n    add_subsurf(hull, levels=2)\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Static check errors:\n- Forbidden import 'os' in Blender script\n- Script defines def main() but never calls main()!",
        "bad": """import os\ndef main():\n    clear_scene()\n    add_box("Base", loc=(0, 0, .1), scale=(1, 1, .2))\n    add_studio_lighting()\n    frame_all()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_box("Base", loc=(0, 0, .1), scale=(1, 1, .2)), preset="stone")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: make_metaball_organic() got an unexpected keyword argument 'elements'",
        "bad": """def main():\n    clear_scene()\n    make_metaball_organic("Creature", elements=[{"co": (0, 0, .4), "radius": .3}], material_preset="fur_coat")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    blobs = [{"type": "ELLIPSOID", "co": (0, .06, .30), "radius": .28, "size_x": .9, "size_y": 1.1, "size_z": 1}, {"type": "ELLIPSOID", "co": (0, -.06, .68), "radius": .22, "size_x": .95, "size_y": .95, "size_z": .9}]\n    make_metaball_organic("Creature", blobs=blobs, resolution=.03, smooth_iters=3, material_preset="fur_coat", color=(.74, .34, .12))\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=55)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "AttributeError: 'list' object has no attribute 'data' after make_wheel_assembly (do not overwrite its multi-material)",
        "bad": """def main():\n    clear_scene()\n    w = make_wheel_assembly("Wheel", loc=(0, 0, .34), radius=.34)\n    set_procedural_material(w, preset="rubber")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    make_wheel_assembly("Wheel_Stand", loc=(0, 0, .34), radius=.34, width=.25, spokes=5, axis="X", side=1)\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=55)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Static check errors:\n- Script is JSON/data instead of executable Blender 5.3 Python code",
        "bad": """{"reasoning": "Creating a chalice", "code": "clear_scene()"}""",
        "fix": MASTERPIECES[24]["code"],
    },
    {
        "err": "Geometry Audit issues:\n- Subject faces +Y instead of -Y",
        "bad": """def main():\n    clear_scene()\n    set_procedural_material(add_box("Cam", loc=(0, 0, .4), scale=(1.2, .4, .7)), preset="leather")\n    set_procedural_material(add_cylinder("Lens", loc=(0, .35, .4), radius=.25, depth=.3, rot=(math.radians(90), 0, 0)), preset="anodized_metal")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    body = add_box("Camera_Body", loc=(0, 0, .40), scale=(1.2, .42, .72))\n    add_bevel(body, width=.03, segments=3)\n    set_procedural_material(body, preset="leather", color=(.09, .09, .10))\n    make_lathe("Lens", profile_rz=[(.26, 0), (.28, .12), (.24, .32), (.20, .32)], loc=(0, -.21, .40), rot=(math.radians(90), 0, 0), segments=48, material_preset="anodized_metal")\n    set_procedural_material(add_sphere("Glass", loc=(0, -.52, .40), radius=.19, scale=(1, .25, 1)), preset="glass")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=55)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: add_torus() got an unexpected keyword argument 'radius'\nGeometry Audit issues:\n- Floating disconnected object: Crown\n- Objects missing materials: Case",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Case", loc=(0, 0, .1), radius=.45, depth=.16)\n    add_torus("Bezel", loc=(0, 0, .18), radius=.45, minor_radius=.04)\n    add_cylinder("Crown", loc=(0, .85, .1), radius=.06, depth=.10)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Case", loc=(0, 0, .09), radius=.45, depth=.18, vertices=48), preset="brass")\n    set_procedural_material(add_torus("Bezel", loc=(0, 0, .18), major_radius=.44, minor_radius=.035), preset="gold")\n    set_procedural_material(add_cylinder("Dial", loc=(0, 0, .185), radius=.41, depth=.02, vertices=48), preset="porcelain")\n    add_strut("Crown_Stem", p0=(0, .44, .10), p1=(0, .54, .10), r0=.03, r1=.03, material_preset="brass")\n    set_procedural_material(add_cylinder("Crown", loc=(0, .56, .10), radius=.07, depth=.08, rot=(math.radians(90), 0, 0)), preset="gold")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=55)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: add_box() got an unexpected keyword argument 'size'",
        "bad": """def main():\n    clear_scene()\n    set_procedural_material(add_box("Pedestal", loc=(0, 0, .25), size=(1.2, 1.2, .5)), preset="stone")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    ped = add_box("Pedestal", loc=(0, 0, .25), scale=(1.2, 1.2, .5))\n    add_bevel(ped, width=.03, segments=3)\n    set_procedural_material(ped, preset="stone")\n    make_lathe("Urn", profile_rz=[(0, .5), (.26, .5), (.18, .66), (.34, .95), (.22, 1.15), (.28, 1.24), (0, 1.20)], segments=40, material_preset="marble")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: add_plane() got an unexpected keyword argument 'depth'",
        "bad": """def main():\n    clear_scene()\n    set_procedural_material(add_plane("Deck", loc=(0, 0, .02), width=2.5, depth=3.0), preset="oak")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    deck = add_box("Deck", loc=(0, 0, .06), scale=(2.5, 3.0, .12))\n    add_bevel(deck, width=.02, segments=2)\n    set_procedural_material(deck, preset="oak")\n    for sx in (-.9, .9):\n        add_strut(f"Post_{sx}", p0=(sx, -.9, .10), p1=(sx, -.9, .95), r0=.045, r1=.04, material_preset="oak")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="daylight")\n    auto_frame_camera(padding=1.45, lens=48)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: make_loft() got an unexpected keyword argument 'profile_rz'",
        "bad": """def main():\n    clear_scene()\n    make_loft("Tower", profile_rz=[(0, 0), (.5, 0), (.4, 2)], material_preset="stone")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    secs = [[(0, y, .12), (.75, y, .24), (.62, y, .92), (0, y, 1.02), (-.62, y, .92), (-.75, y, .24)] for y in (-1.4, 0, 1.4)]\n    hull = make_loft("Loft_Hull", sections=secs, material_preset="car_paint", color=(.14, .28, .58))\n    add_crease_edges(hull, angle_deg=32, crease=.85)\n    add_subsurf(hull, levels=1)\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "TypeError: make_tube_along_curve() got an unexpected keyword argument 'depth'",
        "bad": """def main():\n    clear_scene()\n    make_tube_along_curve("Arch", points=[(-1, 0, 0), (0, 0, 1.4), (1, 0, 0)], depth=.06, material_preset="brass")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_box("Base", loc=(0, 0, .06), scale=(2.3, .6, .12)), preset="marble")\n    make_tube_along_curve("Arch", points=[(-1.0, 0, .10), (-.6, 0, 1.05), (0, 0, 1.38), (.6, 0, 1.05), (1.0, 0, .10)], radius=.06, material_preset="brass")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Script defines build_sculpture() but never calls it!",
        "bad": """def build_sculpture():\n    clear_scene()\n    make_lathe("Vase", profile_rz=[(0, 0), (.26, 0), (.38, .48), (.20, .86), (.26, 1.0)], segments=40, material_preset="ceramic_glaze")\n    add_studio_lighting()\n    frame_all()""",
        "fix": """def build_sculpture():\n    clear_scene()\n    set_procedural_material(add_cylinder("Plinth", loc=(0, 0, .05), radius=.34, depth=.10), preset="walnut")\n    make_lathe("Vase", profile_rz=[(0, .10), (.26, .10), (.38, .58), (.20, .96), (.26, 1.10), (.22, 1.10), (.18, .96), (0, .20)], segments=48, material_preset="ceramic_glaze", color=(.12, .36, .52))\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=55)\n    frame_all()\n\nbuild_sculpture()""",
    },
    {
        "err": "SyntaxError at line 7: '(' was never closed\nGeometry Audit issues:\n- Objects missing materials: Base",
        "bad": """def main():\n    clear_scene()\n    add_box("Base", loc=(0, 0, .15), scale=(1.2, .8, .3)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    base = add_box("Base", loc=(0, 0, .15), scale=(1.2, .8, .3))\n    add_bevel(base, width=.025, segments=3)\n    set_procedural_material(base, preset="steel")\n    set_procedural_material(add_cylinder("Pillar", loc=(0, 0, .55), radius=.22, depth=.52), preset="brass")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Geometry Audit issues:\n- Floating disconnected object: Wing_Left, Wing_Right\n- Object sinks below ground: Hull",
        "bad": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Hull", loc=(0, 0, 0), radius=.3, depth=2.0, rot=(math.radians(90), 0, 0)), preset="steel")\n    set_procedural_material(add_box("Wing_Left", loc=(-1.2, 0, .8), scale=(1.2, .5, .06)), preset="car_paint")\n    set_procedural_material(add_box("Wing_Right", loc=(1.2, 0, .8), scale=(1.2, .5, .06)), preset="car_paint")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Hull", loc=(0, 0, .52), radius=.32, depth=2.2, rot=(math.radians(90), 0, 0)), preset="steel")\n    set_procedural_material(add_box("Wing_Main", loc=(0, -.1, .58), scale=(3.2, .55, .06)), preset="car_paint", color=(.78, .12, .10))\n    for sx in (-.42, .42):\n        add_strut(f"Gear_{sx}", p0=(sx * .4, -.3, .36), p1=(sx, -.4, .14), r0=.025, r1=.02, material_preset="steel")\n        make_wheel_assembly(f"W_{sx}", loc=(sx, -.4, .14), radius=.14, width=.08, spokes=4, axis="X", side=(-1 if sx < 0 else 1))\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Geometry Audit issues:\n- Objects missing materials: Pillar, Roof\n- Floating disconnected object: Lantern",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Pillar", loc=(0, 0, .5), radius=.25, depth=1.0)\n    add_cone("Roof", loc=(0, 0, 1.25), radius1=.35, radius2=0, depth=.5)\n    set_procedural_material(add_sphere("Lantern", loc=(0, 0, 2.2), radius=.15), preset="gold")\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    set_procedural_material(add_cylinder("Pillar", loc=(0, 0, .50), radius=.25, depth=1.0), preset="stone")\n    set_procedural_material(add_cone("Roof", loc=(0, 0, 1.25), radius1=.35, radius2=.04, depth=.50), preset="copper")\n    add_strut("Post", p0=(0, 0, 1.44), p1=(0, 0, 1.68), r0=.03, r1=.02, material_preset="brass")\n    set_procedural_material(add_sphere("Lantern", loc=(0, 0, 1.72), radius=.12), preset="emissive_neon", color=(1, .86, .45), emission=5)\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=50)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "SyntaxError at line 8: unmatched ')'",
        "bad": """def build_portal():\n    base = add_box("Plinth", loc=(0, 0, .08), scale=(2.8, 1.6, .16))\n    set_procedural_material(add_cylinder("T1", loc=(-1, 0, 1.0), radius=.4, depth=2.0), preset="stone"))\n    add_studio_lighting()\n    frame_all()\n\nbuild_portal()""",
        "fix": MASTERPIECES[82]["code"],
    },
    {
        "err": "SyntaxError at line 14: '(' was never closed",
        "bad": """def build_mech():\n    base = add_box("Pad", loc=(0, 0, .06), scale=(1.5, 1.3, .12))\n    set_procedural_material(add_box("Torso", loc=(0, 0, 1.4), scale=(.8, .6, .5)\n    add_studio_lighting()\n    frame_all()\n\nbuild_mech()""",
        "fix": MASTERPIECES[80]["code"],
    },
    {
        "err": "SyntaxError at line 30: '(' was never closed\nGeometry Audit issues:\n- Floating disconnected object: Mast",
        "bad": """def build_rover():\n    cab = add_box("Chassis", loc=(0, 0, .44), scale=(.8, 1.2, .3))\n    set_procedural_material(add_cylinder("Mast", loc=(0, -.3, 1.8), radius=.04, depth=.5\n    frame_all()""",
        "fix": MASTERPIECES[49]["code"],
    },
    {
        "err": "SyntaxError at line 12: '(' was never closed",
        "bad": """def build_rig():\n    st = [(-2.0, .7, .3, .8), (1.8, .8, .3, 1.3)]\n    set_procedural_material(add_box("Cab", loc=(0, 0, .7), scale=(1.6, 2.8, .8))\n    frame_all()""",
        "fix": MASTERPIECES[83]["code"],
    },
    {
        "err": "Geometry Audit issues:\n- Floating disconnected object: Shade\n- Objects missing materials: Base, Ring, Shade",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Base", loc=(0, 0, .04), radius=.28, depth=.08)\n    add_torus("Ring", loc=(0, 0, .5), major_radius=.22, minor_radius=.03)\n    add_cone("Shade", loc=(0, 0, 1.3), radius1=.25, radius2=.08, depth=.26)\n    add_studio_lighting()\n    frame_all()\n\nmain()""",
        "fix": """def main():\n    clear_scene()\n    make_lathe("Brass_Base", profile_rz=[(0, 0), (.30, 0), (.28, .08), (.10, .16), (0, .16)], segments=36, material_preset="brass")\n    add_strut("Stem", p0=(0, 0, .14), p1=(0, 0, 1.22), r0=.025, r1=.020, material_preset="brass")\n    set_procedural_material(add_torus("Trim_Ring", loc=(0, 0, .70), major_radius=.06, minor_radius=.018), preset="gold")\n    set_procedural_material(add_sphere("Bulb", loc=(0, 0, 1.24), radius=.06), preset="emissive_neon", color=(1, .86, .55), emission=6)\n    shade = add_cone("Lamp_Shade", loc=(0, 0, 1.32), radius1=.28, radius2=.10, depth=.28)\n    add_bevel(shade, width=.01, segments=2)\n    set_procedural_material(shade, preset="fabric", color=(.88, .84, .76))\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="warm_interior")\n    auto_frame_camera(padding=1.45, lens=52)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Geometry Audit issues:\n- Floating disconnected object: Sensor_0, Foot_0, Arm_0",
        "bad": """def main():\n    clear_scene()\n    add_box("Body", loc=(0, 0, 1.4), scale=(.8, .6, .6))\n    add_box("Foot_0", loc=(-.3, 0, .06), scale=(.2, .3, .12))\n    add_box("Sensor_0", loc=(0, 0, 2.2), scale=(.2, .2, .1))\n    frame_all()""",
        "fix": MASTERPIECES[81]["code"],
    },
    {
        "err": "Geometry Audit issues:\n- Floating disconnected object: Dial, Hand_H, Hand_M, Chain",
        "bad": """def main():\n    clear_scene()\n    make_lathe("Case", profile_rz=[(0, 0), (.45, 0), (.45, .14), (0, .14)], material_preset="brass")\n    add_cylinder("Dial", loc=(0, 0, .55), radius=.38, depth=.03)\n    add_box("Hand_H", loc=(0, 0, .75), scale=(.03, .22, .01))\n    frame_all()""",
        "fix": """def main():\n    clear_scene()\n    make_lathe("Stand", profile_rz=[(0, 0), (.52, 0), (.50, .06), (0, .06)], segments=40, material_preset="walnut")\n    make_lathe("Brass_Case", profile_rz=[(0, .06), (.42, .06), (.44, .18), (0, .18)], segments=48, material_preset="brass")\n    set_procedural_material(add_cylinder("Dial", loc=(0, 0, .185), radius=.36, depth=.02, vertices=48), preset="porcelain")\n    set_procedural_material(add_torus("Bezel", loc=(0, 0, .19), major_radius=.38, minor_radius=.025), preset="gold")\n    add_strut("Hand_H", p0=(0, 0, .20), p1=(.12, -.12, .20), r0=.012, r1=.006, material_preset="anodized_metal")\n    add_strut("Hand_M", p0=(0, 0, .20), p1=(-.06, -.26, .20), r0=.010, r1=.005, material_preset="anodized_metal")\n    make_tube_along_curve("Chain", points=[(0, .42, .14), (.18, .58, .08), (0, .74, .06)], radius=.018, material_preset="gold")\n    add_cyclorama_backdrop()\n    add_studio_lighting(style="studio")\n    auto_frame_camera(padding=1.45, lens=55)\n    frame_all()\n\nmain()""",
    },
    {
        "err": "Geometry Audit issues:\n- Objects missing materials: Base, Stem, Ring\n- Objects too sparse (meshes=3)",
        "bad": """def main():\n    clear_scene()\n    add_cylinder("Base", loc=(0, 0, .04), radius=.25, depth=.08)\n    add_cylinder("Stem", loc=(0, 0, .5), radius=.03, depth=.9)\n    add_torus("Ring", loc=(0, 0, .95), major_radius=.2, minor_radius=.02)\n    frame_all()""",
        "fix": MASTERPIECES[84]["code"],
    },
]


def _count_tokens_batch(rows: List[Dict[str, Any]]) -> List[int]:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
        for r in rows:
            tf.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp_path = tf.name

    py_code = f"""
import glob, json, os
from transformers import AutoTokenizer
snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/*")))[0]
tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
counts = []
with open({tmp_path!r}, "r", encoding="utf-8") as f:
    for ln in f:
        row = json.loads(ln)
        txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        counts.append(len(tok.encode(txt)))
print("TOK_COUNTS:" + json.dumps(counts))
"""
    try:
        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        proc = subprocess.run([TRAIN_PY, "-c", py_code], capture_output=True, text=True, timeout=60, env=env)
        for ln in proc.stdout.splitlines():
            if ln.startswith("TOK_COUNTS:"):
                return json.loads(ln.split("TOK_COUNTS:", 1)[1])
    except Exception:
        pass
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return [len(json.dumps(r)) // 3 for r in rows]


def _verify_scripts_in_headless_blender(scripts: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump([{"id": sid, "code": code} for sid, code in scripts], tf)
        in_path = tf.name

    runner_code = f"""
import json, sys
sys.path.insert(0, {os.path.join(WORKSPACE_DIR, 'integrations')!r})
import docai_blender_bridge as b
items = json.load(open({in_path!r}, 'r', encoding='utf-8'))
results = []
for it in items:
    res = b._execute_request({{'cmd': 'exec', 'code': it['code']}})
    audit = res.get('audit') or {{}}
    results.append({{
        'id': it['id'],
        'ok': bool(res.get('ok')),
        'error': res.get('error', ''),
        'traceback': res.get('traceback', '')[-600:],
        'mesh_count': int(audit.get('mesh_count') or 0),
        'total_polygons': int(audit.get('total_polygons') or 0),
        'issues': audit.get('issues') or [],
    }})
print('VERIFY_RESULTS:' + json.dumps(results))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as rf:
        rf.write(runner_code)
        runner_path = rf.name

    try:
        proc = subprocess.run(
            [BLENDER_BIN, "--background", "--python-exit-code", "1", "--python", runner_path],
            capture_output=True, text=True, timeout=300,
        )
        for ln in proc.stdout.splitlines():
            if ln.startswith("VERIFY_RESULTS:"):
                return json.loads(ln.split("VERIFY_RESULTS:", 1)[1])
        raise RuntimeError(f"Blender verify produced no output (rc={proc.returncode}): {proc.stderr[-600:]}")
    finally:
        for p in (in_path, runner_path):
            try:
                os.remove(p)
            except OSError:
                pass


def _make_row(system: str, user: str, assistant: str, family: str) -> Dict[str, Any]:
    return {
        "_family": family,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }


def build_dataset(verify_blender: bool = False) -> Dict[str, Any]:
    os.makedirs(BLENDER_DATA_DIR, exist_ok=True)
    raw_rows: List[Dict[str, Any]] = []
    mp_by_id = {m["id"]: m for m in MASTERPIECES}

    # Safety-check all masterpieces, upgrades, and debug fixes
    verify_batch: List[Tuple[str, str]] = []
    for mp in MASTERPIECES:
        errs = validate_blender_script_safety(mp["code"])
        if errs:
            raise RuntimeError(f"Masterpiece '{mp['id']}' failed safety check: {errs}")
        verify_batch.append((f"mp:{mp['id']}", mp["code"]))

    for idx, dbg in enumerate(DEBUG_REPAIRS):
        errs = validate_blender_script_safety(dbg["fix"])
        if errs:
            raise RuntimeError(f"Debug fix #{idx} failed safety check: {errs}")
        verify_batch.append((f"dbg:{idx}", dbg["fix"]))

    if verify_blender:
        print(f"=== Verifying {len(verify_batch)} Scripts (Masterpieces + Debug Fixes) in Headless Blender 5.3 ===")
        v_res = _verify_scripts_in_headless_blender(verify_batch)
        failures = []
        for r in v_res:
            ok = r["ok"] and r["issues"] == [] and r["mesh_count"] >= 2 and r["total_polygons"] >= 100
            if r["id"].startswith("mp:") and r["id"] != "mp:soccer_ball":
                ok = ok and r["mesh_count"] >= 4 and r["total_polygons"] >= 300
            print(f"  [{'PASS' if ok else 'FAIL'}] {r['id']:28s} meshes={r['mesh_count']:3d} polys={r['total_polygons']:6d} issues={r['issues']}")
            if not ok:
                failures.append(r)
        if failures:
            raise RuntimeError(f"{len(failures)} scripts failed headless Blender 5.3 verification: {failures[:3]}")

    # 1. Curated Masterpieces (2 diverse prompts each — zero subassembly noise!)
    for mp in MASTERPIECES:
        for p_idx, prompt in enumerate(mp["prompts"]):
            if p_idx == 0:
                u = f"User Request: {prompt}\nWrite a complete modular Blender 5.3 Python script."
            else:
                u = f"User Request: {prompt}\nOutput ONLY raw Blender 5.3 Python code ending with main()."
            raw_rows.append(_make_row(NATIVE_BLENDER_SYSTEM_PROMPT, u, mp["code"], "curated_masterpiece"))

    # 2. Blueprint JSON examples
    for user_bp, bp_json in BLUEPRINT_EXAMPLES:
        raw_rows.append(_make_row(BLUEPRINT_SYSTEM_PROMPT, user_bp, json.dumps(bp_json, ensure_ascii=False), "blueprint_json"))

    # 3. Iterative Upgrades (verified masterpiece targets)
    for mp_id, goal, defects, before in UPGRADE_SPEC:
        after_code = mp_by_id[mp_id]["code"]
        u = (
            f"Active Focus: {goal}\n\n"
            f"Observed Defects & Audit Issues:\n{defects}\n\n"
            f"Current Best Working Blender 5.3 Script:\n```python\n{before}\n```\n\n"
            "Upgrade cleanly with rich BMesh geometry and PBR materials. Output ONLY the full updated executable Python script."
        )
        raw_rows.append(_make_row(NATIVE_BLENDER_SYSTEM_PROMPT, u, after_code, "iterative_upgrade"))

    # 4. Targeted Debug Repairs
    for dbg in DEBUG_REPAIRS:
        u = (
            f"The Blender 5.3 script failed with:\n{dbg['err']}\n\n"
            f"Failing Script:\n```python\n{dbg['bad']}\n```\n\n"
            "Fix the exact error completely. Output ONLY raw executable Python code starting with clear_scene() or def (never JSON)."
        )
        raw_rows.append(_make_row(NATIVE_BLENDER_SYSTEM_PROMPT, u, dbg["fix"], "debug_repair"))

    # 5. Any verified self-play examples recorded by blender_trainer.py
    selfplay_path = os.path.join(BLENDER_DATA_DIR, "selfplay.jsonl")
    selfplay_count = 0
    if os.path.isfile(selfplay_path):
        with open(selfplay_path, "r", encoding="utf-8") as sf:
            for ln in sf:
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                    if "messages" in row and len(row["messages"]) == 3:
                        raw_rows.append({"_family": "selfplay", "messages": row["messages"]})
                        selfplay_count += 1
                except Exception:
                    pass

    # Token-length check (MAX_SEQ_TOKENS = 1240 -> zero drops expected!)
    tok_counts = _count_tokens_batch(raw_rows)
    kept: List[Dict[str, Any]] = []
    dropped_rows: List[Tuple[str, int]] = []
    max_tok = 0
    for row, tlen in zip(raw_rows, tok_counts):
        if tlen <= MAX_SEQ_TOKENS:
            kept.append(row)
            max_tok = max(max_tok, tlen)
        else:
            dropped_rows.append((row["_family"], tlen))

    if dropped_rows:
        print(f"WARNING: {len(dropped_rows)} rows exceeded {MAX_SEQ_TOKENS} tokens: {dropped_rows[:5]}")

    rng = random.Random(42)
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for r in kept:
        by_fam.setdefault(r["_family"], []).append(r)

    train_rows, valid_rows, test_rows = [], [], []
    fam_counts: Dict[str, int] = {}
    for fam, items in sorted(by_fam.items()):
        rng.shuffle(items)
        fam_counts[fam] = len(items)
        n = len(items)
        n_val = max(1, round(n * 0.12)) if n >= 5 else 0
        n_test = max(1, round(n * 0.06)) if n >= 10 else 0
        valid_rows.extend(items[:n_val])
        test_rows.extend(items[n_val : n_val + n_test])
        train_rows.extend(items[n_val + n_test :])

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    rng.shuffle(test_rows)

    def _write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    _write_jsonl(os.path.join(BLENDER_DATA_DIR, "train.jsonl"), train_rows)
    _write_jsonl(os.path.join(BLENDER_DATA_DIR, "valid.jsonl"), valid_rows)
    _write_jsonl(os.path.join(BLENDER_DATA_DIR, "test.jsonl"), test_rows)

    stats = {
        "total_kept": len(kept),
        "dropped_over_token_limit": len(dropped_rows),
        "max_tokens_observed": max_tok,
        "train_count": len(train_rows),
        "valid_count": len(valid_rows),
        "test_count": len(test_rows),
        "selfplay_count": selfplay_count,
        "family_counts": fam_counts,
    }
    with open(os.path.join(BLENDER_DATA_DIR, "dataset_stats.json"), "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)

    print("\n=== Round 2 Blender Heavy 3D Dataset Built ===")
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Round 2 Blender 5.3 Heavy 3D LoRA dataset")
    parser.add_argument("--verify-blender", action="store_true")
    args = parser.parse_args()
    build_dataset(verify_blender=args.verify_blender)
