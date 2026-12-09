#!/usr/bin/env python3
"""
Dedicated 12-Task Heavy 3D Blender 5.3 Evaluation Harness (100% Offline).
Grades a target Native MLX model (e.g. myai-v2-native vs myai-blender-3d) across:
  - 8 Unseen Heavy 3D Build Prompts (executed in real headless Blender 5.3)
  - 2 Heavy 3D Blueprint JSON Design Prompts
  - 2 Blender 5.3 Auto-Debug Repair & Iterative Upgrade Prompts (executed in Blender 5.3)

Pass criteria for 3D code tasks:
  1. syntax_ok: passes validate_blender_script_safety()
  2. exec_ok: executes cleanly in headless Blender 5.3
  3. audit_clean: Blender scene_audit()['issues'] == [] (grounded, connected, all meshes textured)
  4. heavy_3d: uses >= 2 advanced studio generators/modifiers AND >= 5 meshes AND >= 500 polygons
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
from typing import Any, Dict, List, Optional

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

from blender_master_builder import (
    BLUEPRINT_SYSTEM_PROMPT,
    extract_python_code,
    validate_blender_script_safety,
)
from build_blender_lora_dataset import NATIVE_BLENDER_SYSTEM_PROMPT
from llm_provider import extract_json_object
from myai_native_client import DEFAULT_NATIVE_MODEL, NativeMLXClient

BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
TRAIN_PY = os.path.join(APP_SUPPORT_MYAI, "train_venv", "bin", "python")
WORKER_SCRIPT = os.path.join(WORKSPACE_DIR, "myai_mlx_worker.py")

ADVANCED_GENERATORS = (
    "make_lathe",
    "make_loft",
    "make_tube_along_curve",
    "make_extruded_profile",
    "make_metaball_organic",
    "make_wheel_assembly",
    "add_wheel_assembly",
    "make_truncated_icosahedron",
    "make_american_football",
    "add_strut",
    "bool_op",
    "add_bevel",
    "add_crease_edges",
    "add_subsurf",
    "add_solidify",
    "add_array",
    "add_displace_noise",
    "add_weighted_normals",
    "set_procedural_material",
)

UNSEEN_BUILD_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "biplane_aircraft",
        "prompt": "Build a heavy 3D vintage biplane fighter aircraft with twin wings, struts, radial propeller, landing gear, and cockpit in Blender",
    },
    {
        "id": "steampunk_pocket_watch",
        "prompt": "Model a detailed steampunk brass pocket watch with open hinged lid, gears, hands, and chain loop on dark walnut in Blender",
    },
    {
        "id": "gothic_cathedral_portal",
        "prompt": "Create a detailed 3D gothic stone cathedral entrance with twin bell towers, arched recessed portal, rose window, and steep pitched roof in Blender",
    },
    {
        "id": "scifi_mech_walker",
        "prompt": "Build a heavy 3D futuristic bipedal sci-fi mech walker with articulated legs, armored cockpit torso, twin shoulder cannons, and baseplate in Blender",
    },
    {
        "id": "seated_owl",
        "prompt": "Sculpt a seated stylized owl with curved body, tufted ears, hooked beak, glossy amber eyes, wings, and wooden perch in Blender",
    },
    {
        "id": "grand_piano",
        "prompt": "Build a detailed 3D classic grand piano with curved body, open lid propped on a strut, keybed, music rack, and three tapered legs in Blender",
    },
    {
        "id": "expedition_truck",
        "prompt": "Model an off-road armored expedition truck with sculpted cab, cargo rack, spare wheel, bullbar, and four detailed alloy wheels in Blender",
    },
    {
        "id": "medieval_trebuchet",
        "prompt": "Build a detailed 3D medieval trebuchet siege catapult with timber A-frame struts, counterweight box, throwing arm, and sling on rocky ground in Blender",
    },
]

BLUEPRINT_TASKS: List[Dict[str, str]] = [
    {
        "id": "bp_biplane",
        "prompt": "User Request: Build a vintage biplane fighter aircraft with twin wings, struts, radial propeller, and landing gear in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.",
    },
    {
        "id": "bp_grand_piano",
        "prompt": "User Request: Build a classic concert grand piano with curved body, open lid, keybed, and three tapered legs in Blender\nTarget Effort: master. Create the comprehensive blueprint JSON.",
    },
]

REPAIR_AND_UPGRADE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "debug_repair_lamp",
        "kind": "repair",
        "min_meshes": 4,
        "min_polys": 300,
        "prompt": (
            "The Blender 5.3 script failed with:\n"
            "TypeError: add_torus() got an unexpected keyword argument 'radius'\n"
            "Geometry Audit issues:\n- Floating disconnected object: Shade\n- Objects missing materials: Base\n\n"
            "Failing Script:\n```python\n"
            "def main():\n"
            "    clear_scene()\n"
            "    add_cylinder('Base', loc=(0, 0, 0.04), radius=0.28, depth=0.08)\n"
            "    add_torus('Ring', loc=(0, 0, 0.5), radius=0.22, minor_radius=0.03)\n"
            "    add_cone('Shade', loc=(0, 0, 1.3), radius1=0.25, radius2=0.08, depth=0.26)\n"
            "    add_studio_lighting()\n"
            "    frame_all()\n\n"
            "main()\n```\n\n"
            "Fix the exact error completely so all objects are connected, grounded on Z=0, and textured. Output ONLY raw executable Python code starting with clear_scene() or def (never JSON)."
        ),
    },
    {
        "id": "upgrade_rover",
        "kind": "upgrade",
        "min_meshes": 8,
        "min_polys": 1000,
        "prompt": (
            "Active Focus: Stage 2 (Secondary & Micro Geometry): Upgrade basic rover blockout into a heavy 3D lunar expedition rover with sculpted chassis, 4 make_wheel_assembly wheels, suspension struts, solar mast, and camera head.\n\n"
            "Observed Defects & Audit Issues:\n- Plain boxes and discs look primitive\n- Missing suspension struts, antenna dish, and procedural PBR materials\n\n"
            "Current Best Working Blender 5.3 Script:\n```python\n"
            "def main():\n"
            "    clear_scene()\n"
            "    add_box('RoverBody', loc=(0, 0, 0.55), scale=(1.2, 1.8, 0.45), color=(0.8, 0.8, 0.8))\n"
            "    for wx in (-0.75, 0.75):\n"
            "        for wy in (-0.65, 0.65):\n"
            "            add_cylinder(f'W_{wx}_{wy}', loc=(wx, wy, 0.30), radius=0.30, depth=0.18, rot=(0, math.radians(90), 0), color=(0.1, 0.1, 0.1))\n"
            "    add_studio_lighting()\n"
            "    frame_all()\n\n"
            "main()\n```\n\n"
            "Upgrade cleanly with rich BMesh geometry and PBR materials. Output ONLY the full updated executable Python script."
        ),
    },
]


def _run_blender_batch(items: List[Dict[str, str]]) -> Dict[str, Dict[str, Any]]:
    """Executes all generated Blender scripts inside one headless Blender 5.3 process."""
    if not items:
        return {}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(items, tf)
        in_path = tf.name

    runner_code = f"""
import json, sys
sys.path.insert(0, {os.path.join(WORKSPACE_DIR, 'integrations')!r})
import docai_blender_bridge as b
items = json.load(open({in_path!r}, 'r', encoding='utf-8'))
out = {{}}
for it in items:
    res = b._execute_request({{'cmd': 'exec', 'code': it['code']}})
    audit = res.get('audit') or {{}}
    out[it['id']] = {{
        'exec_ok': bool(res.get('ok')),
        'error': (res.get('error') or '')[:300],
        'mesh_count': int(audit.get('mesh_count') or 0),
        'total_polygons': int(audit.get('total_polygons') or 0),
        'issues': audit.get('issues') or [],
    }}
print('EVAL_BLENDER_JSON:' + json.dumps(out))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as rf:
        rf.write(runner_code)
        runner_path = rf.name

    try:
        proc = subprocess.run(
            [BLENDER_BIN, "--background", "--python-exit-code", "1", "--python", runner_path],
            capture_output=True, text=True, timeout=240,
        )
        for ln in proc.stdout.splitlines():
            if ln.startswith("EVAL_BLENDER_JSON:"):
                return json.loads(ln.split("EVAL_BLENDER_JSON:", 1)[1])
        return {}
    finally:
        for p in (in_path, runner_path):
            try:
                os.remove(p)
            except OSError:
                pass


def _chat_text_retry(client: NativeMLXClient, **kwargs: Any) -> str:
    """Retries transient HTTP 499 / connection interruptions on the shared local MLX worker."""
    last_exc: Exception = RuntimeError("Unknown chat error")
    for attempt in range(3):
        try:
            return client.chat_text(**kwargs)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code != 499 or attempt >= 2:
                raise
        except ConnectionError as exc:
            last_exc = exc
            if attempt >= 2:
                raise
        print(f"  [WARN] Transient {last_exc!r} on local MLX worker; warming up and retrying ({attempt + 1}/2)...", flush=True)
        time.sleep(3.0)
        client.ensure_running(timeout=20.0)
        client.warmup_model(str(kwargs.get("model") or DEFAULT_NATIVE_MODEL))
    raise last_exc


def _start_isolated_worker(port: int) -> subprocess.Popen:
    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)
    proc = subprocess.Popen(
        [TRAIN_PY, "-u", WORKER_SCRIPT, "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    probe = NativeMLXClient(base_url=f"http://127.0.0.1:{port}")
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Isolated MLX worker exited early on port {port} (rc={proc.returncode})")
        if probe.is_running():
            return proc
        time.sleep(0.4)
    proc.terminate()
    raise RuntimeError(f"Timed out waiting for isolated MLX worker on port {port}")


def _stop_isolated_worker(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def evaluate_model(model: str = DEFAULT_NATIVE_MODEL, save_path: str = "", port: int = 11439) -> Dict[str, Any]:
    iso_proc: Optional[subprocess.Popen] = None
    try:
        if int(port) != 11439:
            iso_proc = _start_isolated_worker(int(port))
            client = NativeMLXClient(base_url=f"http://127.0.0.1:{int(port)}")
        else:
            client = NativeMLXClient()
            if not client.ensure_running(timeout=30.0):
                raise RuntimeError("Native MLX worker failed to start.")
        return _evaluate_with_client(client=client, model=model, save_path=save_path)
    finally:
        _stop_isolated_worker(iso_proc)


def _evaluate_with_client(client: NativeMLXClient, model: str = DEFAULT_NATIVE_MODEL, save_path: str = "") -> Dict[str, Any]:
    client.warmup_model(model)

    generated_code_items: List[Dict[str, str]] = []
    task_records: List[Dict[str, Any]] = []

    # 1. Generate 8 unseen heavy 3D build scripts + 2 repair/upgrade scripts
    all_code_tasks = [
        {
            "id": t["id"],
            "family": "unseen_build",
            "user_prompt": f"User Request: {t['prompt']}\nWrite a complete modular Blender 5.3 Python script.",
            "min_meshes": 5,
            "min_polys": 500,
        }
        for t in UNSEEN_BUILD_PROMPTS
    ] + [
        {
            "id": t["id"],
            "family": t["kind"],
            "user_prompt": t["prompt"],
            "min_meshes": t["min_meshes"],
            "min_polys": t["min_polys"],
        }
        for t in REPAIR_AND_UPGRADE_TASKS
    ]

    for t in all_code_tasks:
        t0 = time.monotonic()
        raw = _chat_text_retry(
            client,
            model=model,
            messages=[{"role": "user", "content": t["user_prompt"]}],
            system=NATIVE_BLENDER_SYSTEM_PROMPT,
            temperature=0.12,
            num_predict=1800,
            num_ctx=2048,
            timeout=180.0,
            repetition_penalty=1.04,
        )
        lat = round(time.monotonic() - t0, 2)
        code = extract_python_code(raw)
        safety_errs = validate_blender_script_safety(code)
        if safety_errs and any("never calls main()" in e for e in safety_errs):
            code = code.rstrip() + "\n\nmain()\n"
            safety_errs = validate_blender_script_safety(code)
        elif safety_errs and any("never calls it!" in e for e in safety_errs):
            for e in safety_errs:
                if "defines build_" in e:
                    fn_part = e.split("defines ", 1)[1].split("()")[0].strip()
                    code = code.rstrip() + f"\n\n{fn_part}()\n"
                    break
            safety_errs = validate_blender_script_safety(code)
        adv_used = [g for g in ADVANCED_GENERATORS if g in code]
        rec = {
            "id": t["id"],
            "family": t["family"],
            "user_prompt": t["user_prompt"],
            "latency_sec": lat,
            "syntax_ok": len(safety_errs) == 0,
            "safety_errs": safety_errs,
            "adv_helpers_count": len(adv_used),
            "adv_helpers": adv_used,
            "min_meshes": t["min_meshes"],
            "min_polys": t["min_polys"],
            "code_chars": len(code),
            "code": code,
        }
        task_records.append(rec)
        if rec["syntax_ok"]:
            generated_code_items.append({"id": t["id"], "code": code})
        print(f"  [GEN] {t['id']:24s} {lat:5.1f}s syntax_ok={rec['syntax_ok']} adv={len(adv_used)} chars={len(code)}")

    # Unload MLX before opening headless Blender to give 8GB RAM breathing room
    client.unload_model()
    time.sleep(0.5)

    blender_results = _run_blender_batch(generated_code_items)

    # Pass@1 grading + queue failed code tasks for 1-retry auto-debug (Pass@2)
    retry_prompts: List[Dict[str, Any]] = []
    for rec in task_records:
        tid = rec["id"]
        br = blender_results.get(tid, {"exec_ok": False, "mesh_count": 0, "total_polygons": 0, "issues": ["syntax_failed"], "error": "; ".join(rec["safety_errs"])})
        exec_ok = bool(br.get("exec_ok"))
        issues = br.get("issues") or []
        audit_clean = exec_ok and len(issues) == 0
        meshes = int(br.get("mesh_count") or 0)
        polys = int(br.get("total_polygons") or 0)
        heavy_ok = (rec["adv_helpers_count"] >= 2) and (meshes >= rec["min_meshes"]) and (polys >= rec["min_polys"])
        passed = rec["syntax_ok"] and exec_ok and audit_clean and heavy_ok

        rec["exec_ok"] = exec_ok
        rec["audit_clean"] = audit_clean
        rec["heavy_3d"] = heavy_ok
        rec["passed"] = passed
        rec["passed_at_2"] = passed
        rec["mesh_count"] = meshes
        rec["total_polygons"] = polys
        rec["issues"] = issues
        rec["error"] = br.get("error", "")

        if not passed:
            err_parts = []
            if rec["safety_errs"]:
                err_parts.extend(rec["safety_errs"])
            if rec["error"]:
                err_parts.append(rec["error"])
            if issues:
                err_parts.append("Geometry Audit issues:\n- " + "\n- ".join(str(x) for x in issues))
            if audit_clean and not heavy_ok:
                err_parts.append(f"Geometry too sparse (meshes={meshes}, polys={polys}, adv={rec['adv_helpers_count']}); enrich with studio helpers and procedural PBR.")
            err_msg = "\n".join(err_parts) or "Unknown error"
            if rec["family"] == "repair":
                r_prompt = (
                    f"The Blender 5.3 script failed with:\n{err_msg[:600]}\n\n"
                    f"Failing Script:\n```python\n{rec['code'][:1800]}\n```\n\n"
                    "Fix the exact error completely. Output ONLY raw executable Python code starting with clear_scene() or def (never JSON)."
                )
            else:
                r_prompt = (
                    f"{rec['user_prompt']}\n\n"
                    f"IMPORTANT: Your previous attempt failed with:\n{err_msg[:450]}\n"
                    "Write a fresh, clean, grounded, fully connected modular Blender 5.3 script that completely avoids that error "
                    "(check every parenthesis, use .location not .loc, connect every part down to Z=0, texture every mesh)."
                )
            retry_prompts.append({"rec": rec, "prompt": r_prompt})

    # Run Pass@2 auto-debug generation + Blender verification for failed tasks
    if retry_prompts:
        client.warmup_model(model)
        retry_blender_items: List[Dict[str, str]] = []
        for item in retry_prompts:
            rec = item["rec"]
            raw2 = _chat_text_retry(
                client,
                model=model,
                messages=[{"role": "user", "content": item["prompt"]}],
                system=NATIVE_BLENDER_SYSTEM_PROMPT,
                temperature=0.32,
                num_predict=1800,
                num_ctx=2048,
                timeout=180.0,
                repetition_penalty=1.04,
            )
            code2 = extract_python_code(raw2)
            s_errs2 = validate_blender_script_safety(code2)
            if s_errs2 and any("never calls main()" in e for e in s_errs2):
                code2 = code2.rstrip() + "\n\nmain()\n"
                s_errs2 = validate_blender_script_safety(code2)
            elif s_errs2 and any("never calls it!" in e for e in s_errs2):
                for e in s_errs2:
                    if "defines build_" in e:
                        fn_part = e.split("defines ", 1)[1].split("()")[0].strip()
                        code2 = code2.rstrip() + f"\n\n{fn_part}()\n"
                        break
                s_errs2 = validate_blender_script_safety(code2)
            adv2 = [g for g in ADVANCED_GENERATORS if g in code2]
            rec["retry_syntax_ok"] = len(s_errs2) == 0
            rec["retry_adv_count"] = len(adv2)
            if rec["retry_syntax_ok"]:
                retry_blender_items.append({"id": rec["id"], "code": code2})
            print(f"  [RTRY] {rec['id']:23s} syntax_ok={rec['retry_syntax_ok']} adv={len(adv2)} chars={len(code2)}")

        client.unload_model()
        time.sleep(0.5)
        br2_map = _run_blender_batch(retry_blender_items)
        for item in retry_prompts:
            rec = item["rec"]
            br2 = br2_map.get(rec["id"], {})
            ex2 = bool(br2.get("exec_ok"))
            iss2 = br2.get("issues") or []
            aud2 = ex2 and len(iss2) == 0
            m2 = int(br2.get("mesh_count") or 0)
            p2 = int(br2.get("total_polygons") or 0)
            hv2 = (rec.get("retry_adv_count", 0) >= 2) and (m2 >= rec["min_meshes"]) and (p2 >= rec["min_polys"])
            rec["passed_at_2"] = bool(rec.get("retry_syntax_ok") and ex2 and aud2 and hv2)
            if rec["passed_at_2"]:
                rec["retry_meshes"] = m2
                rec["retry_polys"] = p2

    # 2. Evaluate 2 Blueprint JSON tasks
    client.warmup_model(model)
    bp_records: List[Dict[str, Any]] = []
    for bp in BLUEPRINT_TASKS:
        t0 = time.monotonic()
        raw = _chat_text_retry(
            client,
            model=model,
            messages=[{"role": "user", "content": bp["prompt"]}],
            system=BLUEPRINT_SYSTEM_PROMPT,
            temperature=0.1,
            num_predict=900,
            num_ctx=1200,
            timeout=120.0,
        )
        lat = round(time.monotonic() - t0, 2)
        obj = extract_json_object(raw)
        comps = obj.get("components") if isinstance(obj, dict) else None
        ok = (
            isinstance(obj, dict)
            and bool(obj.get("subject_type"))
            and isinstance(obj.get("real_world_dimensions"), list)
            and len(obj.get("real_world_dimensions", [])) == 3
            and isinstance(comps, list)
            and len(comps) >= 3
            and isinstance(obj.get("perfection_checklist"), list)
            and len(obj.get("perfection_checklist", [])) >= 3
        )
        bp_records.append({
            "id": bp["id"],
            "family": "blueprint_json",
            "latency_sec": lat,
            "passed": ok,
            "passed_at_2": ok,
            "components_count": len(comps) if isinstance(comps, list) else 0,
        })
        print(f"  [BP ] {bp['id']:24s} {lat:5.1f}s passed={ok} comps={bp_records[-1]['components_count']}")

    # Aggregate results
    passed_total = 0
    passed_at_2_total = 0
    exec_ok_cnt = 0
    audit_clean_cnt = 0
    heavy_3d_cnt = 0
    total_polys = 0
    total_meshes = 0
    latencies: List[float] = []

    print("\n=== Heavy 3D Blender 5.3 Evaluation Breakdown ===")
    for rec in task_records:
        tid = rec["id"]
        exec_ok = rec["exec_ok"]
        audit_clean = rec["audit_clean"]
        heavy_ok = rec["heavy_3d"]
        passed = rec["passed"]
        meshes = rec["mesh_count"]
        polys = rec["total_polygons"]
        issues = rec["issues"]

        if exec_ok:
            exec_ok_cnt += 1
        if audit_clean:
            audit_clean_cnt += 1
        if heavy_ok:
            heavy_3d_cnt += 1
        if passed:
            passed_total += 1
        if rec["passed_at_2"]:
            passed_at_2_total += 1
        total_polys += polys
        total_meshes += meshes
        latencies.append(rec["latency_sec"])

        tag = "PASS" if passed else ("P@2 " if rec["passed_at_2"] else "FAIL")
        print(
            f"  [{tag}] {tid:24s} ({rec['family']:12s}) | exec={exec_ok} audit={audit_clean} "
            f"heavy={heavy_ok} p@2={rec['passed_at_2']} meshes={meshes:2d} polys={polys:5d} adv={rec['adv_helpers_count']:2d} "
            f"lat={rec['latency_sec']:.1f}s err={rec['error'][:55] or issues[:2]}"
        )

    for bpr in bp_records:
        latencies.append(bpr["latency_sec"])
        if bpr["passed"]:
            passed_total += 1
        if bpr["passed_at_2"]:
            passed_at_2_total += 1
        print(f"  [{'PASS' if bpr['passed'] else 'FAIL'}] {bpr['id']:24s} (blueprint_json) | comps={bpr['components_count']} lat={bpr['latency_sec']:.1f}s")

    n_code = len(task_records)
    n_total = n_code + len(bp_records)
    summary = {
        "model": model,
        "total_tasks": n_total,
        "passed": passed_total,
        "pass_rate_pct": round(100.0 * passed_total / max(1, n_total), 1),
        "passed_at_2": passed_at_2_total,
        "pass_at_2_pct": round(100.0 * passed_at_2_total / max(1, n_total), 1),
        "code_tasks": n_code,
        "syntax_ok": sum(1 for r in task_records if r["syntax_ok"]),
        "exec_ok": exec_ok_cnt,
        "audit_clean": audit_clean_cnt,
        "heavy_3d": heavy_3d_cnt,
        "blueprint_ok": sum(1 for r in bp_records if r["passed"]),
        "avg_meshes": round(total_meshes / max(1, n_code), 1),
        "avg_polygons": round(total_polys / max(1, n_code), 1),
        "avg_latency_sec": round(sum(latencies) / max(1, len(latencies)), 2),
        "tasks": [{k: v for k, v in r.items() if k not in ("code", "user_prompt")} for r in task_records] + bp_records,
    }

    print("\n=== SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "tasks"}, indent=2))

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Native MLX model on 12 heavy 3D Blender tasks")
    parser.add_argument("--model", default=DEFAULT_NATIVE_MODEL)
    parser.add_argument("--save", default="")
    parser.add_argument("--port", type=int, default=11439)
    args = parser.parse_args()
    evaluate_model(model=args.model, save_path=args.save, port=args.port)
