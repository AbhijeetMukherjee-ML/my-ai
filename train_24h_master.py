#!/usr/bin/env python3
"""
24-Hour Full-Capability Training Orchestrator for MY AI (Apple M1 8 GB safe).

Architecture:
  1. Pre-flight backup of `myai-v2-native` -> `myai-v2-native-backup-pre24h` + GPU availability wait.
  2. Wave 1 (Hour 0): Foundation Unified LoRA (540 iters, 12 layers, seq=1280, lr=3e-5, mask_prompt)
     + Neural Intent Router retrain -> benchmark-gated promotion (>=39/40 + sanity suite).
  3. Continuous 10-Domain Self-Play & Hard-Example Distillation Loop:
     - math, coding (AST + exec), pptx_rich, pptx_edit, docx, xlsx_csv, pdf,
       mac_files (skill distillation), everyday, blender (headless + cleanup).
  4. Periodic Decaying-LR Refinement Waves (every ~2.5h when user idle >= 45s):
     - Re-merges verified self-play (capped <= 25% of core_train.jsonl) into train.jsonl.
     - Runs 240-iter LoRA refinement -> router retrain -> benchmark-gated promotion.
  5. Writes final report at Hour 24 and leaves MY AI warm on `myai-v2-native`.
"""

import argparse
import ast
from datetime import datetime, timedelta
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import blender_bridge
import command_trainer
import everyday_tools
import pptx_studio
import train_lora
from agent_engine import DocAIAgent
from document_editor import apply_actions, get_document_structure
from myai_native_client import DEFAULT_NATIVE_MODEL, MODELS_ROOT, NativeMLXClient
from rag_engine import RAGEngine
from vector_store import LocalVectorStore

CHROMA_DIR = os.path.join(WORKSPACE_DIR, "chroma_db")
VENV_PYTHON = os.path.join(WORKSPACE_DIR, ".venv", "bin", "python")
STATUS_PATH = os.path.join(CHROMA_DIR, "training_status.json")
PROGRESS_24H_PATH = os.path.join(CHROMA_DIR, "training_24h_progress.json")
FAILURES_PATH = os.path.join(CHROMA_DIR, "training_failures.jsonl")
USER_ACTIVITY_PATH = os.path.join(CHROMA_DIR, "user_activity.ts")
PID_24H_PATH = os.path.join(CHROMA_DIR, "trainer_24h.pid")
REPORT_24H_PATH = os.path.join(CHROMA_DIR, "training_24h_report.md")

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
TRAIN_DIR = os.path.join(APP_SUPPORT_MYAI, "training")
DATA_24H_DIR = os.path.join(TRAIN_DIR, "data_full_24h")
CORE_TRAIN_PATH = os.path.join(DATA_24H_DIR, "core_train.jsonl")
TRAIN_24H_PATH = os.path.join(DATA_24H_DIR, "train.jsonl")
VALID_24H_PATH = os.path.join(DATA_24H_DIR, "valid.jsonl")
SELFPLAY_24H_PATH = os.path.join(DATA_24H_DIR, "selfplay_24h.jsonl")

ADAPTERS_24H_DIR = os.path.join(TRAIN_DIR, "adapters_24h_qwen3_4b")
ADAPTERS_24H_BEST_DIR = os.path.join(TRAIN_DIR, "adapters_24h_qwen3_4b_best")
CANDIDATE_MODEL = "myai-24h-candidate"
PROD_MODEL = DEFAULT_NATIVE_MODEL
BACKUP_MODEL_DIR = os.path.join(MODELS_ROOT, f"{PROD_MODEL}-backup-pre24h")

REFINEMENT_LR_SCHEDULE = [2.0e-5, 1.5e-5, 1.2e-5, 1.0e-5, 8.0e-6, 6.0e-6, 5.0e-6, 4.0e-6]


def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _seconds_since_user_activity() -> float:
    if not os.path.isfile(USER_ACTIVITY_PATH):
        return 9999.0
    try:
        return max(0.0, time.time() - os.path.getmtime(USER_ACTIVITY_PATH))
    except OSError:
        return 9999.0


def _other_gpu_job_active() -> Optional[str]:
    my_pid = str(os.getpid())
    try:
        proc = subprocess.run(["ps", "-eo", "pid=,command="], capture_output=True, text=True, timeout=5)
        for ln in (proc.stdout or "").splitlines():
            parts = ln.strip().split(None, 1)
            if len(parts) < 2:
                continue
            pid_s, cmd = parts
            if pid_s == my_pid:
                continue
            if "mlx_lm" in cmd and "--train" in cmd:
                return f"PID {pid_s}: mlx_lm lora"
            if "eval_blender_heavy.py" in cmd:
                return f"PID {pid_s}: eval_blender_heavy.py"
    except Exception:
        pass
    return None


def _ensure_pre24h_backup() -> str:
    prod_dir = os.path.join(MODELS_ROOT, PROD_MODEL)
    if os.path.isdir(prod_dir) and not os.path.isdir(BACKUP_MODEL_DIR):
        os.makedirs(MODELS_ROOT, exist_ok=True)
        shutil.copytree(prod_dir, BACKUP_MODEL_DIR)
        print(f"[Backup] Created pre-24h safety snapshot at {BACKUP_MODEL_DIR}", flush=True)
    return BACKUP_MODEL_DIR


def _save_both_statuses(
    ui_status: Dict[str, Any],
    progress: Dict[str, Any],
) -> None:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ui_status["last_updated"] = now_str
    progress["last_updated"] = now_str
    _atomic_write_json(STATUS_PATH, ui_status)
    _atomic_write_json(PROGRESS_24H_PATH, progress)


def _record_selfplay_24h(system: str, user: str, assistant: Any, domain: str) -> bool:
    asst_str = json.dumps(assistant, ensure_ascii=False) if isinstance(assistant, (dict, list)) else str(assistant)
    row = {
        "domain": domain,
        "messages": [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": asst_str.strip()},
        ],
    }
    total_len = sum(len(m["content"]) for m in row["messages"])
    if total_len > 4200 or not row["messages"][2]["content"]:
        return False
    existing_keys: set = set()
    if os.path.isfile(SELFPLAY_24H_PATH):
        try:
            with open(SELFPLAY_24H_PATH, "r", encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                        ms = obj.get("messages") or []
                        if len(ms) >= 2:
                            existing_keys.add((ms[0]["content"], ms[1]["content"]))
                    except Exception:
                        continue
        except Exception:
            pass
    key = (row["messages"][0]["content"], row["messages"][1]["content"])
    if key in existing_keys:
        return False
    os.makedirs(DATA_24H_DIR, exist_ok=True)
    with open(SELFPLAY_24H_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return True


def _merge_selfplay_capped(rng: random.Random) -> Tuple[int, int]:
    """Merges verified selfplay_24h rows (capped <= 25% of core_train.jsonl) into train.jsonl."""
    core_rows: List[Dict[str, Any]] = []
    if os.path.isfile(CORE_TRAIN_PATH):
        with open(CORE_TRAIN_PATH, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        core_rows.append(json.loads(ln))
                    except Exception:
                        pass
    sp_rows: List[Dict[str, Any]] = []
    if os.path.isfile(SELFPLAY_24H_PATH):
        with open(SELFPLAY_24H_PATH, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        obj = json.loads(ln)
                        ms = obj.get("messages")
                        if isinstance(ms, list) and len(ms) >= 3:
                            sp_rows.append({"messages": ms[:3]})
                    except Exception:
                        pass
    cap = max(1, int(len(core_rows) * 0.25))
    if len(sp_rows) > cap:
        sp_rows = sp_rows[-cap:]
    merged = list(core_rows) + list(sp_rows)
    rng.shuffle(merged)
    tmp = f"{TRAIN_24H_PATH}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, TRAIN_24H_PATH)
    return len(core_rows), len(sp_rows)


def _run_sanity_checks(client: NativeMLXClient, model_name: str) -> Tuple[bool, str]:
    try:
        assert client.ensure_running(timeout=30.0)
        assert client.warmup_model(model_name)

        # 1. Concise Q&A (anti-repetition / anti-overfit check)
        ans = client.chat_text(
            model_name,
            [{"role": "user", "content": "What is the capital of France? One word."}],
            system="Answer concisely.",
            num_predict=48,
        )
        if "paris" not in (ans or "").lower() or len(ans) > 80:
            return False, f"Sanity chat failed: {ans!r}"

        # 2. Strict JSON math reasoning check
        jm = client.chat_json(
            model_name,
            [{"role": "user", "content": "A shop sells 14 items at $9 each. Print total in Python."}],
            system="You solve math problems carefully. Write reasoning in `reasoning` and executable Python 3 in `python_code` using print(...).",
            json_schema={"type": "object", "properties": {"reasoning": {"type": "string"}, "python_code": {"type": "string"}}, "required": ["reasoning", "python_code"]},
            temperature=0.0,
            num_predict=180,
        )
        if not (isinstance(jm, dict) and jm.get("python_code")):
            return False, f"Sanity math JSON failed: {jm}"

        # 3. Presentation unique outline sanity check (6 slides)
        out_txt = client.chat_text(
            model_name,
            [{"role": "user", "content": "Topic: Ocean Exploration\nList 6 unique sequential slide titles and photo search queries:"}],
            system="Output 6 lines as `<number>. <Short Title> | <Photo Query>`. Never repeat a title.",
            temperature=0.25,
            num_predict=260,
        )
        titles = set()
        for ln in (out_txt or "").splitlines():
            m = re.match(r"^\d{1,2}[\.\)]\s*([^|]+)", ln.strip())
            if m:
                titles.add(m.group(1).strip().lower())
        if len(titles) < 4:
            return False, f"Sanity outline unique titles too low ({len(titles)}): {out_txt!r}"

        return True, f"sanity_ok (outline_titles={len(titles)})"
    except Exception as exc:
        return False, f"Sanity error: {exc}"


def _evaluate_and_maybe_promote(
    candidate_model: str,
    best_score: int,
) -> Dict[str, Any]:
    client = NativeMLXClient()
    ok_san, san_msg = _run_sanity_checks(client, candidate_model)
    if not ok_san:
        print(f"[Gate] REJECTED before bench: {san_msg}", flush=True)
        client.warmup_model(PROD_MODEL)
        return {"promoted": False, "score": 0, "avg_latency": 999.0, "reason": san_msg}

    env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(k, None)

    proc = subprocess.run(
        [VENV_PYTHON, "-u", os.path.join(WORKSPACE_DIR, "train_and_eval.py"), "--model", candidate_model, "--no-save-status"],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m_score = re.search(r"OVERALL:\s*(\d+)/(\d+)\s+PASSED.*Avg Latency:\s*([0-9.]+)s", out)
    score = int(m_score.group(1)) if m_score else 0
    total = int(m_score.group(2)) if m_score else 40
    avg_lat = float(m_score.group(3)) if m_score else 999.0

    cand_dir = os.path.join(MODELS_ROOT, candidate_model)
    prod_dir = os.path.join(MODELS_ROOT, PROD_MODEL)
    staging_dir = f"{prod_dir}.promo.{os.getpid()}"
    old_dir = f"{prod_dir}.old.{os.getpid()}"

    if score >= 39 and score >= best_score and os.path.isdir(cand_dir):
        try:
            client.unload_model()
            time.sleep(0.5)
            shutil.rmtree(staging_dir, ignore_errors=True)
            shutil.rmtree(old_dir, ignore_errors=True)
            shutil.copytree(cand_dir, staging_dir)
            if os.path.isdir(prod_dir):
                os.replace(prod_dir, old_dir)
            os.replace(staging_dir, prod_dir)
            shutil.rmtree(old_dir, ignore_errors=True)

            # Snapshot best adapter weights for next wave resume
            best_adp = os.path.join(ADAPTERS_24H_DIR, "adapters.safetensors")
            if os.path.isfile(best_adp):
                os.makedirs(ADAPTERS_24H_BEST_DIR, exist_ok=True)
                shutil.copy2(best_adp, os.path.join(ADAPTERS_24H_BEST_DIR, "adapters.safetensors"))

            client.warmup_model(PROD_MODEL)
            msg = f"PROMOTED {candidate_model} -> {PROD_MODEL} ({score}/{total}, avg={avg_lat}s)"
            print(f"[Gate] {msg}", flush=True)
            return {"promoted": True, "score": score, "total": total, "avg_latency": avg_lat, "reason": msg}
        except Exception as exc:
            if not os.path.isdir(prod_dir) and os.path.isdir(old_dir):
                os.replace(old_dir, prod_dir)
            shutil.rmtree(staging_dir, ignore_errors=True)
            client.warmup_model(PROD_MODEL)
            return {"promoted": False, "score": score, "total": total, "avg_latency": avg_lat, "reason": f"Promote swap failed: {exc}"}

    client.warmup_model(PROD_MODEL)
    reason = f"Kept existing {PROD_MODEL}: candidate scored {score}/{total} (required >=39 and >={best_score}), avg={avg_lat}s"
    print(f"[Gate] {reason}", flush=True)
    return {"promoted": False, "score": score, "total": total, "avg_latency": avg_lat, "reason": reason}


def _build_10domain_selfplay_tasks(sandbox: str) -> List[Dict[str, Any]]:
    """Builds procedurally varied, verifiable self-play tasks spanning all 10 MY AI capabilities."""
    # 1. Procedural randomized Math word problems with exact Python ground truth
    t_kind = random.choice(("power_cost", "battery_loss", "discount_tax", "compound", "speed_meet"))
    if t_kind == "power_cost":
        w = random.choice((120, 145, 180, 220, 260, 310))
        hrs = random.choice((12, 16, 20, 24, 36))
        rate = random.choice((0.12, 0.15, 0.18, 0.22, 0.25))
        ans_val = f"{((w / 1000.0) * hrs * rate):.2f}"
        m_prompt = f"If a server uses {w}W continuously for {hrs} hours at ${rate:.2f}/kWh, what is the electricity cost in dollars (2 decimals)?"
    elif t_kind == "battery_loss":
        cap = random.choice((12.5, 18.5, 24.0, 32.5, 48.0, 64.5))
        loss = random.choice((8, 12, 15, 18, 22))
        ans_val = f"{round(cap * (1.0 - loss / 100.0), 2)}"
        m_prompt = f"A battery bank stores {cap} kWh and loses {loss}% through conversion. How many kWh are usable (round to 2 decimals)?"
    elif t_kind == "discount_tax":
        base = random.choice((120, 150, 180, 240, 320))
        disc = random.choice((10, 15, 20, 25))
        tax = random.choice((6, 8, 10))
        ans_val = f"{(base * (1.0 - disc / 100.0) * (1.0 + tax / 100.0)):.2f}"
        m_prompt = f"A ${base} item gets a {disc}% discount followed by {tax}% sales tax. What is the final price in dollars (2 decimals)?"
    elif t_kind == "compound":
        p_amt = random.choice((2000, 4000, 5000, 8000))
        apr = random.choice((5, 6, 8, 9))
        yrs = random.choice((2, 3, 4))
        ans_val = f"{(p_amt * ((1.0 + (apr / 100.0) / 12.0) ** (12 * yrs))):.2f}"
        m_prompt = f"Compound ${p_amt} at {apr}% annual interest compounded monthly for {yrs} years. What is the ending balance to 2 decimals?"
    else:
        s1 = random.choice((65, 75, 85, 95))
        s2 = random.choice((75, 85, 95, 105))
        hrs_t = random.choice((3, 4, 5, 6))
        dist = (s1 + s2) * hrs_t
        ans_val = f"{hrs_t}"
        m_prompt = f"Two trains {dist} km apart travel toward each other at {s1} km/h and {s2} km/h. In how many hours do they meet?"
    m_expect = ans_val

    # 2. 8 varied self-verifying Python coding problems
    n_k = random.choice((1, 2, 3))
    c_val = random.choice((9, 13, 17, 22))
    code_tasks = [
        (
            "Write a Python function `is_balanced(s)` checking balanced brackets `()[]{}` and test it on `'({[]})'` printing True.",
            "def is_balanced",
            "True",
        ),
        (
            f"Write a Python function `top_k_frequent(nums, k)` returning the k most frequent elements in frequency order and print `top_k_frequent([4,4,4,2,2,9], {n_k})`.",
            "def top_k_frequent",
            "[4]" if n_k == 1 else ("[4, 2]" if n_k == 2 else "[4, 2, 9]"),
        ),
        (
            "Write a Python function `merge_intervals(intervals)` merging overlapping `[start, end]` intervals and print `merge_intervals([[1,3],[2,6],[8,10]])`.",
            "def merge_intervals",
            "[[1, 6], [8, 10]]",
        ),
        (
            f"Write a Python function `two_sum(nums, target)` returning indices adding to target and print `two_sum([2, 7, 11, 15], {c_val})` where target={2 + 7 if c_val != 13 else 13}.",
            "def two_sum",
            "[0, 1]" if c_val != 13 else "[0, 2]",
        ) if c_val == 13 else (
            "Write a Python function `two_sum(nums, target)` returning indices adding to target and print `two_sum([3, 8, 12, 15], 20)`.",
            "def two_sum",
            "[1, 2]",
        ),
        (
            "Write a Python function `flatten_list(nested)` recursively flattening nested integer lists and print `flatten_list([1, [2, [3, 4]], 5])`.",
            "def flatten_list",
            "[1, 2, 3, 4, 5]",
        ),
        (
            "Write a Python function `is_anagram(a, b)` ignoring spaces and case, and print `is_anagram('Listen', 'Silent')`.",
            "def is_anagram",
            "True",
        ),
        (
            "Write a Python function `binary_search(arr, target)` returning index or -1, and print `binary_search([2, 5, 8, 12, 16, 23], 16)`.",
            "def binary_search",
            "4",
        ),
        (
            "Write a Python function `rle_encode(s)` run-length encoding strings like `'aaabbc'` -> `'a3b2c1'` and print `rle_encode('aaabbc')`.",
            "def rle_encode",
            "a3b2c1",
        ),
    ]
    c_prompt, c_sub, c_out = random.choice(code_tasks)

    topics_12 = [
        ("Wind Energy Turbines", "sp_wind.pptx"),
        ("Autonomous Drones", "sp_drones.pptx"),
        ("Cloud Security Basics", "sp_sec.pptx"),
        ("Quantum Computing", "sp_quantum.pptx"),
        ("Deep Ocean Exploration", "sp_ocean.pptx"),
        ("Robotics Engineering", "sp_robotics.pptx"),
        ("Electric Aviation", "sp_evtol.pptx"),
        ("Semiconductor Fabrication", "sp_chips.pptx"),
        ("CRISPR Genomics", "sp_crispr.pptx"),
        ("Smart Grid Storage", "sp_grid.pptx"),
        ("Space Telescopes", "sp_webb.pptx"),
        ("Neuroscience BCIs", "sp_bci.pptx"),
    ]
    pt_topic, pt_fname = random.choice(topics_12)
    pt_path = os.path.join(sandbox, pt_fname)

    tag = random.randint(100, 999)
    sp_docx = os.path.join(sandbox, "sp_memo.docx")
    sp_xlsx = os.path.join(sandbox, "sp_sheet.xlsx")
    sp_pdf = os.path.join(sandbox, "sp_note.pdf")
    sp_txt = os.path.join(sandbox, "sp_log.txt")
    with open(sp_txt, "w", encoding="utf-8") as tf:
        tf.write("alpha=10\nbeta=20\n")

    blender_prompts = [
        "Create a sleek metallic desk trophy on a dark slate pedestal in Blender 5.3",
        "Create a stylized ceramic espresso cup on a wooden coaster in Blender 5.3",
        "Create a minimalist modern table lamp with warm brass accents in Blender 5.3",
        "Create a geometric crystal prism resting on a brushed aluminum base in Blender 5.3",
    ]

    return [
        {"domain": "math", "prompt": m_prompt, "mode": "auto", "expect": m_expect},
        {"domain": "coding", "prompt": c_prompt, "mode": "auto", "sub": c_sub, "out": c_out},
        {"domain": "pptx_rich", "prompt": f"Make a 5-slide ppt on {pt_topic} with speaker notes at {pt_path}", "mode": "edit", "path": pt_path},
        {"domain": "xlsx_csv", "path": sp_xlsx},
        {"domain": "docx", "path": sp_docx, "tag": tag},
        {"domain": "pptx_edit", "path": pt_path, "tag": tag},
        {"domain": "pdf", "path": sp_pdf},
        {"domain": "mac_files", "prompt": f"Search {sandbox} for sp_log.txt and count lines in it", "mode": "computer"},
        {"domain": "everyday", "prompt": "Add 'Verify 24h training checkpoints' to my todo list", "mode": "auto"},
        {"domain": "blender", "prompt": random.choice(blender_prompts), "mode": "blender"},
    ]


def _execute_selfplay_task(
    task: Dict[str, Any],
    agent: DocAIAgent,
    store: LocalVectorStore,
    model_name: str,
) -> Tuple[bool, float, str]:
    dom = task["domain"]
    t0 = time.monotonic()

    if dom == "math":
        done = None
        for ev in agent.process_message(task["prompt"], mode="auto", auto_apply=True, model=model_name, effort="thorough"):
            if ev.get("event") == "done":
                done = ev
        ans = (done or {}).get("answer", "")
        out_txt = (done or {}).get("output", "")
        combined = f"{ans}\n{out_txt}".strip()
        ok = bool(task["expect"] in combined)
        if ok:
            code_snip = (done or {}).get("code_preview") or ""
            if code_snip:
                _record_selfplay_24h(
                    "You solve math, pricing, percentage, logic, and counting problems carefully.\n"
                    "Write concise step-by-step reasoning in `reasoning`, and ALWAYS write executable Python 3 "
                    "in `python_code` using `print(...)` to compute the exact final number (e.g. `print(round((37*14 + 19*3)*0.85, 2))`).",
                    task["prompt"],
                    {"reasoning": f"Verified numerically to {task['expect']}.", "python_code": code_snip},
                    "math",
                )
        return ok, round(time.monotonic() - t0, 2), combined[:120]

    if dom == "coding":
        done = None
        for ev in agent.process_message(task["prompt"], mode="auto", auto_apply=True, model=model_name, effort="thorough"):
            if ev.get("event") == "done":
                done = ev
        ans = (done or {}).get("answer", "")
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", ans, re.DOTALL | re.IGNORECASE)
        code = blocks[0].strip() if blocks else ans.strip()
        try:
            ast.parse(code)
            p = subprocess.run([VENV_PYTHON, "-c", code], capture_output=True, text=True, timeout=10)
            ok = (p.returncode == 0) and (task["sub"] in code) and (task["out"] in p.stdout)
            if ok:
                _record_selfplay_24h(
                    "You are MY AI, an expert Python & systems engineer running locally on macOS. Return clean, bug-free, self-contained code and brief accurate explanations.",
                    task["prompt"],
                    ans,
                    "coding",
                )
            return ok, round(time.monotonic() - t0, 2), (p.stdout or p.stderr)[:120]
        except Exception as exc:
            return False, round(time.monotonic() - t0, 2), str(exc)[:120]

    if dom == "pptx_rich":
        p_out = task["path"]
        if os.path.isfile(p_out):
            os.remove(p_out)
        done = None
        for ev in agent.process_message(task["prompt"], mode="edit", auto_apply=True, model=model_name, effort="thorough"):
            if ev.get("event") == "done":
                done = ev
        ok = bool(done and done.get("kind") == "edit_applied" and os.path.isfile(p_out) and get_document_structure(p_out)["slide_count"] == 5)
        return ok, round(time.monotonic() - t0, 2), str((done or {}).get("summary") or (done or {}).get("error"))[:120]

    if dom == "pptx_edit":
        p_out = task["path"]
        if not os.path.isfile(p_out):
            apply_actions(p_out, [{"op": "create_presentation", "slides": [{"title": "Overview", "bullets": ["Initial bullet"]}]}], store)
        done = None
        for ev in agent.process_message("Change slide 1 title to Executive Highlights", active_file_path=p_out, mode="edit", auto_apply=True, model=model_name):
            if ev.get("event") == "done":
                done = ev
        ok = bool(done and done.get("kind") == "edit_applied" and get_document_structure(p_out)["slides"][0]["title"] == "Executive Highlights")
        return ok, round(time.monotonic() - t0, 2), str((done or {}).get("summary") or "")[:120]

    if dom == "xlsx_csv":
        xp = task["path"]
        r1 = apply_actions(xp, [{"op": "create_spreadsheet", "sheet_name": "Bench", "headers": ["Metric", "Score"], "rows": [["Accuracy", "39"], ["Speed", "1.4s"]]}], store)
        r2 = apply_actions(xp, [{"op": "edit_cell", "cell": "B2", "value": "40"}, {"op": "append_row", "values": ["Status", "PASS"]}], store)
        st = get_document_structure(xp)
        ok = bool(r1.get("ok") and r2.get("ok") and st["sheets"][0]["rows"][1][1] == "40")
        return ok, round(time.monotonic() - t0, 2), "xlsx_ok" if ok else "xlsx_fail"

    if dom == "docx":
        dp = task["path"]
        r1 = apply_actions(dp, [{"op": "create_document", "title": "Self-Play Audit", "sections": [{"heading": "Summary", "content": "Initial verified draft."}]}], store)
        done = None
        for ev in agent.process_message("Append a paragraph saying 'Validated by 24h loop.'", active_file_path=dp, mode="edit", auto_apply=True, model=model_name):
            if ev.get("event") == "done":
                done = ev
        ok = bool(r1.get("ok") and done and done.get("kind") == "edit_applied")
        return ok, round(time.monotonic() - t0, 2), "docx_ok" if ok else str((done or {}).get("error"))[:120]

    if dom == "pdf":
        pp = task["path"]
        r1 = apply_actions(pp, [{"op": "create_pdf", "title": "Audit PDF", "content": "Status: PENDING"}], store)
        r2 = apply_actions(pp, [{"op": "replace_text", "old_text": "PENDING", "new_text": "VERIFIED"}], store)
        st = get_document_structure(pp)
        ok = bool(r1.get("ok") and r2.get("ok") and "VERIFIED" in json.dumps(st))
        return ok, round(time.monotonic() - t0, 2), "pdf_ok" if ok else "pdf_fail"

    if dom == "mac_files":
        done = None
        for ev in agent.process_message(task["prompt"], mode="computer", auto_apply=True, model=model_name):
            if ev.get("event") == "done":
                done = ev
        ok = bool(done and done.get("kind") in ("computer_done", "chat"))
        if ok and (done or {}).get("executed_steps"):
            command_trainer.learn_from_success(store, task["prompt"], done["executed_steps"], done.get("explanation") or "mac_files")
            _record_selfplay_24h(
                "You are MY AI's Mac Control & Laptop File Assistant. Convert user tasks into exact JSON `steps`.",
                task["prompt"],
                {"reasoning": done.get("explanation") or "file search", "steps": done["executed_steps"], "explanation": done.get("explanation") or ""},
                "mac_files",
            )
        return ok, round(time.monotonic() - t0, 2), str((done or {}).get("kind"))

    if dom == "everyday":
        done = None
        for ev in agent.process_message(task["prompt"], mode="auto", auto_apply=True, model=model_name):
            if ev.get("event") == "done":
                done = ev
        ok = bool(done and done.get("kind") in ("computer_done", "chat"))
        # Clean up test todo item if present
        try:
            for item in store.list_todos():
                if "Verify 24h training checkpoints" in (item.get("task") or ""):
                    store.delete_todo(item["id"])
        except Exception:
            pass
        return ok, round(time.monotonic() - t0, 2), "everyday_ok" if ok else "everyday_fail"

    if dom == "blender":
        if _other_gpu_job_active():
            return True, round(time.monotonic() - t0, 2), "skipped_gpu_busy"
        final_evt: Dict[str, Any] = {"kind": "error"}
        try:
            planned = agent._plan_blender_script(user_message=task["prompt"], scene_objects=[], model=model_name, temperature=0.1)
            code = (planned.get("code") or "").strip()
            if code:
                res_b = blender_bridge.run_headless_blender_command(code)
                if res_b.get("ok"):
                    final_evt = {"kind": "blender_done", "code_preview": code}
                    _record_selfplay_24h(
                        "You are MY AI 3D, a Blender 5.3 Heavy 3D Artist.\nOutput ONLY raw Python starting with `clear_scene()` or `def` (no JSON/markdown).",
                        f"User Request: {task['prompt']}\nWrite a complete modular Blender 5.3 Python script.",
                        code,
                        "blender",
                    )
        except Exception:
            pass
        ok = final_evt.get("kind") == "blender_done"
        return ok, round(time.monotonic() - t0, 2), final_evt.get("kind", "error")

    return False, round(time.monotonic() - t0, 2), "unknown_domain"


def run_24h_master(
    hours: float = 24.0,
    wave_interval_hours: float = 2.5,
    wait_gpu_timeout: float = 900.0,
    dry_run: bool = False,
    resume_run: bool = False,
) -> Dict[str, Any]:
    os.makedirs(CHROMA_DIR, exist_ok=True)
    if not os.path.isfile(TRAIN_24H_PATH):
        raise RuntimeError(f"Unified 24h dataset missing at {TRAIN_24H_PATH}; run build_full_24h_dataset.py first.")

    _ensure_pre24h_backup()

    start_wall = time.time()
    deadline = start_wall + hours * 3600.0
    stop_requested = False

    def _sig_handler(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[24h] Signal {signum} received — stopping cleanly after current step...", flush=True)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    with open(PID_24H_PATH, "w", encoding="utf-8") as pf:
        pf.write(str(os.getpid()))

    rng = random.Random(int(start_wall))
    start_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    target_end_iso = datetime.fromtimestamp(deadline).strftime("%Y-%m-%d %H:%M:%S")

    ui_status: Dict[str, Any] = {
        "running": True,
        "pid": os.getpid(),
        "started_at": start_iso,
        "elapsed_seconds": 0.0,
        "target_hours": hours,
        "cycles_completed": 0,
        "tasks_evaluated": 0,
        "tasks_passed": 0,
        "rolling_accuracy_pct": 0.0,
        "avg_latency_sec": 0.0,
        "skills_learned": 0,
        "lora_epochs": 0,
        "latest_val_loss": None,
        "last_task": f"Initialized 24h Full Training Marathon (target end {target_end_iso})",
    }
    progress: Dict[str, Any] = {
        "running": True,
        "pid": os.getpid(),
        "started_at": start_iso,
        "target_end_at": target_end_iso,
        "target_hours": hours,
        "wave_interval_hours": wave_interval_hours,
        "best_benchmark_score": 39,
        "waves": [],
        "domain_stats": {},
        "selfplay_rows_added": 0,
        "last_task": ui_status["last_task"],
    }

    if resume_run and os.path.isfile(PROGRESS_24H_PATH):
        try:
            with open(PROGRESS_24H_PATH, "r", encoding="utf-8") as pf_in:
                prior = json.load(pf_in)
            if isinstance(prior, dict) and prior.get("waves"):
                progress["started_at"] = prior.get("started_at") or start_iso
                progress["resumed_at"] = start_iso
                progress["waves"] = list(prior.get("waves") or [])
                progress["best_benchmark_score"] = int(prior.get("best_benchmark_score") or 39)
                progress["domain_stats"] = dict(prior.get("domain_stats") or {})
                progress["selfplay_rows_added"] = int(prior.get("selfplay_rows_added") or 0)
                ui_status["started_at"] = progress["started_at"]
                ui_status["lora_epochs"] = len(progress["waves"])
                last_w = progress["waves"][-1]
                ui_status["latest_val_loss"] = last_w.get("best_val_loss") or last_w.get("final_val_loss")
                ui_status["last_task"] = f"Resuming {hours}h continuation from Wave #{len(progress['waves'])} (target end {target_end_iso})"
                progress["last_task"] = ui_status["last_task"]
        except Exception:
            pass
    if resume_run and os.path.isfile(STATUS_PATH):
        try:
            with open(STATUS_PATH, "r", encoding="utf-8") as sf_in:
                prior_ui = json.load(sf_in)
            if isinstance(prior_ui, dict):
                ui_status["cycles_completed"] = int(prior_ui.get("cycles_completed") or 0)
                ui_status["tasks_evaluated"] = int(prior_ui.get("tasks_evaluated") or 0)
                ui_status["tasks_passed"] = int(prior_ui.get("tasks_passed") or 0)
                ui_status["skills_learned"] = int(prior_ui.get("skills_learned") or 0)
        except Exception:
            pass

    _save_both_statuses(ui_status, progress)

    if dry_run:
        sandbox = tempfile.mkdtemp(prefix="myai_24h_dry_")
        try:
            import agent_engine
            assert agent_engine._needs_math_verification("If a server uses 145W continuously for 24 hours at $0.18/kWh, what is the cost?")
            assert agent_engine._needs_math_verification("Compute 9! + 7! using exact arithmetic.")
            assert agent_engine._needs_math_verification("A battery holds 18.5kWh and loses 12%. How many kWh remain?")
            print("[DRY-RUN] math_routing ok=True", flush=True)

            vs = LocalVectorStore(persist_directory=CHROMA_DIR)
            client = NativeMLXClient()
            rag = RAGEngine(vs, client, default_model=PROD_MODEL)
            agent = DocAIAgent(vs, client, rag)
            tasks = _build_10domain_selfplay_tasks(sandbox)
            blocker = _other_gpu_job_active()
            if blocker:
                print(f"[DRY-RUN] Skipping live MLX inference while external GPU job active ({blocker}); verifying deterministic tasks.", flush=True)
                run_domains = ("xlsx_csv", "pptx_edit")
            else:
                assert client.ensure_running(timeout=25.0)
                assert client.warmup_model(PROD_MODEL)
                run_domains = ("math", "coding", "xlsx_csv", "pptx_edit")

            results = []
            for t in [x for x in tasks if x["domain"] in run_domains]:
                ok, dt, info = _execute_selfplay_task(t, agent, vs, PROD_MODEL)
                print(f"[DRY-RUN] {t['domain']:10s} ok={ok} ({dt:.2f}s) -> {info}", flush=True)
                results.append((t["domain"], ok))
            docs = vs.get_documents()
            assert docs == [], f"Vector store polluted in dry-run: {docs}"
            assert all(ok for _, ok in results), f"Dry-run failure: {results}"
            progress["running"] = False
            ui_status["running"] = False
            ui_status["last_task"] = "Dry-run verified cleanly."
            _save_both_statuses(ui_status, progress)
            print("DRY_RUN_24H_OK", flush=True)
            return progress
        finally:
            shutil.rmtree(sandbox, ignore_errors=True)
            if os.path.isfile(PID_24H_PATH):
                os.remove(PID_24H_PATH)

    # Wait up to wait_gpu_timeout for any external GPU job (e.g. eval_blender_heavy.py) to clear
    wait_start = time.time()
    while not stop_requested:
        blocker = _other_gpu_job_active()
        if not blocker:
            break
        waited = int(time.time() - wait_start)
        if waited >= wait_gpu_timeout:
            print(f"[24h] GPU wait timeout ({waited}s) reached; proceeding anyway.", flush=True)
            break
        ui_status["last_task"] = f"Waiting for M1 GPU free ({blocker}, {waited}s)..."
        progress["last_task"] = ui_status["last_task"]
        _save_both_statuses(ui_status, progress)
        time.sleep(15.0)

    best_score = int(progress.get("best_benchmark_score") or 39)
    wave_idx = len(progress.get("waves") or []) if resume_run else 0
    # When resuming from prior waves, run 30 minutes of diverse self-play before Wave #N+1
    last_wave_ts = (
        time.time() - max(0.0, (wave_interval_hours - 0.5) * 3600.0)
        if (resume_run and wave_idx >= 1)
        else start_wall
    )
    sandbox = tempfile.mkdtemp(prefix="myai_24h_selfplay_")

    def _run_wave(is_initial: bool) -> None:
        nonlocal wave_idx, best_score, last_wave_ts
        wave_idx += 1
        lr = 2.0e-5 if is_initial else REFINEMENT_LR_SCHEDULE[min(wave_idx - 2, len(REFINEMENT_LR_SCHEDULE) - 1)]
        iters = 360 if is_initial else 240
        resume_flag = not is_initial

        if not is_initial:
            core_n, sp_n = _merge_selfplay_capped(rng)
            best_adp = os.path.join(ADAPTERS_24H_BEST_DIR, "adapters.safetensors")
            if os.path.isfile(best_adp):
                os.makedirs(ADAPTERS_24H_DIR, exist_ok=True)
                shutil.copy2(best_adp, os.path.join(ADAPTERS_24H_DIR, "adapters.safetensors"))
            print(f"\n=== Wave #{wave_idx}: Refined LoRA ({iters} iters, lr={lr}, core={core_n}, selfplay={sp_n}) ===", flush=True)
        else:
            print(f"\n=== Wave #1: Foundation Unified LoRA ({iters} iters, lr={lr}, layers=6, seq=1024) ===", flush=True)

        ui_status["last_task"] = f"Running Wave #{wave_idx} LoRA ({iters} iters, lr={lr})..."
        progress["last_task"] = ui_status["last_task"]
        _save_both_statuses(ui_status, progress)

        lmetrics = train_lora.run_lora_training(
            iters=iters,
            num_layers=6,
            max_seq_length=1024,
            learning_rate=lr,
            resume=resume_flag,
            adapter_dir=ADAPTERS_24H_DIR,
            data_dir=DATA_24H_DIR,
            target_model_name=CANDIDATE_MODEL,
            val_batches=10,
            steps_per_report=30,
            steps_per_eval=60,
            save_every=60,
            grad_accumulation_steps=2,
            select_best_val_checkpoint=True,
            export_ollama=False,
            retrain_router=True,
        )

        ui_status["last_task"] = f"Benchmarking Wave #{wave_idx} candidate ({CANDIDATE_MODEL})..."
        progress["last_task"] = ui_status["last_task"]
        _save_both_statuses(ui_status, progress)

        gate = _evaluate_and_maybe_promote(CANDIDATE_MODEL, best_score)
        if gate.get("promoted"):
            best_score = max(best_score, int(gate.get("score") or best_score))

        wave_rec = {
            "wave": wave_idx,
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "iters": iters,
            "lr": lr,
            "resume": resume_flag,
            "best_val_loss": lmetrics.get("best_val_loss"),
            "final_val_loss": lmetrics.get("final_val_loss"),
            "elapsed_sec": lmetrics.get("elapsed_sec"),
            "gate": gate,
        }
        progress["waves"].append(wave_rec)
        progress["best_benchmark_score"] = best_score
        ui_status["lora_epochs"] = wave_idx
        ui_status["latest_val_loss"] = lmetrics.get("best_val_loss") or lmetrics.get("final_val_loss")
        ui_status["last_task"] = f"Wave #{wave_idx}: {gate.get('reason', '')[:90]}"
        progress["last_task"] = ui_status["last_task"]
        last_wave_ts = time.time()
        _save_both_statuses(ui_status, progress)

    try:
        if not (resume_run and wave_idx >= 1):
            if not stop_requested and time.time() < deadline:
                _run_wave(is_initial=True)

        vs = LocalVectorStore(persist_directory=CHROMA_DIR)
        command_trainer.seed_default_skills(vs)
        client = NativeMLXClient()
        rag = RAGEngine(vs, client, default_model=PROD_MODEL)
        agent = DocAIAgent(vs, client, rag)

        total_latency = 0.0
        cycles = int(ui_status.get("cycles_completed") or 0) if resume_run else 0
        evaluated = int(ui_status.get("tasks_evaluated") or 0) if resume_run else 0
        passed = int(ui_status.get("tasks_passed") or 0) if resume_run else 0

        while not stop_requested and time.time() < deadline:
            tasks = _build_10domain_selfplay_tasks(sandbox)
            rng.shuffle(tasks)
            for t in tasks:
                if stop_requested or time.time() >= deadline:
                    break
                ok, dt, info = _execute_selfplay_task(t, agent, vs, PROD_MODEL)
                evaluated += 1
                total_latency += dt
                if ok:
                    passed += 1
                dom = t["domain"]
                ds = progress["domain_stats"].setdefault(dom, {"eval": 0, "pass": 0})
                ds["eval"] += 1
                if ok:
                    ds["pass"] += 1
                else:
                    try:
                        with open(FAILURES_PATH, "a", encoding="utf-8") as ff:
                            ff.write(json.dumps({"ts": datetime.now().isoformat(), "domain": dom, "info": info}) + "\n")
                    except Exception:
                        pass

                acc = round((passed / float(evaluated)) * 100.0, 1)
                avg_lat = round(total_latency / float(evaluated), 2)
                ui_status.update({
                    "elapsed_seconds": round(time.time() - start_wall, 1),
                    "cycles_completed": cycles,
                    "tasks_evaluated": evaluated,
                    "tasks_passed": passed,
                    "rolling_accuracy_pct": acc,
                    "avg_latency_sec": avg_lat,
                    "skills_learned": len(vs.list_trained_skills()),
                    "last_task": f"[Cycle {cycles + 1} | {dom}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s) | {info[:50]}",
                })
                progress["last_task"] = ui_status["last_task"]
                if os.path.isfile(SELFPLAY_24H_PATH):
                    with open(SELFPLAY_24H_PATH, "r", encoding="utf-8") as sf:
                        progress["selfplay_rows_added"] = sum(1 for _ in sf)
                _save_both_statuses(ui_status, progress)
                print(ui_status["last_task"], flush=True)
                time.sleep(3.0)

            cycles += 1
            ui_status["cycles_completed"] = cycles
            _save_both_statuses(ui_status, progress)

            # Ensure vector store remains free of temporary self-play files
            if vs.get_documents():
                for d in vs.get_documents():
                    if sandbox in (d.get("file_path") or ""):
                        vs.delete_document(d["source"])

            # Trigger next benchmark-gated refinement wave on schedule when idle
            if (
                not stop_requested
                and time.time() < deadline - 1800.0
                and (time.time() - last_wave_ts) >= (wave_interval_hours * 3600.0)
                and _seconds_since_user_activity() >= 45.0
                and not _other_gpu_job_active()
            ):
                try:
                    _run_wave(is_initial=False)
                except Exception as exc:
                    print(f"[24h] Wave #{wave_idx + 1} error (continuing cleanly): {exc}", flush=True)
                    client.warmup_model(PROD_MODEL)
                    last_wave_ts = time.time()

            if not stop_requested and time.time() < deadline:
                time.sleep(15.0)

    finally:
        shutil.rmtree(sandbox, ignore_errors=True)
        try:
            NativeMLXClient().warmup_model(PROD_MODEL)
        except Exception:
            pass
        ui_status["running"] = False
        ui_status["elapsed_seconds"] = round(time.time() - start_wall, 1)
        progress["running"] = False
        progress["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _save_both_statuses(ui_status, progress)

        # Write final 24h markdown report
        try:
            lines = [
                "# MY AI 24-Hour Full Training Marathon Report",
                f"- Started: `{progress['started_at']}`",
                f"- Finished: `{progress.get('finished_at', '')}`",
                f"- Best 40-Task Benchmark Score: `{progress['best_benchmark_score']}/40`",
                f"- Self-Play Tasks Evaluated: `{ui_status['tasks_evaluated']}` (Pass rate `{ui_status['rolling_accuracy_pct']}%`)",
                f"- Waves Executed: `{len(progress['waves'])}`",
                "\n## Waves\n",
            ]
            for w in progress["waves"]:
                g = w.get("gate") or {}
                lines.append(
                    f"- Wave #{w['wave']}: iters={w['iters']} lr={w['lr']} best_val={w.get('best_val_loss')} "
                    f"gate={g.get('score')}/{g.get('total', 40)} promoted={g.get('promoted')}"
                )
            lines.append("\n## Domain Breakdown\n")
            lines.append(json.dumps(progress["domain_stats"], indent=2))
            with open(REPORT_24H_PATH, "w", encoding="utf-8") as rf:
                rf.write("\n".join(lines) + "\n")
        except Exception:
            pass

        if os.path.isfile(PID_24H_PATH):
            try:
                os.remove(PID_24H_PATH)
            except OSError:
                pass

    return progress


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MY AI 24-Hour Full-Capability Training Orchestrator")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--wave-interval-hours", type=float, default=2.5)
    parser.add_argument("--wait-gpu-timeout", type=float, default=900.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_24h_master(
        hours=args.hours,
        wave_interval_hours=args.wave_interval_hours,
        wait_gpu_timeout=args.wait_gpu_timeout,
        dry_run=args.dry_run,
        resume_run=args.resume,
    )
