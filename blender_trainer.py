"""
Dedicated Blender 5.3 Continual Trainer (Until >= 99% Rolling Accuracy)
Runs headless Blender 5.3 EEVEE + Vision Critic evaluations across a 40-prompt 3D curriculum:
  - Distills verified 0-defect Blender scripts into `blender_memory.jsonl` (live few-shot memory)
    and `selfplay.jsonl` (offline MLX LoRA dataset).
  - Periodically fine-tunes and fuses updated weights into `myai:latest` (max_seq_length=2048).
  - Tracks a strict 100-task rolling accuracy window and runs until >= 99.0% rolling accuracy
    (or safety time ceiling / manual stop).
"""

import argparse
from collections import deque
from datetime import datetime, timedelta
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Deque, Dict, List, Optional

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import continuous_trainer
from agent_engine import DocAIAgent
from blender_master_builder import (
    BUILDER_SYSTEM_PROMPT,
    PROJECTS_ROOT,
    save_verified_blender_example,
)
from ollama_client import OllamaClient
from rag_engine import RAGEngine
from vector_store import LocalVectorStore

CHROMA_DIR = os.path.join(WORKSPACE_DIR, "chroma_db")
STATUS_PATH = os.path.join(CHROMA_DIR, "training_status.json")
LOG_PATH = os.path.join(CHROMA_DIR, "training_log.jsonl")
FAILURES_PATH = os.path.join(CHROMA_DIR, "training_failures.jsonl")
USER_ACTIVITY_PATH = os.path.join(CHROMA_DIR, "user_activity.ts")
PID_PATH = os.path.join(CHROMA_DIR, "trainer.pid")
VENV_PYTHON = os.path.join(WORKSPACE_DIR, ".venv", "bin", "python")

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
SELFPLAY_PATH = os.path.join(APP_SUPPORT_MYAI, "training", "data", "selfplay.jsonl")
TRAIN_JSONL_PATH = os.path.join(APP_SUPPORT_MYAI, "training", "data", "train.jsonl")

BLENDER_CURRICULUM: List[str] = [
    # Props & Everyday Objects
    "Build a photorealistic 32-panel leather soccer ball on a studio cyclorama in Blender",
    "Build an American football with leather grain, white stripes, and stitched laces in Blender",
    "Build a glossy red ceramic coffee mug with a handle and cork coaster on a wooden table in Blender",
    "Build a matte black ceramic espresso cup and saucer on a walnut wood surface in Blender",
    "Build a luxury mechanical wristwatch with metallic bezel, dial hands, and leather strap in Blender",
    "Build a medieval steel longsword with fuller groove, brass crossguard, and leather grip in Blender",
    "Build a retro rangefinder camera with glass lens, dials, and brushed metal body in Blender",
    "Build an acoustic wooden guitar with sound hole, bridge, fretboard, and tuning pegs in Blender",
    "Build a vintage brass oil lantern with glass globe and glowing warm flame in Blender",
    "Build a wooden pirate treasure chest with iron bands, lockplate, and beveled slats in Blender",
    "Build studio over-ear headphones with padded headband and metallic earcup yokes in Blender",
    "Build a crystal wine bottle and fluted wine glass on a marble countertop in Blender",
    "Build a classic brass desk compass with hinged lid and needle on dark wood in Blender",
    "Build a detailed mechanical keyboard with sculpted keycaps and anodized aluminum frame in Blender",
    "Build a glazed cobalt blue ceramic vase with curved stems on a wooden pedestal in Blender",
    "Build an ornate golden chalice goblet with lathed stem and gemstones in Blender",
    # Organic Characters & Animals
    "Sculpt a seated cat with expressive ears, whiskers, collar, and fur PBR shader in Blender",
    "Sculpt a stylized sitting fox with bushy curled tail, pointed ears, and fur shader in Blender",
    "Build a detailed bonsai oak tree with twisted trunk, branches, and layered foliage in Blender",
    "Sculpt a detailed stylized dragon head bust with horns, snout, and scales in Blender",
    "Sculpt a cute stylized penguin with flippers, orange beak, and glossy eyes on snow in Blender",
    "Sculpt a perched owl with feathered chest, hooked beak, and large amber eyes on a branch in Blender",
    "Sculpt a stylized sea turtle with patterned domed shell and curved flippers in Blender",
    "Build a glowing bioluminescent forest mushroom cluster on mossy stone in Blender",
    # Vehicles & Sci-Fi
    "Build a sleek metallic red sports car with glass cabin, alloys, and headlights in Blender",
    "Build a classic matte olive off-road jeep with spare tire, roll cage, and headlights in Blender",
    "Build a retro sci-fi rocket ship on a launchpad with porthole and fins in Blender",
    "Build a futuristic sci-fi astronaut helmet with curved gold reflective visor in Blender",
    "Build a steampunk brass telescope on an articulated wooden tripod in Blender",
    "Build a sleek electric cafe racer motorcycle with spoked wheels, tank, and headlight in Blender",
    "Build a miniature brass and glass hourglass timer with sand cone inside in Blender",
    "Build an articulated industrial robotic arm with servo joints and gripper claws on a baseplate in Blender",
    # Architecture & Environments
    "Build a cozy wooden forest cabin with stone chimney, glowing windows, and pine trees in Blender",
    "Build a multi-tiered Japanese pagoda temple with curved eaves on a stone plinth in Blender",
    "Build a mid-century armchair and articulated brass reading lamp on a wood floor in Blender",
    "Build a stone medieval castle watchtower with battlements and arched wooden door in Blender",
    "Build a coastal striped lighthouse with lantern room and glowing beacon on rocks in Blender",
    "Build a modern studio desk with open metallic laptop, desk lamp, and coffee mug in Blender",
    "Build a sunlit stone courtyard fountain with tiered basins and clear water in Blender",
    "Build a cozy library bookshelf filled with colorful beveled hardcover books and bookends in Blender",
]


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _save_status(status: Dict[str, Any]) -> None:
    os.makedirs(CHROMA_DIR, exist_ok=True)
    status["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    os.replace(tmp, STATUS_PATH)


def _seconds_since_user_activity() -> float:
    if not os.path.isfile(USER_ACTIVITY_PATH):
        return 999999.0
    try:
        with open(USER_ACTIVITY_PATH, "r", encoding="utf-8") as f:
            ts = float(f.read().strip() or "0")
        return max(0.0, time.time() - ts)
    except Exception:
        return 999999.0


def _wait_if_user_active(cooldown_sec: float = 20.0) -> None:
    while _seconds_since_user_activity() < cooldown_sec:
        time.sleep(3.0)


def _prune_training_project_dir(proj_dir: str) -> None:
    if not proj_dir or not os.path.isdir(proj_dir):
        return
    try:
        for entry in os.listdir(proj_dir):
            full = os.path.join(proj_dir, entry)
            if os.path.isdir(full) and entry.endswith("_views"):
                shutil.rmtree(full, ignore_errors=True)
            elif os.path.isfile(full) and (
                entry.endswith(".blend")
                or entry.endswith(".blend1")
                or (entry.startswith("iter_") and entry.endswith(".py"))
                or (entry.startswith("iter_") and entry.endswith("_contact.png"))
            ):
                try:
                    os.remove(full)
                except OSError:
                    pass
    except Exception:
        pass

    try:
        if os.path.isdir(PROJECTS_ROOT):
            dirs = sorted(
                [os.path.join(PROJECTS_ROOT, d) for d in os.listdir(PROJECTS_ROOT) if os.path.isdir(os.path.join(PROJECTS_ROOT, d))],
                key=lambda p: os.path.getmtime(p),
                reverse=True,
            )
            for old_dir in dirs[20:]:
                shutil.rmtree(old_dir, ignore_errors=True)
    except Exception:
        pass


def _record_selfplay_sample(system: str, user: str, assistant_code: str) -> None:
    try:
        os.makedirs(os.path.dirname(SELFPLAY_PATH), exist_ok=True)
        row = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant_code},
            ]
        }
        with open(SELFPLAY_PATH, "a", encoding="utf-8") as sf:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _merge_selfplay_into_train(max_new: int = 120) -> int:
    if not os.path.isfile(SELFPLAY_PATH):
        return 0
    try:
        with open(SELFPLAY_PATH, "r", encoding="utf-8") as sf:
            lines = [ln.strip() for ln in sf if ln.strip()]
        if not lines:
            return 0
        take = lines[-max_new:]
        with open(TRAIN_JSONL_PATH, "a", encoding="utf-8") as tf:
            for ln in take:
                tf.write(ln + "\n")
        with open(SELFPLAY_PATH, "w", encoding="utf-8") as sf:
            sf.write("")
        return len(take)
    except Exception:
        return 0


def start_blender_trainer(
    target_accuracy: float = 99.0,
    window_size: int = 100,
    max_hours: float = 24.0,
) -> Dict[str, Any]:
    cur = continuous_trainer.get_training_status()
    if cur.get("running") and _pid_alive(cur.get("pid")):
        continuous_trainer.stop_background_trainer()
        time.sleep(0.5)

    py_bin = VENV_PYTHON if os.path.isfile(VENV_PYTHON) else sys.executable
    script = os.path.abspath(__file__)
    os.makedirs(CHROMA_DIR, exist_ok=True)
    log_out = open(os.path.join(CHROMA_DIR, "trainer_stdout.log"), "a", encoding="utf-8")

    cmd = [
        py_bin, "-u", script,
        "--target-acc", str(target_accuracy),
        "--window", str(window_size),
        "--max-hours", str(max_hours),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=WORKSPACE_DIR,
        stdout=log_out,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    with open(PID_PATH, "w", encoding="utf-8") as pf:
        pf.write(str(proc.pid))

    if os.path.isfile("/usr/bin/caffeinate"):
        try:
            subprocess.Popen(
                ["/usr/bin/caffeinate", "-i", "-w", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception:
            pass

    stop_at = (datetime.now() + timedelta(hours=float(max_hours))).strftime("%Y-%m-%d %H:%M:%S")
    cur.update({
        "running": True,
        "pid": proc.pid,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stop_at": stop_at,
        "target_hours": float(max_hours),
        "target_accuracy_pct": float(target_accuracy),
        "rolling_window_size": int(window_size),
        "rolling_accuracy_pct": 0.0,
        "tasks_evaluated": 0,
        "tasks_passed": 0,
        "cycles_completed": 0,
        "last_task": f"Started Blender-only trainer toward {target_accuracy:g}%/{window_size} rolling accuracy (PID {proc.pid})",
    })
    _save_status(cur)
    return cur


def _is_transient_provider_error(err_txt: str) -> bool:
    low = (err_txt or "").lower()
    return any(tok in low for tok in ("http 503", "http 429", "unavailable", "high demand", "timed out", "remote end closed"))


def run_blender_training(
    target_accuracy: float = 99.0,
    window_size: int = 100,
    max_hours: float = 24.0,
    lora_every_n_passes: int = 12,
    lora_interval_min: float = 45.0,
    quiet: bool = False,
) -> Dict[str, Any]:
    ollama = OllamaClient()
    ollama.ensure_running(timeout=15.0)

    vs = LocalVectorStore(persist_directory=CHROMA_DIR)
    rag = RAGEngine(vs, ollama, default_model="myai:latest")
    agent = DocAIAgent(vs, ollama, rag)

    start_wall = time.time()
    last_lora_ts = start_wall
    deadline = start_wall + (float(max_hours) * 3600.0)
    stop_at = (datetime.now() + timedelta(hours=float(max_hours))).strftime("%Y-%m-%d %H:%M:%S")

    evaluated = 0
    passed = 0
    total_latency = 0.0
    recipes_saved = 0
    new_passes_since_lora = 0
    lora_epochs = int(continuous_trainer.get_training_status().get("lora_epochs") or 0)
    latest_val_loss = continuous_trainer.get_training_status().get("latest_val_loss")
    window: Deque[bool] = deque(maxlen=max(10, int(window_size)))
    stop_flag = False

    def _on_sigterm(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    status = continuous_trainer.get_training_status()
    status.update({
        "running": True,
        "pid": os.getpid(),
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stop_at": stop_at,
        "target_hours": float(max_hours),
        "target_accuracy_pct": float(target_accuracy),
        "rolling_window_size": int(window_size),
    })
    _save_status(status)

    order = list(BLENDER_CURRICULUM)
    idx_counter = 0

    try:
        while not stop_flag and time.time() < deadline:
            if idx_counter % len(order) == 0:
                random.shuffle(order)
            prompt = order[idx_counter % len(order)]
            idx_counter += 1

            _wait_if_user_active(cooldown_sec=20.0)
            if stop_flag or time.time() >= deadline:
                break

            active_prov = agent.blender_builder.llm.resolve_provider()
            is_ollama = active_prov == "ollama"
            t0 = time.monotonic()
            final_evt: Dict[str, Any] = {"event": "done", "kind": "error", "error": "No event"}
            for attempt in range(2):
                try:
                    for evt in agent.blender_builder.build_scene(
                        user_message=prompt,
                        effort="thorough" if is_ollama else "deep",
                        time_budget_sec=240.0 if is_ollama else 360.0,
                        max_iters_override=3 if is_ollama else 6,
                        early_stop_score=7.8 if is_ollama else 8.0,
                        auto_apply=True,
                        preferred_ollama_model="myai:latest",
                        headless_mode=True,
                    ):
                        if evt.get("event") == "done":
                            final_evt = evt
                except Exception as exc:
                    final_evt = {"event": "done", "kind": "error", "error": str(exc)}

                if final_evt.get("kind") == "blender_done":
                    break
                if (not is_ollama) and attempt == 0 and _is_transient_provider_error(str(final_evt.get("error") or "")):
                    if not quiet:
                        print(f"[BlenderTrainer] Transient provider spike on '{prompt[:42]}'; waiting 25s before retry...")
                    for _ in range(50):
                        if stop_flag:
                            break
                        time.sleep(0.5)
                    if stop_flag:
                        break
                    continue
                break

            elapsed = round(time.monotonic() - t0, 2)
            audit = final_evt.get("audit") or {}
            audit_issues = audit.get("issues") or []
            polys = int(audit.get("total_polygons") or 0)
            qscore = final_evt.get("quality_score")
            ok = (
                final_evt.get("kind") == "blender_done"
                and len(audit_issues) == 0
                and polys >= 150
                and (qscore is None or float(qscore) >= 7.0)
            )
            _prune_training_project_dir(final_evt.get("project_dir") or "")

            evaluated += 1
            total_latency += elapsed
            window.append(ok)
            if ok:
                passed += 1
                new_passes_since_lora += 1
                code_prev = (final_evt.get("code_preview") or "").strip()
                if code_prev:
                    save_verified_blender_example(
                        prompt=prompt,
                        code=code_prev,
                        score=float(qscore) if qscore is not None else 7.5,
                        objects_count=len(final_evt.get("objects") or []),
                    )
                    _record_selfplay_sample(
                        BUILDER_SYSTEM_PROMPT,
                        f"User Request: {prompt}\nWrite a complete modular Blender 5.3 Python script.",
                        code_prev,
                    )
                    recipes_saved += 1
            else:
                try:
                    with open(FAILURES_PATH, "a", encoding="utf-8") as ff:
                        ff.write(json.dumps({
                            "ts": datetime.now().isoformat(),
                            "category": "blender",
                            "prompt": prompt,
                            "elapsed": elapsed,
                            "score": qscore,
                            "audit_issues": audit_issues,
                            "error": final_evt.get("error"),
                        }) + "\n")
                except Exception:
                    pass

            rolling_acc = round((sum(1 for x in window if x) / float(len(window))) * 100.0, 1)
            avg_lat = round(total_latency / float(evaluated), 2)
            cycles_done = evaluated // len(order)
            score_str = f"{float(qscore):.2f}/10" if qscore is not None else "N/A"
            status_msg = f"[{'PASS' if ok else 'FAIL'} {elapsed:.1f}s | {score_str}] {prompt[:48]}"

            try:
                with open(LOG_PATH, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps({
                        "ts": datetime.now().isoformat(),
                        "task_num": evaluated,
                        "category": "blender",
                        "name": prompt[:60],
                        "ok": ok,
                        "score": qscore,
                        "polygons": polys,
                        "rolling_acc_pct": rolling_acc,
                        "elapsed_sec": elapsed,
                    }) + "\n")
            except Exception:
                pass

            status.update({
                "running": True,
                "pid": os.getpid(),
                "elapsed_seconds": round(time.time() - start_wall, 1),
                "cycles_completed": cycles_done,
                "tasks_evaluated": evaluated,
                "tasks_passed": passed,
                "rolling_accuracy_pct": rolling_acc,
                "rolling_window_count": len(window),
                "avg_latency_sec": avg_lat,
                "skills_learned": recipes_saved,
                "lora_epochs": lora_epochs,
                "latest_val_loss": latest_val_loss,
                "last_task": status_msg,
            })
            _save_status(status)

            if not quiet:
                print(
                    f"[Task {evaluated} | win={len(window)}/{window_size}] "
                    f"{'PASS' if ok else 'FAIL'} {elapsed:.1f}s score={score_str} polys={polys} | "
                    f"RollingAcc={rolling_acc}% Avg={avg_lat}s Recipes={recipes_saved}"
                )

            # Target reached: >= 99.0% over full 100-task window!
            if len(window) >= window_size and rolling_acc >= float(target_accuracy):
                status["last_task"] = (
                    f"TARGET REACHED: {rolling_acc}% rolling accuracy over {len(window)} Blender builds!"
                )
                _save_status(status)
                if not quiet:
                    print(f"=== {status['last_task']} ===")
                break

            # Periodic MLX LoRA epoch to distill verified Blender 5.3 scripts into myai:latest
            elapsed_since_lora = time.time() - last_lora_ts
            if (
                not stop_flag
                and (new_passes_since_lora >= lora_every_n_passes or elapsed_since_lora >= lora_interval_min * 60.0)
                and new_passes_since_lora > 0
                and _seconds_since_user_activity() >= 45.0
                and os.path.isfile(os.path.join(WORKSPACE_DIR, "train_lora.py"))
            ):
                merged = _merge_selfplay_into_train()
                status["last_task"] = f"Running Blender MLX LoRA Epoch #{lora_epochs + 1} (+{merged} scripts)..."
                _save_status(status)
                try:
                    import train_lora
                    lmetrics = train_lora.run_lora_training(iters=100, num_layers=4, max_seq_length=768, resume=True)
                    lora_epochs += 1
                    latest_val_loss = lmetrics.get("final_val_loss")
                    new_passes_since_lora = 0
                    last_lora_ts = time.time()
                    status.update({
                        "lora_epochs": lora_epochs,
                        "latest_val_loss": latest_val_loss,
                        "last_task": f"Completed Blender LoRA Epoch #{lora_epochs} (val_loss={latest_val_loss})",
                    })
                    _save_status(status)
                except Exception as exc:
                    status["last_task"] = f"LoRA epoch skipped: {str(exc)[:80]}"
                    _save_status(status)
                    last_lora_ts = time.time()

            time.sleep(2.0)
    finally:
        status["running"] = False
        status["elapsed_seconds"] = round(time.time() - start_wall, 1)
        _save_status(status)
        if os.path.isfile(PID_PATH):
            try:
                os.remove(PID_PATH)
            except OSError:
                pass

    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dedicated Blender 5.3 Continual Trainer until 99% accuracy")
    parser.add_argument("--target-acc", type=float, default=99.0)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--max-hours", type=float, default=24.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_blender_training(
        target_accuracy=args.target_acc,
        window_size=args.window,
        max_hours=args.max_hours,
        quiet=args.quiet,
    )
