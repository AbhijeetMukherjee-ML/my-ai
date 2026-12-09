"""
Continuous Offline Self-Training Engine (10-Hour Idle-Aware Continual Learning Runner)
Runs real adversarial tasks across Math, PPTX, DOCX, PDF, Mac Control, and Blender 5.3
inside an isolated sandbox, genuinely distills newly discovered command recipes into SQLite
`trained_skills`, logs verified self-play training pairs, and triggers periodic idle-aware
MLX LoRA fine-tuning epochs (`train_lora.run_lora_training(resume=True)`).
"""

import argparse
from datetime import datetime, timedelta
import json
import os
import random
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
from agent_engine import DocAIAgent
from blender_master_builder import BUILDER_SYSTEM_PROMPT, PROJECTS_ROOT
from document_editor import apply_actions, get_document_structure
from llm_provider import UnifiedLLMClient
from myai_native_client import DEFAULT_NATIVE_MODEL, NativeMLXClient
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


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def get_training_status() -> Dict[str, Any]:
    os.makedirs(CHROMA_DIR, exist_ok=True)
    default_status = {
        "running": False,
        "pid": None,
        "started_at": "",
        "elapsed_seconds": 0.0,
        "target_hours": 10.0,
        "cycles_completed": 0,
        "tasks_evaluated": 0,
        "tasks_passed": 0,
        "rolling_accuracy_pct": 0.0,
        "avg_latency_sec": 0.0,
        "skills_learned": 0,
        "lora_epochs": 0,
        "latest_val_loss": None,
        "last_task": "Idle — click Start 10h Training to run continual self-training.",
        "last_updated": "",
    }
    if os.path.isfile(STATUS_PATH):
        try:
            with open(STATUS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            default_status.update(data)
        except Exception:
            pass

    pid = default_status.get("pid")
    if default_status.get("running") and not _pid_alive(pid):
        default_status["running"] = False
        _save_status(default_status)

    return default_status


def _save_status(status: Dict[str, Any]) -> None:
    os.makedirs(CHROMA_DIR, exist_ok=True)
    status["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = STATUS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)
    os.replace(tmp, STATUS_PATH)


def _hours_until_clock_time(until_hhmm: str) -> Tuple[float, str]:
    """Computes exact hours from now until the next occurrence of HH:MM local wall-clock time."""
    parts = (until_hhmm or "06:00").strip().split(":")
    hh = max(0, min(23, int(parts[0])))
    mm = max(0, min(59, int(parts[1]))) if len(parts) > 1 else 0
    now = datetime.now()
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    secs = max(60.0, (target - now).total_seconds())
    return round(secs / 3600.0, 4), target.strftime("%Y-%m-%d %H:%M:%S")


def start_background_trainer(hours: float = 10.0, until: Optional[str] = None) -> Dict[str, Any]:
    cur = get_training_status()
    if cur.get("running") and _pid_alive(cur.get("pid")):
        return cur

    stop_at = ""
    if until:
        hours, stop_at = _hours_until_clock_time(until)
    else:
        stop_at = (datetime.now() + timedelta(hours=float(hours))).strftime("%Y-%m-%d %H:%M:%S")

    py_bin = VENV_PYTHON if os.path.isfile(VENV_PYTHON) else sys.executable
    script = os.path.abspath(__file__)
    os.makedirs(CHROMA_DIR, exist_ok=True)
    log_out = open(os.path.join(CHROMA_DIR, "trainer_stdout.log"), "a", encoding="utf-8")

    cmd = [py_bin, "-u", script, "--hours", str(hours)]
    if until:
        cmd += ["--until", until]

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

    # Prevent macOS idle sleep while training is running; auto-exits when trainer PID exits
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

    cur.update({
        "running": True,
        "pid": proc.pid,
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stop_at": stop_at,
        "target_hours": float(hours),
        "last_task": f"Started continual training until {stop_at} (PID {proc.pid})",
    })
    _save_status(cur)
    return cur


def stop_background_trainer() -> Dict[str, Any]:
    cur = get_training_status()
    pid = cur.get("pid")
    if not pid and os.path.isfile(PID_PATH):
        try:
            with open(PID_PATH, "r", encoding="utf-8") as pf:
                pid = int(pf.read().strip())
        except Exception:
            pid = None

    if pid and _pid_alive(pid):
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGTERM)
            except Exception:
                pass
        time.sleep(0.4)
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

    if os.path.isfile(PID_PATH):
        try:
            os.remove(PID_PATH)
        except OSError:
            pass

    cur["running"] = False
    cur["last_task"] = "Stopped by user."
    _save_status(cur)
    return cur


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
    """Politely pauses background training when the user recently chatted with MY AI."""
    while _seconds_since_user_activity() < cooldown_sec:
        time.sleep(3.0)


def _run_agent_once(agent: DocAIAgent, prompt: str, model_name: str = DEFAULT_NATIVE_MODEL, **kwargs) -> Dict[str, Any]:
    t0 = time.monotonic()
    final_evt: Dict[str, Any] = {"event": "done", "kind": "error", "error": "No event"}
    for evt in agent.process_message(prompt, model=model_name, **kwargs):
        if evt.get("event") == "done":
            final_evt = evt
    return {"elapsed": round(time.monotonic() - t0, 3), "event": final_evt}


def _record_selfplay_sample(system: str, user: str, assistant_obj: Any) -> None:
    try:
        os.makedirs(os.path.dirname(SELFPLAY_PATH), exist_ok=True)
        asst_str = (
            json.dumps(assistant_obj, ensure_ascii=False, separators=(",", ":"))
            if isinstance(assistant_obj, (dict, list))
            else str(assistant_obj)
        )
        row = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": asst_str},
            ]
        }
        with open(SELFPLAY_PATH, "a", encoding="utf-8") as sf:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


_UNSEEN_MAC_PROMPTS = [
    "Show my Mac's system uptime and load average",
    "Check my active DNS server configuration on macOS",
    "Display installed Python 3 version and executable path on this Mac",
    "Show current local date, time, and macOS timezone",
    "List disk partitions and mounted APFS volumes using diskutil",
    "Check my Mac's hardware model identifier and serial overview",
    "List currently loaded Homebrew formulae if installed",
    "Check my Mac's screen resolution and connected displays",
    "Show active launchd user agents on my Mac",
    "Count total lines of Python code inside ~/Desktop/Ai",
    "Check my Mac's macOS version, CPU chip, RAM, and free disk space",
    "Check my battery percentage",
    "Show active listening ports on my Mac",
    "Show current Wi-Fi network name and local IP address",
    "List hidden dotfiles in my home directory",
]

_BLENDER_PROMPTS = [
    "Build a photorealistic 32-panel leather soccer ball on a studio cyclorama in Blender",
    "Build an American football with leather grain, white stripes, and stitched laces in Blender",
    "Build a glossy red ceramic coffee mug with a handle and coaster on a wooden table in Blender",
    "Build a luxury mechanical wristwatch with metallic bezel, dial hands, and leather strap in Blender",
    "Build a medieval steel longsword with fuller groove, brass crossguard, and leather grip in Blender",
    "Build a retro rangefinder camera with glass lens, dials, and brushed metal body in Blender",
    "Build an acoustic wooden guitar with sound hole, bridge, fretboard, and tuning pegs in Blender",
    "Build a vintage brass oil lantern with glass globe and glowing flame in Blender",
    "Build a wooden pirate treasure chest with iron bands, lockplate, and beveled slats in Blender",
    "Build studio over-ear headphones with padded headband and metallic earcup yokes in Blender",
    "Sculpt a seated cat with expressive ears, whiskers, collar, and fur PBR shader in Blender",
    "Sculpt a stylized sitting fox with bushy curled tail, pointed ears, and fur shader in Blender",
    "Build a detailed bonsai oak tree with twisted trunk, branches, and layered foliage in Blender",
    "Sculpt a detailed stylized dragon head bust with horns, snout, and scales in Blender",
    "Build a sleek metallic red sports car with glass cabin, alloys, and headlights in Blender",
    "Build a retro sci-fi rocket ship on a launchpad with porthole and fins in Blender",
    "Build a futuristic sci-fi astronaut helmet with curved gold reflective visor in Blender",
    "Build a cozy wooden forest cabin with stone chimney, glowing windows, and pine trees in Blender",
    "Build a multi-tiered Japanese pagoda temple with curved eaves on a stone plinth in Blender",
    "Build a mid-century armchair and articulated brass reading lamp on a wood floor in Blender",
    "Build a stone medieval castle watchtower with battlements and arched wooden door in Blender",
    "Build a coastal striped lighthouse with lantern room and glowing beacon on rocks in Blender",
    "Build a glazed ceramic fluted vase with curved stems on a beveled wood table in Blender",
    "Build a modern studio desk with open metallic laptop, desk lamp, and coffee mug in Blender",
]


def _prune_training_project_dir(proj_dir: str) -> None:
    """Keeps build_report.json and final_beauty.png while trimming bulky intermediate .blend/render caches."""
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

    # Cap total training project directories at newest 25 to protect SSD space
    try:
        if os.path.isdir(PROJECTS_ROOT):
            dirs = sorted(
                [os.path.join(PROJECTS_ROOT, d) for d in os.listdir(PROJECTS_ROOT) if os.path.isdir(os.path.join(PROJECTS_ROOT, d))],
                key=lambda p: os.path.getmtime(p),
                reverse=True,
            )
            for old_dir in dirs[25:]:
                shutil.rmtree(old_dir, ignore_errors=True)
    except Exception:
        pass


def _build_training_tasks(sandbox: str, vs: LocalVectorStore, cycle_idx: int) -> List[Dict[str, Any]]:
    """Builds a diverse adversarial curriculum batch across 6 laptop domains."""
    topics = [
        "Solar Energy Microgrids",
        "Supply Chain Optimization",
        "Quarterly Engineering Review",
        "Offline Privacy Architecture",
        "Product Launch Roadmap",
        "Zero-Trust Security",
        "Apple Silicon ML Engineering",
        "Clean Mobility Systems",
    ]
    topic = random.choice(topics)

    def _task_math() -> Dict[str, Any]:
        kind = cycle_idx % 3
        if kind == 0:
            a, b = random.randint(12, 95), random.randint(4, 24)
            c, d = random.randint(5, 40), random.randint(2, 12)
            disc = random.choice([10, 15, 20, 25])
            expected = round((a * b + c * d) * (1 - disc / 100.0), 2)
            prompt = f"Calculate ({a} * {b} + {c} * {d}) * {1 - disc/100:.2f}"
            name = f"Formula {a}*{b}+{c}*{d} w/ {disc}% off"
        elif kind == 1:
            r1, d1 = random.randint(10, 35), random.randint(4, 15)
            r2, d2 = random.randint(8, 30), random.randint(3, 12)
            expected = r1 * d1 + r2 * d2
            prompt = f"If a team completes {r1} tasks per day for {d1} days and {r2} tasks per day for {d2} days, what is the total number of tasks?"
            name = f"Word problem {r1}*{d1}+{r2}*{d2}"
        else:
            p = random.choice([1000, 2000, 5000])
            rate = random.choice([5, 8, 10])
            yrs = random.randint(2, 5)
            expected = round(p * ((1 + rate / 100.0) ** yrs), 2)
            prompt = f"What is the final value of ${p} invested at {rate}% annual compound interest for {yrs} years?"
            name = f"Compound interest ${p}@{rate}%x{yrs}y"
        return {
            "category": "math",
            "name": name,
            "prompt": prompt,
            "mode": "auto",
            "verify": lambda r, exp=expected: r["event"].get("kind") == "chat" and f"{exp:g}" in (r["event"].get("answer") or "").replace(",", ""),
        }

    def _task_pptx() -> Dict[str, Any]:
        pptx_path = os.path.join(sandbox, f"deck_{random.randint(100,999)}.pptx")
        res_seed = apply_actions(
            pptx_path,
            [{
                "op": "create_presentation",
                "slides": [
                    {"title": topic, "bullets": ["Initial status: Draft"]},
                    {"title": "Metrics", "bullets": ["Revenue: $1.2M", "Users: 10k"]},
                ],
            }],
            vs,
        )
        assert res_seed.get("ok")
        if cycle_idx % 3 == 0:
            prompt = f'In {pptx_path} change "Draft" to "Approved"'
            verify_fn = lambda r, p=pptx_path: (
                r["event"].get("kind") == "edit_applied"
                and any("Approved" in b for s in get_document_structure(p)["slides"] for b in s.get("bullets", []))
            )
            name = f"PPTX replace in {os.path.basename(pptx_path)}"
        elif cycle_idx % 3 == 1:
            prompt = f'In {pptx_path} add a new slide titled "Next Steps" with bullets Launch Beta, Scale Infra'
            verify_fn = lambda r, p=pptx_path: (
                r["event"].get("kind") == "edit_applied"
                and get_document_structure(p)["slide_count"] == 3
            )
            name = f"PPTX add slide in {os.path.basename(pptx_path)}"
        else:
            prompt = f"In {pptx_path} change the title on slide 1 to Approved Q4 Strategy"
            verify_fn = lambda r, p=pptx_path: (
                r["event"].get("kind") == "edit_applied"
                and "Approved Q4 Strategy" in (get_document_structure(p)["slides"][0].get("title") or "")
            )
            name = f"PPTX natural title edit in {os.path.basename(pptx_path)}"
        return {
            "category": "pptx",
            "name": name,
            "prompt": prompt,
            "mode": "edit",
            "verify": verify_fn,
        }

    def _task_docx() -> Dict[str, Any]:
        docx_path = os.path.join(sandbox, f"doc_{random.randint(100,999)}.docx")
        res_seed = apply_actions(
            docx_path,
            [{
                "op": "create_document",
                "title": topic,
                "sections": [{"heading": "Summary", "content": "Policy version v1.0 active."}],
            }],
            vs,
        )
        assert res_seed.get("ok")
        if cycle_idx % 2 == 0:
            prompt = f'In {docx_path} replace "v1.0" with "v2.0"'
            verify_fn = lambda r, p=docx_path: (
                r["event"].get("kind") == "edit_applied"
                and any("v2.0" in pr.get("text", "") for pr in get_document_structure(p)["paragraphs"])
            )
            name = f"DOCX replace in {os.path.basename(docx_path)}"
        else:
            prompt = f'In {docx_path} add a section titled "Security" with content "All data stays local."'
            verify_fn = lambda r, p=docx_path: (
                r["event"].get("kind") == "edit_applied"
                and any("Security" in pr.get("text", "") for pr in get_document_structure(p)["paragraphs"])
            )
            name = f"DOCX add section in {os.path.basename(docx_path)}"
        return {
            "category": "docx",
            "name": name,
            "prompt": prompt,
            "mode": "edit",
            "verify": verify_fn,
        }

    def _task_mac() -> Dict[str, Any]:
        prompt = _UNSEEN_MAC_PROMPTS[cycle_idx % len(_UNSEEN_MAC_PROMPTS)]
        return {
            "category": "mac",
            "name": prompt[:48],
            "prompt": prompt,
            "mode": "computer",
            "verify": lambda r: r["event"].get("kind") == "computer_done" and len((r["event"].get("output") or "").strip()) >= 4,
        }

    def _task_blender(offset: int = 0) -> Dict[str, Any]:
        prompt = _BLENDER_PROMPTS[(cycle_idx * 2 + offset) % len(_BLENDER_PROMPTS)]
        return {
            "category": "blender",
            "name": f"Blender: {prompt[:46]}",
            "prompt": prompt,
            "mode": "blender",
            "verify": lambda r: (
                r["event"].get("kind") == "blender_done"
                and len(r["event"].get("audit", {}).get("issues") or []) == 0
                and (r["event"].get("quality_score") is None or float(r["event"].get("quality_score") or 0.0) >= 7.0)
            ),
        }

    def _task_creative_pptx() -> Dict[str, Any]:
        pptx_path = os.path.join(sandbox, f"creative_{random.randint(100,999)}.pptx")
        return {
            "category": "pptx_create",
            "name": f"Creative 3-slide PPTX: {topic}",
            "prompt": f"Create a 3-slide PowerPoint presentation about {topic} at {pptx_path}",
            "mode": "edit",
            "verify": lambda r, p=pptx_path: (
                r["event"].get("kind") == "edit_applied"
                and os.path.isfile(p)
                and get_document_structure(p).get("slide_count", 0) >= 2
            ),
        }

    doc_task = _task_pptx() if cycle_idx % 3 == 0 else (_task_docx() if cycle_idx % 3 == 1 else _task_creative_pptx())
    return [_task_blender(0), _task_math(), _task_blender(1), _task_mac(), doc_task]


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
        # Clear consumed selfplay buffer
        with open(SELFPLAY_PATH, "w", encoding="utf-8") as sf:
            sf.write("")
        return len(take)
    except Exception:
        return 0


def run_continuous_training(
    hours: float = 10.0,
    until: Optional[str] = None,
    max_cycles: Optional[int] = None,
    lora_interval_min: float = 60.0,
    quiet: bool = False,
) -> Dict[str, Any]:
    cfg_provider = (UnifiedLLMClient().load_config().get("provider") or "myai_native").strip().lower()
    use_native = cfg_provider == "myai_native"
    if use_native:
        client = NativeMLXClient()
        model_name = DEFAULT_NATIVE_MODEL
        if not client.ensure_running(timeout=25.0):
            raise RuntimeError("MY AI Native MLX server is not running locally.")
        client.warmup_model(model_name)
    else:
        client = OllamaClient()
        model_name = "myai:latest"
        if not client.ensure_running(timeout=15.0):
            raise RuntimeError("Ollama is not running locally.")
        client.warmup_model(model_name)

    vs = LocalVectorStore(persist_directory=CHROMA_DIR)
    command_trainer.seed_default_skills(vs)
    rag = RAGEngine(vs, client, default_model=model_name)
    agent = DocAIAgent(vs, client, rag)

    stop_at = ""
    if until:
        hours, stop_at = _hours_until_clock_time(until)
    else:
        stop_at = (datetime.now() + timedelta(hours=float(hours))).strftime("%Y-%m-%d %H:%M:%S")

    start_wall = time.time()
    last_lora_ts = start_wall
    deadline = start_wall + (float(hours) * 3600.0)
    cycles = 0
    evaluated = 0
    passed = 0
    total_latency = 0.0
    skills_learned = 0
    lora_epochs = int(get_training_status().get("lora_epochs") or 0)
    latest_val_loss = get_training_status().get("latest_val_loss")
    stop_flag = False

    def _on_sigterm(_signum, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sigterm)
    signal.signal(signal.SIGINT, _on_sigterm)

    status = get_training_status()
    status.update({
        "running": True,
        "pid": os.getpid(),
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stop_at": stop_at,
        "target_hours": float(hours),
    })
    _save_status(status)

    sandbox = tempfile.mkdtemp(prefix="myai_train_")
    try:
        while not stop_flag and time.time() < deadline:
            if max_cycles is not None and cycles >= max_cycles:
                break

            tasks = _build_training_tasks(sandbox, vs, cycle_idx=cycles)
            for t in tasks:
                if stop_flag or time.time() >= deadline:
                    break
                _wait_if_user_active(cooldown_sec=20.0)
                if stop_flag:
                    break

                try:
                    if t["category"] == "blender":
                        t0 = time.monotonic()
                        final_evt: Dict[str, Any] = {"event": "done", "kind": "error", "error": "No event"}
                        for evt in agent.blender_builder.build_scene(
                            user_message=t["prompt"],
                            effort="thorough",
                            time_budget_sec=90.0,
                            auto_apply=True,
                            preferred_ollama_model=model_name,
                            headless_mode=True,
                        ):
                            if evt.get("event") == "done":
                                final_evt = evt
                        if final_evt.get("kind") != "blender_done":
                            try:
                                import blender_bridge
                                planned = agent._plan_blender_script(
                                    user_message=t["prompt"],
                                    scene_objects=[],
                                    model=model_name,
                                    temperature=0.1,
                                )
                                code = (planned.get("code") or "").strip()
                                if code:
                                    res_b = blender_bridge.run_headless_blender_command(code)
                                    if res_b.get("ok"):
                                        final_evt = {
                                            "event": "done",
                                            "kind": "blender_done",
                                            "code_preview": code,
                                            "objects": res_b.get("objects", []),
                                            "audit": res_b.get("audit") or {},
                                        }
                            except Exception:
                                pass
                        res = {"elapsed": round(time.monotonic() - t0, 3), "event": final_evt}
                        _prune_training_project_dir(final_evt.get("project_dir") or "")
                    else:
                        res = _run_agent_once(agent, t["prompt"], model_name=model_name, mode=t["mode"], effort="thorough")
                    ok = bool(t["verify"](res))
                except Exception as exc:
                    res = {"elapsed": 0.0, "event": {"kind": "error", "error": str(exc)}}
                    ok = False

                evaluated += 1
                total_latency += float(res.get("elapsed") or 0.0)
                if ok:
                    passed += 1
                    if t["category"] == "blender" and (res["event"].get("code_preview") or "").strip():
                        _record_selfplay_sample(
                            BUILDER_SYSTEM_PROMPT,
                            f"User Request: {t['prompt']}\nWrite a complete modular Blender 5.3 Python script.",
                            res["event"]["code_preview"],
                        )
                        skills_learned += 1
                    exec_steps = res["event"].get("executed_steps")
                    if exec_steps:
                        before_cnt = len(vs.list_trained_skills())
                        saved = command_trainer.learn_from_success(
                            vs, t["prompt"], exec_steps, res["event"].get("explanation") or t["name"]
                        )
                        after_cnt = len(vs.list_trained_skills())
                        if saved or after_cnt > before_cnt:
                            skills_learned += 1
                        _record_selfplay_sample(
                            "Plan exact macOS automation steps as JSON.",
                            t["prompt"],
                            {"reasoning": res["event"].get("explanation") or t["name"], "steps": exec_steps, "explanation": res["event"].get("explanation") or t["name"]},
                        )
                else:
                    try:
                        with open(FAILURES_PATH, "a", encoding="utf-8") as ff:
                            ff.write(json.dumps({
                                "ts": datetime.now().isoformat(),
                                "category": t["category"],
                                "prompt": t["prompt"],
                                "elapsed": res.get("elapsed"),
                                "event": res.get("event"),
                            }) + "\n")
                    except Exception:
                        pass

                entry = {
                    "ts": datetime.now().isoformat(),
                    "cycle": cycles + 1,
                    "category": t["category"],
                    "name": t["name"],
                    "ok": ok,
                    "elapsed_sec": res.get("elapsed"),
                }
                try:
                    with open(LOG_PATH, "a", encoding="utf-8") as lf:
                        lf.write(json.dumps(entry) + "\n")
                except Exception:
                    pass

                acc = round((passed / float(evaluated)) * 100.0, 1) if evaluated else 0.0
                avg_lat = round(total_latency / float(evaluated), 2) if evaluated else 0.0
                status.update({
                    "running": True,
                    "pid": os.getpid(),
                    "elapsed_seconds": round(time.time() - start_wall, 1),
                    "cycles_completed": cycles,
                    "tasks_evaluated": evaluated,
                    "tasks_passed": passed,
                    "rolling_accuracy_pct": acc,
                    "avg_latency_sec": avg_lat,
                    "skills_learned": skills_learned,
                    "lora_epochs": lora_epochs,
                    "latest_val_loss": latest_val_loss,
                    "last_task": f"[{'PASS' if ok else 'FAIL'} {res.get('elapsed', 0):.2f}s] {t['name']}",
                })
                _save_status(status)
                if not quiet:
                    print(f"[Cycle {cycles + 1}] {'PASS' if ok else 'FAIL'} {res.get('elapsed', 0):.2f}s | {t['name']} | Acc={acc}% Avg={avg_lat}s Skills={skills_learned}")

                if not max_cycles:
                    time.sleep(2.5)

            cycles += 1
            status["cycles_completed"] = cycles
            _save_status(status)

            # Periodic Idle-Aware MLX LoRA Continual Weight Update during long multi-hour runs
            elapsed_since_lora = time.time() - last_lora_ts
            if (
                not max_cycles
                and not stop_flag
                and lora_interval_min > 0
                and elapsed_since_lora >= lora_interval_min * 60.0
                and _seconds_since_user_activity() >= 60.0
                and os.path.isfile(os.path.join(WORKSPACE_DIR, "train_lora.py"))
            ):
                merged_cnt = _merge_selfplay_into_train()
                status["last_task"] = f"Running LoRA Epoch #{lora_epochs + 1} (+{merged_cnt} self-play samples)..."
                _save_status(status)
                try:
                    import train_lora
                    lmetrics = train_lora.run_lora_training(
                        iters=80,
                        learning_rate=3e-5,
                        resume=True,
                        target_model_name=model_name,
                        export_ollama=(not use_native),
                    )
                    lora_epochs += 1
                    latest_val_loss = lmetrics.get("final_val_loss")
                    last_lora_ts = time.time()
                    status.update({
                        "lora_epochs": lora_epochs,
                        "latest_val_loss": latest_val_loss,
                        "last_task": f"Completed LoRA Epoch #{lora_epochs} (val_loss={latest_val_loss})",
                    })
                    _save_status(status)
                    client.warmup_model(model_name)
                except Exception as exc:
                    status["last_task"] = f"LoRA epoch skipped: {str(exc)[:80]}"
                    _save_status(status)
                    last_lora_ts = time.time()

            if not max_cycles and not stop_flag and time.time() < deadline:
                time.sleep(8.0)
    finally:
        shutil.rmtree(sandbox, ignore_errors=True)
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
    parser = argparse.ArgumentParser(description="MY AI Continuous Offline Trainer")
    parser.add_argument("--hours", type=float, default=10.0, help="Target training duration in hours (default: 10)")
    parser.add_argument("--until", type=str, default=None, help="Optional 24h local stop time HH:MM (e.g. 06:00)")
    parser.add_argument("--cycles", type=int, default=None, help="Optional max cycle count (e.g. --cycles 1 for quick verify)")
    parser.add_argument("--lora-interval-min", type=float, default=60.0, help="Minutes between periodic MLX LoRA epochs")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout progress lines")
    args = parser.parse_args()
    run_continuous_training(
        hours=args.hours,
        until=args.until,
        max_cycles=args.cycles,
        lora_interval_min=args.lora_interval_min,
        quiet=args.quiet,
    )
