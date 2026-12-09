"""
Zero-Localhost NDJSON IPC Bridge
Runs as a child process of the native macOS MY AI.app via stdin/stdout pipes.
Handles non-blocking streaming chat, instant hard cancellation, local documents,
direct PPTX/DOCX/PDF editing, full Mac control, live Blender 5.3, and 10h offline training.
"""

import json
import os
import sys
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

# Redirect stdout -> stderr immediately so third-party prints never corrupt NDJSON IPC.
REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(WORKSPACE_DIR)
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import blender_bridge
import command_trainer
import computer_tools
import continuous_trainer
import everyday_tools
from agent_engine import DocAIAgent
from computer_tools import execute_computer_steps, get_system_context, run_mac_control
from document_editor import apply_actions, get_document_structure, undo_edit
from myai_native_client import DEFAULT_NATIVE_MODEL, NativeMLXClient
from ollama_client import OllamaCancelledError, OllamaClient
from rag_engine import RAGEngine
from vector_store import LocalVectorStore

SUPPORTED_EXTENSIONS = {".pptx", ".docx", ".pdf", ".txt", ".md", ".csv", ".json", ".log"}
_EMIT_LOCK = threading.Lock()
_WORK_LOCK = threading.Lock()
_ACTIVE_REQ_ID: Optional[str] = None
_ACTIVE_START_TS: float = 0.0
_CANCELLED_REQ_IDS: set = set()
_CANCEL_EVENT = threading.Event()
_USER_ACTIVITY_PATH = os.path.join(WORKSPACE_DIR, "chroma_db", "user_activity.ts")


def emit(payload: Dict[str, Any]) -> None:
    with _EMIT_LOCK:
        REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
        REAL_STDOUT.flush()


def _touch_user_activity() -> None:
    try:
        os.makedirs(os.path.dirname(_USER_ACTIVITY_PATH), exist_ok=True)
        with open(_USER_ACTIVITY_PATH, "w", encoding="utf-8") as f:
            f.write(str(time.time()))
    except Exception:
        pass


def _everyday_state(vector_store: LocalVectorStore) -> Dict[str, Any]:
    skills = vector_store.list_trained_skills()
    return {
        "trained_count": len(skills),
        "trained_skills": [
            {
                "id": s["id"],
                "trigger_phrase": s["trigger_phrase"],
                "category": s["category"],
                "source": s["source"],
                "description": s.get("description", ""),
            }
            for s in skills[:60]
        ],
        "memories": vector_store.list_memories()[:30],
        "todos": vector_store.list_todos(include_done=True)[:30],
        "timers": everyday_tools.list_timers(include_completed=False)[:20],
    }


def _collect_supported_files(paths: List[str]) -> List[str]:
    collected: List[str] = []
    seen = set()
    for raw_path in paths:
        if not raw_path:
            continue
        p = os.path.abspath(raw_path)
        if os.path.isfile(p):
            ext = os.path.splitext(p)[1].lower()
            if ext in SUPPORTED_EXTENSIONS and p not in seen:
                collected.append(p)
                seen.add(p)
        elif os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
                for fname in sorted(files):
                    if fname.startswith("~$") or fname.startswith("."):
                        continue
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        fp = os.path.abspath(os.path.join(root, fname))
                        if fp not in seen:
                            collected.append(fp)
                            seen.add(fp)
    return collected


def _handle_send_message_worker(
    req_id: str,
    req: Dict[str, Any],
    agent: DocAIAgent,
    ollama: OllamaClient,
    vector_store: LocalVectorStore,
) -> None:
    global _ACTIVE_REQ_ID
    t0 = time.monotonic()
    user_message = req.get("message", "")
    active_file_path = req.get("active_file_path")
    mode = req.get("mode", "auto")
    auto_apply = bool(req.get("auto_apply", True))
    search_scope = req.get("search_scope", "all")
    model = req.get("model") or "myai:latest"
    chat_history = req.get("chat_history") or []
    top_k = int(req.get("top_k", 5))
    effort = req.get("effort") or "thorough"
    time_budget_sec = req.get("time_budget_sec")

    try:
        if not ollama.is_running():
            ollama.ensure_running(timeout=10.0)

        final_evt: Dict[str, Any] = {"event": "done", "kind": "error", "error": "No response"}
        for evt in agent.process_message(
            user_message=user_message,
            active_file_path=active_file_path,
            mode=mode,
            auto_apply=auto_apply,
            search_scope=search_scope,
            model=model,
            chat_history=chat_history,
            top_k=top_k,
            effort=effort,
            time_budget_sec=time_budget_sec,
            cancel_event=_CANCEL_EVENT,
        ):
            with _WORK_LOCK:
                already_cancelled = req_id in _CANCELLED_REQ_IDS
            if already_cancelled or _CANCEL_EVENT.is_set():
                return

            etype = evt.get("event")
            if etype in ("status", "token", "blender_progress"):
                evt["id"] = req_id
                emit(evt)
            elif etype == "done":
                final_evt = evt

        with _WORK_LOCK:
            if req_id in _CANCELLED_REQ_IDS:
                return
            if _ACTIVE_REQ_ID == req_id:
                _ACTIVE_REQ_ID = None

        final_evt["id"] = req_id
        final_evt["ok"] = final_evt.get("kind") != "error"
        final_evt["elapsed_sec"] = round(time.monotonic() - t0, 2)
        final_evt["documents"] = vector_store.get_documents()
        final_evt["history"] = vector_store.get_edit_history(limit=30)
        final_evt["system_status"] = get_system_context()
        final_evt["blender"] = blender_bridge.get_blender_status()
        final_evt["everyday"] = _everyday_state(vector_store)
        final_evt["training"] = continuous_trainer.get_training_status()
        final_evt["llm_config"] = agent.llm_provider.get_public_status(preferred_ollama_model=model)
        emit(final_evt)

    except OllamaCancelledError:
        with _WORK_LOCK:
            already_cancelled = req_id in _CANCELLED_REQ_IDS
            _CANCELLED_REQ_IDS.add(req_id)
            if _ACTIVE_REQ_ID == req_id:
                _ACTIVE_REQ_ID = None
        if not already_cancelled:
            emit({
                "id": req_id,
                "event": "done",
                "ok": True,
                "kind": "cancelled",
                "message": "Stopped by user.",
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "everyday": _everyday_state(vector_store),
                "training": continuous_trainer.get_training_status(),
            })
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        with _WORK_LOCK:
            already_cancelled = req_id in _CANCELLED_REQ_IDS
            if _ACTIVE_REQ_ID == req_id:
                _ACTIVE_REQ_ID = None
        if not already_cancelled:
            emit({
                "id": req_id,
                "event": "done",
                "ok": False,
                "kind": "error",
                "error": str(exc),
                "elapsed_sec": round(time.monotonic() - t0, 2),
            })


def main() -> None:
    global _ACTIVE_REQ_ID, _ACTIVE_START_TS

    ollama = NativeMLXClient()
    vector_store = LocalVectorStore(persist_directory=os.path.join(WORKSPACE_DIR, "chroma_db"), llm_client=ollama)
    rag_engine = RAGEngine(vector_store, ollama, default_model=DEFAULT_NATIVE_MODEL)
    agent = DocAIAgent(vector_store, ollama, rag_engine)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        req_id = "unknown"
        try:
            req = json.loads(line)
            req_id = str(req.get("id", "unknown"))
            cmd = req.get("cmd", "")

            if cmd == "cancel":
                with _WORK_LOCK:
                    target_id = _ACTIVE_REQ_ID
                    elapsed = round(time.monotonic() - _ACTIVE_START_TS, 2) if _ACTIVE_START_TS else 0.0
                    _CANCEL_EVENT.set()
                    if target_id:
                        _CANCELLED_REQ_IDS.add(target_id)
                    _ACTIVE_REQ_ID = None

                ollama.abort_active_requests()
                agent.llm_provider.abort_active_requests()
                computer_tools.abort_active_processes()
                try:
                    everyday_tools.speak_text("", stop=True)
                except Exception:
                    pass

                emit({
                    "id": target_id or req_id,
                    "event": "done",
                    "ok": True,
                    "kind": "cancelled",
                    "message": "Stopped by user.",
                    "elapsed_sec": elapsed,
                    "everyday": _everyday_state(vector_store),
                    "training": continuous_trainer.get_training_status(),
                })
                continue

            if cmd == "init":
                running = ollama.ensure_running(timeout=15.0)
                models = ollama.get_chat_model_names() if running else []
                docs = vector_store.get_documents()
                history = vector_store.get_edit_history(limit=30)

                try:
                    blender_bridge.install_blender_startup_bridge()
                except Exception:
                    pass

                sys_status = get_system_context()
                bl_status = blender_bridge.get_blender_status()

                def _bg_seed_and_warmup():
                    try:
                        import pptx, docx, pypdf, PIL  # noqa: F401
                    except Exception:
                        pass
                    try:
                        command_trainer.seed_default_skills(vector_store)
                        emit({
                            "event": "everyday_updated",
                            "everyday": _everyday_state(vector_store),
                            "training": continuous_trainer.get_training_status(),
                        })
                    except Exception:
                        pass
                    if running and models:
                        try:
                            ollama.warmup_model(models[0])
                        except Exception:
                            pass

                threading.Thread(target=_bg_seed_and_warmup, daemon=True).start()

                emit({
                    "id": req_id,
                    "event": "ready",
                    "ok": True,
                    "ollama_running": running,
                    "models": models,
                    "ollama": {"running": running, "models": models},
                    "blender": bl_status,
                    "documents": docs,
                    "history": history,
                    "system_status": sys_status,
                    "everyday": _everyday_state(vector_store),
                    "training": continuous_trainer.get_training_status(),
                    "llm_config": agent.llm_provider.get_public_status(),
                })

            elif cmd == "refresh_ollama":
                running = ollama.ensure_running(timeout=10.0)
                models = ollama.get_chat_model_names() if running else []
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": True,
                    "ollama_running": running,
                    "models": models,
                    "ollama": {"running": running, "models": models},
                    "blender": blender_bridge.get_blender_status(),
                    "system_status": get_system_context(),
                    "everyday": _everyday_state(vector_store),
                    "training": continuous_trainer.get_training_status(),
                    "llm_config": agent.llm_provider.get_public_status(),
                })

            elif cmd == "get_system_status":
                running = ollama.is_running()
                models = ollama.get_chat_model_names() if running else []
                emit({
                    "id": req_id,
                    "event": "system_status",
                    "ok": True,
                    "ollama": {"running": running, "models": models},
                    "blender": blender_bridge.get_blender_status(),
                    "system_status": get_system_context(),
                    "everyday": _everyday_state(vector_store),
                    "training": continuous_trainer.get_training_status(),
                    "llm_config": agent.llm_provider.get_public_status(),
                })

            elif cmd == "get_training_status":
                emit({
                    "id": req_id,
                    "event": "training_updated",
                    "ok": True,
                    "training": continuous_trainer.get_training_status(),
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "start_training":
                hours = float(req.get("hours") or 10.0)
                st = continuous_trainer.start_background_trainer(hours=hours)
                emit({
                    "id": req_id,
                    "event": "training_updated",
                    "ok": True,
                    "training": st,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "stop_training":
                st = continuous_trainer.stop_background_trainer()
                emit({
                    "id": req_id,
                    "event": "training_updated",
                    "ok": True,
                    "training": st,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "install_blender_bridge":
                res = blender_bridge.install_blender_startup_bridge()
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": bool(res.get("ok")),
                    "kind": "system_notice",
                    "installed_paths": res.get("installed_paths", []),
                    "error": res.get("error"),
                    "blender": blender_bridge.get_blender_status(),
                    "system_status": get_system_context(),
                })

            elif cmd == "request_accessibility":
                res = run_mac_control(["request-accessibility"], timeout=10)
                emit({
                    "id": req_id,
                    "event": "system_status",
                    "ok": bool(res.get("ok")),
                    "system_status": get_system_context(),
                })

            elif cmd == "open_accessibility_settings":
                res = run_mac_control(["open-accessibility-settings"], timeout=10)
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": bool(res.get("ok")),
                })

            elif cmd == "add_files":
                raw_paths = req.get("paths") or []
                target_files = _collect_supported_files(raw_paths)
                added = []
                errors = []
                for fp in target_files:
                    try:
                        emit({"id": req_id, "event": "status", "message": f"Indexing {os.path.basename(fp)}..."})
                        info = vector_store.index_file(fp)
                        added.append(info)
                    except Exception as exc:
                        errors.append({"file_path": fp, "error": str(exc)})

                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": True,
                    "added": added,
                    "errors": errors,
                    "documents": vector_store.get_documents(),
                })

            elif cmd == "remove_file":
                target = req.get("file_path") or req.get("source") or ""
                if target:
                    vector_store.delete_document(target)
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": True,
                    "documents": vector_store.get_documents(),
                })

            elif cmd == "clear_all":
                vector_store.reset()
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": True,
                    "documents": vector_store.get_documents(),
                })

            elif cmd == "get_structure":
                fp = req.get("file_path") or ""
                struct = get_document_structure(fp)
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": True,
                    "structure": struct,
                })

            elif cmd == "send_message":
                _touch_user_activity()
                with _WORK_LOCK:
                    _CANCEL_EVENT.clear()
                    ollama.reset_cancel()
                    agent.llm_provider.reset_cancel()
                    computer_tools.reset_cancel()
                    _ACTIVE_REQ_ID = req_id
                    _ACTIVE_START_TS = time.monotonic()

                threading.Thread(
                    target=_handle_send_message_worker,
                    args=(req_id, req, agent, ollama, vector_store),
                    daemon=True,
                ).start()

            elif cmd == "apply_pending_edit":
                fp = req.get("file_path") or ""
                actions = req.get("actions") or []
                explanation = req.get("explanation") or ""
                res = apply_actions(fp, actions, vector_store)
                if res.get("ok"):
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": True,
                        "kind": "edit_applied",
                        "file_path": res["file_path"],
                        "source": res["source"],
                        "edit_id": res["edit_id"],
                        "changes": res["changes"],
                        "summary": res["summary"],
                        "explanation": explanation,
                        "diff_preview": res["diff_preview"],
                        "structure": res["structure"],
                        "documents": vector_store.get_documents(),
                        "history": vector_store.get_edit_history(limit=30),
                    })
                else:
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": False,
                        "kind": "error",
                        "error": res.get("error", "Failed to apply edit"),
                    })

            elif cmd == "apply_pending_computer":
                computer_tools.reset_cancel()
                steps = req.get("steps") or []
                explanation = req.get("explanation") or "Executed computer task."
                category = req.get("tool_category") or "computer"
                res = execute_computer_steps(steps, vector_store=vector_store)
                if res.get("cancelled"):
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": True,
                        "kind": "cancelled",
                        "message": "Stopped by user.",
                    })
                elif res.get("ok"):
                    kind = "blender_done" if category == "blender" else "computer_done"
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": True,
                        "kind": kind,
                        "explanation": explanation,
                        "summary": res.get("summary", ""),
                        "output": res.get("output", ""),
                        "code_preview": res.get("code_preview", ""),
                        "executed_steps": steps,
                        "script_path": res.get("script_path", ""),
                        "objects": res.get("objects", []),
                        "results": res.get("results", []),
                        "system_status": get_system_context(),
                        "everyday": _everyday_state(vector_store),
                    })
                else:
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": False,
                        "kind": "error",
                        "error": res.get("error", "Execution failed"),
                        "code_preview": res.get("code_preview", ""),
                        "needs_accessibility": bool(res.get("needs_accessibility", False)),
                        "system_status": get_system_context(),
                    })

            elif cmd == "undo_edit":
                edit_id = req.get("edit_id")
                fp = req.get("file_path")
                res = undo_edit(vector_store, edit_id=edit_id, file_path=fp)
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": bool(res.get("ok")),
                    "kind": "undo_applied" if res.get("ok") else "error",
                    "edit_id": res.get("edit_id"),
                    "file_path": res.get("file_path"),
                    "source": res.get("source"),
                    "summary": res.get("summary"),
                    "error": res.get("error"),
                    "structure": res.get("structure"),
                    "documents": vector_store.get_documents(),
                    "history": vector_store.get_edit_history(limit=30),
                })

            elif cmd == "get_history":
                fp = req.get("file_path")
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": True,
                    "history": vector_store.get_edit_history(file_path=fp, limit=30),
                })

            elif cmd == "launch_blender":
                res = blender_bridge.launch_blender()
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": bool(res.get("ok")),
                    "blender": blender_bridge.get_blender_status(),
                    "launch_result": res,
                    "error": res.get("error"),
                })

            elif cmd == "open_privacy_pane":
                import subprocess as _sp
                pane = str(req.get("pane") or "accessibility")
                mac_bin = os.path.join(WORKSPACE_DIR, "bin", "mac_control")
                try:
                    proc = _sp.run([mac_bin, "open-settings", pane], capture_output=True, text=True, timeout=5)
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": proc.returncode == 0,
                        "pane": pane,
                        "output": (proc.stdout or "").strip(),
                        "error": (proc.stderr or "").strip() if proc.returncode != 0 else None,
                    })
                except Exception as exc:
                    emit({
                        "id": req_id,
                        "event": "done",
                        "ok": False,
                        "error": str(exc),
                    })

            elif cmd == "get_everyday_state":
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": True,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "teach_skill":
                trigger = str(req.get("trigger") or "").strip()
                instruction = str(req.get("instruction") or "").strip()
                explicit_steps = req.get("steps")
                model = req.get("model") or "myai:latest"
                res = command_trainer.teach_custom_skill(
                    vector_store=vector_store,
                    agent=agent,
                    trigger_phrase=trigger,
                    instruction=instruction,
                    explicit_steps=explicit_steps,
                    model=model,
                )
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": bool(res.get("ok")),
                    "teach_result": res,
                    "error": res.get("error"),
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "save_last_as_skill":
                trigger = str(req.get("trigger") or "").strip()
                steps = req.get("steps") or []
                explanation = str(req.get("explanation") or "").strip()
                res = command_trainer.teach_custom_skill(
                    vector_store=vector_store,
                    agent=agent,
                    trigger_phrase=trigger,
                    instruction=explanation,
                    explicit_steps=steps,
                )
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": bool(res.get("ok")),
                    "teach_result": res,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "delete_skill":
                sid = str(req.get("skill_id") or "")
                vector_store.delete_trained_skill(sid)
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": True,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "toggle_todo":
                tid = str(req.get("todo_id") or "")
                vector_store.toggle_todo(tid)
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": True,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "delete_todo":
                tid = str(req.get("todo_id") or "")
                vector_store.delete_todo(tid)
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": True,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "delete_memory":
                mid = str(req.get("memory_id") or "")
                vector_store.delete_memory(mid)
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": True,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "cancel_timer":
                tid = str(req.get("timer_id") or "")
                everyday_tools.cancel_timer(tid)
                emit({
                    "id": req_id,
                    "event": "everyday_updated",
                    "ok": True,
                    "everyday": _everyday_state(vector_store),
                })

            elif cmd == "speak_text":
                everyday_tools.speak_text(str(req.get("text") or ""), stop=bool(req.get("stop", False)))
                emit({"id": req_id, "event": "done", "ok": True})

            elif cmd == "get_llm_config":
                emit({
                    "id": req_id,
                    "event": "llm_config_updated",
                    "ok": True,
                    "llm_config": agent.llm_provider.get_public_status(),
                })

            elif cmd == "save_llm_config":
                updates = req.get("config") if isinstance(req.get("config"), dict) else req
                st = agent.llm_provider.save_config(updates)
                emit({
                    "id": req_id,
                    "event": "llm_config_updated",
                    "ok": True,
                    "llm_config": st,
                })

            elif cmd == "test_llm_connection":
                res = agent.llm_provider.test_connection()
                emit({
                    "id": req_id,
                    "event": "llm_test_result",
                    "ok": bool(res.get("ok")),
                    "test_result": res,
                    "llm_config": agent.llm_provider.get_public_status(),
                })

            elif cmd == "open_path":
                import subprocess as _sp
                target_p = os.path.expanduser(str(req.get("path") or ""))
                reveal = bool(req.get("reveal", False))
                if target_p and os.path.exists(target_p):
                    cmd_args = ["/usr/bin/open", "-R", target_p] if reveal else ["/usr/bin/open", target_p]
                    _sp.Popen(cmd_args, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL)
                    emit({"id": req_id, "event": "done", "ok": True})
                else:
                    emit({"id": req_id, "event": "done", "ok": False, "kind": "error", "error": f"Path not found: {target_p}"})

            else:
                emit({
                    "id": req_id,
                    "event": "done",
                    "ok": False,
                    "kind": "error",
                    "error": f"Unknown command: {cmd}",
                })

        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({
                "id": req_id,
                "event": "done",
                "ok": False,
                "kind": "error",
                "error": str(exc),
            })


if __name__ == "__main__":
    main()
