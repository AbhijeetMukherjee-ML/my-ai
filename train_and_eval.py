#!/usr/bin/env python3
"""
40-Task Comprehensive Offline Training & Verification Benchmark for MY AI.
Verifies:
  - >= 95.0% accuracy across PPTX, DOCX, PDF, Everyday Tools, Math, Mac Control, Blender 5.3, Stop/Cancel, & On-Demand Docs
  - < 10.0s average response time across interactive AI tasks
  - Instant Stop/Cancel IPC (< 1.0s abort time)
  - Strict on-demand document reading (LocalVectorStore.get_documents() == [])
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import agent_engine
import command_trainer
import continuous_trainer
import everyday_tools
from agent_engine import DocAIAgent
from document_editor import apply_actions, get_document_structure, undo_edit
from llm_provider import UnifiedLLMClient
from myai_native_client import DEFAULT_NATIVE_MODEL, NativeMLXClient
from ollama_client import OllamaClient
from rag_engine import RAGEngine
from vector_store import LocalVectorStore


def run_benchmark(
    model: Optional[str] = None,
    engine: str = "auto",
    save_status: bool = True,
) -> bool:
    cfg_provider = (UnifiedLLMClient().load_config().get("provider") or "myai_native").strip().lower()
    use_native = (
        engine == "native"
        or (engine == "auto" and ((model or "").startswith("myai-v2") or cfg_provider == "myai_native"))
    )
    if use_native:
        target_model = model or DEFAULT_NATIVE_MODEL
        client = NativeMLXClient()
        assert client.ensure_running(timeout=25.0), "MY AI Native MLX server could not be started"
        assert client.warmup_model(target_model), f"Failed to warm up Native MLX model: {target_model}"
        engine_label = f"MY AI Native MLX ({target_model})"
    else:
        target_model = model or "myai:latest"
        client = OllamaClient()
        assert client.ensure_running(timeout=15.0), "Local Ollama could not be started"
        existing_models = [m.lower() for m in client.get_chat_model_names()]
        if not any(m.startswith("myai:") or m == "myai" for m in existing_models):
            modelfile_path = os.path.join(WORKSPACE_DIR, "Modelfile")
            res_model = client.create_custom_model("myai", modelfile_path)
            assert res_model.get("ok"), f"Failed creating myai model: {res_model}"
            assert any("myai" in m.lower() for m in client.get_chat_model_names()), "myai:latest missing"
        client.warmup_model(target_model)
        engine_label = f"Ollama ({target_model})"

    # Warm Office/PDF/Image libraries before timing individual user tasks
    import docx  # noqa: F401
    import PIL.Image  # noqa: F401
    import pptx  # noqa: F401
    import pypdf  # noqa: F401

    store = LocalVectorStore(persist_directory=os.path.join(WORKSPACE_DIR, "chroma_db"))
    seeded = command_trainer.seed_default_skills(store)
    assert seeded >= 30 and len(store.list_trained_skills()) >= 30
    print(f"Setup ready: {engine_label} warmed up, {len(store.list_trained_skills())} trained skills loaded.\n")

    rag = RAGEngine(store, client, default_model=target_model)
    agent = DocAIAgent(store, client, rag)

    results: List[Dict[str, Any]] = []
    sandbox = tempfile.mkdtemp(prefix="myai_bench40_")

    def ask(msg: str, mode: str = "auto", effort: str = "thorough", model: str = target_model, active_file: str = None):
        done = None
        for ev in agent.process_message(
            msg,
            active_file_path=active_file,
            mode=mode,
            auto_apply=True,
            model=model,
            effort=effort,
        ):
            if ev.get("event") == "done":
                done = ev
        return done or {"kind": "error", "error": "No done event"}

    def record(cat: str, name: str, fn: Callable[[], None]):
        t0 = time.monotonic()
        ok = False
        err = ""
        try:
            fn()
            ok = True
        except Exception as exc:
            err = str(exc)
        elapsed = round(time.monotonic() - t0, 3)
        results.append({"category": cat, "name": name, "ok": ok, "elapsed": elapsed, "error": err})
        tag = "PASS" if ok else "FAIL"
        extra = f" -> {err}" if err else ""
        print(f"[{len(results):02d}/40] {tag} ({elapsed:5.2f}s) [{cat:8s}] {name}{extra}")

    try:
        # ======================== PPTX SUITE (8 tasks) ========================
        pptx_file = os.path.join(sandbox, "quarterly_deck.pptx")

        def t_pptx_create():
            r = apply_actions(
                pptx_file,
                [{
                    "op": "create_presentation",
                    "slides": [
                        {"title": "Q4 Business Review", "subtitle": "Offline Strategy"},
                        {
                            "title": "Revenue & Growth",
                            "bullets": ["Total Revenue: $42.5M", "Active Users: 120K"],
                            "table": {"headers": ["Region", "Target"], "rows": [["NA", "$20M"], ["EU", "$12M"]]},
                        },
                    ],
                }],
                store,
            )
            assert r.get("ok") and os.path.isfile(pptx_file)
            st = get_document_structure(pptx_file)
            assert st["slide_count"] == 2 and "Q4 Business Review" in st["slides"][0]["title"]

        record("PPTX", "01 Styled 16:9 presentation creation", t_pptx_create)

        def t_pptx_replace():
            res = ask(f'On slide 2 change "$42.5M" to "$48.9M"', mode="edit", active_file=pptx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(pptx_file)
            assert any("$48.9M" in b for b in st["slides"][1]["bullets"])

        record("PPTX", "02 Direct slide text replace", t_pptx_replace)

        def t_pptx_add_slide():
            res = ask('Add a new slide titled "Next Quarter Goals" with bullets Expand APAC, Launch MY AI', mode="edit", active_file=pptx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(pptx_file)
            assert st["slide_count"] == 3 and st["slides"][2]["title"] == "Next Quarter Goals"

        record("PPTX", "03 Add new slide with bullets", t_pptx_add_slide)

        def t_pptx_add_bullet():
            res = ask('Add a bullet "Customer NPS: 74" to slide 2', mode="edit", active_file=pptx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(pptx_file)
            assert any("NPS: 74" in b for b in st["slides"][1]["bullets"])

        record("PPTX", "04 Add bullet to slide 2", t_pptx_add_bullet)

        def t_pptx_edit_table():
            res = ask('On slide 2 set table 1 row 3 col 2 to "$15M"', mode="edit", active_file=pptx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(pptx_file)
            assert st["slides"][1]["tables"][0][2][1] == "$15M"

        record("PPTX", "05 Edit PPTX table cell", t_pptx_edit_table)

        def t_pptx_set_notes():
            r = apply_actions(pptx_file, [{"op": "set_notes", "slide_number": 2, "notes": "Verified Q4 numbers"}], store)
            assert r.get("ok") and "Verified Q4 numbers" in get_document_structure(pptx_file)["slides"][1]["notes"]

        record("PPTX", "06 Update speaker notes", t_pptx_set_notes)

        def t_pptx_delete_and_undo():
            res = ask("Delete slide 3", mode="edit", active_file=pptx_file)
            assert res.get("kind") == "edit_applied"
            assert get_document_structure(pptx_file)["slide_count"] == 2
            u = undo_edit(store, edit_id=res["edit_id"])
            assert u.get("ok") and get_document_structure(pptx_file)["slide_count"] == 3

        record("PPTX", "07 Delete slide + undo restore", t_pptx_delete_and_undo)

        def t_pptx_creative():
            ai_pptx = os.path.join(sandbox, "solar_ai_deck.pptx")
            res = ask(f"Create a 3-slide PowerPoint presentation about Solar Energy at {ai_pptx}", mode="edit")
            assert res.get("kind") == "edit_applied" and os.path.isfile(ai_pptx)
            st = get_document_structure(ai_pptx)
            assert st["slide_count"] >= 2

        record("PPTX", "08 AI-generated 3-slide topic PPTX", t_pptx_creative)

        # ======================== DOCX SUITE (7 tasks) ========================
        docx_file = os.path.join(sandbox, "vendor_agreement.docx")

        def t_docx_create():
            r = apply_actions(
                docx_file,
                [{
                    "op": "create_document",
                    "title": "Service Agreement",
                    "sections": [{
                        "heading": "1. Terms",
                        "content": "Payment schedule is Net-30 days from invoice.",
                        "bullets": ["99.9% uptime SLA"],
                        "table": {"headers": ["Tier", "Rate"], "rows": [["Standard", "$500"]]},
                    }],
                }],
                store,
            )
            assert r.get("ok") and os.path.isfile(docx_file)

        record("DOCX", "09 Styled Word document creation", t_docx_create)

        def t_docx_replace():
            res = ask('Replace "Net-30 days" with "Net-45 days"', mode="edit", active_file=docx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(docx_file)
            assert any("Net-45 days" in p["text"] for p in st["paragraphs"])

        record("DOCX", "10 Replace text in Word doc", t_docx_replace)

        def t_docx_add_section():
            res = ask('Add a section titled "2. Support" with content "24/7 local offline support included."', mode="edit", active_file=docx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(docx_file)
            assert any("2. Support" in p["text"] for p in st["paragraphs"])

        record("DOCX", "11 Add new headed section", t_docx_add_section)

        def t_docx_append_para():
            res = ask('Append a paragraph saying "Signed by Executive Board."', mode="edit", active_file=docx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(docx_file)
            assert any("Executive Board" in p["text"] for p in st["paragraphs"])

        record("DOCX", "12 Append paragraph to Word doc", t_docx_append_para)

        def t_docx_edit_table():
            res = ask('Set table 1 row 2 col 2 to "$650"', mode="edit", active_file=docx_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(docx_file)
            assert st["tables"][0]["rows"][1][1] == "$650"

        record("DOCX", "13 Edit Word table cell", t_docx_edit_table)

        def t_docx_undo():
            res = ask('Append a paragraph saying "Temp Draft Line"', mode="edit", active_file=docx_file)
            assert res.get("kind") == "edit_applied"
            u = undo_edit(store, edit_id=res["edit_id"])
            assert u.get("ok")
            st = get_document_structure(docx_file)
            assert all("Temp Draft Line" not in p["text"] for p in st["paragraphs"])

        record("DOCX", "14 Undo edit restores prior Word doc", t_docx_undo)

        def t_docx_creative():
            ai_docx = os.path.join(sandbox, "security_report.docx")
            res = ask(f"Create a Word document report about Cybersecurity Best Practices at {ai_docx}", mode="edit")
            assert res.get("kind") == "edit_applied" and os.path.isfile(ai_docx)
            st = get_document_structure(ai_docx)
            assert st["paragraph_count"] >= 3

        record("DOCX", "15 AI-generated Word report", t_docx_creative)

        # ======================== PDF SUITE (3 tasks) ========================
        pdf_file = os.path.join(sandbox, "audit_brief.pdf")

        def t_pdf_create():
            r = apply_actions(
                pdf_file,
                [{"op": "create_pdf", "title": "Security Brief", "content": "Compliance baseline: ISO 27001 verified."}],
                store,
            )
            assert r.get("ok") and os.path.isfile(pdf_file)

        record("PDF", "16 Create native PDF on disk", t_pdf_create)

        def t_pdf_edit():
            res = ask('Replace "ISO 27001" with "SOC 2 Type II"', mode="edit", active_file=pdf_file)
            assert res.get("kind") == "edit_applied"
            st = get_document_structure(pdf_file)
            assert "SOC 2" in st["pages"][0]["text"]

        record("PDF", "17 Direct PDF text replacement", t_pdf_edit)

        def t_img_to_pdf_merge():
            from PIL import Image
            from pypdf import PdfReader

            img1 = os.path.join(sandbox, "p1.png")
            Image.new("RGB", (600, 300), color=(20, 180, 220)).save(img1)
            rs = everyday_tools.convert_or_resize_image(img1, output_format="jpg", max_width=300)
            assert rs.get("ok") and rs["width"] == 300
            p2 = os.path.join(sandbox, "img.pdf")
            r2 = everyday_tools.images_to_pdf([rs["output_path"]], p2)
            merged = os.path.join(sandbox, "merged.pdf")
            rm = everyday_tools.merge_pdfs([pdf_file, p2], merged)
            assert rm.get("ok") and len(PdfReader(merged).pages) >= 2

        record("PDF", "18 Image resize + Images-to-PDF + merge", t_img_to_pdf_merge)

        # ======================== EVERYDAY TOOLS (8 tasks) ========================
        def t_mem_save():
            r = ask("Remember that my benchmark vault code is Helios-42")
            assert "Helios-42" in r.get("answer", "")

        record("TOOLS", "19 Personal memory save", t_mem_save)

        def t_mem_recall_forget():
            r1 = ask("What do you remember?")
            assert "Helios-42" in r1.get("answer", "")
            r2 = ask("Forget Helios-42")
            assert "Removed" in r2.get("answer", "")
            assert all("Helios-42" not in m["fact"] for m in store.list_memories())

        record("TOOLS", "20 Personal memory recall & forget", t_mem_recall_forget)

        def t_todo_roundtrip():
            a1 = ask("Add Buy fresh espresso beans to my todo list")
            assert "espresso" in a1.get("answer", "").lower()
            a2 = ask("Show my todos")
            assert "espresso" in a2.get("answer", "").lower()
            a3 = ask("Mark todo espresso done")
            assert "Marked" in a3.get("answer", "")
            store.delete_todo("Buy fresh espresso beans")

        record("TOOLS", "21 Local To-Do add, list, done", t_todo_roundtrip)

        def t_timer_roundtrip():
            t1 = ask("Set a 120 second timer for benchmark brew")
            assert t1.get("kind") == "computer_done"
            t2 = ask("Cancel timer benchmark brew")
            assert t2.get("kind") == "computer_done"

        record("TOOLS", "22 Background Mac timer set & cancel", t_timer_roundtrip)

        def t_clipboard():
            orig = everyday_tools.get_clipboard().get("text", "")
            try:
                c1 = ask("Copy MYAI_CLIP_TEST_991 to clipboard")
                assert c1.get("kind") == "computer_done"
                c2 = ask("Read my clipboard")
                assert "MYAI_CLIP_TEST_991" in c2.get("answer", "")
            finally:
                everyday_tools.set_clipboard(orig)

        record("TOOLS", "23 Clipboard write & read roundtrip", t_clipboard)

        def t_briefing():
            b = ask("Give me my daily briefing")
            assert "Daily Briefing" in b.get("answer", "") and "Battery" in b.get("answer", "")

        record("TOOLS", "24 Daily briefing snapshot", t_briefing)

        def t_organize():
            od = os.path.join(sandbox, "org_box")
            os.makedirs(od, exist_ok=True)
            for fn in ("photo.png", "report.pdf", "bundle.zip", "script.py"):
                with open(os.path.join(od, fn), "w") as f:
                    f.write("x")
            r_org = everyday_tools.organize_folder(od, dry_run=False)
            assert r_org.get("ok") and r_org.get("moved_count") == 4
            r_un = everyday_tools.undo_last_organize()
            assert r_un.get("ok") and r_un.get("restored_count") == 4

        record("TOOLS", "25 Safe folder organize + full undo", t_organize)

        def t_custom_teach():
            taught = command_trainer.teach_custom_skill(
                store, agent, trigger_phrase="my custom host check",
                explicit_steps=[{"tool": "run_shell", "command": "hostname && sw_vers -productName"}],
            )
            assert taught.get("ok")
            run_r = ask("my custom host check")
            store.delete_trained_skill("my custom host check")
            assert run_r.get("kind") == "computer_done" and "macOS" in run_r.get("output", "")

        record("TOOLS", "26 Teach custom command & execute", t_custom_teach)

        # ======================== MATH SUITE (5 tasks) ========================
        def t_math_pct_off():
            r = ask("What is 15% off 240?")
            assert r.get("kind") == "chat" and "204" in r.get("answer", "")

        record("MATH", "27 Percentage discount fast-path", t_math_pct_off)

        def t_math_expr():
            r = ask("Calculate 145 * 28 + 312")
            assert r.get("kind") == "chat" and "4372" in r.get("answer", "").replace(",", "")

        record("MATH", "28 Direct arithmetic fast-path (4372)", t_math_expr)

        def t_math_word_1():
            r = ask("A store sells 37 notebooks at $14 each and 19 pens at $3 each, then gives a 15% discount on the total. What is the exact final price?")
            assert r.get("kind") == "chat" and "488.75" in r.get("answer", "")

        record("MATH", "29 Multi-item discount word problem (488.75)", t_math_word_1)

        def t_math_fact():
            r = ask("What is the factorial of 8?")
            assert r.get("kind") == "chat" and "40320" in r.get("answer", "").replace(",", "")

        record("MATH", "30 Factorial exact check (40320)", t_math_fact)

        def t_math_word_2():
            r = ask("If a team completes 18 tasks per day for 12 days and 24 tasks per day for 5 days, what is the total number of tasks?")
            assert r.get("kind") == "chat" and "336" in r.get("answer", "").replace(",", "")

        record("MATH", "31 Multi-rate sum word problem (336)", t_math_word_2)

        # ======================== MAC CONTROL SUITE (4 tasks) ========================
        def t_mac_specs():
            r = ask("Check my Mac's macOS version, CPU chip, RAM, and free disk space", mode="computer")
            assert r.get("kind") == "computer_done" and "Apple M1" in r.get("output", "")

        record("MAC", "32 macOS version, chip, RAM & disk", t_mac_specs)

        def t_mac_batt():
            r = ask("Check my battery percentage", mode="computer")
            assert r.get("kind") == "computer_done" and ("%" in r.get("output", "") or "Battery" in r.get("output", ""))

        record("MAC", "33 Battery status check", t_mac_batt)

        def t_mac_ports():
            r = ask("Show listening ports on my Mac", mode="computer")
            assert r.get("kind") == "computer_done"

        record("MAC", "34 Active listening ports check", t_mac_ports)

        def t_mac_python():
            py_p = os.path.join(sandbox, "sum_check.py")
            r = ask(f"Write a python script at {py_p} that prints 123 + 456 and run it", mode="computer")
            assert r.get("kind") == "computer_done" and "579" in r.get("output", "")

        record("MAC", "35 Write & execute local Python script", t_mac_python)

        # ======================== BLENDER 5.3 SUITE (3 tasks) ========================
        def run_bg_blender(code: str, auto_launch: bool = True):
            code_path = os.path.join(sandbox, "bl_scene.py")
            runner_path = os.path.join(sandbox, "bl_runner.py")
            with open(code_path, "w") as f:
                f.write(code)
            runner = f"""
import json, sys
sys.path.insert(0, {os.path.join(os.path.dirname(os.path.abspath(__file__)), 'integrations')!r})
import docai_blender_bridge as b
code = open({code_path!r}, 'r').read()
res = b._execute_request({{'cmd': 'exec', 'code': code}})
print('BLENDER_JSON:' + json.dumps(res))
"""
            with open(runner_path, "w") as f:
                f.write(runner)
            proc = subprocess.run(
                ["/Applications/Blender.app/Contents/MacOS/Blender", "--background", "--python-exit-code", "1", "--python", runner_path],
                capture_output=True, text=True, timeout=60,
            )
            if proc.returncode != 0:
                return {"ok": False, "error": proc.stderr[-400:]}
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("BLENDER_JSON:")]
            res = json.loads(lines[-1].split("BLENDER_JSON:", 1)[1])
            res["summary"] = f"Built live inside Blender ({len(res.get('objects', []))} scene object(s))"
            res["script_path"] = code_path
            return res

        orig_exec = agent_engine.exec_blender_script
        agent_engine.exec_blender_script = run_bg_blender
        try:
            def t_bl_mug():
                r = ask("Build a glossy red ceramic coffee mug with a handle on a wooden table", mode="blender")
                assert r.get("kind") == "blender_done" and str(r.get("blender_version", "")).startswith("5.3")
                assert r.get("audit", {}).get("issues") == [] and len(r.get("objects", [])) >= 5

            record("BLENDER", "36 Blender 5.3 glossy mug on wooden table", t_bl_mug)

            def t_bl_tree():
                r = ask("Build a stylized oak tree in Blender", mode="blender")
                assert r.get("kind") == "blender_done" and r.get("audit", {}).get("issues") == []

            record("BLENDER", "37 Blender 5.3 stylized oak tree", t_bl_tree)

            def t_bl_lamp():
                r = ask("Build a blue desk lamp on a wooden desk in Blender", mode="blender")
                assert r.get("kind") == "blender_done" and r.get("audit", {}).get("issues") == []

            record("BLENDER", "38 Blender 5.3 articulated desk lamp", t_bl_lamp)
        finally:
            agent_engine.exec_blender_script = orig_exec

        # ======================== STOP / CANCEL & ON-DEMAND (2 tasks) ========================
        def t_stop_cancel():
            py_bin = os.path.join(WORKSPACE_DIR, ".venv", "bin", "python")
            bridge_py = os.path.join(WORKSPACE_DIR, "backend_bridge.py")
            proc = subprocess.Popen(
                [py_bin, "-u", bridge_py],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                cwd=WORKSPACE_DIR,
            )
            try:
                proc.stdin.write(json.dumps({"id": "c1", "cmd": "send_message", "message": "Explain the complete history of quantum computing in 15 detailed paragraphs", "effort": "fast", "mode": "chat"}) + "\n")
                proc.stdin.flush()
                time.sleep(0.45)
                t_cancel0 = time.monotonic()
                proc.stdin.write(json.dumps({"id": "c2", "cmd": "cancel"}) + "\n")
                proc.stdin.flush()
                cancelled_evt = None
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    ln = proc.stdout.readline()
                    if not ln:
                        break
                    obj = json.loads(ln)
                    if obj.get("event") == "done" and obj.get("kind") == "cancelled":
                        cancelled_evt = obj
                        break
                cancel_dt = time.monotonic() - t_cancel0
                assert cancelled_evt is not None, "Did not receive cancelled event"
                assert cancel_dt < 1.0, f"Cancel took too long: {cancel_dt:.2f}s"
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    proc.kill()

        record("CONTROL", "39 Instant Stop/Cancel mid-generation (<1s)", t_stop_cancel)

        def t_ondemand_doc():
            note_p = os.path.join(sandbox, "vault_key.txt")
            with open(note_p, "w") as f:
                f.write("On-demand vault key: AURORA-5510.\n")
            r = ask(f"Read {note_p} and tell me the vault key")
            assert r.get("kind") == "chat" and "AURORA-5510" in r.get("answer", "")
            assert store.get_documents() == [], f"Documents DB polluted: {store.get_documents()}"

        record("DOC_READ", "40 Strict on-demand read + empty DB []", t_ondemand_doc)

    finally:
        shutil.rmtree(sandbox, ignore_errors=True)

    # Compute & print summary
    total = len(results)
    passed = sum(1 for r in results if r["ok"])
    acc = round((passed / float(total)) * 100.0, 1) if total else 0.0
    latencies = [r["elapsed"] for r in results]
    avg_lat = round(sum(latencies) / float(total), 2) if total else 0.0
    max_lat = round(max(latencies), 2) if latencies else 0.0

    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)

    print("\n" + "=" * 68)
    print(f"{'CATEGORY':10s} | {'PASS':7s} | {'ACCURACY':8s} | {'AVG LATENCY':11s} | {'MAX':7s}")
    print("-" * 68)
    for cat, items in by_cat.items():
        cp = sum(1 for x in items if x["ok"])
        ca = round((cp / float(len(items))) * 100.0, 1)
        cl = round(sum(x["elapsed"] for x in items) / float(len(items)), 2)
        cm = round(max(x["elapsed"] for x in items), 2)
        print(f"{cat:10s} | {cp:2d}/{len(items):<4d} | {ca:6.1f}%  | {cl:8.2f}s   | {cm:5.2f}s")
    print("=" * 68)
    print(f"OVERALL: {passed}/{total} PASSED ({acc:.1f}% accuracy) | Avg Latency: {avg_lat:.2f}s | Max: {max_lat:.2f}s")

    # Save verified baseline to training_status.json for sidebar UI display
    if save_status:
        st = continuous_trainer.get_training_status()
        st.update({
            "tasks_evaluated": total,
            "tasks_passed": passed,
            "rolling_accuracy_pct": acc,
            "avg_latency_sec": avg_lat,
            "last_task": f"40-Task Benchmark ({target_model}): {passed}/{total} ({acc:.1f}%, avg {avg_lat:.2f}s)",
        })
        continuous_trainer._save_status(st)

    ok_acc = acc >= 95.0
    ok_lat = avg_lat < 10.0
    if not ok_acc:
        print(f"FAIL: Accuracy {acc:.1f}% is below 95.0% target!")
    if not ok_lat:
        print(f"FAIL: Average latency {avg_lat:.2f}s exceeds 10.0s target!")
    return ok_acc and ok_lat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="40-Task End-to-End MY AI Verification Benchmark")
    parser.add_argument("--model", default=None, help="Target model name (e.g. myai-v2-native or myai-v2-candidate)")
    parser.add_argument("--engine", default="auto", choices=["auto", "native", "ollama"])
    parser.add_argument("--no-save-status", action="store_true", help="Do not overwrite training_status.json")
    args = parser.parse_args()
    ok = run_benchmark(model=args.model, engine=args.engine, save_status=not args.no_save_status)
    sys.exit(0 if ok else 1)
