"""
Semantic Command Trainer & Continual Learning Playbook for MY AI.
Seeds 35+ verified offline macOS & everyday recipes into SQLite with
`nomic-embed-text` embeddings, retrieves relevant few-shot examples during
planning, lets users teach custom commands, and learns from successful runs.
"""

import json
import re
from typing import Any, Dict, List, Optional

SEED_SKILLS: List[Dict[str, Any]] = [
    # --- System & Hardware ---
    {
        "trigger_phrase": "Check my Mac's macOS version, CPU chip, RAM, and free disk space",
        "category": "system",
        "description": "Prints exact macOS version, Apple Silicon/Intel chip, total RAM in GB, and root disk space.",
        "steps": [{"tool": "run_shell", "command": 'sw_vers && sysctl -n machdep.cpu.brand_string && echo "RAM: $(($(sysctl -n hw.memsize) / 1073741824)) GB" && df -h /'}],
    },
    {
        "trigger_phrase": "Check battery percentage and power status",
        "category": "system",
        "description": "Checks Mac battery level and charging adapter state.",
        "steps": [{"tool": "run_shell", "command": "pmset -g batt"}],
    },
    {
        "trigger_phrase": "Check Mac battery health and cycle count",
        "category": "system",
        "description": "Reads battery cycle count and condition from SPPowerDataType.",
        "steps": [{"tool": "run_shell", "command": "system_profiler SPPowerDataType | grep -E 'Cycle Count|Condition|State of Charge|Fully Charged'"}],
    },
    {
        "trigger_phrase": "Check Wi-Fi network and local IP address",
        "category": "system",
        "description": "Displays current local IPv4 address and Wi-Fi SSID.",
        "steps": [{"tool": "run_shell", "command": "ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null; networksetup -getairportnetwork en0 2>/dev/null || true"}],
    },
    {
        "trigger_phrase": "Show top CPU and memory consuming apps",
        "category": "system",
        "description": "Lists top 10 processes sorted by CPU/RAM usage.",
        "steps": [{"tool": "run_shell", "command": "ps -arcwwwxo pid,pcpu,pmem,comm | head -n 12"}],
    },
    {
        "trigger_phrase": "Set Mac output volume to 50%",
        "category": "system",
        "description": "Adjusts speaker output volume via osascript.",
        "steps": [{"tool": "applescript", "script": "set volume output volume 50"}],
    },
    {
        "trigger_phrase": "Mute Mac speaker volume",
        "category": "system",
        "description": "Mutes system audio.",
        "steps": [{"tool": "applescript", "script": "set volume with output muted"}],
    },
    {
        "trigger_phrase": "Unmute Mac speaker volume",
        "category": "system",
        "description": "Unmutes system audio.",
        "steps": [{"tool": "applescript", "script": "set volume without output muted"}],
    },
    {
        "trigger_phrase": "Turn on macOS Dark Mode",
        "category": "system",
        "description": "Enables macOS system dark appearance.",
        "steps": [{"tool": "applescript", "script": 'tell application "System Events" to tell appearance preferences to set dark mode to true'}],
    },
    {
        "trigger_phrase": "Turn on macOS Light Mode",
        "category": "system",
        "description": "Switches macOS system appearance to light mode.",
        "steps": [{"tool": "applescript", "script": 'tell application "System Events" to tell appearance preferences to set dark mode to false'}],
    },
    {
        "trigger_phrase": "Keep my Mac awake for 1 hour",
        "category": "system",
        "description": "Runs caffeinate in the background for 3600 seconds.",
        "steps": [{"tool": "run_shell", "command": "nohup caffeinate -dimsu -t 3600 >/dev/null 2>&1 & echo 'Mac will stay awake for 60 minutes (PID '$!').'"}],
    },
    {
        "trigger_phrase": "Put my Mac display to sleep",
        "category": "system",
        "description": "Sleeps displays immediately via pmset.",
        "steps": [{"tool": "run_shell", "command": "pmset displaysleepnow"}],
    },
    {
        "trigger_phrase": "Empty Trash safely",
        "category": "system",
        "description": "Asks Finder to empty the macOS Trash.",
        "steps": [{"tool": "applescript", "script": 'tell application "Finder" to empty trash'}],
    },
    # --- Everyday Productivity ---
    {
        "trigger_phrase": "Create an Apple Note titled Daily Ideas with bullet points",
        "category": "productivity",
        "description": "Creates a formatted HTML note in Apple Notes.",
        "steps": [{"tool": "applescript", "script": 'tell application "Notes"\n  activate\n  make new note at folder "Notes" of default account with properties {body:"<h1>Daily Ideas</h1><p>- Item 1</p>"}\nend tell'}],
    },
    {
        "trigger_phrase": "List my recent Apple Notes",
        "category": "productivity",
        "description": "Lists titles of the most recent Apple Notes.",
        "steps": [{"tool": "applescript", "script": 'tell application "Notes"\n  set noteNames to name of notes 1 thru (min of {15, count of notes}) in folder "Notes" of default account\n  return noteNames as string\nend tell'}],
    },
    {
        "trigger_phrase": "Add a reminder to Apple Reminders",
        "category": "productivity",
        "description": "Adds a reminder to the default Apple Reminders list.",
        "steps": [{"tool": "applescript", "script": 'tell application "Reminders" to make new reminder with properties {name:"Follow up"}'}],
    },
    {
        "trigger_phrase": "Show my open Apple Reminders",
        "category": "productivity",
        "description": "Lists incomplete items from Apple Reminders.",
        "steps": [{"tool": "applescript", "script": 'tell application "Reminders"\n  set outList to name of (every reminder whose completed is false)\n  return outList as string\nend tell'}],
    },
    {
        "trigger_phrase": "Show today's Apple Calendar events",
        "category": "productivity",
        "description": "Lists all events scheduled for today across Calendar.",
        "steps": [{"tool": "applescript", "script": 'set startD to current date\nset hours of startD to 0\nset minutes of startD to 0\nset seconds of startD to 0\nset endD to startD + (1 * days)\ntell application "Calendar"\n  set outList to {}\n  repeat with c in calendars\n    repeat with e in (every event of c whose start date >= startD and start date < endD)\n      set end of outList to (summary of e & " @ " & (start date of e as string))\n    end repeat\n  end repeat\n  return outList as string\nend tell'}],
    },
    {
        "trigger_phrase": "Read my macOS clipboard contents",
        "category": "productivity",
        "description": "Reads current text from the clipboard.",
        "steps": [{"tool": "everyday_tool", "action": "get_clipboard"}],
    },
    {
        "trigger_phrase": "Set a 5 minute focus timer",
        "category": "productivity",
        "description": "Starts a background countdown timer with macOS notification.",
        "steps": [{"tool": "everyday_tool", "action": "start_timer", "seconds": 300, "label": "Focus Timer"}],
    },
    {
        "trigger_phrase": "Give me my morning daily briefing",
        "category": "productivity",
        "description": "Summarizes time, battery, disk, timers, to-dos, and Calendar.",
        "steps": [{"tool": "everyday_tool", "action": "daily_briefing"}],
    },
    {
        "trigger_phrase": "Speak a message out loud offline",
        "category": "productivity",
        "description": "Speaks text using macOS speech synthesizer.",
        "steps": [{"tool": "everyday_tool", "action": "speak", "text": "Ready when you are."}],
    },
    # --- Files, Downloads, Images & PDFs ---
    {
        "trigger_phrase": "Safely organize my Downloads folder into categories",
        "category": "files",
        "description": "Sorts loose files in ~/Downloads by type with full undo log.",
        "steps": [{"tool": "everyday_tool", "action": "organize_folder", "path": "~/Downloads", "dry_run": False}],
    },
    {
        "trigger_phrase": "Find the 15 largest files in my home folder",
        "category": "files",
        "description": "Scans Desktop, Downloads, Documents for largest files.",
        "steps": [{"tool": "run_shell", "command": 'find "$HOME/Downloads" "$HOME/Desktop" "$HOME/Documents" -maxdepth 3 -type f -exec stat -f "%z %N" {} + 2>/dev/null | sort -rn | head -n 15 | awk \'{printf "%.1f MB  %s\\n", $1/1048576, substr($0, index($0,$2))}\''}],
    },
    {
        "trigger_phrase": "Show files modified today on Desktop and Downloads",
        "category": "files",
        "description": "Lists files changed in the last 24 hours.",
        "steps": [{"tool": "run_shell", "command": 'find "$HOME/Desktop" "$HOME/Downloads" -maxdepth 2 -type f -mtime -1 -print 2>/dev/null | head -n 30'}],
    },
    {
        "trigger_phrase": "List files inside my Downloads folder",
        "category": "files",
        "description": "Lists ~/Downloads cleanly.",
        "steps": [{"tool": "file_op", "sub_op": "list", "path": "~/Downloads"}],
    },
    {
        "trigger_phrase": "Take a screenshot and save to Desktop",
        "category": "files",
        "description": "Captures screen silently to Desktop PNG.",
        "steps": [{"tool": "mac_ui", "ui_action": "screenshot", "path": "~/Desktop/MYAI_screenshot.png"}],
    },
    {
        "trigger_phrase": "Resize or convert an image to PNG or JPG",
        "category": "media",
        "description": "Uses offline Pillow/sips to convert or resize images.",
        "steps": [{"tool": "everyday_tool", "action": "image_tool", "path": "~/Desktop/input.jpg", "output_format": "png", "max_width": 1600}],
    },
    {
        "trigger_phrase": "Merge multiple PDFs into one PDF",
        "category": "media",
        "description": "Combines PDF files offline using pypdf.",
        "steps": [{"tool": "everyday_tool", "action": "pdf_merge", "paths": ["~/Desktop/a.pdf", "~/Desktop/b.pdf"], "destination": "~/Desktop/merged.pdf"}],
    },
    {
        "trigger_phrase": "Convert images into a single PDF",
        "category": "media",
        "description": "Combines PNG/JPG images into a multi-page PDF.",
        "steps": [{"tool": "everyday_tool", "action": "images_to_pdf", "paths": ["~/Desktop/img1.png", "~/Desktop/img2.png"], "destination": "~/Desktop/images.pdf"}],
    },
    {
        "trigger_phrase": "Compress a folder into a zip archive",
        "category": "files",
        "description": "Zips a directory cleanly using macOS zip.",
        "steps": [{"tool": "run_shell", "command": 'cd "$HOME/Desktop" && zip -r archive.zip TargetFolder'}],
    },
    # --- Apps, UI & Developer ---
    {
        "trigger_phrase": "List currently running Mac applications",
        "category": "apps",
        "description": "Reports frontmost app and all running regular macOS apps.",
        "steps": [{"tool": "mac_ui", "ui_action": "list-apps"}],
    },
    {
        "trigger_phrase": "Open Safari or Visual Studio Code or Finder",
        "category": "apps",
        "description": "Launches or focuses a macOS application.",
        "steps": [{"tool": "open_app", "app_name": "Finder"}],
    },
    {
        "trigger_phrase": "Show git status and recent commits in workspace",
        "category": "developer",
        "description": "Checks git status and last 5 commits.",
        "steps": [{"tool": "run_shell", "command": "git status -s && git log -n 5 --oneline"}],
    },
    {
        "trigger_phrase": "Show active listening TCP ports on my Mac",
        "category": "developer",
        "description": "Lists open listening TCP sockets cleanly without DNS lookup.",
        "steps": [{"tool": "run_shell", "command": "lsof -iTCP -sTCP:LISTEN -P -n"}],
    },
    {
        "trigger_phrase": "Count lines of code in a project folder",
        "category": "developer",
        "description": "Runs find + wc across Python/Swift/JS files.",
        "steps": [{"tool": "run_shell", "command": "find . -maxdepth 3 -type f \\( -name '*.py' -o -name '*.swift' \\) -not -path './.venv/*' -exec wc -l {} + | tail -n 15"}],
    },
]


def seed_default_skills(vector_store: Any) -> int:
    """Idempotently inserts and embeds verified offline recipes into trained_skills."""
    count = 0
    for item in SEED_SKILLS:
        vector_store.upsert_trained_skill(
            trigger_phrase=item["trigger_phrase"],
            category=item["category"],
            steps_json=json.dumps(item["steps"]),
            description=item.get("description", ""),
            source="seed",
        )
        count += 1
    return count


def retrieve_training_examples(vector_store: Any, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    """Retrieves closest verified command examples for dynamic few-shot planning."""
    try:
        hits = vector_store.search_trained_skills(query, top_k=top_k)
    except Exception:
        return []
    out = []
    for h in hits:
        try:
            steps = json.loads(h["steps_json"])
        except Exception:
            steps = []
        out.append({
            "id": h["id"],
            "trigger_phrase": h["trigger_phrase"],
            "category": h["category"],
            "description": h.get("description", ""),
            "steps": steps,
            "score": h.get("score", 0.0),
            "source": h.get("source", "seed"),
        })
    return out


def teach_custom_skill(
    vector_store: Any,
    agent: Any,
    trigger_phrase: str,
    instruction: str = "",
    explicit_steps: Optional[List[Dict[str, Any]]] = None,
    model: str = "myai:latest",
) -> Dict[str, Any]:
    """
    Compiles a user-taught workflow (explicit steps OR natural-language instruction)
    and saves it permanently as a `user_taught` trained skill.
    """
    trig = (trigger_phrase or "").strip()
    if not trig:
        return {"ok": False, "error": "Trigger phrase cannot be empty."}

    steps = explicit_steps
    explanation = (instruction or "").strip() or f"Custom trained command: {trig}"

    if not steps:
        from computer_tools import get_system_context
        sys_ctx = get_system_context()
        plan_input = instruction.strip() or trig
        plan = agent._plan_computer_steps(plan_input, sys_ctx, model=model)
        steps = plan.get("steps") or []
        explanation = plan.get("explanation") or explanation
        errs = agent._validate_computer_steps(steps)
        if errs:
            repaired = agent._plan_computer_steps(
                plan_input,
                sys_ctx,
                model=model,
                repair_error="; ".join(errs),
                prior_steps=steps,
            )
            if repaired.get("steps"):
                steps = repaired["steps"]
                explanation = repaired.get("explanation") or explanation

    if not steps:
        return {"ok": False, "error": "Could not compile valid executable steps for that command."}

    saved = vector_store.upsert_trained_skill(
        trigger_phrase=trig,
        category="user_taught",
        steps_json=json.dumps(steps),
        description=explanation,
        source="user_taught",
    )
    return {"ok": True, "skill": saved, "steps": steps, "explanation": explanation}


def learn_from_success(
    vector_store: Any,
    user_message: str,
    steps: List[Dict[str, Any]],
    explanation: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Saves a verified, novel working Mac workflow into `trained_skills` (source='learned')
    so future similar commands retrieve an already-tested recipe.
    """
    msg = (user_message or "").strip()
    if not msg or not steps or len(msg) > 180:
        return None
    # Skip transient one-off file paths or test prompts
    if re.search(r"/tmp/", msg):
        return None
    try:
        existing = vector_store.search_trained_skills(msg, top_k=1)
        if existing and (
            existing[0].get("trigger_phrase", "").lower() == msg.lower()
            or float(existing[0].get("score") or 0) >= 0.92
        ):
            vector_store.record_skill_outcome(existing[0]["id"], success=True)
            return None
        return vector_store.upsert_trained_skill(
            trigger_phrase=msg,
            category="learned",
            steps_json=json.dumps(steps),
            description=(explanation or "Verified working command").strip()[:220],
            source="learned",
        )
    except Exception:
        return None
