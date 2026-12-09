"""
Live Microsoft PowerPoint & Word macOS Automation Bridge (100% offline).
Reads the active presentation/document from Microsoft PowerPoint / Microsoft Word via
osascript and can apply edits directly in the live open PowerPoint window or reload
saved files after python-pptx edits.
"""

import json
import os
import subprocess
from typing import Any, Dict, List, Optional


def _run_osascript(script: str, timeout: float = 4.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["/usr/bin/osascript", "-"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").strip()
    except Exception:
        pass
    return None


def _is_app_running(process_name: str) -> bool:
    script = f'tell application "System Events" to return (exists process "{process_name}")'
    out = _run_osascript(script, timeout=2.5)
    return out == "true"


def get_open_powerpoint_info() -> Optional[Dict[str, Any]]:
    """Returns metadata about the active Microsoft PowerPoint presentation, or None if not open."""
    if not _is_app_running("Microsoft PowerPoint"):
        return None
    script = (
        'tell application "Microsoft PowerPoint"\n'
        '  if (count of presentations) = 0 then return ""\n'
        '  set p to active presentation\n'
        '  set pName to name of p\n'
        '  set pFull to ""\n'
        '  try\n'
        '    set pFull to full name of p\n'
        '    if pFull contains ":" then set pFull to POSIX path of (pFull as alias)\n'
        '  end try\n'
        '  return pName & "||" & pFull\n'
        'end tell'
    )
    out = _run_osascript(script, timeout=3.0)
    if not out or "||" not in out:
        return None
    name, fp = out.split("||", 1)
    fp = fp.strip()
    if fp and not os.path.isfile(fp):
        fp = ""
    return {"running": True, "name": name.strip(), "file_path": fp}


def get_open_word_info() -> Optional[Dict[str, Any]]:
    """Returns metadata about the active Microsoft Word document, or None if not open."""
    if not _is_app_running("Microsoft Word"):
        return None
    script = (
        'tell application "Microsoft Word"\n'
        '  if (count of documents) = 0 then return ""\n'
        '  set d to active document\n'
        '  set dName to name of d\n'
        '  set dFull to ""\n'
        '  try\n'
        '    set dFull to full name of d\n'
        '    if dFull contains ":" then set dFull to POSIX path of (dFull as alias)\n'
        '  end try\n'
        '  return dName & "||" & dFull\n'
        'end tell'
    )
    out = _run_osascript(script, timeout=3.0)
    if not out or "||" not in out:
        return None
    name, fp = out.split("||", 1)
    fp = fp.strip()
    if fp and not os.path.isfile(fp):
        fp = ""
    return {"running": True, "name": name.strip(), "file_path": fp}


def get_open_powerpoint_structure() -> Optional[Dict[str, Any]]:
    """Reads slides and shape text directly from the currently open Microsoft PowerPoint window."""
    if not _is_app_running("Microsoft PowerPoint"):
        return None
    jxa = """
    (function() {
      var pp = Application("Microsoft PowerPoint");
      if (pp.presentations.length === 0) return JSON.stringify({ok: false});
      var pres = pp.activePresentation();
      var slides = [];
      var sc = pres.slides.length;
      for (var i = 0; i < sc; i++) {
        var sl = pres.slides[i];
        var texts = [];
        for (var j = 0; j < sl.shapes.length; j++) {
          var sh = sl.shapes[j];
          try {
            if (sh.hasTextFrame()) {
              var txt = sh.textFrame().textRange().content();
              if (txt && txt.trim().length > 0) {
                texts.push(txt.trim());
              }
            }
          } catch (e) {}
        }
        var title = texts.length > 0 ? texts[0] : "";
        var bullets = [];
        for (var k = 1; k < texts.length; k++) {
          var lines = texts[k].split(/[\\r\\n]+/);
          for (var l = 0; l < lines.length; l++) {
            if (lines[l].trim()) bullets.push(lines[l].trim());
          }
        }
        slides.push({slide_number: i + 1, title: title, bullets: bullets, tables: [], notes: ""});
      }
      return JSON.stringify({
        ok: true,
        source: pres.name(),
        file_type: "pptx",
        slide_count: slides.length,
        slides: slides
      });
    })();
    """
    try:
        proc = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-"],
            input=jxa,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip())
            if data.get("ok"):
                return data
    except Exception:
        pass
    return None


def apply_live_powerpoint_actions(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Applies PPTX actions live inside the frontmost open Microsoft PowerPoint presentation."""
    if not _is_app_running("Microsoft PowerPoint"):
        return {"ok": False, "error": "Microsoft PowerPoint is not running."}

    payload_json = json.dumps(actions)
    jxa = f"""
    (function() {{
      var pp = Application("Microsoft PowerPoint");
      if (pp.presentations.length === 0) return JSON.stringify({{ok: false, error: "No open presentation."}});
      var pres = pp.activePresentation();
      var actions = {payload_json};
      var changes = [];

      function getTextShapes(sl) {{
        var out = [];
        for (var j = 0; j < sl.shapes.length; j++) {{
          var sh = sl.shapes[j];
          try {{
            if (sh.hasTextFrame()) out.push(sh);
          }} catch (e) {{}}
        }}
        return out;
      }}

      for (var i = 0; i < actions.length; i++) {{
        var act = actions[i] || {{}};
        var op = act.op || "";

        if (op === "replace_text") {{
          var oldT = String(act.old_text || "");
          var newT = String(act.new_text !== undefined && act.new_text !== null ? act.new_text : "");
          var sNum = act.slide_number || 0;
          var hits = 0;
          for (var s = 0; s < pres.slides.length; s++) {{
            if (sNum && (s + 1) !== sNum) continue;
            var tShapes = getTextShapes(pres.slides[s]);
            for (var k = 0; k < tShapes.length; k++) {{
              var tr = tShapes[k].textFrame().textRange();
              var cur = String(tr.content() || "");
              if (cur.indexOf(oldT) !== -1) {{
                tr.content = cur.split(oldT).join(newT);
                hits++;
              }}
            }}
          }}
          if (hits === 0) return JSON.stringify({{ok: false, error: "Text '" + oldT + "' not found in live PowerPoint."}});
          changes.push("Replaced '" + oldT + "' -> '" + newT + "' live in PowerPoint");
        }} else if (op === "edit_slide") {{
          var sNum = act.slide_number;
          if (!sNum || sNum < 1 || sNum > pres.slides.length) {{
            return JSON.stringify({{ok: false, error: "Invalid slide number " + sNum}});
          }}
          var tShapes = getTextShapes(pres.slides[sNum - 1]);
          if (act.title !== undefined && act.title !== null && tShapes.length > 0) {{
            tShapes[0].textFrame().textRange().content = String(act.title);
            changes.push("Updated Slide " + sNum + " title live");
          }}
          if (act.bullets !== undefined && act.bullets !== null) {{
            var targetIdx = tShapes.length > 1 ? 1 : 0;
            if (tShapes.length > targetIdx) {{
              tShapes[targetIdx].textFrame().textRange().content = (act.bullets || []).join("\\r");
              changes.push("Updated Slide " + sNum + " bullets live");
            }}
          }}
        }} else if (op === "add_bullet") {{
          var sNum = act.slide_number || 1;
          if (sNum < 1 || sNum > pres.slides.length) return JSON.stringify({{ok: false, error: "Invalid slide number " + sNum}});
          var tShapes = getTextShapes(pres.slides[sNum - 1]);
          var bodyIdx = tShapes.length > 1 ? 1 : 0;
          if (tShapes.length > bodyIdx) {{
            var cur = String(tShapes[bodyIdx].textFrame().textRange().content() || "");
            var addTxt = (act.bullets || []).join("\\r");
            tShapes[bodyIdx].textFrame().textRange().content = cur ? (cur + "\\r" + addTxt) : addTxt;
            changes.push("Added bullet to Slide " + sNum + " live");
          }}
        }} else if (op === "delete_slide") {{
          var sNum = act.slide_number;
          if (!sNum || sNum < 1 || sNum > pres.slides.length) return JSON.stringify({{ok: false, error: "Invalid slide number " + sNum}});
          pres.slides[sNum - 1].delete();
          changes.push("Deleted Slide " + sNum + " live");
        }}
      }}
      return JSON.stringify({{ok: true, source: pres.name(), changes: changes, summary: changes.join("; ")}});
    }})();
    """
    try:
        proc = subprocess.run(
            ["/usr/bin/osascript", "-l", "JavaScript", "-"],
            input=jxa,
            capture_output=True,
            text=True,
            timeout=6.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip())
        return {"ok": False, "error": proc.stderr.strip() or "PowerPoint live edit failed"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def reload_powerpoint_if_open(file_path: str) -> bool:
    """If `file_path` is currently open in Microsoft PowerPoint, saves & reopens it so edits appear immediately."""
    info = get_open_powerpoint_info()
    if not info or not info.get("file_path"):
        return False
    if os.path.abspath(info["file_path"]) != os.path.abspath(file_path):
        return False
    abs_p = os.path.abspath(file_path).replace('"', '\\"')
    script = (
        f'tell application "Microsoft PowerPoint"\n'
        f'  try\n'
        f'    close active presentation saving no\n'
        f'  end try\n'
        f'  open POSIX file "{abs_p}"\n'
        f'end tell'
    )
    return _run_osascript(script, timeout=5.0) is not None


def reload_word_if_open(file_path: str) -> bool:
    """If `file_path` is currently open in Microsoft Word, closes & reopens it so disk edits appear immediately."""
    info = get_open_word_info()
    if not info or not info.get("file_path"):
        return False
    if os.path.abspath(info["file_path"]) != os.path.abspath(file_path):
        return False
    abs_p = os.path.abspath(file_path).replace('"', '\\"')
    script = (
        f'tell application "Microsoft Word"\n'
        f'  try\n'
        f'    close active document saving no\n'
        f'  end try\n'
        f'  open POSIX file "{abs_p}"\n'
        f'end tell'
    )
    return _run_osascript(script, timeout=5.0) is not None


def open_file_in_default_app(file_path: str) -> bool:
    """Opens a local file with macOS default app (PowerPoint, Word, Excel, Preview, etc.)."""
    abs_p = os.path.abspath(os.path.expanduser(file_path))
    if not os.path.exists(abs_p):
        return False
    try:
        proc = subprocess.run(["/usr/bin/open", abs_p], capture_output=True, timeout=6)
        return proc.returncode == 0
    except Exception:
        return False
