#!/usr/bin/env python3
"""
Builds a 100% UNIQUE (zero duplicate rows), verified ChatML LoRA training dataset
for MY AI at `~/Library/Application Support/MYAI/training/data/{train,valid}.jsonl`.

Focuses heavily on natural "Gemini-style" PPTX & Word editing (rewriting, shortening,
fixing typos/grammar, tone shifts, summarizing bullets, adding slides) plus everyday
normal tasks, Mac control, verified Python math, and Blender 5.3.
"""

import ast
import json
import os
import random
import re
import sys
from typing import Any, Dict, List

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
if WORKSPACE_DIR not in sys.path:
    sys.path.insert(0, WORKSPACE_DIR)

import agent_engine
import command_trainer

DATA_DIR = os.path.expanduser("~/Library/Application Support/MYAI/training/data")
TRAIN_PATH = os.path.join(DATA_DIR, "train.jsonl")
VALID_PATH = os.path.join(DATA_DIR, "valid.jsonl")
CURATED_EXTRAS_PATH = os.path.join(DATA_DIR, "curated_round2_extras.jsonl")


def _load_curated_extras() -> List[Dict[str, Any]]:
    """Load optional locally persisted curated Round-2 training examples."""
    if not os.path.isfile(CURATED_EXTRAS_PATH):
        return []
    out: List[Dict[str, Any]] = []
    try:
        with open(CURATED_EXTRAS_PATH, "r", encoding="utf-8") as cf:
            for line in cf:
                ln = line.strip()
                if not ln:
                    continue
                obj = json.loads(ln)
                if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
                    out.append(obj)
    except Exception:
        return []
    return out

PPTX_CREATE_SYS = (
    "Create a clean PowerPoint presentation in compact single-line JSON. "
    "Slide 1 is the cover (short title + 1-line tagline bullet). Add content slides matching requested count "
    "(default 3-4 slides total), each with 2-3 crisp bullets (<10 words each, no * or -)."
)

DOCX_CREATE_SYS = (
    "Create a structured Microsoft Word document in compact single-line JSON. "
    "Include a clear title and 3 concise sections (each 1-2 crisp sentences)."
)

MATH_SYS = (
    "You solve math, pricing, percentage, logic, and counting problems carefully.\n"
    "Write concise step-by-step reasoning in `reasoning`, and ALWAYS write executable Python 3 "
    "in `python_code` using `print(...)` to compute the exact final number (e.g. `print(round((37*14 + 19*3)*0.85, 2))`)."
)


def _msg(system: str, user: str, assistant: Any) -> Dict[str, Any]:
    if isinstance(assistant, (dict, list)):
        asst_str = json.dumps(assistant, ensure_ascii=False, separators=(",", ":"))
    else:
        asst_str = str(assistant)
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": asst_str},
        ]
    }


def _build_pptx_examples(rng: random.Random) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    _, pptx_edit_sys = agent_engine._schema_for_extension(".pptx")

    # 1. Gemini-Style Natural Semantic Slide Rewriting Examples (Unquoted, Real Contexts)
    semantic_cases = [
        # (slide_num, orig_title, orig_bullets, instruction, new_title, new_bullets, expl)
        (1, "Comprehensive Overview of Annual Quarterly Business Performance Metrics and Operational Efficiency Improvements in 2025",
         ["Revenue went up a lot compared to last year because sales did really good", "Lots of new enterprise customers signed up across multiple regions globally"],
         "Make slide 1 shorter and sound more executive",
         "2025 Performance Overview",
         ["Strong YoY revenue growth driven by sales", "Expanded global enterprise adoption"],
         "Shortened Slide 1 title and made bullets executive."),
        (2, "Why Renewable Solar Energy Systems Are Becoming Cheaper Every Single Year",
         ["Solar panels cost way less money now than ten years ago so more people buy them", "Grid battery storage systems also got much cheaper and last way longer now"],
         "Make slide 2 punchier and concise",
         "Solar & Storage Economics",
         ["Panel costs fell dramatically over the past decade", "Grid-scale batteries deliver affordable, reliable backup"],
         "Made Slide 2 title and bullets punchier and more concise."),
        (2, "Market Growth Trends",
         ["Global solar panel costs dropped by over 80 percent across utility projects", "Lithium battery storage became far cheaper for balancing grid supply", "Industrial microgrids pair solar and batteries to lower peak power costs"],
         "Rewrite slide 2 bullets to sound more professional",
         "Market Growth Trends",
         ["Utility-scale solar costs fell over 80%, accelerating global adoption", "Grid-scale battery storage delivers cost-effective load balancing", "Industrial microgrids combine solar and storage to cut peak energy expenses"],
         "Refined Slide 2 bullets into a professional tone while keeping the title."),
        (3, "Customr Feedbak & Suport Improvments",
         ["We fixed alot of bugs in the mobil app", "Responce times dropped from 4 hours to 25 minuts"],
         "Fix the spelling and grammar mistakes on slide 3",
         "Customer Feedback & Support Improvements",
         ["We fixed a lot of bugs in the mobile app", "Response times dropped from 4 hours to 25 minutes"],
         "Fixed all spelling and grammar errors on Slide 3."),
        (2, "Projct Timelne & Milstones",
         ["Finalze the desgin doc by Wednsday", "Launch beta testing for all custmers next weak"],
         "Fix spelling and grammar on slide 2",
         "Project Timeline & Milestones",
         ["Finalize the design doc by Wednesday", "Launch beta testing for all customers next week"],
         "Fixed all spelling errors on Slide 2."),
        (1, "Montly Sales Perforance",
         ["Total revnue increasd by fiftene percent this qaurter", "Enterprize client retension hit ninety eight percnet"],
         "Correct the typos and grammar mistakes on slide 1",
         "Monthly Sales Performance",
         ["Total revenue increased by 15% this quarter", "Enterprise client retention hit 98%"],
         "Corrected all typos and grammar on Slide 1."),
        (2, "Product Roadmap Update",
         ["In Q1 we will be launching the brand new offline local AI assistant for Mac laptops with Apple Silicon chips", "In Q2 we plan to add direct editing support for PowerPoint presentations and Microsoft Word documents", "In Q3 we are going to focus heavily on improving speed so every response completes in under 5 seconds"],
         "Summarize slide 2 into 3 short bullets",
         "Product Roadmap Update",
         ["Q1: Launch offline Apple Silicon AI assistant", "Q2: Add direct PowerPoint & Word editing", "Q3: Optimize speed below 5s latency"],
         "Condensed Slide 2 into three crisp roadmap bullets."),
        (1, "Introduction to Machine Learning",
         ["Algorithms learn patterns directly from historical data examples without explicit rules", "Modern models run efficiently offline on laptop GPUs after 4-bit quantization"],
         "Rewrite slide 1 bullets in simple words for beginners",
         "Introduction to Machine Learning",
         ["Computers learn patterns from examples instead of fixed rules", "Small quantized models can now run privately on your laptop"],
         "Simplified Slide 1 bullets for beginners."),
        (4, "Project Risks",
         ["Staff might forget to back up data", "Servers can crash if overloaded"],
         "Make slide 4 sound more formal and professional",
         "Key Project Risks & Mitigations",
         ["Unbacked data loss without scheduled offline snapshots", "Service degradation under peak traffic load"],
         "Refined Slide 4 into formal risk statements."),
        (2, "Marketing Channels",
         ["Social media posts", "Email newsletter", "Partner webinars"],
         "Expand slide 2 bullets to be more actionable",
         "Marketing Growth Channels",
         ["Publish weekly product demos across social channels", "Send segmented monthly email updates to subscribers", "Co-host live onboarding webinars with partners"],
         "Expanded Slide 2 bullets with clear actions."),
        (3, "Engineering Sprint Goals",
         ["Ship v2 UI", "Write tests", "Fix slow queries"],
         "Polish slide 3 bullets for a leadership presentation",
         "Q4 Engineering Sprint Priorities",
         ["Deliver redesigned dark-glass desktop UI", "Expand automated end-to-end test coverage above 95%", "Optimize database queries for sub-second response"],
         "Polished Slide 3 for leadership."),
        (1, "Untitled Presentation",
         ["Welcome everyone to today session on clean transport"],
         "Improve the title and bullet on slide 1",
         "The Future of Clean Transport",
         ["Exploring electric mobility, batteries, and urban transit"],
         "Upgraded Slide 1 title and opening bullet."),
        (2, "Team Responsibilities",
         ["John handles design", "Sarah does backend code", "Alex talks to clients"],
         "Make slide 2 sound professional",
         "Team Ownership & Roles",
         ["Design & UX Architecture — John", "Backend Systems & Reliability — Sarah", "Client Success & Partnerships — Alex"],
         "Reformatted Slide 2 roles professionally."),
        (3, "Q3 Financial Takeaways",
         ["Operating expenses decreased by 14 percent year over year after migrating inference locally", "Gross margin improved from 64 percent to 71 percent across core subscriptions", "Free cash flow turned positive for the third consecutive quarter"],
         "Condense slide 3 to highlight the numbers cleanly",
         "Q3 Financial Highlights",
         ["OpEx down 14% YoY via local inference", "Gross margin rose from 64% to 71%", "Third straight quarter of positive free cash flow"],
         "Tightened Slide 3 around key financial metrics."),
        (2, "Securty Checklist",
         ["Use strong paswords evrywhere", "Enable two factr auth on admin acounts", "Keep offlne backups"],
         "Correct all typos on slide 2",
         "Security Checklist",
         ["Use strong passwords everywhere", "Enable two-factor authentication on admin accounts", "Maintain verified offline backups"],
         "Corrected all spelling mistakes on Slide 2."),
    ]
    phrasings_edit = [
        "{instr}",
        "Please {instr_low}",
        "In my presentation, {instr_low}",
        "Update the ppt: {instr_low}",
    ]
    for s_num, o_title, o_b, instr, n_title, n_b, expl in semantic_cases:
        b_lines = "\n".join(f"  - Bullet {i+1}: {b}" for i, b in enumerate(o_b))
        ctx = f"File: deck.pptx (type: pptx)\nTotal slides: 4\n\n[Slide {s_num}] Title: {o_title}\n{b_lines}"
        for p_tpl in phrasings_edit:
            instr_low = instr[0].lower() + instr[1:]
            u_text = p_tpl.format(instr=instr, instr_low=instr_low)
            u = f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{u_text}\n\nThink carefully about exact matching strings/indices in `reasoning`, then return ONLY the JSON object matching the schema."
            out.append(_msg(pptx_edit_sys, u, {
                "reasoning": f"Slide {s_num} needs semantic rewrite with edit_slide.",
                "actions": [{"op": "edit_slide", "slide_number": s_num, "title": n_title, "bullets": n_b}],
                "explanation": expl,
            }))

    # 2. Natural Unquoted Title Edits & Text Replacements
    title_swaps = [
        (1, "Old Draft Title", "2026 Strategic Plan"),
        (1, "Project Overview", "MY AI Product Launch"),
        (2, "Numbers", "Q4 Revenue & Growth"),
        (3, "Wrap Up", "Next Steps & Timeline"),
        (2, "Architecture", "Offline Apple Silicon Architecture"),
        (1, "Energy Slides", "Clean Solar Microgrids"),
    ]
    for s_num, old_t, new_t in title_swaps:
        ctx = f"File: deck.pptx (type: pptx)\nTotal slides: 4\n\n[Slide {s_num}] Title: {old_t}\n  - Bullet 1: Core milestone"
        for tpl in [
            f"Change the title on slide {s_num} to {new_t}",
            f"Rename slide {s_num} title to {new_t}",
            f"On slide {s_num} update title to {new_t}",
        ]:
            out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{tpl}\n\nReturn ONLY the JSON object matching the schema.", {
                "reasoning": f"Update title of slide {s_num} to '{new_t}' using edit_slide.",
                "actions": [{"op": "edit_slide", "slide_number": s_num, "title": new_t}],
                "explanation": f"Updated Slide {s_num} title to '{new_t}'.",
            }))

    replaces = [
        ("$45.2 Million", "$50.0 Million", 2), ("Draft", "Approved", 1), ("Q3 2025", "Q4 2025", 1),
        ("Net-30", "Net-45", 3), ("12.4%", "15.8%", 2), ("Alpha Beta", "Production Launch", 2),
        ("Pending Review", "Finalized", 1), ("$1.8M", "$2.4M", 3), ("Tier 2", "Enterprise Tier", 2),
        ("Tokyo Office", "Singapore Hub", 2), ("150 users", "420 users", 2), ("May 10", "June 15", 1),
    ]
    for old_t, new_t, s_num in replaces:
        ctx = f"File: deck.pptx (type: pptx)\nTotal slides: 3\n\n[Slide {s_num}] Title: Overview\n  - Bullet 1: Value is {old_t}"
        for phrase in [f"On slide {s_num} change {old_t} to {new_t}", f'Replace "{old_t}" with "{new_t}" on slide {s_num}']:
            out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{phrase}\n\nReturn ONLY the JSON object matching the schema.", {
                "reasoning": f"Slide {s_num} contains exact text '{old_t}'. Use replace_text.",
                "actions": [{"op": "replace_text", "slide_number": s_num, "old_text": old_t, "new_text": new_t}],
                "explanation": f"Replaced '{old_t}' with '{new_t}' on Slide {s_num}.",
            }))

    # 3. Natural Slide & Bullet Additions + Table + Delete
    slide_adds = [
        ("Thank You & Questions", ["Questions & open discussion", "Contact: team@example.com"], "Add a Thank You slide at the end"),
        ("Conclusion & Next Steps", ["Finalize budget by Friday", "Kick off sprint on Monday"], "Add a conclusion slide with next steps"),
        ("Agenda", ["Market Overview", "Product Demo", "Q&A Session"], "Add an agenda slide"),
        ("Budget Summary", ["Engineering: $120K", "Operations: $45K"], "Add a new slide titled Budget Summary with bullets Engineering: $120K and Operations: $45K"),
        ("Risk Mitigation", ["Maintain offline backups", "Run weekly security audits"], "Append a slide titled Risk Mitigation with bullets Maintain offline backups and Run weekly security audits"),
    ]
    for stitle, sbullets, phrase in slide_adds:
        ctx = "File: deck.pptx (type: pptx)\nTotal slides: 3\n\n[Slide 1] Title: Intro"
        out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{phrase}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Add a new slide titled '{stitle}'.",
            "actions": [{"op": "add_slide", "title": stitle, "bullets": sbullets}],
            "explanation": f"Added '{stitle}' slide.",
        }))

    for tbl_row, tbl_col, val in [(2, 2, "$95,000"), (3, 1, "Europe"), (2, 3, "Completed"), (4, 2, "Q1 2027")]:
        ctx = "File: deck.pptx (type: pptx)\n[Slide 2] Title: Data\n  [Table 1]\n    Row 1: Item | Value | Status"
        out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\nOn slide 2 set table 1 row {tbl_row} col {tbl_col} to {val}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Update 1-based table cell ({tbl_row}, {tbl_col}) on slide 2.",
            "actions": [{"op": "edit_table_cell", "slide_number": 2, "table_index": 1, "row": tbl_row, "col": tbl_col, "new_text": val}],
            "explanation": f"Updated Slide 2 table cell ({tbl_row}, {tbl_col}) to '{val}'.",
        }))

    # 3b. Multi-action & date/metric single-token replace_text examples (never rewrite unrelated bullets)
    single_date_swaps = [
        (1, "Q3 Goals", "Fall 2025 Review", "Winter 2025 Review"),
        (1, "Launch Overview", "March 2026 Keynote", "April 2026 Keynote"),
        (2, "Roadmap", "Phase 1 Pilot", "Phase 2 Rollout"),
        (3, "Regional Plan", "Austin Hub", "Denver Hub"),
    ]
    for s_num, stitle, old_v, new_v in single_date_swaps:
        ctx = f"File: deck.pptx (type: pptx)\nTotal slides: 4\n\n[Slide {s_num}] Title: {stitle}\n  - Bullet 1: {old_v}\n  - Bullet 2: Internal Strategy Brief"
        out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\nOn slide {s_num} change {old_v} to {new_v}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Slide {s_num} has exact substring '{old_v}'. Use targeted replace_text so other bullets remain intact.",
            "actions": [{"op": "replace_text", "slide_number": s_num, "old_text": old_v, "new_text": new_v}],
            "explanation": f"Replaced '{old_v}' with '{new_v}' on Slide {s_num}.",
        }))

    multi_pptx_cases = [
        (3, "Denver", "Seattle", "$180,000", "$225,000"),
        (2, "Boston", "Austin", "$310,000", "$345,000"),
        (3, "v1.4", "v2.0", "12 servers", "18 servers"),
        (2, "May 12", "June 30", "Tier-B", "Tier-A"),
        (1, "Internal Draft Beta", "Approved Release", "January 2026", "March 2026"),
    ]
    for s_num, old_a, new_a, old_b, new_b in multi_pptx_cases:
        ctx = (
            f"File: deck.pptx (type: pptx)\nTotal slides: 4\n\n"
            f"[Slide 1] Title: Annual Plan\n  - Bullet 1: Overview\n\n"
            f"[Slide {s_num}] Title: Rollout\n  - Bullet 1: Location {old_a}\n  - Bullet 2: Allocation {old_b}"
        )
        out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\nOn slide {s_num} replace {old_a} with {new_a} and {old_b} with {new_b}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Two targeted text replacements on slide {s_num}.",
            "actions": [
                {"op": "replace_text", "slide_number": s_num, "old_text": old_a, "new_text": new_a},
                {"op": "replace_text", "slide_number": s_num, "old_text": old_b, "new_text": new_b},
            ],
            "explanation": f"Replaced '{old_a}' and '{old_b}' on Slide {s_num}.",
        }))

    # 3-action complex PPTX refactor examples
    ctx_complex_ppt = (
        "File: deck.pptx (type: pptx)\nTotal slides: 4\n\n"
        "[Slide 1] Title: Comprehensive Quarterly Operational Efficiency and Regional Execution Overview\n"
        "  - Bullet 1: Draft v1\n\n"
        "[Slide 2] Title: Targets\n"
        "  - Bullet 1: Revenue target $10.5M\n"
        "  - Bullet 2: Market Phoenix\n\n"
        "[Slide 3] Title: Cost\n  - Bullet 1: Budget $400K"
    )
    out.append(_msg(
        pptx_edit_sys,
        f"Document Context:\n{ctx_complex_ppt}\n\nUser Edit Instruction:\nShorten slide 1 title to Q3 Operations Brief, replace $10.5M with $12.8M and Phoenix with Portland on slide 2, and add a Conclusion slide at the end\n\nReturn ONLY the JSON object matching the schema.",
        {
            "reasoning": "Three coordinated edits: shorten slide 1 title via edit_slide, apply two replace_text actions on slide 2, and append a Conclusion slide.",
            "actions": [
                {"op": "edit_slide", "slide_number": 1, "title": "Q3 Operations Brief"},
                {"op": "replace_text", "slide_number": 2, "old_text": "$10.5M", "new_text": "$12.8M"},
                {"op": "replace_text", "slide_number": 2, "old_text": "Phoenix", "new_text": "Portland"},
                {"op": "add_slide", "title": "Conclusion", "bullets": ["Execute Portland launch plan", "Track $12.8M revenue target"]},
            ],
            "explanation": "Shortened Slide 1 title, updated Slide 2 metrics, and added Conclusion slide.",
        },
    ))
    out.append(_msg(
        pptx_edit_sys,
        f"Document Context:\n{ctx_complex_ppt}\n\nUser Edit Instruction:\nOn slide 1 change Draft v1 to Executive Copy and on slide 3 replace $400K with $460K\n\nReturn ONLY the JSON object matching the schema.",
        {
            "reasoning": "Preserve slide 1 title and replace only Draft v1 on slide 1 plus $400K on slide 3.",
            "actions": [
                {"op": "replace_text", "slide_number": 1, "old_text": "Draft v1", "new_text": "Executive Copy"},
                {"op": "replace_text", "slide_number": 3, "old_text": "$400K", "new_text": "$460K"},
            ],
            "explanation": "Updated Slide 1 copy status and Slide 3 budget.",
        },
    ))

    combo_cases = [
        ("Board Brief", 2, "$8.4M", "$9.6M"),
        ("Operations Summary", 3, "Q2 2026", "Q3 2026"),
        ("Product Review", 4, "74%", "81%"),
        ("Cloud Transition", 2, "$420K", "$510K"),
    ]
    for new_t1, s_n, old_s, new_s in combo_cases:
        ctx = (
            f"File: deck.pptx (type: pptx)\nTotal slides: 4\n\n"
            f"[Slide 1] Title: Draft Deck\n  - Bullet 1: Internal Only\n\n"
            f"[Slide {s_n}] Title: Metrics\n  - Bullet 1: Current figure is {old_s}"
        )
        out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\nChange slide 1 title to {new_t1} and on slide {s_n} replace {old_s} with {new_s}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Update slide 1 title via edit_slide and replace '{old_s}' on slide {s_n} via replace_text.",
            "actions": [
                {"op": "edit_slide", "slide_number": 1, "title": new_t1},
                {"op": "replace_text", "slide_number": s_n, "old_text": old_s, "new_text": new_s},
            ],
            "explanation": f"Updated Slide 1 title to '{new_t1}' and replaced '{old_s}' on Slide {s_n}.",
        }))

    # 4. Presentation Creation Examples
    topics = [
        ("Renewable Energy", "Clean power for a sustainable grid", [("Solar & Wind Growth", ["Utility solar costs dropped 80%", "Offshore wind capacity expands rapidly"]), ("Battery Storage", ["LFP batteries stabilize peak grid load", "Microgrids boost local resilience"])]),
        ("Artificial Intelligence", "Private on-device intelligence", [("Local Inference", ["Models run offline on Apple Silicon", "Zero cloud latency or data leaks"]), ("Productivity", ["Automates slides, Word docs, and files", "Verifies math with Python code"])]),
        ("Cybersecurity Strategy", "Zero-trust enterprise defense", [("Core Controls", ["Hardware passkeys stop phishing", "Automated patching closes CVEs"]), ("Readiness", ["Immutable offline backups prevent ransomware", "Continuous audits spot anomalies"])]),
        ("Q4 Financial Review", "Strong revenue & margin expansion", [("Revenue Highlights", ["Quarterly revenue grew 24% YoY", "Recurring subscriptions reached 82%"]), ("Discipline", ["Gross margin improved to 71.5%", "Free cash flow doubled QoQ"])]),
        ("Climate Technology", "Scalable decarbonization tools", [("Clean Industry", ["Green steel cuts smelter emissions", "Heat pumps replace fossil boilers"]), ("Circular Economy", ["Battery recycling recovers 95% lithium", "Smart ag cuts waste"])]),
        ("Electric Vehicles", "Next-generation mobility", [("Powertrain", ["800V packs charge in 18 minutes", "V2G supports home backup"]), ("Economics", ["EV maintenance drops 40%", "Off-peak charging saves cost"])]),
        ("Product Launch Plan", "Go-to-market execution roadmap", [("Readiness", ["Beta validated 98% uptime", "Support playbooks trained"]), ("Growth", ["Partner webinars build pipeline", "Guided tours lift activation"])]),
        ("Cloud Architecture", "Resilient distributed systems", [("Reliability", ["Multi-zone failover", "Automated canary rollbacks"]), ("Efficiency", ["Right-sized containers trim CPU", "Tiered cold archives"])]),
        ("Healthcare Innovation", "Precision care & privacy", [("Clinical Tools", ["Local AI summarizes visit notes", "Imaging triage flags urgent scans"]), ("Privacy", ["On-premise processing protects PHI", "Audit trails track access"])]),
        ("Modern Education", "Personalized active learning", [("Engagement", ["Adaptive quizzes target gaps", "Interactive 3D aids geometry"]), ("Teacher Tools", ["Automated slide outlines save prep", "Offline equity in classrooms"])]),
        ("Edge Computing", "Low-latency local processing", [("Architecture", ["Process sensor streams near source", "Cut cloud bandwidth by 70%"]), ("Resilience", ["Continue operating during WAN drops", "Sync summaries asynchronously"]), ("Security", ["Hardware root of trust keys", "Zero plaintext telemetry"])]),
        ("DevOps Automation", "Reliable CI/CD delivery", [("Pipelines", ["Automated lint, build, and tests", "Ephemeral preview environments"]), ("Deployment", ["Canary rollouts limit blast radius", "One-click rollback on error spike"]), ("Observability", ["Unified traces and latency SLOs", "Automated alert triage"])]),
        ("FinTech Risk Control", "Real-time fraud prevention", [("Detection", ["Score transactions in under 15ms", "Flag velocity anomalies instantly"]), ("Compliance", ["Immutable audit logs for regulators", "Automated KYC document checks"]), ("Governance", ["Weekly false-positive reviews", "Quarterly model stress tests"])]),
        ("Remote Onboarding", "Fast 30-day team ramp", [("Week One", ["Pre-provision laptops and passkeys", "Pair new hires with peer buddies"]), ("Enablement", ["Recorded architecture walkthroughs", "Clear 30-60-90 day milestones"]), ("Feedback", ["Biweekly manager check-ins", "Day-30 onboarding retro"])]),
        ("Supply Chain Analytics", "Predictable inventory flow", [("Forecasting", ["Combine seasonal and lead-time signals", "Flag supplier bottleneck risks early"]), ("Execution", ["Automate safety-stock reorders", "Optimize regional hub routing"]), ("Results", ["Cut stockouts by 35%", "Lower holding costs 18%"])]),
        ("Green Logistics", "Cleaner freight networks", [("Routing", ["Consolidate multi-stop loads", "Avoid peak congestion corridors"]), ("Fleet", ["Transition vans to electric powertrains", "Schedule off-peak depot charging"]), ("Reporting", ["Track CO2 per shipment", "Audit carrier fuel efficiency"])]),
    ]
    for topic, tagline, sections in topics:
        slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
        # Topics with 2 sections produce 3-slide and 4-slide decks; topics with 3 sections produce 4-slide and 5-slide decks
        if len(sections) == 2:
            variants = [
                (3, f"Create a 3-slide PowerPoint presentation about {topic} on my Desktop"),
                (4, f"Make a 4-slide deck about {topic} at ~/Desktop/{slug}.pptx"),
            ]
        else:
            variants = [
                (4, f"Make a 4-slide presentation on {topic} at ~/Desktop/{slug}.pptx"),
                (5, f"Create a 5-slide PowerPoint presentation about {topic} on my Desktop"),
            ]
        for n, tpl in variants:
            slides = [{"title": topic, "bullets": [tagline]}] + [{"title": t, "bullets": b} for t, b in sections]
            if n > len(slides):
                slides.append({"title": "Next Steps", "bullets": [f"Apply {topic.lower()} plan", "Review quarterly progress"]})
            out.append(_msg(PPTX_CREATE_SYS, tpl, {"title": topic, "slides": slides[:n], "explanation": f"Created a {n}-slide PowerPoint presentation on {topic}."}))

    # Preserve Slide 1 title while replacing a subtitle/date phrase
    for old_sub, new_sub, title_s1 in [
        ("October 2025 Review", "November 2025 Review", "Enterprise Growth Strategy Overview"),
        ("Internal Beta Draft", "Board Final Copy", "Q1 Operational Performance Summary"),
    ]:
        ctx_s1 = f"File: deck.pptx (type: pptx)\nTotal slides: 3\n\n[Slide 1] Title: {title_s1}\n  - Bullet 1: Prepared for Leadership\n  - Bullet 2: {old_sub}"
        out.append(_msg(pptx_edit_sys, f"Document Context:\n{ctx_s1}\n\nUser Edit Instruction:\nOn slide 1 change {old_sub} to {new_sub}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Slide 1 contains exact text '{old_sub}'. Use replace_text so the slide title and other bullets stay untouched.",
            "actions": [{"op": "replace_text", "slide_number": 1, "old_text": old_sub, "new_text": new_sub}],
            "explanation": f"Replaced '{old_sub}' with '{new_sub}' on Slide 1.",
        }))

    return out


def _build_docx_examples() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    _, docx_edit_sys = agent_engine._schema_for_extension(".docx")

    # Gemini-style natural paragraph rewrites
    para_rewrites = [
        (1, "we are going to ship the prodct next weak if all tests passes cleanly",
         "Fix the spelling and grammar errors in paragraph 1",
         "We will ship the product next week once all tests pass cleanly.",
         "Fixed spelling and grammar in Paragraph 1."),
        (2, "Hey guys, just wanted to say our Q3 revenue number actually looked super awesome and beat expectations by a ton!",
         "Make paragraph 2 sound formal and executive",
         "Third-quarter revenue exceeded projections substantially, reflecting strong operational performance.",
         "Rewrote Paragraph 2 in a formal executive tone."),
        (1, "This comprehensive document outlines the complete and detailed technical implementation guidelines for configuring local offline inference pipelines across Apple Silicon workstation environments without relying on remote cloud endpoints.",
         "Make paragraph 1 shorter and simpler",
         "This guide explains how to set up fast offline AI inference on Apple Silicon Macs without internet access.",
         "Shortened and simplified Paragraph 1."),
        (3, "System latency stayed below threshold.",
         "Expand paragraph 3 with clear detail",
         "System response latency consistently remained below the 10-second target across all offline document, automation, and 3D benchmarks.",
         "Expanded Paragraph 3 with specific detail."),
    ]
    for p_idx, orig, instr, fixed, expl in para_rewrites:
        ctx = f"File: report.docx (type: docx)\n[P{p_idx} | Normal]: {orig}"
        for u_txt in [instr, f"Please {instr.lower()} in my Word document"]:
            out.append(_msg(docx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{u_txt}\n\nReturn ONLY the JSON object.", {
                "reasoning": f"Rewrite paragraph {p_idx} cleanly with edit_paragraph.",
                "actions": [{"op": "edit_paragraph", "paragraph_index": p_idx, "new_text": fixed}],
                "explanation": expl,
            }))

    for old_t, new_t in [
        ("Net-30 days", "Net-45 days"), ("version 1.0", "version 2.0"), ("$500/month", "$650/month"),
        ("Draft Status", "Approved Final"), ("January 15", "February 1"), ("Alice Chen", "Jordan Patel"),
        ("99.5% SLA", "99.9% SLA"), ("San Francisco", "Seattle"),
    ]:
        ctx = f"File: doc.docx (type: docx)\n[P1 | Normal]: Clause states {old_t}."
        out.append(_msg(docx_edit_sys, f'Document Context:\n{ctx}\n\nUser Edit Instruction:\nReplace "{old_t}" with "{new_t}"\n\nReturn ONLY the JSON object.', {
            "reasoning": f"Replace exact text '{old_t}' with '{new_t}'.",
            "actions": [{"op": "replace_text", "old_text": old_t, "new_text": new_t}],
            "explanation": f"Replaced '{old_t}' with '{new_t}'.",
        }))

    for h, c in [
        ("3. Security Policy", "All data stays strictly local on device."),
        ("4. Support Hours", "24/7 offline diagnostics and rollback support."),
        ("5. Sign-Off", "Approved by executive steering committee."),
    ]:
        out.append(_msg(docx_edit_sys, f'Document Context:\nFile: doc.docx\n\nUser Edit Instruction:\nAdd a section titled "{h}" with content "{c}"', {
            "reasoning": f"Add headed section '{h}'.",
            "actions": [{"op": "add_section", "heading": h, "content": c}],
            "explanation": f"Added section '{h}'.",
        }))

    docs_spec = [
        ("Weekly Project Status", [("Executive Summary", "Core milestones are on schedule with zero critical blockers."), ("Completed Work", "Offline LoRA training and document automation passed all tests."), ("Next Priorities", "Monitor benchmark latency and prepare desktop release.")]),
        ("Cybersecurity Best Practices", [("Access Control", "Enforce passkeys and MFA across all privileged accounts."), ("Offline Backups", "Maintain encrypted local snapshots before every automated edit."), ("Auditing", "Review open TCP listeners and patch local packages promptly.")]),
        ("Vendor Service Proposal", [("Scope of Work", "Deliver offline Word, PowerPoint, and PDF workflow automation."), ("Deliverables", "Complete setup in two weeks followed by QA and team training."), ("Support SLA", "Includes automatic restore points and full undo history.")]),
        ("Quarterly Engineering Retro", [("Wins", "Unified fast-path routing delivered sub-second file edits."), ("Lessons", "Keeping dependencies on local SSD eliminated cloud-sync stalls."), ("Actions", "Run automated benchmarks on every release build.")]),
        ("Product Requirements Brief", [("Objective", "Enable natural Gemini-style editing across PowerPoint and Word."), ("Requirements", "Preserve original slide fonts and support live Microsoft Office updates."), ("Success Target", "Achieve >=95% pass rate under 10s average latency.")]),
        ("Incident Response Playbook", [("Triage", "Acknowledge severity-1 alerts within ten minutes and assign an incident commander."), ("Containment", "Isolate affected hosts, revoke compromised tokens, and capture forensic logs."), ("Postmortem", "Publish a blameless root-cause review and preventive action owners within 48 hours.")]),
        ("API Design Guide", [("Conventions", "Use plural resource nouns, standard HTTP status codes, and consistent JSON envelopes."), ("Versioning", "Prefix breaking schema revisions and maintain deprecation notices for 90 days."), ("Security", "Require scoped bearer tokens, rate limits, and strict input validation on every endpoint.")]),
        ("Remote Work Charter", [("Communication", "Default to structured written updates with clear decisions and owners."), ("Focus Hours", "Reserve daily uninterrupted maker blocks free from recurring status calls."), ("Equipment", "Maintain encrypted local disk storage and verified automatic backups.")]),
        ("Data Retention Policy", [("Classification", "Tag datasets as public, internal, confidential, or regulated upon creation."), ("Retention Windows", "Purge temporary logs after 30 days while retaining financial records for seven years."), ("Verification", "Run quarterly deletion audits and log disposal certificates.")]),
        ("Vendor Audit Summary", [("Scope", "Evaluated access controls, encryption posture, and uptime commitments across core vendors."), ("Findings", "No critical vulnerabilities identified; two minor logging gaps scheduled for Q2 fix."), ("Recommendation", "Renew contract for twelve months under updated SLA reporting terms.")]),
    ]
    for title, secs in docs_spec:
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
        for u in [f"Create a Word document report about {title} on my Desktop", f"Make a Word doc titled {title} at ~/Desktop/{slug}.docx"]:
            out.append(_msg(DOCX_CREATE_SYS, u, {"title": title, "sections": [{"heading": h, "content": c} for h, c in secs], "explanation": f"Created Word document '{title}'."}))

    # Genuine filler-free executive DOCX rewrites + edit_section + multi-replace
    exec_rewrites = [
        (3, "actually our app makes daily document chores super easy so nobody needs to upload files to sketchy servers",
         "Rewrite paragraph 3 to sound formal and executive",
         "Our application streamlines daily document workflows while keeping sensitive files strictly on-device.",
         "Rewrote Paragraph 3 in concise executive prose without casual filler."),
        (3, "kind of everyone in engineering needs to rotate api secrets pretty often and never paste keys into public chats",
         "Make paragraph 3 formal and professional",
         "All engineering personnel must rotate API credentials regularly and never disclose secrets in public channels.",
         "Formalized Paragraph 3 policy language cleanly."),
        (3, "basically the local assistant crunches documents super quick and keeps private stuff off outside servers.",
         "Make paragraph 3 formal and remove all casual words",
         "Our local assistant processes documents rapidly while keeping confidential information strictly on-device.",
         "Rewrote Paragraph 3 cleanly without casual phrasing."),
        (3, "super quick updates let staff fix stuff way faster without bugging IT for random cloud tools.",
         "Rewrite paragraph 3 in executive tone",
         "Rapid local updates empower staff to resolve issues independently without relying on external cloud utilities.",
         "Refined Paragraph 3 into executive prose."),
    ]
    for p_idx, orig, instr, fixed, expl in exec_rewrites:
        ctx = f"File: policy.docx (type: docx)\n[P1 | Title]: Charter\n[P2 | Heading 1]: Overview\n[P{p_idx} | Normal]: {orig}"
        out.append(_msg(docx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{instr}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Remove casual filler and rewrite paragraph {p_idx} cleanly with edit_paragraph.",
            "actions": [{"op": "edit_paragraph", "paragraph_index": p_idx, "new_text": fixed}],
            "explanation": expl,
        }))

    section_updates = [
        ("Billing Terms", "Invoice total is $3,200 due Net-30.", "Annual fee is $3,900 billed semi-annually."),
        ("Support SLA", "Standard email support during business hours.", "Priority response within four hours guaranteed 24/7."),
        ("Audit Fees", "External review fee is $7,500 due Net-15.", "Annual audit fee is $8,400 due Net-45."),
        ("Retention", "Logs are retained for 30 days.", "Encrypted backups are retained offline for 90 days."),
    ]
    for h, old_c, new_c in section_updates:
        ctx = f"File: agreement.docx (type: docx)\n[P1 | Heading 1]: {h}\n[P2 | Normal]: {old_c}"
        out.append(_msg(docx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\nUpdate the {h} section content to '{new_c}'\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Update the '{h}' section body directly to the new content via edit_section.",
            "actions": [{"op": "edit_section", "heading": h, "content": new_c}],
            "explanation": f"Updated '{h}' section content.",
        }))

    for h_add, c_add in [
        ("Warranty", "Includes a 24-month hardware and software reliability guarantee."),
        ("Executive Sign-Off", "Director review is required prior to annual renewal."),
    ]:
        ctx = "File: charter.docx (type: docx)\n[P1 | Heading 1]: Scope\n[P2 | Normal]: Covers local workstations."
        out.append(_msg(docx_edit_sys, f"Document Context:\n{ctx}\n\nUser Edit Instruction:\nAdd a {h_add} section at the end stating {c_add}\n\nReturn ONLY the JSON object matching the schema.", {
            "reasoning": f"Append a new section '{h_add}' with exact body content.",
            "actions": [{"op": "add_section", "heading": h_add, "content": c_add}],
            "explanation": f"Added '{h_add}' section.",
        }))

    # Multi-action complex DOCX refactors + zero-filler executive rewrites
    ctx_complex_doc = (
        "File: contract.docx (type: docx)\n"
        "[P1 | Title]: Vendor Agreement\n"
        "[P2 | Heading 1]: Summary\n"
        "[P3 | Normal]: basically this software helps teams finish reports lots faster without weird cloud uploads and stuff.\n"
        "[P4 | Heading 1]: Pricing\n"
        "[P5 | Normal]: Annual subscription is $6,000 billed on Net-15 terms."
    )
    out.append(_msg(
        docx_edit_sys,
        f"Document Context:\n{ctx_complex_doc}\n\nUser Edit Instruction:\nRewrite paragraph 3 in crisp executive language without casual filler, update the Pricing section content to 'Annual subscription is $7,200 billed on Net-30 terms.', and add a Governance section at the end stating Quarterly security reviews are mandatory.\n\nReturn ONLY the JSON object matching the schema.",
        {
            "reasoning": "Execute three coordinated actions: remove casual filler from paragraph 3 via edit_paragraph, update Pricing via edit_section, and add Governance via add_section.",
            "actions": [
                {"op": "edit_paragraph", "paragraph_index": 3, "new_text": "This software accelerates team reporting workflows while keeping sensitive data strictly on-device."},
                {"op": "edit_section", "heading": "Pricing", "content": "Annual subscription is $7,200 billed on Net-30 terms."},
                {"op": "add_section", "heading": "Governance", "content": "Quarterly security reviews are mandatory."},
            ],
            "explanation": "Formalized Paragraph 3, updated Pricing, and added Governance section.",
        },
    ))
    out.append(_msg(
        docx_edit_sys,
        f"Document Context:\n{ctx_complex_doc}\n\nUser Edit Instruction:\nReplace '$6,000' with '$6,800', change 'Net-15' to 'Net-45', and append a paragraph saying Status: Approved Final.\n\nReturn ONLY the JSON object matching the schema.",
        {
            "reasoning": "Apply two replace_text edits and append the final status paragraph using content.",
            "actions": [
                {"op": "replace_text", "old_text": "$6,000", "new_text": "$6,800"},
                {"op": "replace_text", "old_text": "Net-15", "new_text": "Net-45"},
                {"op": "append_paragraph", "content": "Status: Approved Final."},
            ],
            "explanation": "Updated subscription pricing, payment terms, and appended final approval status.",
        },
    ))
    out.append(_msg(
        docx_edit_sys,
        f"Document Context:\n{ctx_complex_doc}\n\nUser Edit Instruction:\nReplace 'Net-15' with 'Net-60' and append a paragraph saying Reviewed by Legal Department.\n\nReturn ONLY the JSON object matching the schema.",
        {
            "reasoning": "Replace Net-15 via replace_text and append paragraph via append_paragraph with content key.",
            "actions": [
                {"op": "replace_text", "old_text": "Net-15", "new_text": "Net-60"},
                {"op": "append_paragraph", "content": "Reviewed by Legal Department."},
            ],
            "explanation": "Updated Net-60 payment terms and appended review line.",
        },
    ))
    return out


def _build_pdf_examples() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    _, pdf_edit_sys = agent_engine._schema_for_extension(".pdf")
    for old_t, new_t in [("ISO 27001", "SOC 2 Type II"), ("Confidential Draft", "Public Release"), ("v1.2", "v2.0"), ("Pending", "Approved")]:
        out.append(_msg(pdf_edit_sys, f'Document Context:\nFile: brief.pdf\n[Page 1]\n{old_t}\n\nUser Edit Instruction:\nReplace "{old_t}" with "{new_t}"', {
            "reasoning": f"Replace '{old_t}' on matching PDF page.",
            "actions": [{"op": "replace_text", "old_text": old_t, "new_text": new_t}],
            "explanation": f"Replaced '{old_t}' with '{new_t}' in PDF.",
        }))
    for pg, note in [(1, "Approved by CISO"), (2, "Verify Q4 numbers"), (3, "Final review complete")]:
        out.append(_msg(pdf_edit_sys, f'Document Context:\nFile: brief.pdf\n\nUser Edit Instruction:\nAdd a note on page {pg} saying "{note}"', {
            "reasoning": f"Add sticky note on page {pg}.",
            "actions": [{"op": "add_annotation", "page_number": pg, "note": note}],
            "explanation": f"Added note on page {pg}.",
        }))
    for h, c in [("Summary", "All compliance checks passed."), ("Addendum", "Updated terms effective immediately.")]:
        out.append(_msg(pdf_edit_sys, f'Document Context:\nFile: brief.pdf\n\nUser Edit Instruction:\nAppend a page titled "{h}" with content "{c}"', {
            "reasoning": f"Append new page '{h}'.",
            "actions": [{"op": "append_page", "heading": h, "content": c}],
            "explanation": f"Appended '{h}' page.",
        }))
    return out


def _build_computer_examples() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    comp_sys = (
        "You are MY AI's macOS Computer Automation Planner. Return ONLY compact valid JSON with "
        "`reasoning`, `steps` (using open_app, run_shell, run_python, applescript, file_op, mac_ui), and `explanation`."
    )
    for sk in command_trainer.SEED_SKILLS:
        trig = sk["trigger_phrase"]
        desc = sk.get("description", trig)
        out.append(_msg(comp_sys, f"Local Mac Environment:\nHome directory: /Users/user\n\nUser Request:\n{trig}\n\nReturn ONLY the JSON object.", {
            "reasoning": desc, "steps": sk["steps"], "explanation": desc,
        }))

    extras = [
        ("Write a python script at /tmp/hello.py that prints 42 and run it", "Save and run /tmp/hello.py.",
         [{"tool": "file_op", "sub_op": "write", "path": "/tmp/hello.py", "content": "print(42)\n"}, {"tool": "run_shell", "command": "python3 /tmp/hello.py"}], "Executed /tmp/hello.py."),
        ("Show my Mac's system uptime and load average", "Run uptime.",
         [{"tool": "run_shell", "command": "uptime"}], "Checked Mac uptime."),
        ("Check my active DNS server configuration on macOS", "Query scutil --dns.",
         [{"tool": "run_shell", "command": "scutil --dns | grep 'nameserver\\[' | head -n 6"}], "Checked active DNS servers."),
        ("Show current local date, time, and macOS timezone", "Run date and systemsetup timezone.",
         [{"tool": "run_shell", "command": "date && readlink /etc/localtime | sed 's|.*/zoneinfo/||'"}], "Checked current date and timezone."),
        ("List files on my Desktop", "Use file_op list on ~/Desktop.",
         [{"tool": "file_op", "sub_op": "list", "path": "~/Desktop"}], "Listed Desktop files."),
        ("List files in Documents", "Use file_op list on ~/Documents.",
         [{"tool": "file_op", "sub_op": "list", "path": "~/Documents"}], "Listed Documents folder."),
        ("Check my battery cycle count and condition", "Query SPPowerDataType.",
         [{"tool": "run_shell", "command": "system_profiler SPPowerDataType | grep -E 'Cycle Count|Condition|State of Charge'"}], "Checked battery health."),
    ]
    for u, rsn, steps, expl in extras:
        out.append(_msg(comp_sys, f"Local Mac Environment:\nHome directory: /Users/user\n\nUser Request:\n{u}\n\nReturn ONLY the JSON object.", {
            "reasoning": rsn, "steps": steps, "explanation": expl,
        }))

    for app in ["Calculator", "Notes", "Finder", "Calendar", "Reminders", "Safari", "Terminal", "Microsoft PowerPoint", "Microsoft Word", "Blender", "System Settings", "Activity Monitor", "Preview", "Disk Utility"]:
        out.append(_msg(comp_sys, f"User Request:\nOpen {app}", {
            "reasoning": f"Launch {app} via open_app.",
            "steps": [{"tool": "open_app", "app_name": app}],
            "explanation": f"Opened {app}.",
        }))

    shot_clipboard = [
        ("Take a screenshot and save it to ~/Desktop/capture.png", "Use macOS screencapture via run_shell.",
         [{"tool": "run_shell", "command": "screencapture -x ~/Desktop/capture.png"}], "Saved screenshot to ~/Desktop/capture.png."),
        ("Capture a screenshot to /tmp/screen.png", "Run screencapture -x via run_shell.",
         [{"tool": "run_shell", "command": "screencapture -x /tmp/screen.png"}], "Captured screenshot to /tmp/screen.png."),
        ("Copy 'Deploy verified OK' to clipboard", "Pipe text into pbcopy via run_shell.",
         [{"tool": "run_shell", "command": "printf %s 'Deploy verified OK' | pbcopy"}], "Copied text to clipboard."),
        ("Check free disk space with df -h", "Run df -h via run_shell.",
         [{"tool": "run_shell", "command": "df -h /"}], "Checked free disk space."),
    ]
    for u, rsn, steps, expl in shot_clipboard:
        out.append(_msg(comp_sys, f"User Request:\n{u}", {"reasoning": rsn, "steps": steps, "explanation": expl}))

    # Complex multi-step macOS automation chains (ONLY valid tools: run_shell, run_python, file_op, open_app, applescript)
    complex_chains = [
        ("Find all CSV files inside ~/Documents using shell", "Use run_shell with find command (never a separate find tool).",
         [{"tool": "run_shell", "command": "find ~/Documents -maxdepth 2 -type f -name '*.csv'"}],
         "Listed CSV files in ~/Documents."),
        ("Find all .py scripts inside ~/Desktop/Ai and count them", "Run find and wc -l via run_shell.",
         [{"tool": "run_shell", "command": "find ~/Desktop/Ai -maxdepth 2 -type f -name '*.py' | wc -l"}],
         "Counted Python files in ~/Desktop/Ai."),
        ("Write a Python script at /tmp/stats.py to compute mean and max of [14, 28, 35, 91], run it, and copy the result to clipboard",
         "Write script with file_op, execute with python3, and pipe output to pbcopy.",
         [
             {"tool": "file_op", "sub_op": "write", "path": "/tmp/stats.py", "content": "nums=[14,28,35,91]\nprint(f'mean={sum(nums)/len(nums):.2f},max={max(nums)}')\n"},
             {"tool": "run_shell", "command": "python3 /tmp/stats.py | tee /tmp/stats.out | pbcopy && cat /tmp/stats.out"},
         ],
         "Computed array stats and copied output to clipboard."),
        ("Check macOS version, chip, and free disk space, then save the report to ~/Desktop/mac_health.txt",
         "Combine sw_vers, sysctl, and df -h via run_shell and save report.",
         [
             {"tool": "run_shell", "command": "{ sw_vers; sysctl -n machdep.cpu.brand_string; df -h /; } > ~/Desktop/mac_health.txt && cat ~/Desktop/mac_health.txt"},
         ],
         "Saved system health report to ~/Desktop/mac_health.txt."),
        ("Count ERROR lines in /tmp/app.log with Python and save the count to /tmp/err_count.txt",
         "Use run_python to scan /tmp/app.log safely and write /tmp/err_count.txt.",
         [
             {"tool": "run_python", "code": "import os\np='/tmp/app.log'\ncnt=sum(1 for l in open(p) if 'ERROR' in l) if os.path.exists(p) else 0\nopen('/tmp/err_count.txt','w').write(str(cnt))\nprint('ERROR_COUNT:', cnt)"},
         ],
         "Counted ERROR lines and saved result to /tmp/err_count.txt."),
        ("Summarize JSON file /tmp/metrics.json using Python and copy summary to clipboard",
         "Inspect JSON keys/values with python3 and copy to pbcopy via run_shell.",
         [
             {"tool": "run_shell", "command": "python3 -c \"import json; d=json.load(open('/tmp/metrics.json')); s=f'keys={len(d)}'; print(s)\" | pbcopy"},
         ],
         "Summarized /tmp/metrics.json and copied summary to clipboard."),
        ("Create a zip archive of ~/Desktop/notes_folder at ~/Desktop/notes_backup.zip and print its size",
         "Use zip -r and ls -lh via run_shell.",
         [{"tool": "run_shell", "command": "zip -rq ~/Desktop/notes_backup.zip ~/Desktop/notes_folder && ls -lh ~/Desktop/notes_backup.zip"}],
         "Created notes_backup.zip and verified archive size."),
        ("Take a silent screenshot to /tmp/preview_shot.png and inspect its pixel dimensions",
         "Use screencapture -x and sips via run_shell (valid tool).",
         [{"tool": "run_shell", "command": "screencapture -x /tmp/preview_shot.png && sips -g pixelWidth -g pixelHeight /tmp/preview_shot.png"}],
         "Captured silent screenshot and inspected dimensions."),
        ("Find all markdown files in ~/Documents via shell",
         "Always use tool='run_shell' with find (never tool='find').",
         [{"tool": "run_shell", "command": "find ~/Documents -maxdepth 2 -type f -name '*.md'"}],
         "Found markdown files in ~/Documents."),
        ("Find all PDF files in ~/Desktop via shell",
         "Use tool='run_shell' with find command.",
         [{"tool": "run_shell", "command": "find ~/Desktop -maxdepth 2 -type f -name '*.pdf'"}],
         "Listed PDF files in ~/Desktop."),
        ("Capture a silent screenshot to ~/Desktop/snapshot.png",
         "Use tool='run_shell' with screencapture -x (never tool='mac_ui' or tool='screencapture').",
         [{"tool": "run_shell", "command": "screencapture -x ~/Desktop/snapshot.png"}],
         "Saved silent screenshot to ~/Desktop/snapshot.png."),
        ("Write a Python script at /tmp/fib.py printing the first 8 Fibonacci numbers and run it",
         "Use file_op write then run_shell python3.",
         [
             {"tool": "file_op", "sub_op": "write", "path": "/tmp/fib.py", "content": "a,b=0,1\nout=[]\nfor _ in range(8):\n out.append(a); a,b=b,a+b\nprint(out)\n"},
             {"tool": "run_shell", "command": "python3 /tmp/fib.py"},
         ],
         "Wrote and ran /tmp/fib.py."),
        ("Run Python to compute sum and average of [10, 20, 30, 40] and copy result to clipboard",
         "Execute inline python3 and pipe output into pbcopy via run_shell.",
         [{"tool": "run_shell", "command": "python3 -c \"nums=[10,20,30,40]; print(f'sum={sum(nums)}, avg={sum(nums)/len(nums)}')\" | pbcopy"}],
         "Computed summary in Python and copied to clipboard."),
        ("Check free disk space and active user via shell",
         "Use tool='run_shell' (never 'name' key).",
         [{"tool": "run_shell", "command": "whoami && df -h /"}],
         "Checked current user and disk space."),
        ("Open Finder app on macOS",
         "Use tool='open_app' with app_name='Finder'.",
         [{"tool": "open_app", "app_name": "Finder"}],
         "Opened Finder."),
        ("Open System Settings app",
         "Use tool='open_app' with app_name='System Settings'.",
         [{"tool": "open_app", "app_name": "System Settings"}],
         "Opened System Settings."),
    ]
    for u, rsn, steps, expl in complex_chains:
        out.append(_msg(comp_sys, f"Local Mac Environment:\nHome directory: /Users/user\n\nUser Request:\n{u}\n\nReturn ONLY the JSON object.", {
            "reasoning": rsn, "steps": steps, "explanation": expl,
        }))
    return out


def _build_math_examples(rng: random.Random) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    items = [("notebooks", "pens"), ("shirts", "ties"), ("coffees", "muffins"), ("licenses", "add-ons"), ("boxes", "rolls")]

    for _ in range(70):
        i1, i2 = rng.choice(items)
        q1, p1 = rng.randint(5, 50), rng.randint(4, 30)
        q2, p2 = rng.randint(3, 35), rng.randint(2, 18)
        disc = rng.choice([5, 10, 15, 20, 25, 30])
        code = f"print(round(({q1} * {p1} + {q2} * {p2}) * {1 - disc / 100.0:.2f}, 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if not ok:
            continue
        user_q = f"A store sells {q1} {i1} at ${p1} each and {q2} {i2} at ${p2} each, then gives a {disc}% discount on the total. What is the exact final price?"
        out.append(_msg(MATH_SYS, user_q, {
            "reasoning": f"Compute ({q1}*{p1} + {q2}*{p2}) * {1 - disc/100:.2f} in Python -> {res}.",
            "python_code": code,
        }))

    for _ in range(50):
        r1, d1 = rng.randint(8, 35), rng.randint(3, 18)
        r2, d2 = rng.randint(6, 40), rng.randint(2, 14)
        code = f"print({r1} * {d1} + {r2} * {d2})"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if not ok:
            continue
        user_q = f"If a team completes {r1} tasks per day for {d1} days and {r2} tasks per day for {d2} days, what is the total number of tasks?"
        out.append(_msg(MATH_SYS, user_q, {
            "reasoning": f"Sum {r1}*{d1} + {r2}*{d2} = {res}.",
            "python_code": code,
        }))

    for _ in range(40):
        principal = rng.choice([1000, 2500, 5000, 8000, 12000])
        rate = rng.choice([4, 5, 6, 7, 8, 10])
        years = rng.randint(2, 8)
        code = f"print(round({principal} * (1 + {rate}/100.0) ** {years}, 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if not ok:
            continue
        out.append(_msg(MATH_SYS, f"What is the final value of ${principal} invested at {rate}% annual compound interest for {years} years?", {
            "reasoning": f"Compound formula P*(1+r)^t gives {res}.",
            "python_code": code,
        }))

    # Parenthesized average speed across 2 segments: (d1 + d2) / (t1 + t2)
    for d1, t1, d2, t2 in [
        (120, 2.0, 180, 3.0), (105, 1.5, 135, 2.5), (80, 1.0, 160, 3.0),
        (150, 2.0, 210, 4.0), (75, 1.5, 165, 2.5), (110, 2.0, 130, 2.0),
    ]:
        code = f"print(round(({d1} + {d2}) / ({t1} + {t2}), 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"A vehicle travels {d1} km in {t1} hours and then {d2} km in {t2} hours. What is its average speed in km/h?", {
                "reasoning": f"Divide total distance ({d1} + {d2}) by total time ({t1} + {t2}) -> {res}.",
                "python_code": code,
            }))

    # Positive unit profit: qty * (sell - cost)
    for qty, cost, sell in [(28, 14, 23), (42, 11, 19), (16, 25, 39), (50, 9, 15), (30, 16, 24), (18, 22, 35)]:
        code = f"print(round({qty} * ({sell} - {cost}), 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"A store buys {qty} items for ${cost} each and sells all of them for ${sell} each. What is the total profit?", {
                "reasoning": f"Profit is quantity * (sell_price - cost_price) = {qty} * ({sell} - {cost}) = {res}.",
                "python_code": code,
            }))

    # Chained discount + sales tax: price * (1 - d/100) * (1 + t/100)
    for price, disc, tax in [(1500, 20, 6), (2200, 15, 8), (800, 10, 7), (3200, 25, 5)]:
        code = f"print(round({price} * (1 - {disc}/100.0) * (1 + {tax}/100.0), 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"An item costs ${price} before a {disc}% discount, plus {tax}% sales tax on the discounted price. What is the final cost?", {
                "reasoning": f"Multiply discounted total {price}*(1-{disc}/100) by (1+{tax}/100) -> {res}.",
                "python_code": code,
            }))

    # 3-leg average speed: (d1 + d2 + d3) / (t1 + t2 + t3)
    for d1, t1, d2, t2, d3, t3 in [
        (50, 1.0, 120, 2.0, 90, 1.5),
        (80, 1.0, 100, 2.0, 140, 2.0),
        (70, 1.5, 110, 2.0, 60, 1.5),
        (100, 2.0, 150, 2.5, 50, 1.5),
    ]:
        code = f"print(round(({d1} + {d2} + {d3}) / ({t1} + {t2} + {t3}), 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"A train travels {d1} km in {t1} hours, then {d2} km in {t2} hours, and finally {d3} km in {t3} hours. What is its average speed in km/h (rounded to 2 decimals)?", {
                "reasoning": f"Total distance = ({d1}+{d2}+{d3}), total time = ({t1}+{t2}+{t3}). Divide total distance by total time -> {res}.",
                "python_code": code,
            }))

    # Break-even units: math.ceil(fixed / (price - unit_cost))
    for fixed, ucost, price in [(12000, 15, 40), (18500, 22, 55), (9600, 12, 30), (25000, 30, 75)]:
        code = f"import math; print(math.ceil({fixed} / ({price} - {ucost})))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"A workshop has fixed costs of ${fixed}, a unit cost of ${ucost}, and sells each unit for ${price}. How many whole units must be sold to break even?", {
                "reasoning": f"Contribution margin is ({price} - {ucost}). Divide fixed cost {fixed} by margin and round up with math.ceil -> {res}.",
                "python_code": code,
            }))

    # Sequential percentage discounts + tax + shipping
    for base, d1, d2, tax, ship in [(2000, 10, 5, 8, 20), (1600, 20, 10, 6, 15), (2500, 15, 5, 7, 30), (1200, 10, 10, 5, 18)]:
        code = f"print(round({base} * (1 - {d1}/100.0) * (1 - {d2}/100.0) * (1 + {tax}/100.0) + {ship}, 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"An order of ${base} gets a {d1}% discount, then an additional {d2}% coupon discount, then {tax}% tax on the discounted amount, plus ${ship} flat shipping. What is the final total?", {
                "reasoning": f"Apply sequential discounts, tax, then add ${ship} shipping -> {res}.",
                "python_code": code,
            }))

    # Weighted average & multi-year growth with withdrawal
    for w1, s1, w2, s2, w3, s3 in [(0.25, 80, 0.50, 92, 0.25, 84), (0.20, 75, 0.35, 88, 0.45, 94)]:
        code = f"print(round({w1} * {s1} + {w2} * {s2} + {w3} * {s3}, 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"Compute the weighted score with weights {w1}, {w2}, {w3} for scores {s1}, {s2}, {s3}.", {
                "reasoning": f"Sum weighted terms {w1}*{s1} + {w2}*{s2} + {w3}*{s3} -> {res}.",
                "python_code": code,
            }))
    for cap, g, w in [(8000, 10, 1000), (12000, 8, 2000), (15000, 12, 2500), (9000, 5, 1200), (20000, 6, 3000)]:
        code = f"print(round(({cap} * (1 + {g}/100.0) - {w}) * (1 + {g}/100.0), 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"An account starts with ${cap}, grows {g}% in year 1, has ${w} withdrawn at the end of year 1, and grows {g}% again in year 2. What is the final balance?", {
                "reasoning": f"Compute balance after year 1 growth minus withdrawal, then apply year 2 growth -> {res}.",
                "python_code": code,
            }))

    # Extra sharp multi-step math reinforcement
    extra_speeds = [(90, 1.5, 120, 2.5, 150, 2.0), (45, 0.5, 135, 2.0, 90, 1.5)]
    for d1, t1, d2, t2, d3, t3 in extra_speeds:
        code = f"print(round(({d1} + {d2} + {d3}) / ({t1} + {t2} + {t3}), 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"A courier drives {d1} km in {t1} hours, {d2} km in {t2} hours, and {d3} km in {t3} hours. What is the overall average speed in km/h?", {
                "reasoning": f"Average speed = ({d1}+{d2}+{d3})/({t1}+{t2}+{t3}) -> {res}.",
                "python_code": code,
            }))
    for fixed, ucost, price in [(16000, 20, 52), (21000, 25, 60)]:
        code = f"import math; print(math.ceil({fixed} / ({price} - {ucost})))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"Fixed costs are ${fixed}, unit cost is ${ucost}, and unit selling price is ${price}. How many whole units break even?", {
                "reasoning": f"Use math.ceil({fixed}/({price}-{ucost})) -> {res}.",
                "python_code": code,
            }))
    for base, d1, d2, tax, ship in [(1400, 15, 5, 7, 22), (3000, 20, 10, 8, 35)]:
        code = f"print(round({base} * (1 - {d1}/100.0) * (1 - {d2}/100.0) * (1 + {tax}/100.0) + {ship}, 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"A ${base} order gets {d1}% off, then {d2}% off, then {tax}% sales tax, plus ${ship} shipping. What is the exact final price?", {
                "reasoning": f"Apply {d1}% and {d2}% discounts, then {tax}% tax, then +${ship} shipping -> {res}.",
                "python_code": code,
            }))
    for w1, s1, w2, s2, w3, s3 in [(0.40, 85, 0.35, 92, 0.25, 78), (0.30, 80, 0.40, 95, 0.30, 82)]:
        code = f"print(round({w1} * {s1} + {w2} * {s2} + {w3} * {s3}, 2))"
        ok, res = agent_engine._safe_eval_python_verification(code)
        if ok:
            out.append(_msg(MATH_SYS, f"Find the weighted average for weights {w1}, {w2}, {w3} and scores {s1}, {s2}, {s3}.", {
                "reasoning": f"Weighted sum = {w1}*{s1} + {w2}*{s2} + {w3}*{s3} -> {res}.",
                "python_code": code,
            }))

    return out


def _build_blender_examples() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    bl_sys = (
        "You are a 3D technical artist for Blender 5.3. Return compact JSON with `clear_first`, "
        "`objects` (plane, box, cylinder, hollow_cylinder, tapered_cylinder, sphere, cone, torus, handle_arc centered at X=0,Y=0 on Z>=0), and `explanation`."
    )
    scenes = [
        ("Build a glossy red ceramic coffee mug with a handle", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "TableSurface", "loc": [0, 0, 0], "size": 8.0, "color": [0.35, 0.2, 0.1], "roughness": 0.45},
                {"kind": "hollow_cylinder", "name": "MugBody", "loc": [0, 0, 0.46], "radius": 0.4, "depth": 0.92, "wall_thickness": 0.05, "color": [0.76, 0.04, 0.04], "roughness": 0.1, "smooth": True},
                {"kind": "handle_arc", "name": "MugHandle", "loc": [0.38, 0, 0.46], "radius": 0.26, "minor_radius": 0.05, "arc_deg": 190, "color": [0.76, 0.04, 0.04], "roughness": 0.1, "smooth": True},
            ],
            "explanation": "Built a glossy red ceramic mug with an attached C-handle.",
        }),
        ("Build a modern bookshelf in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "Floor", "loc": [0, 0, 0], "size": 10.0, "color": [0.25, 0.24, 0.22], "roughness": 0.6},
                {"kind": "box", "name": "LeftSide", "loc": [-0.9, 0, 1.2], "scale": [0.08, 0.5, 2.4], "color": [0.38, 0.22, 0.11], "bevel": True},
                {"kind": "box", "name": "RightSide", "loc": [0.9, 0, 1.2], "scale": [0.08, 0.5, 2.4], "color": [0.38, 0.22, 0.11], "bevel": True},
                {"kind": "box", "name": "ShelfMid", "loc": [0, 0, 1.2], "scale": [1.8, 0.48, 0.06], "color": [0.42, 0.25, 0.13]},
            ],
            "explanation": "Built a wooden modern bookshelf grounded on Z=0.",
        }),
        ("Build a metallic rocket on a launchpad in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "LaunchPad", "loc": [0, 0, 0], "size": 10.0, "color": [0.22, 0.23, 0.25], "roughness": 0.75},
                {"kind": "cylinder", "name": "RocketBody", "loc": [0, 0, 1.6], "radius": 0.42, "depth": 2.4, "color": [0.88, 0.89, 0.92], "metallic": 0.8, "roughness": 0.22, "smooth": True},
                {"kind": "cone", "name": "NoseCone", "loc": [0, 0, 3.25], "radius": 0.42, "radius2": 0.0, "depth": 0.95, "color": [0.78, 0.08, 0.08], "smooth": True},
            ],
            "explanation": "Built a metallic rocket with nose cone centered on a launchpad.",
        }),
    ]
    for prompt, plan in scenes:
        for prefix in ("", "Please "):
            u = f"Current Blender Scene Objects: []\n\nUser Request: {prefix}{prompt}\n\nDecompose this 3D scene into structured JSON primitive `objects` centered at (0, 0, Z>=0)."
            out.append(_msg(bl_sys, u, plan))

    # Expanded Blender 5.3 runtime prompt scenes aligned with agent_engine.BLENDER_SYSTEM_PROMPT
    rt_bl_sys = agent_engine.BLENDER_SYSTEM_PROMPT
    studio_scenes = [
        ("Build a crimson sports car on a studio floor in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "StudioFloor", "loc": [0, 0, 0], "size": 10.0, "color": [0.18, 0.19, 0.21], "roughness": 0.7},
                {"kind": "box", "name": "CarChassis", "loc": [0, 0, 0.42], "scale": [1.8, 4.1, 0.48], "color": [0.68, 0.04, 0.06], "bevel": True},
                {"kind": "box", "name": "GlassCabin", "loc": [0, -0.15, 0.85], "scale": [1.35, 1.8, 0.44], "color": [0.08, 0.11, 0.14], "bevel": True},
                {"kind": "cylinder", "name": "WheelFL", "loc": [-0.88, 1.35, 0.34], "radius": 0.34, "depth": 0.24, "rot_deg": [0, 90, 0], "color": [0.08, 0.08, 0.09], "smooth": True},
                {"kind": "cylinder", "name": "WheelFR", "loc": [0.88, 1.35, 0.34], "radius": 0.34, "depth": 0.24, "rot_deg": [0, 90, 0], "color": [0.08, 0.08, 0.09], "smooth": True},
                {"kind": "cylinder", "name": "WheelRL", "loc": [-0.88, -1.35, 0.36], "radius": 0.36, "depth": 0.28, "rot_deg": [0, 90, 0], "color": [0.08, 0.08, 0.09], "smooth": True},
                {"kind": "cylinder", "name": "WheelRR", "loc": [0.88, -1.35, 0.36], "radius": 0.36, "depth": 0.28, "rot_deg": [0, 90, 0], "color": [0.08, 0.08, 0.09], "smooth": True},
            ],
            "explanation": "Built a crimson sports car chassis, glass cabin, and four grounded wheels.",
        }),
        ("Build an antique brass hourglass on a walnut pedestal in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "Desk", "loc": [0, 0, 0], "size": 8.0, "color": [0.16, 0.11, 0.08], "roughness": 0.55},
                {"kind": "box", "name": "WalnutPedestal", "loc": [0, 0, 0.12], "scale": [1.1, 1.1, 0.24], "color": [0.22, 0.12, 0.07], "bevel": True},
                {"kind": "cylinder", "name": "BrassBasePlate", "loc": [0, 0, 0.28], "radius": 0.42, "depth": 0.08, "color": [0.76, 0.58, 0.24], "smooth": True},
                {"kind": "tapered_cylinder", "name": "LowerBulb", "loc": [0, 0, 0.6], "radius": 0.3, "radius_top": 0.06, "depth": 0.56, "color": [0.86, 0.92, 0.96], "smooth": True},
                {"kind": "tapered_cylinder", "name": "UpperBulb", "loc": [0, 0, 1.16], "radius": 0.06, "radius_top": 0.3, "depth": 0.56, "color": [0.86, 0.92, 0.96], "smooth": True},
                {"kind": "cylinder", "name": "BrassTopCap", "loc": [0, 0, 1.48], "radius": 0.42, "depth": 0.08, "color": [0.76, 0.58, 0.24], "smooth": True},
            ],
            "explanation": "Built an antique brass hourglass centered on a dark walnut pedestal.",
        }),
        ("Build a vintage rangefinder camera with glass lens in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "StudioSurface", "loc": [0, 0, 0], "size": 8.0, "color": [0.22, 0.21, 0.2], "roughness": 0.65},
                {"kind": "box", "name": "CameraBody", "loc": [0, 0, 0.52], "scale": [1.45, 0.52, 0.88], "color": [0.12, 0.12, 0.13], "bevel": True},
                {"kind": "box", "name": "SilverTopPlate", "loc": [0, 0, 1.02], "scale": [1.45, 0.52, 0.16], "color": [0.78, 0.79, 0.81], "bevel": True},
                {"kind": "cylinder", "name": "LensBarrel", "loc": [0, -0.44, 0.52], "radius": 0.32, "depth": 0.36, "rot_deg": [90, 0, 0], "color": [0.18, 0.18, 0.2], "smooth": True},
                {"kind": "cylinder", "name": "GlassOptic", "loc": [0, -0.63, 0.52], "radius": 0.26, "depth": 0.04, "rot_deg": [90, 0, 0], "color": [0.12, 0.26, 0.38], "smooth": True},
                {"kind": "cylinder", "name": "ShutterDial", "loc": [0.46, 0, 1.15], "radius": 0.11, "depth": 0.1, "color": [0.8, 0.8, 0.82], "smooth": True},
            ],
            "explanation": "Built a vintage rangefinder camera with silver top plate and lens barrel.",
        }),
        ("Build a stainless steel espresso machine on a walnut counter in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "WalnutCounter", "loc": [0, 0, 0], "size": 8.0, "color": [0.24, 0.14, 0.08], "roughness": 0.48},
                {"kind": "box", "name": "DripTray", "loc": [0, -0.35, 0.08], "scale": [1.1, 0.55, 0.16], "color": [0.75, 0.77, 0.8], "bevel": True},
                {"kind": "box", "name": "MachineTower", "loc": [0, 0.15, 0.85], "scale": [1.1, 0.9, 1.7], "color": [0.82, 0.84, 0.86], "bevel": True},
                {"kind": "cylinder", "name": "GroupHead", "loc": [0, -0.38, 1.08], "radius": 0.2, "depth": 0.28, "color": [0.78, 0.8, 0.82], "smooth": True},
                {"kind": "hollow_cylinder", "name": "EspressoCup", "loc": [0, -0.38, 0.34], "radius": 0.16, "depth": 0.36, "wall_thickness": 0.03, "color": [0.95, 0.94, 0.9], "smooth": True},
            ],
            "explanation": "Built a stainless steel espresso machine and ceramic cup on a walnut counter.",
        }),
        ("Build a coastal striped lighthouse with glowing beacon in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "CoastalRock", "loc": [0, 0, 0], "size": 10.0, "color": [0.26, 0.25, 0.23], "roughness": 0.85},
                {"kind": "tapered_cylinder", "name": "TowerLower", "loc": [0, 0, 0.9], "radius": 0.8, "radius_top": 0.62, "depth": 1.8, "color": [0.92, 0.92, 0.9], "smooth": True},
                {"kind": "tapered_cylinder", "name": "TowerStripe", "loc": [0, 0, 2.25], "radius": 0.62, "radius_top": 0.52, "depth": 0.9, "color": [0.76, 0.09, 0.08], "smooth": True},
                {"kind": "cylinder", "name": "GalleryDeck", "loc": [0, 0, 2.78], "radius": 0.66, "depth": 0.16, "color": [0.16, 0.17, 0.19], "smooth": True},
                {"kind": "hollow_cylinder", "name": "LanternRoom", "loc": [0, 0, 3.16], "radius": 0.42, "depth": 0.6, "wall_thickness": 0.04, "color": [0.88, 0.94, 0.98], "smooth": True},
                {"kind": "cone", "name": "BeaconRoof", "loc": [0, 0, 3.71], "radius": 0.48, "radius2": 0.0, "depth": 0.5, "color": [0.15, 0.16, 0.18], "smooth": True},
            ],
            "explanation": "Built a coastal red-and-white striped lighthouse with lantern room.",
        }),
        ("Build a polished brass telescope on a wooden tripod in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "Floor", "loc": [0, 0, 0], "size": 8.0, "color": [0.22, 0.2, 0.18], "roughness": 0.6},
                {"kind": "cylinder", "name": "TripodLeg1", "loc": [0.35, -0.25, 0.72], "radius": 0.04, "depth": 1.5, "rot_deg": [-15, -20, 0], "color": [0.28, 0.15, 0.08], "smooth": True},
                {"kind": "cylinder", "name": "TripodLeg2", "loc": [-0.35, -0.25, 0.72], "radius": 0.04, "depth": 1.5, "rot_deg": [-15, 20, 0], "color": [0.28, 0.15, 0.08], "smooth": True},
                {"kind": "cylinder", "name": "TripodLeg3", "loc": [0, 0.4, 0.72], "radius": 0.04, "depth": 1.5, "rot_deg": [20, 0, 0], "color": [0.28, 0.15, 0.08], "smooth": True},
                {"kind": "cylinder", "name": "TripodHub", "loc": [0, 0, 1.44], "radius": 0.12, "depth": 0.14, "color": [0.76, 0.58, 0.22], "smooth": True},
                {"kind": "tapered_cylinder", "name": "OpticalTube", "loc": [0, -0.1, 1.62], "radius": 0.16, "radius_top": 0.11, "depth": 1.35, "rot_deg": [70, 0, 0], "color": [0.8, 0.62, 0.24], "smooth": True},
            ],
            "explanation": "Built a polished brass refractor telescope mounted on a wooden tripod.",
        }),
        ("Build a glazed ceramic fluted vase on a wood table in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "WoodTable", "loc": [0, 0, 0], "size": 8.0, "color": [0.32, 0.2, 0.11], "roughness": 0.5},
                {"kind": "cylinder", "name": "VaseFoot", "loc": [0, 0, 0.06], "radius": 0.28, "depth": 0.12, "color": [0.16, 0.42, 0.48], "smooth": True},
                {"kind": "sphere", "name": "VaseBelly", "loc": [0, 0, 0.52], "radius": 0.44, "scale": [1.0, 1.0, 1.15], "color": [0.16, 0.42, 0.48], "smooth": True},
                {"kind": "hollow_cylinder", "name": "VaseNeck", "loc": [0, 0, 1.02], "radius": 0.22, "depth": 0.45, "wall_thickness": 0.03, "color": [0.18, 0.46, 0.52], "smooth": True},
            ],
            "explanation": "Built a glazed teal ceramic vase grounded cleanly on a wood table.",
        }),
        ("Build a sleek desk lamp next to an open laptop in Blender", {
            "clear_first": True,
            "objects": [
                {"kind": "plane", "name": "DeskTop", "loc": [0, 0, 0], "size": 8.0, "color": [0.28, 0.2, 0.13], "roughness": 0.55},
                {"kind": "box", "name": "LaptopBase", "loc": [-0.55, 0, 0.03], "scale": [0.9, 0.65, 0.06], "color": [0.76, 0.78, 0.81], "bevel": True},
                {"kind": "box", "name": "LaptopScreen", "loc": [-0.55, 0.32, 0.34], "scale": [0.9, 0.04, 0.62], "rot_deg": [-15, 0, 0], "color": [0.15, 0.17, 0.2], "bevel": True},
                {"kind": "cylinder", "name": "LampBase", "loc": [0.65, 0, 0.05], "radius": 0.24, "depth": 0.1, "color": [0.14, 0.28, 0.62], "smooth": True},
                {"kind": "cylinder", "name": "LampStem", "loc": [0.65, 0, 0.55], "radius": 0.035, "depth": 0.9, "color": [0.78, 0.79, 0.82], "smooth": True},
                {"kind": "cone", "name": "LampShade", "loc": [0.48, 0, 1.02], "radius": 0.24, "radius2": 0.08, "depth": 0.32, "rot_deg": [0, 25, 0], "color": [0.14, 0.28, 0.62], "smooth": True},
            ],
            "explanation": "Built a silver laptop and articulated blue desk lamp on a wooden desk.",
        }),
    ]
    for prompt, plan in studio_scenes:
        u = (
            f"Current Blender Scene Objects: []\n\nUser Request: {prompt}\n\n"
            "Decompose this 3D scene into structured JSON primitive `objects` centered at (0, 0, Z>=0). "
            "Return compact single-line JSON (no extra whitespace) with 5 to 8 well-proportioned objects."
        )
        out.append(_msg(rt_bl_sys, u, plan))

    # Iterative "work on top of existing scene" examples (clear_first: false)
    iterative_scenes = [
        ('[{"name":"CarChassis","loc":[0,0,0.42],"size":[1.8,4.1,0.48]}]',
         "Work on top of the existing car and add a matte carbon rear spoiler",
         {"clear_first": False, "objects": [
             {"kind": "box", "name": "SpoilerStrutL", "loc": [-0.55, -1.78, 0.78], "scale": [0.06, 0.14, 0.24], "color": [0.08, 0.08, 0.09], "bevel": True},
             {"kind": "box", "name": "SpoilerStrutR", "loc": [0.55, -1.78, 0.78], "scale": [0.06, 0.14, 0.24], "color": [0.08, 0.08, 0.09], "bevel": True},
             {"kind": "box", "name": "SpoilerWing", "loc": [0, -1.82, 0.92], "scale": [1.65, 0.34, 0.05], "rot_deg": [-10, 0, 0], "color": [0.1, 0.1, 0.11], "bevel": True},
         ], "explanation": "Added twin struts and angled rear spoiler wing without clearing the existing car."}),
        ('[{"name":"MugBody","loc":[0,0,0.46],"size":[0.8,0.8,0.92]}]',
         "Work on top of this coffee mug and add a wooden coaster underneath and a brass spoon resting beside it",
         {"clear_first": False, "objects": [
             {"kind": "cylinder", "name": "CorkCoaster", "loc": [0, 0, 0.02], "radius": 0.56, "depth": 0.04, "color": [0.48, 0.3, 0.14], "smooth": True},
             {"kind": "cylinder", "name": "BrassSpoonHandle", "loc": [0.68, 0, 0.03], "radius": 0.03, "depth": 0.72, "rot_deg": [90, 0, 12], "color": [0.78, 0.6, 0.24], "smooth": True},
         ], "explanation": "Added coaster and brass spoon alongside the existing mug."}),
        ('[{"name":"DeskTop","loc":[0,0,0],"size":[8,8,0.05]}]',
         "Add a stack of three colorful hardcover books on the desk without clearing it",
         {"clear_first": False, "objects": [
             {"kind": "box", "name": "BookBottom", "loc": [0, 0, 0.06], "scale": [0.7, 0.95, 0.12], "color": [0.14, 0.26, 0.54], "bevel": True},
             {"kind": "box", "name": "BookMiddle", "loc": [0.02, -0.01, 0.17], "scale": [0.66, 0.9, 0.1], "rot_deg": [0, 0, 6], "color": [0.65, 0.14, 0.12], "bevel": True},
             {"kind": "box", "name": "BookTop", "loc": [-0.01, 0.02, 0.27], "scale": [0.62, 0.85, 0.1], "rot_deg": [0, 0, -5], "color": [0.16, 0.45, 0.26], "bevel": True},
         ], "explanation": "Added three stacked hardcover books on top of the existing desk."}),
        ('[{"name":"Pedestal","loc":[0,0,0.15],"size":[1.2,1.2,0.3]}]',
         "Add a golden trophy chalice centered on top of the pedestal",
         {"clear_first": False, "objects": [
             {"kind": "tapered_cylinder", "name": "TrophyStem", "loc": [0, 0, 0.45], "radius": 0.14, "radius_top": 0.06, "depth": 0.3, "color": [0.85, 0.66, 0.2], "smooth": True},
             {"kind": "tapered_cylinder", "name": "TrophyCup", "loc": [0, 0, 0.8], "radius": 0.1, "radius_top": 0.28, "depth": 0.4, "color": [0.88, 0.7, 0.22], "smooth": True},
         ], "explanation": "Placed a golden trophy chalice atop the existing pedestal."}),
    ]
    for sc_json, prompt, plan in iterative_scenes:
        u = (
            f"Current Blender Scene Objects: {sc_json}\n\nUser Request: {prompt}\n\n"
            "Decompose this 3D scene into structured JSON primitive `objects` centered at (0, 0, Z>=0). "
            "Return compact single-line JSON (no extra whitespace) with well-proportioned objects."
        )
        out.append(_msg(rt_bl_sys, u, plan))
    return out


def _build_everyday_normal_chat_examples() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    gen_sys = agent_engine.GENERAL_ASSISTANT_SYSTEM

    # Diverse everyday normal tasks — every single pair unique!
    qa = [
        ("What is the capital of France? One word.", "Paris"),
        ("What is the capital of Japan? One word.", "Tokyo"),
        ("Name the largest planet in our solar system.", "Jupiter."),
        ("Explain what LoRA fine-tuning is in two crisp sentences.", "LoRA trains small low-rank adapter matrices inside a frozen base model instead of updating all weights, cutting GPU memory drastically. Once trained, the adapters merge cleanly into the base model for fast offline use."),
        ("Write a short polite email rescheduling tomorrow's 2 PM meeting to Thursday at 3 PM.", "Subject: Rescheduling Tomorrow's 2:00 PM Meeting\n\nHi team,\n\nCould we move tomorrow's 2:00 PM sync to Thursday at 3:00 PM? Please let me know if that time works for everyone.\n\nThanks,\n[Your Name]"),
        ("Write a quick thank-you note to a colleague for helping debug a release.", "Hi [Name],\n\nThanks so much for jumping in to help debug the release today—your help got us unstuck right on time. Really appreciate it!\n\nBest,\n[Your Name]"),
        ("Summarize this in one sentence: Local AI models run directly on your laptop GPU, ensuring private data never leaves your device while eliminating cloud API fees.", "Running AI models locally on your laptop GPU keeps your data private and eliminates cloud API costs."),
        ("Fix the grammar in this sentence: Me and him goes to the office yesterday for finish the report.", "He and I went to the office yesterday to finish the report."),
        ("Make this sentence shorter and clearer: Due to the fact that it was raining heavily outside, we made the decision to postpone the outdoor event.", "Because of heavy rain, we postponed the outdoor event."),
        ("Rewrite this to sound more professional: Hey, the slides aren't done yet, gonna send them sometime tomorrow morning maybe.", "Hello, the presentation is currently being finalized, and I will share the completed slides tomorrow morning."),
        ("Give 3 catchy title ideas for a presentation on clean solar energy.", "1. **Powering Tomorrow with Solar**\n2. **Clean Energy, Lower Costs**\n3. **The Solar Transition at Scale**"),
        ("Write a Python function to reverse words in a sentence.", "```python\ndef reverse_words(text: str) -> str:\n    return \" \".join(text.split()[::-1])\n```"),
        ("What documents do I have open right now?", "No documents were attached or requested yet. Name a file or open a PowerPoint/Word file anytime you want me to read or edit it."),
        ("What does my contract say?", "No contract file is loaded right now—attach the file in the sidebar or share its path so I can read it on demand."),
        ("How do I stop MY AI if it is taking too long?", "Click the red **Stop** button in the composer or press **Esc** to immediately cancel the active process."),
        ("Give me a 3-point checklist before giving a PowerPoint presentation.", "1. **Trim slides** to 1 clear idea and 3–4 short bullets each.\n2. **Test display & audio** in presenter view beforehand.\n3. **Verify numbers & dates** on every chart and table."),
        ("Draft a 2-sentence Slack update saying the v2 build passed all tests.", "Quick update: the v2 offline build passed all 40 verification tests under our latency target and is ready for review."),
        ("What is the difference between RAM and storage on a Mac?", "**RAM (Unified Memory)** holds active apps and models currently running for instant access, while **SSD storage** permanently saves your files and apps when powered off."),
        ("Write a Python function `binary_search(nums, target)` that returns the index of target or -1 if missing.",
         "```python\ndef binary_search(nums: list, target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("Write a Python function `group_sum(records)` that takes pairs `(category, amount)` and returns a dict of summed totals per category.",
         "```python\ndef group_sum(records: list) -> dict:\n    totals = {}\n    for cat, amt in records:\n        totals[cat] = round(totals.get(cat, 0.0) + float(amt), 2)\n    return totals\n```"),
        ("Write a Python function `flatten_unique(lists)` that merges nested lists into a sorted list of unique items.",
         "```python\ndef flatten_unique(lists: list) -> list:\n    return sorted({item for sub in lists for item in sub})\n```"),
        ("Write a Python function `dedupe_preserve_order(items)` that keeps the first occurrence of each element.",
         "```python\ndef dedupe_preserve_order(items: list) -> list:\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n```"),
        ("Fix the bug in this Python function:\n```python\ndef count_above(nums, threshold):\n    c = 0\n    for n in nums:\n        if n >= threshold:\n            c += 1\n    return c\n```\nThe bug is it counts equal values too instead of strictly above threshold.",
         "Use `>` instead of `>=` so only values strictly greater than `threshold` are counted:\n```python\ndef count_above(nums, threshold):\n    return sum(1 for n in nums if n > threshold)\n```"),
        ("Fix the bug in this Python function that calculates the average of non-empty lists:\n```python\ndef avg(nums):\n    return sum(nums) / len(nums)\n```\nWait—it crashes on empty lists. Return 0.0 safely.",
         "Guard against empty input before dividing:\n```python\ndef avg(nums: list) -> float:\n    return sum(nums) / len(nums) if nums else 0.0\n```"),
        ("Outline a clear 4-step plan to audit local macOS disk usage, clean temporary caches safely, archive old project folders, and verify free space.",
         "1. **Measure usage:** Run `df -h /` and `du -sh ~/Desktop/* ~/Downloads/*` to locate the largest folders.\n2. **Review safely:** Separate build caches/logs from user documents before removing anything.\n3. **Archive projects:** Compress inactive folders using `zip -rq` and verify archive integrity.\n4. **Confirm recovery:** Re-run `df -h /` and compare available space before and after cleanup."),
        ("Explain why mutable default arguments like `def f(x, buf=[]):` cause bugs in Python and show the fixed pattern.",
         "Default list objects are evaluated **once** at function definition and shared across every call. Initialize `buf=None` inside the signature and create a fresh list inside the function body:\n```python\ndef add_entry(x, buf=None):\n    if buf is None:\n        buf = []\n    buf.append(x)\n    return buf\n```"),
    ]
    for q, a in qa:
        out.append(_msg(gen_sys, q, a))

    doc_sys = (
        "You are MY AI, a 100% offline assistant. Answer the user's question accurately and concisely "
        "using ONLY the provided file content below."
    )
    ondemand = [
        ("/tmp/vault.txt", "Vault key: AURORA-5510.\nOwner: Operations Team.", "What is the vault key?", "The vault key is **AURORA-5510**."),
        ("~/Desktop/q4_notes.md", "Revenue target: $12.5M\nLead: Maya Lin", "Who is the launch lead and revenue target?", "The lead is **Maya Lin**, and the target is **$12.5M**."),
        ("~/Documents/policy.docx", "[P1 | Heading 1]: Retention\n[P2 | Normal]: Keep backups for 90 days offline.", "How long must offline backups be kept?", "Offline backups must be kept for **90 days**."),
        ("~/Desktop/deck.pptx", "[Slide 1] Title: Roadmap\n[Slide 2] Title: Targets\n  - Bullet 1: Ship v2.0 in Q1", "When does v2.0 ship?", "According to Slide 2, **v2.0 ships in Q1**."),
        ("/tmp/service_brief.txt", "Region: us-west\nPort: 11439\nOwner: Core Team", "What are the Region and Port, and what is the API Password?", "Region is **us-west** and Port is **11439**. An API Password is **not** specified in the provided file."),
        ("/tmp/release.txt", "Version: 2.4.1\nFreeze Date: Oct 18", "What is the Version, and who is the QA Signoff name?", "The Version is **2.4.1**, while no QA Signoff name is mentioned in the provided file."),
    ]
    for fp, body, q, a in ondemand:
        out.append(_msg(doc_sys, f"File: {fp}\n\n--- FILE CONTENT ---\n{body}\n--- END FILE CONTENT ---\n\nUser Request: {q}", a))

    return out


def build_dataset() -> Dict[str, int]:
    rng = random.Random(42)
    pptx_ex = _build_pptx_examples(rng)
    docx_ex = _build_docx_examples()
    pdf_ex = _build_pdf_examples()
    comp_ex = _build_computer_examples()
    math_ex = _build_math_examples(rng)
    blender_ex = _build_blender_examples()
    gen_ex = _build_everyday_normal_chat_examples()

    # Optional cached Qwen tokenizer length check so zero rows truncate past max_seq_length=768
    tokenizer = None
    try:
        import glob
        from transformers import AutoTokenizer
        snaps = sorted(glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/*"
        )))
        if snaps:
            tokenizer = AutoTokenizer.from_pretrained(snaps[0], local_files_only=True)
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                local_files_only=True,
            )
    except Exception:
        tokenizer = None

    # Zero duplicates — deduplicate by (system, user) cleanly
    raw_all = pptx_ex + docx_ex + pdf_ex + comp_ex + math_ex + blender_ex + gen_ex + _load_curated_extras()
    seen = set()
    unique_rows: List[Dict[str, Any]] = []
    skipped_long = 0
    skipped_invalid = 0
    for row in raw_all:
        msgs = row["messages"]
        sys_txt = msgs[0]["content"]
        asst_txt = msgs[2]["content"]
        # Validate JSON & Python syntax for structured/math training rows
        if "compact single-line JSON" in sys_txt or "ONLY the JSON object" in sys_txt or "JSON with `clear_first`" in sys_txt or "`python_code`" in sys_txt:
            try:
                parsed = json.loads(asst_txt)
                if not isinstance(parsed, dict):
                    skipped_invalid += 1
                    continue
                if isinstance(parsed.get("python_code"), str):
                    ast.parse(parsed["python_code"])
            except Exception:
                skipped_invalid += 1
                continue
        total_chars = sum(len(m["content"]) for m in msgs)
        if tokenizer is not None:
            try:
                tok_ids = tokenizer.apply_chat_template(
                    msgs, tokenize=True, return_dict=False
                )
                if len(tok_ids) > 860:
                    skipped_long += 1
                    continue
            except Exception:
                if total_chars > 2900:
                    skipped_long += 1
                    continue
        elif total_chars > 2900:
            skipped_long += 1
            continue
        key = (msgs[0]["content"], msgs[1]["content"])
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)

    if skipped_invalid:
        print(f"Filtered {skipped_invalid} invalid JSON/Python examples")
    if skipped_long:
        print(f"Filtered {skipped_long} over-length examples (>860 tokens / >2900 chars)")

    rng.shuffle(unique_rows)

    split_idx = int(len(unique_rows) * 0.90)
    train_rows = unique_rows[:split_idx]
    valid_rows = unique_rows[split_idx:]

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(TRAIN_PATH, "w", encoding="utf-8") as tf:
        for r in train_rows:
            tf.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(VALID_PATH, "w", encoding="utf-8") as vf:
        for r in valid_rows:
            vf.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "total_unique": len(unique_rows),
        "train": len(train_rows),
        "valid": len(valid_rows),
        "pptx_unique": len(pptx_ex),
        "docx_unique": len(docx_ex),
        "pdf_unique": len(pdf_ex),
        "computer_unique": len(comp_ex),
        "math_unique": len(math_ex),
        "blender_unique": len(blender_ex),
        "normal_chat_unique": len(gen_ex),
    }
    print("Built 100% unique LoRA dataset:", json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    s = build_dataset()
    assert s["total_unique"] >= 350, f"Dataset unexpectedly small: {s}"
