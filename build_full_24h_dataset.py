#!/usr/bin/env python3
"""
Unified 24-Hour Full-Capability Dataset Builder for MY AI.
Combines validated existing datasets (general + Blender 5.3 + verified self-play)
with rich new examples covering Presentation Studio (unique outlines, per-slide
JSON, stats, two-column, tables, set_slide_image), Excel/CSV, Word, Mac automation,
whole-laptop file ops, coding/debugging, Python-verified math, and strict honesty.

Writes to: ~/Library/Application Support/MYAI/training/data_full_24h/
  - train.jsonl
  - valid.jsonl
  - core_train.jsonl  (immutable core snapshot used to keep self-play <= 25%)
  - stats.json
"""

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
BASE_DATA_DIR = os.path.join(APP_SUPPORT_MYAI, "training", "data")
BLENDER_DATA_DIR = os.path.join(APP_SUPPORT_MYAI, "training", "blender_data")
OUT_DIR = os.path.join(APP_SUPPORT_MYAI, "training", "data_full_24h")

MAX_CHARS = 4400
MAX_TOKENS = 1220


def _msg_row(system: str, user: str, assistant: Any, group: str) -> Tuple[str, Dict[str, Any]]:
    asst_str = json.dumps(assistant, ensure_ascii=False) if isinstance(assistant, (dict, list)) else str(assistant)
    return group, {
        "messages": [
            {"role": "system", "content": str(system).strip()},
            {"role": "user", "content": str(user).strip()},
            {"role": "assistant", "content": asst_str.strip()},
        ]
    }


def _load_jsonl_group(path: str, group: str) -> List[Tuple[str, Dict[str, Any]]]:
    rows: List[Tuple[str, Dict[str, Any]]] = []
    if not os.path.isfile(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msgs = obj.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 3:
                rows.append((group, {"messages": msgs[:3]}))
    return rows


def _presentation_studio_examples() -> List[Tuple[str, Dict[str, Any]]]:
    examples: List[Tuple[str, Dict[str, Any]]] = []

    # 1. Unique sequential numbered slide outlines (no duplicate titles!)
    topics_outlines = [
        ("Solar Systems", 12, [
            ("Solar Systems Overview", "solar system planets NASA"),
            ("Formation of the Solar System", "protoplanetary disk space"),
            ("The Sun: Our Central Star", "sun solar flare NASA"),
            ("Inner Rocky Worlds: Mercury & Venus", "mercury venus planets"),
            ("Earth & the Moon System", "earth moon from space NASA"),
            ("Mars: The Red Frontier", "mars planet surface rover"),
            ("The Asteroid Belt & Dwarf Planets", "ceres asteroid belt space"),
            ("Jupiter: King of the Planets", "jupiter great red spot NASA"),
            ("Saturn & Its Iconic Rings", "saturn rings cassini NASA"),
            ("Ice Giants: Uranus & Neptune", "neptune uranus planet space"),
            ("Planetary Comparison Table", "planets solar system scale"),
            ("Key Takeaways & Deep Space Missions", "james webb telescope space"),
        ]),
        ("Artificial Intelligence", 10, [
            ("Artificial Intelligence Landscape", "artificial intelligence technology"),
            ("From Rule Systems to Machine Learning", "machine learning neural network"),
            ("Deep Learning & Transformer Architectures", "server gpu cluster datacenter"),
            ("Large Language & Multimodal Models", "data visualization glowing nodes"),
            ("Edge & On-Device Local AI", "apple silicon microchip circuit"),
            ("Industry Adoption Benchmarks", "business analytics dashboard"),
            ("Traditional vs Generative Pipelines", "software engineering code screen"),
            ("Safety, Alignment & Privacy Controls", "cybersecurity lock digital"),
            ("Enterprise ROI & Risk Matrix", "modern office team strategy"),
            ("Key Takeaways & Future Roadmap", "futuristic city skyline night"),
        ]),
        ("Renewable Energy Grid", 10, [
            ("Clean Energy Transition", "renewable energy solar wind"),
            ("Utility-Scale Solar Photovoltaics", "solar panel farm sunlight"),
            ("Onshore & Offshore Wind Turbines", "offshore wind turbine ocean"),
            ("Grid-Scale Battery Storage", "lithium battery storage facility"),
            ("Smart Grids & Demand Forecasting", "power grid transmission lines"),
            ("Global Clean Power Benchmarks", "green energy landscape"),
            ("Solar vs Wind Levelized Economics", "wind turbines solar panels"),
            ("Green Hydrogen & Industrial Heat", "hydrogen energy plant"),
            ("Regional Capacity Comparison", "hydroelectric dam mountain"),
            ("Net-Zero Milestones & Next Steps", "sustainable smart city"),
        ]),
        ("Biotech & Genomics", 8, [
            ("Modern Genomics & Precision Medicine", "dna helix microscope lab"),
            ("Next-Generation Sequencing Advances", "genomics laboratory scientist"),
            ("CRISPR Gene Editing Mechanisms", "crispr dna molecular"),
            ("Clinical Impact Metrics", "biotech cleanroom research"),
            ("Small Molecules vs Biologics", "pharmaceutical vials laboratory"),
            ("mRNA Therapeutics & Vaccines", "medical research pipette"),
            ("Diagnostic Turnaround Comparison", "hospital radiology scanner"),
            ("Ethical Governance & Key Takeaways", "modern medical center"),
        ]),
        ("Cybersecurity Architecture", 8, [
            ("Zero Trust Security Architecture", "cybersecurity operations center"),
            ("Identity & Hardware Authentication", "server rack network fiber"),
            ("Endpoint Telemetry & Threat Hunting", "security analyst workstation"),
            ("Breach Response Key Metrics", "digital shield network"),
            ("Zero Trust vs Perimeter Defense", "cloud infrastructure datacenter"),
            ("Encryption & Key Management", "cryptography padlock code"),
            ("Control Coverage Comparison Table", "enterprise network hub"),
            ("Resilience Checklist & Takeaways", "secure data vault"),
        ]),
        ("Robotics & Autonomous Systems", 8, [
            ("Autonomous Robotics Overview", "autonomous industrial robot"),
            ("Perception: LiDAR & Vision Fusion", "robotic sensor camera"),
            ("Motion Planning & Control Loops", "robotic arm factory precision"),
            ("Deployment Performance Metrics", "warehouse automation robots"),
            ("Fixed Automation vs Mobile Cobots", "collaborative robot engineer"),
            ("Actuators, Batteries & Compute", "robotics circuit engineering"),
            ("Sector Comparison Matrix", "surgical robot hospital"),
            ("Safety Standards & Next Frontier", "humanoid robot research"),
        ]),
        ("Quantum Computing", 7, [
            ("Quantum Computing Foundations", "quantum computer dilution refrigerator"),
            ("Superposition, Entanglement & Qubits", "quantum processor chip"),
            ("Hardware Modalities & Error Mitigation", "physics laser optics lab"),
            ("Coherence & Gate Fidelity Stats", "superconducting quantum circuit"),
            ("Classical HPC vs Quantum Accelerators", "supercomputer server aisle"),
            ("Cryptography & Chemistry Applications", "molecular simulation screen"),
            ("Readiness Timeline & Takeaways", "quantum research facility"),
        ]),
        ("Ocean Exploration & Climate", 7, [
            ("Deep Ocean & Climate Systems", "deep ocean coral reef"),
            ("Thermohaline Circulation Currents", "earth ocean currents satellite"),
            ("Autonomous Submersibles & ROVs", "underwater research submersible"),
            ("Marine Biodiversity Metrics", "kelp forest ocean sunlight"),
            ("Coastal vs Deep-Sea Ecosystems", "hydrothermal vent deep sea"),
            ("Carbon Sequestration & Coral Health", "ocean surface waves aerial"),
            ("Conservation Priorities & Takeaways", "research vessel ocean"),
        ]),
        ("Semiconductor Manufacturing", 7, [
            ("Modern Semiconductor Fabrication", "silicon wafer semiconductor cleanroom"),
            ("EUV Lithography at Atomic Scale", "lithography machine cleanroom"),
            ("Transistor Density & 3D Packaging", "microprocessor silicon die"),
            ("Fab Yield & Node Scaling Metrics", "chip testing probe microscope"),
            ("Monolithic SoCs vs Chiplets", "printed circuit board macro"),
            ("Global Supply Chain Stages", "semiconductor fab robotics"),
            ("Packaging Roadmap & Key Takeaways", "advanced computer chip"),
        ]),
        ("Electric Aviation & Mobility", 6, [
            ("Next-Generation Electric Mobility", "electric vehicle charging station"),
            ("Solid-State & High-Density Batteries", "battery cell manufacturing"),
            ("eVTOL Urban Air Architecture", "electric aircraft prototype"),
            ("Range & Charging Speed Metrics", "high speed electric train"),
            ("Battery Electric vs Hydrogen Fuel Cell", "aerospace wind tunnel"),
            ("Infrastructure Scale-Up Takeaways", "modern airport terminal"),
        ]),
        ("Neuroscience & Brain Interfaces", 6, [
            ("Brain-Computer Interfaces Overview", "neuroscience brain imaging scan"),
            ("Neural Signal Acquisition & Decoding", "eeg headset research lab"),
            ("Clinical Prosthetics & Rehabilitation", "medical robotics rehabilitation"),
            ("Bandwidth & Latency Benchmarks", "fmri scanner neuroscience"),
            ("Non-Invasive vs Implantable Arrays", "microelectrode wafer medical"),
            ("Clinical Ethics & Key Takeaways", "medical innovation conference"),
        ]),
        ("Sustainable Urban Architecture", 6, [
            ("Climate-Resilient Smart Cities", "green skyscraper sustainable city"),
            ("Mass Timber & Low-Carbon Concrete", "modern timber building architecture"),
            ("Passive Cooling & Urban Forests", "vertical garden architecture"),
            ("Building Energy Intensity Stats", "solar roof urban neighborhood"),
            ("Transit-Oriented vs Car-Centric Design", "pedestrian plaza tram city"),
            ("Urban Policy & Design Takeaways", "architectural blueprint studio"),
        ]),
    ]
    for topic, count, items in topics_outlines:
        sys_p = (
            "You are a presentation architect. Output a plain numbered list of EXACTLY "
            f"{count} UNIQUE, non-repeating slides covering the full topic in logical order.\n"
            "Format EVERY line strictly as:\n"
            "<number>. <Concise Slide Title (2-5 words)> | <Concrete Photo Search Query (2-4 words)>\n"
            "Rules:\n"
            "- EVERY slide MUST have a completely distinct subtopic and unique title (NEVER repeat a title).\n"
            "- Line 1 is the cover slide title.\n"
            f"- Line {count} is Key Takeaways / Conclusion.\n"
            "- No markdown bold, no JSON, no extra commentary."
        )
        usr_p = f"Topic: {topic}\nUser request: make a {count} slide presentation on {topic} with photos\nList {count} unique sequential slide titles and photo search queries:"
        asst_txt = "\n".join(f"{idx + 1}. {t} | {q}" for idx, (t, q) in enumerate(items))
        examples.append(_msg_row(sys_p, usr_p, asst_txt, "pptx_rich"))

    # 2. Focused single-slide JSON content (strictly on topic, concise bullets, notes)
    single_slide_samples = [
        ("Solar Systems", "Solar Systems Overview", 1, 12, "cover", {
            "bullets": [
                "Eight diverse planets orbiting a G-type main-sequence star",
                "Formed 4.6 billion years ago from a rotating solar nebula",
                "Spans from rocky inner worlds to the Kuiper Belt",
            ],
            "notes": "Welcome everyone to our tour of the Solar System, from the Sun out to interstellar space.",
            "subtitle": "From our central Sun to icy outer worlds and robotic exploration",
        }),
        ("Solar Systems", "The Sun: Our Central Star", 3, 12, "image_right", {
            "bullets": [
                "Contains 99.86% of the entire Solar System mass",
                "Fuses roughly 600 million tons of hydrogen every second",
                "Core temperatures reach 15 million degrees Celsius",
            ],
            "notes": "The Sun anchors every planetary orbit gravitationally and drives space weather across the heliosphere.",
        }),
        ("Solar Systems", "Mars: The Red Frontier", 6, 12, "image_left", {
            "bullets": [
                "Home to Olympus Mons, tallest volcano in the Solar System",
                "Thin carbon dioxide atmosphere causes stark temperature swings",
                "NASA Perseverance and Curiosity rovers explore ancient lakebeds",
            ],
            "notes": "Evidence of dried river deltas makes Mars the prime target in searching for ancient microbial life.",
        }),
        ("Solar Systems", "Saturn & Its Iconic Rings", 9, 12, "image_right", {
            "bullets": [
                "Ring system spans 282,000 km wide yet averages 10 meters thick",
                "Composed of billions of water ice and rocky fragments",
                "Titan hosts liquid methane lakes and a dense nitrogen sky",
            ],
            "notes": "Cassini revealed how shepherd moons sculpt Saturn's ring gaps and icy plumes erupt from Enceladus.",
        }),
        ("Solar Systems", "Ice Giants: Uranus & Neptune", 10, 12, "image_left", {
            "bullets": [
                "Mantles contain dense water, ammonia, and methane ices",
                "Uranus rotates sideways with an extreme 98-degree axial tilt",
                "Neptune drives supersonic winds exceeding 2,000 km per hour",
            ],
            "notes": "Unlike gas giants Jupiter and Saturn, Uranus and Neptune hold most mass in volatile ices rather than metallic hydrogen.",
        }),
        ("Artificial Intelligence", "Edge & On-Device Local AI", 5, 10, "image_right", {
            "bullets": [
                "Runs quantized neural models privately on Apple Silicon GPUs",
                "Eliminates cloud API fees, network latency, and data leaks",
                "Works offline across documents, local code, and automation",
            ],
            "notes": "Local quantization allows responsive tool planning directly inside personal laptops.",
        }),
        ("Cybersecurity Architecture", "Identity & Hardware Authentication", 2, 8, "image_left", {
            "bullets": [
                "Phishing-resistant FIDO2 passkeys replace reusable passwords",
                "Short-lived tokens restrict lateral movement after compromise",
                "Continuous device posture checks gate every internal service",
            ],
            "notes": "Modern breaches overwhelmingly exploit stolen credentials, making cryptographic identity critical.",
        }),
        ("Quantum Computing", "Superposition, Entanglement & Qubits", 2, 7, "image_right", {
            "bullets": [
                "Qubits exist in coherent superpositions of 0 and 1 states",
                "Entanglement links qubit states across joint probability amplitudes",
                "Quantum interference amplifies valid solutions while canceling errors",
            ],
            "notes": "Quantum speedups arise from interference over structured problems, not brute-force checking all answers.",
        }),
    ]
    for topic, stitle, snum, total, layout, out_dict in single_slide_samples:
        extra_cov = " Also include a crisp 1-sentence `subtitle`." if layout == "cover" else ""
        sys_s = (
            "Write concise, scientifically accurate presentation slide content in compact JSON. "
            "Output `bullets` (array of 3 crisp factual bullets, 7-13 words each, plain strings) and "
            "`notes` (1-2 natural presenter sentences)." + extra_cov + " "
            f"Write STRICTLY about \"{stitle}\" within \"{topic}\". "
            "Do NOT mix in facts about other subtopics or planets. Avoid double quotes inside string values."
        )
        usr_s = f"Deck title: {topic}\nSlide {snum}/{total}: {stitle}\nTopic: {topic}\nReturn ONLY a valid JSON object matching keys ['bullets', 'notes']. Do NOT include markdown fences or extra text."
        examples.append(_msg_row(sys_s, usr_s, out_dict, "pptx_rich"))

    # 3. Stats KPI cards, Two-column comparison, Table comparison JSON
    stats_samples = [
        ("Solar Systems", "Earth & the Moon System", {"stats": [
            {"value": "149.6M km", "label": "Average Sun-Earth Distance (1 AU)"},
            {"value": "71%", "label": "Earth Surface Covered by Oceans"},
            {"value": "384,400 km", "label": "Mean Distance to the Moon"},
        ]}),
        ("Artificial Intelligence", "Industry Adoption Benchmarks", {"stats": [
            {"value": "4-bit MLX", "label": "Local Quantized Model Footprint"},
            {"value": "<1 ms", "label": "Scratch Neural Intent Router Latency"},
            {"value": "100%", "label": "On-Device Data Privacy Retained"},
        ]}),
        ("Renewable Energy Grid", "Global Clean Power Benchmarks", {"stats": [
            {"value": "85%", "label": "Utility Solar Cost Drop Since 2010"},
            {"value": "4+ hrs", "label": "LFP Grid Battery Dispatch Window"},
            {"value": "15 MW", "label": "Next-Gen Offshore Wind Turbine Output"},
        ]}),
        ("Semiconductor Manufacturing", "Fab Yield & Node Scaling Metrics", {"stats": [
            {"value": "13.5 nm", "label": "Extreme Ultraviolet Light Wavelength"},
            {"value": "100B+", "label": "Transistors on Modern Flagship SoCs"},
            {"value": "3 nm", "label": "Leading-Edge Gate-All-Around Node"},
        ]}),
    ]
    for topic, stitle, out_d in stats_samples:
        examples.append(_msg_row(
            'Output compact single-line JSON: {"stats":[{"value":"...","label":"..."}]}.\nReturn ONLY a valid JSON object matching keys [\'stats\']. Do NOT include markdown fences or extra text.',
            f"Topic: {topic}. Slide: {stitle}. Output 3 impressive short numeric stats strictly about '{stitle}' in JSON `stats` array of {{value, label}}.",
            out_d,
            "pptx_rich",
        ))

    two_col_samples = [
        ("Solar Systems", "Terrestrial vs Giant Planets", {
            "left_title": "Inner Rocky Worlds",
            "left_bullets": ["Mercury, Venus, Earth, and Mars", "Compact silicate crusts and iron cores", "Few moons and no planetary rings"],
            "right_title": "Outer Giant Planets",
            "right_bullets": ["Jupiter, Saturn, Uranus, and Neptune", "Massive hydrogen, helium, or ice envelopes", "Extensive ring systems and dozens of moons"],
        }),
        ("Artificial Intelligence", "Traditional vs Generative Pipelines", {
            "left_title": "Deterministic Rules & ML",
            "left_bullets": ["Explicitly programmed thresholds and trees", "Predictable low-compute inference", "Brittle on unseen natural phrasing"],
            "right_title": "Local Generative + Verified Tools",
            "right_bullets": ["Understands free-form user goals", "Grounds math, files, and edits with tools", "Self-verifies outputs before saving to disk"],
        }),
        ("Quantum Computing", "Classical HPC vs Quantum Accelerators", {
            "left_title": "Classical Supercomputers",
            "left_bullets": ["Deterministic bits at room temperature", "Excels at PDEs, rendering, and big data", "Mature error-free silicon scaling"],
            "right_title": "Quantum Processors",
            "right_bullets": ["Coherent qubits exploiting interference", "Targets chemistry, optimization, factoring", "Requires error mitigation at cryogenic Kelvin"],
        }),
    ]
    for topic, stitle, out_d in two_col_samples:
        examples.append(_msg_row(
            'Output compact JSON: {"left_title":"...","left_bullets":["..."],"right_title":"...","right_bullets":["..."]}.\nReturn ONLY a valid JSON object matching keys [\'left_title\', \'left_bullets\', \'right_title\', \'right_bullets\']. Do NOT include markdown fences or extra text.',
            f"Topic: {topic}. Slide: {stitle}. Compare two groups concisely strictly about '{stitle}'.",
            out_d,
            "pptx_rich",
        ))

    table_samples = [
        ("Solar Systems", "Planetary Comparison Table", {
            "headers": ["Planet", "Distance (AU)", "Diameter (km)", "Known Moons"],
            "rows": [
                ["Mercury", "0.39 AU", "4,879 km", "0"],
                ["Earth", "1.00 AU", "12,742 km", "1"],
                ["Mars", "1.52 AU", "6,779 km", "2"],
                ["Jupiter", "5.20 AU", "139,820 km", "95"],
                ["Saturn", "9.58 AU", "116,460 km", "146"],
            ],
        }),
        ("Renewable Energy Grid", "Regional Capacity Comparison", {
            "headers": ["Technology", "Capacity Factor", "Dispatch Role", "Storage Need"],
            "rows": [
                ["Utility Solar PV", "22-29%", "Daytime Peak", "4-8 hr LFP"],
                ["Offshore Wind", "45-55%", "Baseload & Evening", "Moderate"],
                ["LFP Battery", "85-90% RTE", "Frequency & Ramping", "N/A"],
                ["Hydro Pumped", "75-82% RTE", "Multi-Hour Shift", "Topography"],
            ],
        }),
        ("Biotech & Genomics", "Diagnostic Turnaround Comparison", {
            "headers": ["Method", "Turnaround", "Resolution", "Primary Use"],
            "rows": [
                ["PCR Panel", "2-4 hours", "Targeted Loci", "Rapid Pathogen ID"],
                ["Targeted NGS", "2-3 days", "500+ Genes", "Oncology Biomarkers"],
                ["Whole Exome", "5-7 days", "Coding Regions", "Rare Disease"],
                ["Whole Genome", "7-10 days", "Full 3.2 Gb", "Structural Variants"],
            ],
        }),
    ]
    for topic, stitle, out_d in table_samples:
        examples.append(_msg_row(
            'Output ONLY compact single-line JSON: {"headers":[...],"rows":[[...]]}.\nReturn ONLY a valid JSON object matching keys [\'headers\', \'rows\']. Do NOT include markdown fences or extra text.',
            f"Topic: {topic}. Slide: {stitle}. Output a compact comparison table with `headers` (4 short strings) and `rows` (5 rows of 4 short strings).",
            out_d,
            "pptx_rich",
        ))

    # 4. Follow-up set_slide_image actions
    img_sys = (
        "You are MY AI's PowerPoint (.pptx) editor. Convert natural user instructions into exact JSON actions.\n"
        "Return ONLY the JSON object matching the schema."
    )
    for instr, snum, iq, ip, exp in [
        ("Change slide 5 photo to Saturn rings NASA", 5, "Saturn rings NASA", None, "Updated Slide 5 photo to Saturn rings NASA."),
        ("Replace image on slide 3 with Mars surface rover", 3, "Mars surface rover", None, "Updated Slide 3 photo to Mars surface rover."),
        ("Add a photo of solar panels aerial view to slide 4", 4, "solar panels aerial view", None, "Added solar panels photo to Slide 4."),
        ("Put ~/Pictures/logo.png on slide 1", 1, None, "~/Pictures/logo.png", "Placed local image onto Slide 1."),
    ]:
        act: Dict[str, Any] = {"op": "set_slide_image", "slide_number": snum}
        if ip:
            act["image_path"] = ip
        else:
            act["image_query"] = iq
        examples.append(_msg_row(
            img_sys,
            f"User Edit Instruction:\n{instr}\nReturn ONLY the JSON object matching the schema.",
            {"actions": [act], "explanation": exp},
            "pptx_rich",
        ))

    return examples


def _xlsx_csv_docx_examples() -> List[Tuple[str, Dict[str, Any]]]:
    examples: List[Tuple[str, Dict[str, Any]]] = []

    xlsx_create_sys = (
        "Create a clean Excel spreadsheet in compact single-line JSON. "
        "Include `sheet_name`, column `headers` list, 3-6 realistic `rows` of string cells matching the headers, and `explanation`."
    )
    xlsx_creates = [
        ("monthly personal budget in budget.xlsx", {
            "sheet_name": "Monthly Budget",
            "headers": ["Category", "Planned ($)", "Actual ($)", "Status"],
            "rows": [
                ["Housing", "1800", "1800", "On Track"],
                ["Groceries", "550", "490", "Under Budget"],
                ["Utilities", "220", "235", "Slightly Over"],
                ["Savings", "700", "700", "On Track"],
            ],
            "explanation": "Created Monthly Budget spreadsheet in budget.xlsx.",
        }),
        ("Q4 cloud infrastructure cost sheet in cloud_costs.xlsx", {
            "sheet_name": "Q4 Costs",
            "headers": ["Service", "Monthly ($)", "Q4 Total ($)", "Owner"],
            "rows": [
                ["Compute Cluster", "420", "1260", "Platform"],
                ["Object Storage", "95", "285", "Data"],
                ["Vector Index", "60", "180", "AI Team"],
                ["Backups", "45", "135", "Ops"],
            ],
            "explanation": "Created Q4 Cloud Costs spreadsheet in cloud_costs.xlsx.",
        }),
        ("study timetable spreadsheet in study_plan.xlsx", {
            "sheet_name": "Weekly Plan",
            "headers": ["Day", "Focus Topic", "Hours", "Goal"],
            "rows": [
                ["Monday", "Linear Algebra", "2.0", "Matrix decompositions"],
                ["Tuesday", "Python Algorithms", "2.5", "Graphs and dynamic programming"],
                ["Wednesday", "MLX Fine-Tuning", "2.0", "LoRA validation curves"],
                ["Thursday", "System Design", "2.0", "Caching and queues"],
            ],
            "explanation": "Created Weekly Study Plan in study_plan.xlsx.",
        }),
    ]
    for prompt_u, out_d in xlsx_creates:
        examples.append(_msg_row(xlsx_create_sys, f"Create Excel spreadsheet for: {prompt_u}", out_d, "xlsx_csv"))

    xlsx_edit_sys = (
        "You are MY AI's Excel (.xlsx/.csv) editor. Convert user instructions into exact JSON actions.\n"
        "Supported ops: create_spreadsheet, edit_cell (cell like 'B2' or 1-based row/col + value), append_row (values list), replace_text."
    )
    xlsx_edits = [
        ("Sheet: Monthly Budget | Row 1: Category, Planned ($), Actual ($) | Row 2: Housing, 1800, 1800",
         "Change cell B2 to 1850 and add a row for Internet costing 75 planned and 75 actual",
         {"actions": [
             {"op": "edit_cell", "cell": "B2", "value": "1850"},
             {"op": "append_row", "values": ["Internet", "75", "75"]},
         ], "explanation": "Updated cell B2 to 1850 and appended Internet budget row."}),
        ("Sheet: Inventory | Row 1: Item, Qty, Price | Row 2: Pen, 5, 2.00 | Row 3: Notebook, 8, 6.50",
         "Update row 3 col 2 to 15 and replace 'Pen' with 'Gel Pen'",
         {"actions": [
             {"op": "edit_cell", "row": 3, "col": 2, "value": "15"},
             {"op": "replace_text", "old_text": "Pen", "new_text": "Gel Pen"},
         ], "explanation": "Updated Notebook quantity to 15 and renamed Pen to Gel Pen."}),
        ("Sheet: Metrics | Row 1: Model, Score, Latency | Row 2: v1, 37/40, 2.4s",
         "Append row v2, 40/40, 1.3s",
         {"actions": [{"op": "append_row", "values": ["v2", "40/40", "1.3s"]}],
          "explanation": "Appended v2 benchmark row."}),
    ]
    for ctx, instr, out_d in xlsx_edits:
        examples.append(_msg_row(
            xlsx_edit_sys,
            f"Document Context:\n{ctx}\n\nUser Edit Instruction:\n{instr}\nReturn ONLY the JSON object matching the schema.",
            out_d,
            "xlsx_csv",
        ))

    docx_create_sys = (
        "Create a structured Microsoft Word document in compact single-line JSON. "
        "Include `title` (string), `sections` (array of 3 objects each with `heading` and `content` strings), and `explanation` (string)."
    )
    docx_creates = [
        ("Create a Word doc about Private Local AI Security Policy", {
            "title": "Private Local AI Security Policy",
            "sections": [
                {"heading": "On-Device Execution", "content": "All inference and document parsing run locally on Apple Silicon without sending files to external cloud APIs."},
                {"heading": "Reversible File Safeguards", "content": "Document edits create automatic backups before saving, and destructive shell commands require explicit user confirmation."},
                {"heading": "Permissions Governance", "content": "Folder access, Finder automation, and Accessibility controls follow standard macOS Privacy & Security settings."},
            ],
            "explanation": "Created structured Word document on Private Local AI Security Policy.",
        }),
        ("Create a project proposal Word document for Campus Solar Microgrid", {
            "title": "Campus Solar Microgrid Proposal",
            "sections": [
                {"heading": "Executive Summary", "content": "Installing a 450 kW rooftop photovoltaic array paired with 900 kWh LFP battery storage reduces peak grid draw by 38%."},
                {"heading": "Implementation Phases", "content": "Phase 1 covers structural roof audits and metering, followed by inverter commissioning and automated load balancing."},
                {"heading": "Projected ROI", "content": "Annual electricity savings of $118,000 yield an estimated payback period of 5.4 years."},
            ],
            "explanation": "Created Campus Solar Microgrid Proposal Word document.",
        }),
    ]
    for u, out_d in docx_creates:
        examples.append(_msg_row(docx_create_sys, f"Create Word document for: {u}", out_d, "docx_extra"))

    return examples


def _coding_math_mac_examples() -> List[Tuple[str, Dict[str, Any]]]:
    examples: List[Tuple[str, Dict[str, Any]]] = []

    comp_sys = (
        "You are MY AI's Mac Control & Laptop File Assistant. Convert user tasks into exact JSON `steps`.\n"
        "Actions: `file_op` (read/write/append/list/search/copy/move/delete->Trash), `run_shell`, `run_python`, `open_app`."
    )
    comp_cases = [
        ("Find all PowerPoint presentations on my Mac with solar in the name", {
            "reasoning": "Search whole laptop using Spotlight/BFS file search for .pptx matching 'solar'.",
            "steps": [{"action": "file_op", "op": "search", "path": "~", "pattern": "*.pptx|solar"}],
            "explanation": "Searching your Mac for PowerPoint decks matching 'solar'.",
        }),
        ("Search ~/Documents for quarterly budget excel files", {
            "reasoning": "Search Documents folder for .xlsx files matching budget.",
            "steps": [{"action": "file_op", "op": "search", "path": "~/Documents", "pattern": "*.xlsx|budget"}],
            "explanation": "Searched ~/Documents for matching Excel spreadsheets.",
        }),
        ("Append 'Reviewed and finalized.' to ~/Desktop/checklist.txt", {
            "reasoning": "Append line safely to checklist.txt.",
            "steps": [{"action": "file_op", "op": "append", "path": "~/Desktop/checklist.txt", "content": "Reviewed and finalized.\n"}],
            "explanation": "Appended note to ~/Desktop/checklist.txt.",
        }),
        ("Move ~/Desktop/old_draft.txt to Trash safely", {
            "reasoning": "Use reversible Trash delete via file_op.",
            "steps": [{"action": "file_op", "op": "delete", "path": "~/Desktop/old_draft.txt"}],
            "explanation": "Moved old_draft.txt to Trash.",
        }),
        ("Show disk usage and Apple Silicon memory size", {
            "reasoning": "Query macOS hardware memory and root filesystem usage.",
            "steps": [{"action": "run_shell", "command": "sysctl -n machdep.cpu.brand_string hw.memsize && df -h /"}],
            "explanation": "Checked chip, unified RAM, and disk availability.",
        }),
        ("Write and run a Python snippet computing the first 10 Fibonacci numbers", {
            "reasoning": "Compute Fibonacci sequence cleanly in Python.",
            "steps": [{"action": "run_python", "code": "a, b = 0, 1\nseq = []\nfor _ in range(10):\n    seq.append(a)\n    a, b = b, a + b\nprint(seq)"}],
            "explanation": "Computed the first 10 Fibonacci numbers using local Python.",
        }),
    ]
    for u, out_d in comp_cases:
        examples.append(_msg_row(comp_sys, u, out_d, "mac_ops"))

    math_sys = (
        "You solve math, pricing, percentage, logic, and counting problems carefully.\n"
        "Write concise step-by-step reasoning in `reasoning`, and ALWAYS write executable Python 3 "
        "in `python_code` using `print(...)` to compute the exact final number (e.g. `print(round((37*14 + 19*3)*0.85, 2))`)."
    )
    math_cases = [
        ("A solar array generates 24 kWh/day. After losing 15% in inverter & battery conversion, how much energy reaches the home over 30 days?",
         {
             "reasoning": "Daily net energy is 24 * (1 - 0.15) kWh, multiplied by 30 days.",
             "python_code": "gross = 24 * 30\nnet = gross * (1 - 0.15)\nprint(round(net, 2))",
         }),
        ("If a server uses 145W continuously for 24 hours at $0.18/kWh, what is the cost in dollars (2 decimals)?",
         {
             "reasoning": "Convert watts to kilowatts by dividing by 1000: (145 / 1000) * 24 kWh, then multiply by $0.18/kWh.",
             "python_code": "kwh = (145 / 1000.0) * 24\ncost = kwh * 0.18\nprint(f'{cost:.2f}')",
         }),
        ("A workstation draws 220W for 15 hours per day over 30 days at $0.14/kWh. Compute the electricity cost rounded to 2 decimals.",
         {
             "reasoning": "Convert 220W to 0.22 kW, multiply by 15 hours * 30 days for total kWh, then multiply by 0.14.",
             "python_code": "kwh = (220 / 1000.0) * 15 * 30\nprint(round(kwh * 0.14, 2))",
         }),
        ("A battery bank stores 18.5 kWh and loses 12% through conversion. How many kWh are usable?",
         {
             "reasoning": "Multiply 18.5 kWh by (1 - 0.12) to subtract the 12% loss.",
             "python_code": "print(round(18.5 * (1 - 0.12), 2))",
         }),
        ("Compute 9! + 7! using exact arithmetic.",
         {
             "reasoning": "Use Python's math.factorial for exact integer arithmetic on 9! and 7!.",
             "python_code": "import math\nprint(math.factorial(9) + math.factorial(7))",
         }),
        ("Compute 10! - 8! + 5! accurately.",
         {
             "reasoning": "Evaluate each factorial exactly with math.factorial.",
             "python_code": "import math\nprint(math.factorial(10) - math.factorial(8) + math.factorial(5))",
         }),
        ("A store marks up a $160 jacket by 25%, then offers a 20% discount at checkout plus 8% sales tax. What is the final price?",
         {
             "reasoning": "Apply 1.25 markup, then 0.80 discount, then multiply by 1.08 for tax.",
             "python_code": "price = 160 * 1.25 * 0.80 * 1.08\nprint(round(price, 2))",
         }),
        ("Compound $5,000 at 6% annual interest compounded monthly for 3 years. Print the ending balance to 2 decimals.",
         {
             "reasoning": "Monthly rate is 0.06/12 over 36 compounding periods.",
             "python_code": "bal = 5000 * (1 + 0.06 / 12) ** 36\nprint(round(bal, 2))",
         }),
        ("Two trains 540 km apart head toward each other at 85 km/h and 95 km/h. In how many hours do they meet?",
         {
             "reasoning": "Combined closing speed is 85 + 95 = 180 km/h; time = distance / combined speed.",
             "python_code": "t = 540 / (85 + 95)\nprint(t)",
         }),
        ("An EV battery holds 75 kWh, charges from 20% to 90% at 88% charger efficiency at $0.16/kWh. Compute charging cost to 2 decimals.",
         {
             "reasoning": "Net energy added is 75 * (0.90 - 0.20) = 52.5 kWh. Divide by 0.88 for grid draw, then multiply by $0.16.",
             "python_code": "grid_kwh = (75 * 0.70) / 0.88\nprint(round(grid_kwh * 0.16, 2))",
         }),
    ]
    for u, out_d in math_cases:
        examples.append(_msg_row(math_sys, u, out_d, "math_extra"))

    code_sys = (
        "You are MY AI, an expert Python & systems engineer running locally on macOS. "
        "Return clean, bug-free, self-contained code and brief accurate explanations."
    )
    code_cases = [
        ("Write a Python function `merge_intervals(intervals)` that merges overlapping [start, end] pairs in O(n log n) time.",
         "```python\ndef merge_intervals(intervals):\n    if not intervals:\n        return []\n    intervals = sorted(intervals, key=lambda x: x[0])\n    merged = [list(intervals[0])]\n    for s, e in intervals[1:]:\n        if s <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], e)\n        else:\n            merged.append([s, e])\n    return merged\n```"),
        ("Write a Python function `top_k_frequent(nums, k)` returning the k most frequent elements and print result for ([1,1,1,2,2,3], 2).",
         "```python\nfrom collections import Counter\n\ndef top_k_frequent(nums, k):\n    return [item for item, _ in Counter(nums).most_common(k)]\n\nprint(top_k_frequent([1, 1, 1, 2, 2, 3], 2))\n```"),
        ("Write a Python function `is_balanced(s)` checking balanced brackets `()[]{}` and test it on `'({[]})'` printing True.",
         "```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n\nprint(is_balanced('({[]})'))\n```"),
        ("Write a Python function `two_sum(nums, target)` returning indices of the two numbers adding up to target in O(n) time, and print `two_sum([2, 7, 11, 15], 9)`.",
         "```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, n in enumerate(nums):\n        need = target - n\n        if need in seen:\n            return [seen[need], i]\n        seen[n] = i\n    return []\n\nprint(two_sum([2, 7, 11, 15], 9))\n```"),
        ("Write a Python function `binary_search(arr, target)` returning the index or -1, and print `binary_search([1, 3, 5, 7, 9], 7)`.",
         "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n\nprint(binary_search([1, 3, 5, 7, 9], 7))\n```"),
        ("Write a thread-safe LRU cache class in Python with O(1) get and put using OrderedDict.",
         "```python\nfrom collections import OrderedDict\nimport threading\n\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = max(1, capacity)\n        self._data = OrderedDict()\n        self._lock = threading.Lock()\n\n    def get(self, key, default=None):\n        with self._lock:\n            if key not in self._data:\n                return default\n            self._data.move_to_end(key)\n            return self._data[key]\n\n    def put(self, key, value) -> None:\n        with self._lock:\n            if key in self._data:\n                self._data.move_to_end(key)\n            self._data[key] = value\n            if len(self._data) > self.capacity:\n                self._data.popitem(last=False)\n```"),
        ("Why would a `for` loop inside `os.walk()` hang on a macOS directory even with a monotonic time deadline check?",
         "Because `os.walk` calls `os.scandir(dir)` and reads every directory entry in C (`__getdirentries64`) before yielding back to Python. If `os.walk` enters a massive SDK cache or stalled macOS `.dSYM`/FileProvider directory, the time check in the loop body never executes until that blocking syscall finishes. Use a bounded BFS `os.scandir` queue that checks the deadline inside the iterator and skips SDK/bundle suffixes (`.app`, `.framework`, `.xcframework`, `.dSYM`)."),
    ]
    for u, a in code_cases:
        examples.append(_msg_row(code_sys, u, a, "coding"))

    return examples


def _validate_and_filter(
    raw_items: List[Tuple[str, Dict[str, Any]]],
    tokenizer: Optional[Any] = None,
) -> Tuple[List[Tuple[str, Dict[str, Any]]], int, int]:
    seen: set = set()
    valid: List[Tuple[str, Dict[str, Any]]] = []
    skipped_invalid = 0
    skipped_long = 0

    for group, row in raw_items:
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            skipped_invalid += 1
            continue
        sys_c = str(msgs[0].get("content") or "").strip()
        usr_c = str(msgs[1].get("content") or "").strip()
        asst_c = str(msgs[2].get("content") or "").strip()
        if not (sys_c and usr_c and asst_c):
            skipped_invalid += 1
            continue
        low_sys = sys_c.lower()
        if ("valid json" in low_sys or "compact single-line json" in low_sys or "compact json" in low_sys) and "no json" not in low_sys:
            try:
                parsed = json.loads(asst_c)
                if not isinstance(parsed, dict):
                    skipped_invalid += 1
                    continue
            except Exception:
                skipped_invalid += 1
                continue

        total_chars = len(sys_c) + len(usr_c) + len(asst_c)
        if total_chars > MAX_CHARS:
            skipped_long += 1
            continue
        if tokenizer is not None:
            try:
                tok_ids = tokenizer.apply_chat_template(msgs[:3], tokenize=True, return_dict=False)
                if len(tok_ids) > MAX_TOKENS:
                    skipped_long += 1
                    continue
            except Exception:
                pass

        key = (sys_c, usr_c)
        if key in seen:
            continue
        seen.add(key)
        valid.append((group, {"messages": [
            {"role": "system", "content": sys_c},
            {"role": "user", "content": usr_c},
            {"role": "assistant", "content": asst_c},
        ]}))

    return valid, skipped_invalid, skipped_long


def build_full_dataset(seed: int = 42) -> Dict[str, Any]:
    rng = random.Random(seed)

    tokenizer = None
    try:
        from transformers import AutoTokenizer
        for repo_dir in (
            "models--mlx-community--Qwen3-4B-Instruct-2507-4bit",
            "models--mlx-community--Qwen2.5-1.5B-Instruct-4bit",
        ):
            snap_root = os.path.expanduser(f"~/.cache/huggingface/hub/{repo_dir}/snapshots")
            if os.path.isdir(snap_root):
                snaps = sorted(os.listdir(snap_root))
                if snaps:
                    tokenizer = AutoTokenizer.from_pretrained(os.path.join(snap_root, snaps[0]), local_files_only=True)
                    break
    except Exception:
        tokenizer = None

    raw: List[Tuple[str, Dict[str, Any]]] = []
    raw.extend(_load_jsonl_group(os.path.join(BASE_DATA_DIR, "train.jsonl"), "core_general"))
    raw.extend(_load_jsonl_group(os.path.join(BASE_DATA_DIR, "valid.jsonl"), "core_general"))
    raw.extend(_load_jsonl_group(os.path.join(BASE_DATA_DIR, "curated_round2_extras.jsonl"), "core_extras"))
    raw.extend(_load_jsonl_group(os.path.join(BASE_DATA_DIR, "selfplay_verified.jsonl"), "core_selfplay"))
    raw.extend(_load_jsonl_group(os.path.join(BLENDER_DATA_DIR, "train.jsonl"), "blender_3d"))
    raw.extend(_load_jsonl_group(os.path.join(BLENDER_DATA_DIR, "valid.jsonl"), "blender_3d"))
    raw.extend(_presentation_studio_examples())
    raw.extend(_xlsx_csv_docx_examples())
    raw.extend(_coding_math_mac_examples())

    valid_items, skipped_invalid, skipped_long = _validate_and_filter(raw, tokenizer=tokenizer)

    # Stratified 90/10 split by source group so every capability appears in both train & valid
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for group, row in valid_items:
        by_group.setdefault(group, []).append(row)

    train_rows: List[Dict[str, Any]] = []
    valid_rows: List[Dict[str, Any]] = []
    group_counts: Dict[str, int] = {}

    for group, items in sorted(by_group.items()):
        rng.shuffle(items)
        group_counts[group] = len(items)
        n_val = max(1, int(round(len(items) * 0.10))) if len(items) >= 5 else 0
        valid_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)

    os.makedirs(OUT_DIR, exist_ok=True)
    train_path = os.path.join(OUT_DIR, "train.jsonl")
    core_train_path = os.path.join(OUT_DIR, "core_train.jsonl")
    valid_path = os.path.join(OUT_DIR, "valid.jsonl")
    stats_path = os.path.join(OUT_DIR, "stats.json")

    for p, rows in ((train_path, train_rows), (core_train_path, train_rows), (valid_path, valid_rows)):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "out_dir": OUT_DIR,
        "total_unique": len(valid_items),
        "train": len(train_rows),
        "valid": len(valid_rows),
        "core_train_count": len(train_rows),
        "skipped_invalid": skipped_invalid,
        "skipped_long": skipped_long,
        "groups": group_counts,
    }
    with open(stats_path, "w", encoding="utf-8") as sf:
        json.dump(stats, sf, indent=2)

    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    s = build_full_dataset()
    assert s["total_unique"] >= 900, f"Dataset too small: {s['total_unique']}"
