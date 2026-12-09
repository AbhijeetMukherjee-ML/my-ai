#!/usr/bin/env python3
"""
From-Scratch Neural Intent Router for MY AI (trained via Apple MLX on M1 GPU).
Architecture:
  Input: 2048-dim L2-normalized hashed word + char (3-5 gram) feature vector
  Hidden: Linear(2048 -> 128) + ReLU
  Output: Linear(128 -> 4) softmax over ["chat", "doc_edit", "computer", "blender"]

Runtime inference (`MyAINeuralRouter`) uses pure Python only (< 1 ms latency, zero deps).
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
from typing import Dict, List, Optional, Tuple

INTENT_LABELS: Tuple[str, ...] = ("chat", "doc_edit", "computer", "blender")
FEATURE_DIM = 2048
HIDDEN_DIM = 128

APP_SUPPORT_MYAI = os.path.expanduser("~/Library/Application Support/MYAI")
DEFAULT_ROUTER_WEIGHTS_PATH = os.path.join(APP_SUPPORT_MYAI, "models", "myai_router.json")
DEFAULT_DATA_DIR = os.path.join(APP_SUPPORT_MYAI, "training", "data")


def _extract_features(text: str, dim: int = FEATURE_DIM) -> Dict[int, float]:
    """Extracts L2-normalized hashed word unigrams, bigrams, and char 3-5 grams."""
    clean = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not clean:
        return {}
    counts: Dict[int, float] = {}

    words = re.findall(r"[a-z0-9_.\-/]+", clean)
    for w in words:
        idx = int(hashlib.blake2b(f"w:{w}".encode(), digest_size=4).hexdigest(), 16) % dim
        counts[idx] = counts.get(idx, 0.0) + 1.5

    for i in range(len(words) - 1):
        bg = f"{words[i]}_{words[i + 1]}"
        idx = int(hashlib.blake2b(f"b:{bg}".encode(), digest_size=4).hexdigest(), 16) % dim
        counts[idx] = counts.get(idx, 0.0) + 1.8

    padded = f"<{clean[:320]}>"
    for n in (3, 4, 5):
        for i in range(max(0, len(padded) - n + 1)):
            cg = padded[i : i + n]
            idx = int(hashlib.blake2b(f"c{n}:{cg}".encode(), digest_size=4).hexdigest(), 16) % dim
            counts[idx] = counts.get(idx, 0.0) + 0.45

    norm_sq = sum(v * v for v in counts.values())
    if norm_sq > 0.0:
        inv_norm = 1.0 / math.sqrt(norm_sq)
        for k in counts:
            counts[k] *= inv_norm
    return counts


class MyAINeuralRouter:
    """Pure-Python forward pass over scratch-trained MLX MLP weights (< 1 ms)."""

    def __init__(self, weights_path: str = DEFAULT_ROUTER_WEIGHTS_PATH):
        self.weights_path = weights_path
        self.loaded = False
        self.labels: Tuple[str, ...] = INTENT_LABELS
        self.feature_dim: int = FEATURE_DIM
        self.hidden_dim: int = HIDDEN_DIM
        self.w1: List[List[float]] = []  # [feature_dim][hidden_dim]
        self.b1: List[float] = []
        self.w2: List[List[float]] = []  # [hidden_dim][num_classes]
        self.b2: List[float] = []
        self.meta: Dict[str, object] = {}
        self.load()

    def load(self) -> bool:
        if not os.path.isfile(self.weights_path):
            self.loaded = False
            return False
        try:
            with open(self.weights_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.labels = tuple(data["labels"])
            self.feature_dim = int(data["feature_dim"])
            self.hidden_dim = int(data["hidden_dim"])
            self.w1 = data["w1"]
            self.b1 = data["b1"]
            self.w2 = data["w2"]
            self.b2 = data["b2"]
            self.meta = data.get("meta") or {}
            self.loaded = True
            return True
        except Exception:
            self.loaded = False
            return False

    def predict(self, text: str) -> Tuple[str, float]:
        """Returns (predicted_intent, confidence_probability)."""
        if not self.loaded:
            return ("chat", 0.0)
        feats = _extract_features(text, dim=self.feature_dim)
        if not feats:
            return ("chat", 0.0)

        h = list(self.b1)
        h_dim = self.hidden_dim
        w1 = self.w1
        for f_idx, f_val in feats.items():
            row = w1[f_idx]
            for j in range(h_dim):
                h[j] += f_val * row[j]

        # ReLU activation
        for j in range(h_dim):
            if h[j] < 0.0:
                h[j] = 0.0

        logits = list(self.b2)
        n_cls = len(self.labels)
        w2 = self.w2
        for j in range(h_dim):
            hj = h[j]
            if hj > 0.0:
                row2 = w2[j]
                for c in range(n_cls):
                    logits[c] += hj * row2[c]

        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        s = sum(exps) or 1.0
        probs = [e / s for e in exps]
        best_c = max(range(n_cls), key=lambda c: probs[c])
        return (self.labels[best_c], round(float(probs[best_c]), 4))


def _strip_prompt_wrapper(user_txt: str) -> str:
    txt = (user_txt or "").strip()
    m_edit = re.search(r"User Edit Instruction:\s*(.+)$", txt, flags=re.IGNORECASE | re.DOTALL)
    if m_edit:
        return m_edit.group(1).strip()
    m_req = re.search(r"User Request:\s*(.+)$", txt, flags=re.IGNORECASE | re.DOTALL)
    if m_req:
        return m_req.group(1).strip()
    return txt


def _infer_label_from_record(sys_txt: str, user_txt: str) -> Optional[str]:
    low_s = (sys_txt or "").lower()
    if "blender" in low_s or "bmesh" in low_s:
        return "blender"
    if "macos computer automation" in low_s:
        return "computer"
    if any(k in low_s for k in ("word document", "powerpoint", "pdf editing planner", "document editing planner")):
        return "doc_edit"
    if any(k in low_s for k in ("solve math", "helpful local ai", "grounded", "exact calculator")):
        return "chat"
    low_u = (user_txt or "").lower()
    if "blender" in low_u or "3d" in low_u:
        return "blender"
    return "chat"


def _curated_intent_samples() -> List[Tuple[str, int]]:
    c2i = {lbl: idx for idx, lbl in enumerate(INTENT_LABELS)}
    samples: List[Tuple[str, int]] = []

    blender_prompts = [
        "Build a metallic crimson supercar in Blender",
        "Build an antique brass and glass hourglass on a dark walnut pedestal",
        "Build a vintage rangefinder camera with glass lens",
        "Build a stainless steel espresso machine on a walnut counter",
        "Build a striped coastal lighthouse with glowing beacon",
        "Build a polished brass telescope on a wooden tripod",
        "Build a matte black sport superbike motorcycle",
        "Make a blue coffee mug on a wooden table in Blender",
        "Create a cozy wooden cabin with pine trees",
        "Work on top of this car and add glowing headlights and wider rims",
        "Add a rear spoiler and exhaust tips to the model in Blender",
        "Move the vase to the left in Blender",
        "Build a red rocket on a launchpad",
        "Sculpt a stylized fox with fur shader in 3D",
        "Render a 32-panel classic football in Blender",
        "Make a desk lamp next to a laptop",
        "Work on top of the current mug scene and add a coaster and golden spoon",
        "Add three stacked books and a desk lamp to the existing studio desk",
    ]
    doc_prompts = [
        "Create a 5 slide PowerPoint on renewable energy",
        "Make a Word document summarizing Q3 budgets on Desktop",
        "Edit paragraph 2 in report.docx to say Q4 target achieved",
        "Update slide 3 title to Product Roadmap 2027",
        "Replace 'draft' with 'final' in proposal.docx",
        "Delete slide 4 from deck.pptx",
        "Add a bullet point to slide 2 about latency improvements",
        "Create a formatted docx report on Mac security",
        "Rewrite conclusion paragraph in notes.docx",
        "Summarize my uploaded PDF contract",
        "Shorten slide 1 title, update two numbers on slide 2, and add a summary slide in deck.pptx",
        "Rewrite paragraph 3 formally, update the Pricing section, and add a Governance section in contract.docx",
    ]
    computer_prompts = [
        "Open Safari",
        "Open Finder and Downloads folder",
        "Check Mac health, CPU, RAM and battery",
        "Turn volume to 40 percent",
        "Mute system audio",
        "Take a screenshot",
        "Show what is currently in the clipboard",
        "List files on Desktop",
        "Open Notes and make a note for groceries",
        "Set a timer for 10 minutes",
        "Add Buy milk to my todo list",
        "What processes are using the most CPU",
        "Check free disk space on my Mac",
        "Open Blender application",
        "Find all log files in Desktop and save a report to a text file",
        "Run a Python script to summarize stats and copy the result to clipboard",
    ]
    chat_prompts = [
        "What is 18% of 450?",
        "Calculate compound interest on $1000 at 8% for 3 years",
        "Why is the sky blue?",
        "Explain how neural networks work in simple terms",
        "Write a Python function to reverse a linked list",
        "What is the capital of Japan?",
        "If a store sells 15 apples/day for 4 days and 20/day for 3 days how many total?",
        "Compare TCP and UDP briefly",
        "Hello who are you?",
        "What accuracy did MY AI reach?",
        "Write a Python function to merge overlapping intervals and explain its complexity",
        "Break down a 4-step plan to audit macOS storage and archive old folders safely",
    ]

    for p in blender_prompts:
        samples.append((p, c2i["blender"]))
    for p in doc_prompts:
        samples.append((p, c2i["doc_edit"]))
    for p in computer_prompts:
        samples.append((p, c2i["computer"]))
    for p in chat_prompts:
        samples.append((p, c2i["chat"]))
    return samples


def train_router(
    data_dir: str = DEFAULT_DATA_DIR,
    weights_path: str = DEFAULT_ROUTER_WEIGHTS_PATH,
    epochs: int = 35,
    lr: float = 4e-3,
) -> Dict[str, object]:
    """Trains the 2-layer neural intent router from scratch using Apple MLX on M1 GPU."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np

    c2i = {lbl: idx for idx, lbl in enumerate(INTENT_LABELS)}
    dataset: List[Tuple[str, int]] = []

    for fname in ("train.jsonl", "valid.jsonl", "curated_round2_extras.jsonl"):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    msgs = json.loads(ln).get("messages") or []
                except Exception:
                    continue
                sys_txt = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
                usr_txt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                clean_u = _strip_prompt_wrapper(usr_txt)
                lbl = _infer_label_from_record(sys_txt, clean_u)
                if clean_u and lbl in c2i:
                    dataset.append((clean_u, c2i[lbl]))

    # Replicate curated interactive examples so all 4 intents are well balanced
    curated = _curated_intent_samples()
    for _ in range(4):
        dataset.extend(curated)

    rng = random.Random(42)
    rng.shuffle(dataset)

    split = max(1, int(len(dataset) * 0.85))
    train_rows = dataset[:split]
    val_rows = dataset[split:]

    def vectorize(rows: List[Tuple[str, int]]) -> Tuple[np.ndarray, np.ndarray]:
        x = np.zeros((len(rows), FEATURE_DIM), dtype=np.float32)
        y = np.zeros((len(rows),), dtype=np.int32)
        for i, (txt, lbl) in enumerate(rows):
            for col, val in _extract_features(txt, dim=FEATURE_DIM).items():
                x[i, col] = val
            y[i] = lbl
        return x, y

    x_tr_np, y_tr_np = vectorize(train_rows)
    x_va_np, y_va_np = vectorize(val_rows)

    x_tr = mx.array(x_tr_np)
    y_tr = mx.array(y_tr_np)
    x_va = mx.array(x_va_np)
    y_va = mx.array(y_va_np)

    class RouterMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(FEATURE_DIM, HIDDEN_DIM)
            self.fc2 = nn.Linear(HIDDEN_DIM, len(INTENT_LABELS))

        def __call__(self, x):
            return self.fc2(nn.relu(self.fc1(x)))

    model = RouterMLP()
    mx.eval(model.parameters())
    optimizer = optim.Adam(learning_rate=lr)

    def loss_fn(m, x, y):
        logits = m(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="mean")
        l2 = 1e-4 * (mx.sum(m.fc1.weight * m.fc1.weight) + mx.sum(m.fc2.weight * m.fc2.weight))
        return ce + l2

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    batch_size = 64
    n_tr = len(train_rows)

    for epoch in range(1, epochs + 1):
        perm = np.random.RandomState(epoch + 100).permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            b_idx = mx.array(perm[start : start + batch_size])
            loss, grads = loss_and_grad(model, x_tr[b_idx], y_tr[b_idx])
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

    tr_preds = mx.argmax(model(x_tr), axis=1)
    va_preds = mx.argmax(model(x_va), axis=1)
    tr_acc = float(mx.mean(tr_preds == y_tr).item())
    va_acc = float(mx.mean(va_preds == y_va).item())

    # Export transposed W1 [feature_dim][hidden_dim] and W2 [hidden_dim][num_classes]
    w1_np = np.round(np.array(model.fc1.weight).T, 6)
    b1_np = np.round(np.array(model.fc1.bias), 6)
    w2_np = np.round(np.array(model.fc2.weight).T, 6)
    b2_np = np.round(np.array(model.fc2.bias), 6)

    os.makedirs(os.path.dirname(os.path.abspath(weights_path)), exist_ok=True)
    payload = {
        "labels": list(INTENT_LABELS),
        "feature_dim": FEATURE_DIM,
        "hidden_dim": HIDDEN_DIM,
        "w1": w1_np.tolist(),
        "b1": b1_np.tolist(),
        "w2": w2_np.tolist(),
        "b2": b2_np.tolist(),
        "meta": {
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
            "framework": "mlx-scratch-m1-gpu",
        },
    }
    tmp = f"{weights_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, weights_path)

    print(
        f"MYAI Neural Router trained from scratch via MLX M1 GPU: "
        f"train={len(train_rows)} ({tr_acc * 100:.1f}%), val={len(val_rows)} ({va_acc * 100:.1f}%) -> {weights_path}"
    )
    return payload["meta"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MY AI From-Scratch Neural Intent Router")
    parser.add_argument("--train", action="store_true", help="Train router from scratch via MLX")
    parser.add_argument("--test", type=str, default="", help="Predict intent for a sample text")
    args = parser.parse_args()

    if args.train:
        train_router()
    elif args.test:
        r = MyAINeuralRouter()
        print(r.predict(args.test))
    else:
        parser.print_help()
