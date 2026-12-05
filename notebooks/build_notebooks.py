"""Generate the 8 Kaggle notebooks in notebooks/kaggle/ from one template.

Run:  python notebooks/build_notebooks.py
Edit CONFIGS below and re-run to change the sweep; every notebook stays in sync.
"""
import json
import os

# Training budgets assume ~2.2 s/step at batch 64 on one T4 (the paper's LoRA run: 6,248 steps in under 4 h).
# Every budget leaves at least 45 minutes for setup and evaluation inside Kaggle's 12 h session limit.
CONFIGS = [
    dict(id=1, name="lora_r4_attn",  mode="lora", rank=4,   targets=["qkv_proj", "o_proj"], hours=1.5,   trainable=107_522),
    dict(id=2, name="lora_r8_attn",  mode="lora", rank=8,   targets=["qkv_proj", "o_proj"], hours=2.5,   trainable=205_826),
    dict(id=3, name="lora_r8_all",   mode="lora", rank=8,   targets=None,                   hours=3.75,  trainable=566_274),
    dict(id=4, name="lora_r16_all",  mode="lora", rank=16,  targets=None,                   hours=5.0,   trainable=1_123_330),
    dict(id=5, name="lora_r32_all",  mode="lora", rank=32,  targets=None,                   hours=6.5,   trainable=2_237_442),
    dict(id=6, name="lora_r64_all",  mode="lora", rank=64,  targets=None,                   hours=8.0,   trainable=4_465_666),
    dict(id=7, name="lora_r128_all", mode="lora", rank=128, targets=None,                   hours=9.5,   trainable=8_922_114),
    dict(id=8, name="full_ft",       mode="full", rank=0,   targets=None,                   hours=10.75, trainable=27_272_194),
]
# LoRA: higher LR is standard for adapters; the token embedding + LM head (8,192 params) also train so the
# 9x9 vocabulary can re-map to 6x6. Full fine-tuning keeps HRM's own Sudoku recipe (lr 7e-5, wd 1.0).
HPARAMS = {"lora": dict(lr=3e-4, wd=0.1, extra="--train_io"), "full": dict(lr=7e-5, wd=1.0, extra="")}
BASE_PARAMS = 27_272_194
ALL = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
REPO = "https://github.com/jagan25-mj/NHRT.git"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def describe(c):
    if c["mode"] == "full":
        return "Full fine-tuning (all weights trainable, upper bound)"
    t = "attention only (qkv, o)" if c["targets"] else "all four projections"
    return f"LoRA rank {c['rank']}, alpha {2 * c['rank']}, {t}, + embed/head"


def table():
    rows = ["| # | Configuration | Trainable params | % of base | Training budget | Est. steps |",
            "|---|---|---|---|---|---|"]
    for c in CONFIGS:
        rows.append(f"| {c['id']} | {describe(c)} | {c['trainable']:,} | {100 * c['trainable'] / BASE_PARAMS:.2f}% "
                    f"| {c['hours']:g} h | ~{int(c['hours'] * 3600 / 2.2):,} |")
    return "\n".join(rows)


def notebook(c):
    targets = c["targets"] or ALL
    title = f"NHRT {c['id']}/8: {describe(c)}"
    cells = [
        md(f"""
# {title}

Fine-tunes the pretrained HRM (ACT, 27.3M params, `{'sapientinc/HRM-checkpoint-sudoku-extreme'}`) on 6x6 Sudoku
and evaluates it. Part of an 8-notebook sweep where trainable parameters and session time both increase.

| Setting | Value |
|---|---|
| Mode | {c['mode']} |
| Trainable parameters | {c['trainable']:,} ({100 * c['trainable'] / BASE_PARAMS:.2f}% of {BASE_PARAMS:,}) |
| Training budget | {c['hours']:g} h wall clock (training stops here, then evaluates) |
| Data | 1,000 train / 100 val (paper split) / 1,000 extra test puzzles, 20 blanks, seed 0 |
| Optimiser | AdamW, lr {HPARAMS[c['mode']]['lr']:g}, weight decay {HPARAMS[c['mode']]['wd']:g}, batch 64, 2,000 warmup steps, then constant LR |
| Augmentation | random Sudoku symmetries per sample (band/row/stack/column shuffles + digit relabelling) |

**Before running:** Settings → Accelerator **GPU T4 x1**, Internet **on**. Use **Save Version → Save & Run All (Commit)**
so the run continues after you close the browser. Results land in `/kaggle/working/outputs/{c['name']}/`.

**Reported:** frozen base accuracy (no training), then fine-tuned cell, blank-cell, puzzle (with 95% Wilson interval)
and Q-halt accuracy, plus accuracy when the Q-head decides when to stop.
"""),
        code(f"""
# ---- configuration (edit here) ----
RUN_NAME    = "{c['name']}"
MODE        = "{c['mode']}"
RANK        = {c['rank']}
TARGETS     = {targets!r}
TRAIN_HOURS = {c['hours']}
LR          = {HPARAMS[c['mode']]['lr']!r}
WEIGHT_DECAY= {HPARAMS[c['mode']]['wd']!r}
SEED        = 0          # change and re-run to measure seed variance
REPO_BRANCH = "main"
EXTRA_ARGS  = "{HPARAMS[c['mode']]['extra']}"  # paper recipe instead: "--no_augment" with LR 7e-5, WEIGHT_DECAY 1.0
                         # "--dtype float16" may run faster on the T4 (untested)
"""),
        code(f"""
import os, subprocess, sys, time
NOTEBOOK_START = time.time()
# Works on Kaggle (/kaggle/working), Google Colab (/content) or any Linux machine with a GPU
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else os.getcwd())
os.chdir(WORK)
if not os.path.exists("NHRT/lora_hrm.py"):
    subprocess.run(["rm", "-rf", "NHRT"])
    subprocess.run(["git", "clone", "--depth", "1", "-b", REPO_BRANCH, "{REPO}", "NHRT"], check=True)
    if not os.path.exists("NHRT/lora_hrm.py"):  # PR not merged yet: use the PR branch
        subprocess.run(["rm", "-rf", "NHRT"])
        subprocess.run(["git", "clone", "--depth", "1", "-b", "kaggle-lora-sweep", "{REPO}", "NHRT"], check=True)
os.chdir(f"{{WORK}}/NHRT")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "pydantic", "huggingface_hub", "pyyaml"], check=True)
import torch
print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU: enable the T4 accelerator")
"""),
        code("""
targets = " ".join(TARGETS)
lora_args = f"--rank {RANK} --targets {targets}" if MODE == "lora" else ""
cmd = (f"python -u lora_hrm.py --run_name {RUN_NAME} --mode {MODE} {lora_args} "
       f"--train_hours {TRAIN_HOURS} --lr {LR} --weight_decay {WEIGHT_DECAY} --seed {SEED} --out_dir {WORK}/outputs "
       f"--cache_dir {WORK}/checkpoints {EXTRA_ARGS}")
print(cmd)
!{cmd}
"""),
        md("## Results"),
        code("""
import json
R = json.load(open(f"{WORK}/outputs/{RUN_NAME}/results.json"))
p, t = R["params"], R["training"]
print(f"{RUN_NAME}: {p['trainable']:,} trainable ({p['trainable_pct']:.2f}%), {t['steps']:,} steps, "
      f"{t['hours']:.2f} h training ({t['sec_per_step']:.2f} s/step, stop: {t['stop_reason']}), {R['total_hours']:.2f} h total")
print(f"\\n{'model':<12}{'split':<10}{'cell':>8}{'blank':>8}{'puzzle':>9}{'95% CI':>12}{'Q-halt':>8}{'ACT puzzle':>12}{'ACT steps':>10}")
for tag in ("frozen_base", "finetuned"):
    for split, m in R.get(tag, {}).items():
        lo, hi = m["puzzle_acc_ci95"]
        print(f"{tag:<12}{split:<10}{m['cell_acc']:>7.2f}%{m['blank_cell_acc']:>7.2f}%{m['puzzle_acc']:>8.2f}%"
              f"{f'{lo:.0f}-{hi:.0f}%':>12}{m['q_halt_acc']:>7.2f}%{m['act_puzzle_acc']:>11.2f}%{m['act_mean_steps']:>10.1f}")
"""),
        code("""
# Learning curve on the 100 validation puzzles
import matplotlib.pyplot as plt
curve = R["training"]["curve"]
if curve:
    s = [c["step"] for c in curve]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(s, [c["cell_acc"] for c in curve], label="cell"); ax[0].plot(s, [c["blank_cell_acc"] for c in curve], label="blank cell")
    ax[1].plot(s, [c["puzzle_acc"] for c in curve], label="puzzle"); ax[1].plot(s, [c["q_halt_acc"] for c in curve], label="Q-halt")
    for a in ax: a.set_xlabel("step"); a.set_ylabel("%"); a.legend(); a.grid(alpha=.3)
    fig.suptitle(RUN_NAME); plt.tight_layout()
    plt.savefig(f"{WORK}/outputs/{RUN_NAME}/curve.png", dpi=150); plt.show()
"""),
        code("""
# McNemar exact test: does fine-tuning solve different puzzles than the frozen base? (1,000-puzzle test set)
import numpy as np
from scipy.stats import binomtest
P = np.load(f"{WORK}/outputs/{RUN_NAME}/per_puzzle_solved.npz")
if "frozen_base_test1000" in P:
    a, b = P["frozen_base_test1000"].astype(bool), P["finetuned_test1000"].astype(bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    pval = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    print(f"fine-tuned only: {n01}, base only: {n10}, McNemar p = {pval:.3g}")
"""),
        code("""
# One CSV row per run, for the paper table (collect rows from all 8 notebooks with notebooks/collect_results.py)
import csv
f, v = R["finetuned"]["val100"], R.get("frozen_base", {}).get("val100", {})
te = R["finetuned"].get("test1000", {})
row = dict(run=RUN_NAME, trainable=p["trainable"], trainable_pct=round(p["trainable_pct"], 2),
           steps=t["steps"], train_hours=round(t["hours"], 2),
           base_cell=round(v.get("cell_acc", float("nan")), 2), base_puzzle=round(v.get("puzzle_acc", float("nan")), 2),
           cell=round(f["cell_acc"], 2), blank_cell=round(f["blank_cell_acc"], 2), puzzle=round(f["puzzle_acc"], 2),
           q_halt=round(f["q_halt_acc"], 2), test1000_puzzle=round(te.get("puzzle_acc", float("nan")), 2))
with open(f"{WORK}/outputs/{RUN_NAME}/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)
print(row)
print(f"notebook wall time: {(time.time() - NOTEBOOK_START) / 3600:.2f} h")
"""),
    ]
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
        "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle")
    os.makedirs(out, exist_ok=True)
    smoke = dict(id=0, name="smoke_test", mode="lora", rank=8, targets=None, hours=0.2, trainable=566_274)
    nb = notebook(smoke)
    nb["cells"][1]["source"] = [l.replace('EXTRA_ARGS  = "--train_io"', 'EXTRA_ARGS  = "--train_io --log_every 20 --eval_every 200"')
                                for l in nb["cells"][1]["source"]]
    nb["cells"][0]["source"].insert(1, "\n**Smoke test:** 12 minutes of training to check the pipeline and measure s/step on a T4 before the long runs.\n")
    with open(os.path.join(out, "00_smoke_test.ipynb"), "w") as f:
        json.dump(nb, f, indent=1)
    for c in CONFIGS:
        path = os.path.join(out, f"{c['id']:02d}_{c['name']}.ipynb")
        with open(path, "w") as f:
            json.dump(notebook(c), f, indent=1)
        print("wrote", path)
    print()
    print(table())
