"""Generate the path-planning notebooks in notebooks/kaggle_planning/.

Run:  python notebooks/build_planning_notebooks.py
      python notebooks/build_planning_notebooks.py --standalone DIR   (code packed inside, no GitHub clone)
      python notebooks/build_planning_notebooks.py --colab [04_rank ...]   (Google Colab, one T4, survives disconnects)
Kaggle's "GPU T4 x2" session has two GPUs, so every notebook runs two queues of experiments side by side.
"""
import argparse
import base64
import io
import json
import os
import zipfile

REPO = "https://github.com/jagan25-mj/NHRT.git"
BRANCH = "claude/project-thread-kwcadm"  # falls back to main once this branch is merged and deleted
H = 4.0  # training hours per HRM run
LORA = "--model hrm --mode lora --lr 3e-4 --weight_decay 0.1"
FULL = "--model hrm --mode full --lr 1e-4 --weight_decay 1.0"  # HRM's own maze recipe
EXACT = "--halt_target exact"
CONV = "--lr 1e-3 --weight_decay 0.01 --batch_size 64 --train_hours 0.6 --eval_every 1000 --log_every 200"


def lora(rank, seed, extra="", tag=""):
    return f"--run_name lora_r{rank}{tag}_s{seed} {LORA} --rank {rank} --seed {seed} --train_hours {H} {extra}".strip()


def full(seed, extra="", name="full"):
    return f"--run_name {name}_s{seed} {FULL} --seed {seed} --train_hours {H} {extra}".strip()


NOTEBOOKS = [
    dict(file="00_pilot", title="Pilot: check the pipeline and measure step time", hours=0.8,
         queues=[["--run_name pilot_lora " + LORA + " --rank 16 --train_hours 0.25 --eval_every 100 --log_every 10 --eval_base"],
                 ["--run_name pilot_full " + FULL + " --train_hours 0.25 --eval_every 100 --log_every 10"]]),
    dict(file="01_main_seed0", title="LoRA rank 16 and full fine-tuning, seed 0", hours=5,
         queues=[[lora(16, 0, "--eval_base")], [full(0)]]),
    dict(file="02_main_seed1", title="LoRA rank 16 and full fine-tuning, seed 1", hours=5, queues=[[lora(16, 1)], [full(1)]]),
    dict(file="03_main_seed2", title="LoRA rank 16 and full fine-tuning, seed 2", hours=5, queues=[[lora(16, 2)], [full(2)]]),
    dict(file="04_rank", title="LoRA rank 4 and rank 64", hours=5, queues=[[lora(4, 0)], [lora(64, 0)]]),
    dict(file="05_ablation", title="Label and halting-target ablation", hours=5,
         queues=[[lora(16, 0, "--labels single --halt_target exact", "_single_exact")],
                 [lora(16, 0, "--labels set --halt_target exact", "_set_exact")]]),
    dict(file="06_baselines", title="HRM from scratch, U-Net and Value Iteration Network", hours=5.5,
         queues=[[full(0, "--random_base", "scratch")],
                 [f"--run_name {m}_s{s} --model {m} --seed {s} {CONV}" for s in range(3) for m in ("unet", "vin")]]),
    dict(file="07_data", title="Data efficiency: 100 and 300 training maps per family", hours=5,
         queues=[[lora(16, 0, "--train_subset 100", "_n100")], [lora(16, 0, "--train_subset 300", "_n300")]]),
    dict(file="08_cost", title="Inference cost on the Kaggle host", hours=0.5, queues=None),
    dict(file="09_average", title="LoRA and full fine-tuning with weight averaging, seed 0", hours=5,
         queues=[[lora(16, 0, "--ema 0.999", "_ema")], [full(0, "--ema 0.999", "full_ema")]]),
    dict(file="10_control", title="Full fine-tuning with LoRA's weight decay and learning rate, seed 0", hours=5,
         queues=[[full(0, "--weight_decay 0.1", "full_wd01")],
                 [full(0, "--weight_decay 0.1 --lr 3e-4", "full_wd01_lr3e4")]]),
    # HRM's own halting target ("exact") did better in 05, so the main comparison is repeated with it.
    dict(file="11_exact_seed1", title="Exact halting target: LoRA rank 16 and full fine-tuning, seed 1", hours=5,
         queues=[[lora(16, 1, EXACT, "_exact")], [full(1, EXACT, "full_exact")]]),
    dict(file="12_exact_seed2", title="Exact halting target: LoRA rank 16 and full fine-tuning, seed 2", hours=5,
         queues=[[lora(16, 2, EXACT, "_exact")], [full(2, EXACT, "full_exact")]]),
    dict(file="13_exact_seed0", title="Exact halting target: full fine-tuning with HRM's and LoRA's weight decay, seed 0", hours=5,
         queues=[[full(0, EXACT, "full_exact")], [full(0, EXACT + " --weight_decay 0.1", "full_exact_wd01")]]),
    dict(file="14_exact_rank", title="Exact halting target: LoRA rank 4 and rank 64", hours=5,
         queues=[[lora(4, 0, EXACT, "_exact")], [lora(64, 0, EXACT, "_exact")]]),
    dict(file="15_exact_data", title="Exact halting target: 100 and 300 training maps per family", hours=5,
         queues=[[lora(16, 0, EXACT + " --train_subset 100", "_exact_n100")], [lora(16, 0, EXACT + " --train_subset 300", "_exact_n300")]]),
]


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


SETUP = f'''
import json, os, subprocess, sys, time
T0 = time.time()
os.chdir("/kaggle/working")
if not os.path.exists("NHRT"):
    for branch in ("{BRANCH}", "main"):
        if subprocess.run(["git", "clone", "--depth", "1", "-b", branch, "{REPO}", "NHRT"]).returncode == 0:
            break
os.chdir("/kaggle/working/NHRT")
print("commit", subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "pydantic", "huggingface_hub", "pyyaml"], check=True)
sys.path.insert(0, os.getcwd())
import torch
GPUS = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", [torch.cuda.get_device_name(i) for i in range(GPUS)])
assert GPUS >= 1, "Turn on the GPU: Settings > Accelerator > GPU T4 x2"
WORK = "/kaggle/temp"
OUT = "/kaggle/working/outputs"
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)
PATHS = f"--data_dir {{WORK}}/planning-30x30 --map_cache {{WORK}}/movingai --cache_dir {{WORK}}/checkpoints"
'''

DATA = '''
# Build the maps and download the checkpoint once, before the two GPU queues start
from huggingface_hub import snapshot_download
from planning import maps as M
M.build_dataset(f"{WORK}/planning-30x30", f"{WORK}/movingai")
snapshot_download(repo_id="sapientinc/HRM-checkpoint-maze-30x30-hard", local_dir=f"{WORK}/checkpoints/HRM-checkpoint-maze-30x30-hard")
info = json.load(open(f"{WORK}/planning-30x30/build_info.json"))
json.dump(info, open(f"{OUT}/data_info.json", "w"), indent=2)
for split, fams in info["counts"].items():
    for fam, c in fams.items():
        print(f"{split:6}{fam:10} n={c['n']:5}  path length {c['mean_len']:5.1f}  detour x{c['mean_ratio']:.2f}  blocked {100 * c['blocked']:4.1f}%  source maps {c['source_maps']}")
'''

SHOW = '''
# One example per map family: free cells white, obstacles black, cells on shortest paths blue
import matplotlib.pyplot as plt, numpy as np
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(1, 6, figsize=(18, 3.2))
i = 0
for split in ("test", "ood"):
    d = M.load_split(f"{WORK}/planning-30x30", split)
    for fam in dict.fromkeys(d["family"]):
        ax[i].imshow(d["labels_set"][np.flatnonzero(d["family"] == fam)[0]].reshape(30, 30), vmin=0, vmax=5,
                     cmap=ListedColormap(["grey", "black", "white", "green", "red", "deepskyblue"]))
        ax[i].set_title(f"{fam} ({split})"); ax[i].axis("off"); i += 1
plt.tight_layout(); plt.savefig(f"{OUT}/examples.png", dpi=150); plt.show()
'''


def run_cell(queues):
    return f'''
QUEUES = {json.dumps(queues, indent=4)}
if GPUS == 1:
    QUEUES = [QUEUES[0] + QUEUES[1]]  # one GPU: run everything in sequence (needs twice the time)

def script(gpu, runs):
    lines = [f"export CUDA_VISIBLE_DEVICES={{gpu}} OMP_NUM_THREADS=2"]
    for r in runs:
        name = r.split("--run_name ")[1].split()[0]
        lines.append(f"python -u -m planning.run {{r}} {{PATHS}} --out_dir {{OUT}} > {{OUT}}/{{name}}.log 2>&1 || echo FAILED {{name}}")
    return "\\n".join(lines)

NAMES = [r.split("--run_name ")[1].split()[0] for q in QUEUES for r in q]
procs = [subprocess.Popen(["bash", "-c", script(i, q)]) for i, q in enumerate(QUEUES)]
seen = {{n: 0 for n in NAMES}}
while True:
    alive = any(p.poll() is None for p in procs)
    for n in NAMES:  # copy new validation, test and error lines into the notebook log
        path = f"{{OUT}}/{{n}}.log"
        if os.path.exists(path):
            lines = open(path).read().splitlines()
            fresh = lines[seen[n]:]
            seen[n] = len(lines)
            keep = [l for l in fresh if not l.startswith("[train]")] + [l for l in fresh if l.startswith("[train]")][-1:]
            for l in keep:
                print(f"{{(time.time() - T0) / 3600:5.2f}}h {{n}}: {{l}}", flush=True)
    if not alive:
        break
    time.sleep(120)
missing = [n for n in NAMES if not os.path.exists(f"{{OUT}}/{{n}}/results.json")]
print("finished runs:", [n for n in NAMES if n not in missing], "| failed runs:", missing)
'''


TABLE = '''
print(f"{'run':<26}{'split':<6}{'family':<11}{'optimal':>9}{'95% CI':>12}{'verified':>10}{'connected':>11}{'ACT opt.':>10}{'steps':>7}{'exp./A*':>9}{'fallback':>10}")
for n in NAMES:
    p = f"{OUT}/{n}/results.json"
    if not os.path.exists(p):
        continue
    R = json.load(open(p))
    for tag, label in (("frozen_base", " (base)"), ("finetuned", "")):
        for split, fams in R.get(tag, {}).items():
            for fam, m in fams.items():
                if fam == "optimal_by_step":
                    continue
                lo, hi = m["full_optimal_ci95"]
                print(f"{n + label:<26}{split:<6}{fam:<11}{m['full_optimal']:>8.1f}%{f'{lo:.0f}-{hi:.0f}%':>12}{m['full_verified']:>9.1f}%"
                      f"{m['full_connected']:>10.1f}%{m['act_optimal']:>9.1f}%{m['halt_step']:>7.1f}{m['expansion_ratio']:>9.2f}{m['fallback_rate']:>9.1f}%")
    t = R["training"]
    print(f"   {R['params']['trainable']:,} trainable ({R['params']['trainable_pct']:.2f}%), {t['steps']:,} steps at {t['sec_per_step']:.2f} s, "
          f"{t['hours']:.2f} h, peak GPU {t['peak_gpu_gb']:.1f} GB, best step {R['best_step']}")
if missing:
    for n in missing:
        print(f"--- last lines of {n}.log"); print("\\n".join(open(f"{OUT}/{n}.log").read().splitlines()[-25:]) if os.path.exists(f"{OUT}/{n}.log") else "never started")
    raise RuntimeError(f"runs failed: {missing}")
'''

COST = '''
!python -u -m planning.cost {PATHS} --out {OUT}/cost.json
C = json.load(open(f"{OUT}/cost.json"))
print(C["gpu"], "|", C["cpu"], "| threads", C["cpu_threads"])
print("A*:", C["astar"])
print(f"{'model':<18}{'device':<7}{'batch':>6}{'ms/step':>10}{'p95':>9}{'peak GB':>9}{'watts':>8}")
for s in C["steps"]:
    print(f"{s['model']:<18}{s['device']:<7}{s['batch']:>6}{s['median_ms']:>10.2f}{s['p95_ms']:>9.2f}{s.get('peak_gb') or float('nan'):>9.2f}{s.get('power_w') or float('nan'):>8.0f}")
print(C["adapters"])
'''

FINISH = '''
subprocess.run(["rm", "-rf", "/kaggle/working/NHRT"])
print(f"notebook wall time {(time.time() - T0) / 3600:.2f} h")
print(sorted(os.listdir(OUT)))
# One small file with all results. Model weights (.pt) are left out.
import zipfile
pack = f"/kaggle/working/results_{NAMES[0]}.zip" if "NAMES" in globals() else "/kaggle/working/results_cost.zip"
with zipfile.ZipFile(pack, "w", zipfile.ZIP_DEFLATED) as z:
    for folder, _, files in os.walk(OUT):
        for f in files:
            if not f.endswith((".pt", ".tmp")):
                z.write(os.path.join(folder, f), os.path.relpath(os.path.join(folder, f), OUT))
print("send back:", pack, f"{os.path.getsize(pack) / 1e6:.1f} MB")
'''


def colab_setup():
    """Setup for Colab: one GPU, a fresh machine every session, results kept on Google Drive."""
    code = SETUP.replace("/kaggle/working/outputs", "/content/drive/MyDrive/nhrt-planning/outputs")
    code = code.replace("/kaggle/working", "/content").replace("/kaggle/temp", "/content/temp")
    mount = 'from google.colab import drive\ndrive.mount("/content/drive")\n'
    return mount + code.replace("Turn on the GPU: Settings > Accelerator > GPU T4 x2", "Turn on the GPU: Runtime > Change runtime type > T4 GPU")


COLAB_RUN = """
# Runs one experiment after another. Finished runs are skipped and a half-finished run continues from its last saved state.
RUNS = {runs}
NAMES = [r.split("--run_name ")[1].split()[0] for r in RUNS]
for n, r in zip(NAMES, RUNS):
    if os.path.exists(f"{{OUT}}/{{n}}/results.json"):
        print("already finished:", n)
        continue
    cmd = f"set -o pipefail; python -u -m planning.run {{r}} --resume {{PATHS}} --out_dir {{OUT}} 2>&1 | tee -a {{OUT}}/{{n}}.log"
    p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        print(f"{{(time.time() - T0) / 3600:5.2f}}h {{n}}: {{line}}", end="", flush=True)
    print("exit code", p.wait())
missing = [n for n in NAMES if not os.path.exists(f"{{OUT}}/{{n}}/results.json")]
print("finished runs:", [n for n in NAMES if n not in missing], "| not finished:", missing)
"""


def colab_notebook(nb):
    runs = [r for q in nb["queues"] or [] for r in q]
    intro = f"""
# NHRT path planning {nb['file'][:2]} on Google Colab: {nb['title'].replace('Kaggle', 'Colab')}

Same code, data and training time per run as the Kaggle notebooks. Colab gives one T4, so runs go one after another.

- **Settings:** Runtime > Change runtime type > **T4 GPU**, then Runtime > **Run all**, and allow Google Drive when asked
- **Session time:** about {5 * len(runs) or 0.5:g} h. Results land in Google Drive under `nhrt-planning/outputs`
"""
    if runs:
        intro += "- **After a disconnect:** press Run all again. The run continues and loses about 10 to 15 minutes at most\n"
    cells = [cell("markdown", intro), cell("code", colab_setup()), cell("code", DATA.replace(", before the two GPU queues start", ""))]
    cells += [cell("code", COLAB_RUN.format(runs=json.dumps(runs, indent=4))), cell("code", TABLE)] if runs else [cell("code", COST)]
    return {"cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 0}


def packed_code():
    """The Python files the notebooks need, as a base64 zip."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = ["lora_hrm.py"] + [os.path.join(d, f) for d in ("planning", "models", "models/hrm")
                               for f in sorted(os.listdir(os.path.join(root, d))) if f.endswith(".py")]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(root, f), f)
    return base64.b64encode(buf.getvalue()).decode()


def standalone_setup():
    start, end = SETUP.index('if not os.path.exists("NHRT")'), SETUP.index("subprocess.run([sys.executable")
    unpack = f'''import base64, io, zipfile
CODE = "{packed_code()}"  # zip of lora_hrm.py, models/ and planning/ from the NHRT repository
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("NHRT")
os.chdir("/kaggle/working/NHRT")
'''
    return SETUP[:start] + unpack + SETUP[end:]


def notebook(nb, setup=SETUP):
    runs = [r.split("--run_name ")[1].split()[0] for q in nb["queues"] or [] for r in q]
    intro = f"""
# NHRT path planning {nb['file'][:2]}: {nb['title']}

Adapts the public HRM maze checkpoint (27.3M parameters) to robot path planning on 30x30 occupancy maps, in simulation.

- **Runs:** {', '.join(f'`{r}`' for r in runs) or 'timing only, no training'}
- **Train and test families:** city streets, rooms, warehouses. **Unseen test families:** game maps, mazes, random obstacles
- **Settings:** Accelerator **GPU T4 x2**, Internet **on**, then **Save Version > Save & Run All (Commit)**
- **Session time:** about {nb['hours']:g} h. Results land in `/kaggle/working/outputs/`
"""
    cells = [cell("markdown", intro), cell("code", setup), cell("code", DATA), cell("code", SHOW)]
    cells += [cell("code", COST)] if nb["queues"] is None else [cell("code", run_cell(nb["queues"])), cell("code", TABLE)]
    cells.append(cell("code", FINISH))
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}},
        "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--standalone", metavar="DIR", help="write notebooks with the code packed inside to DIR")
    ap.add_argument("--colab", nargs="*", metavar="NAME", help="write notebooks/colab_planning/ for these notebooks")
    args = ap.parse_args()
    if args.colab is not None:
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colab_planning")
        os.makedirs(out, exist_ok=True)
        for nb in NOTEBOOKS:
            if nb["file"] in (args.colab or ["04_rank", "05_ablation", "07_data", "08_cost"]):
                with open(os.path.join(out, nb["file"] + "_colab.ipynb"), "w") as f:
                    json.dump(colab_notebook(nb), f, indent=1)
                print("colab_planning/" + nb["file"] + "_colab.ipynb")
        raise SystemExit
    out = args.standalone or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_planning")
    setup = standalone_setup() if args.standalone else SETUP
    os.makedirs(out, exist_ok=True)
    for nb in NOTEBOOKS:
        with open(os.path.join(out, nb["file"] + ".ipynb"), "w") as f:
            json.dump(notebook(nb, setup), f, indent=1)
        print(f"{nb['file']:<16}{nb['hours']:>5} h  {nb['title']}")
    print("total session hours:", sum(n["hours"] for n in NOTEBOOKS))
