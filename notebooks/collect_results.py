"""Combine results.json files from the 8 Kaggle runs into one paper table.

Download each notebook's /kaggle/working/outputs/<run>/results.json into one folder, then:
    python notebooks/collect_results.py path/to/folder          # prints Markdown + LaTeX rows
"""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "outputs"
rows = []
for f in sorted(glob.glob(os.path.join(root, "**", "results.json"), recursive=True)):
    R = json.load(open(f))
    fb = R.get("frozen_base", {}).get("val100", {})
    ft, te = R["finetuned"]["val100"], R["finetuned"].get("test1000", {})
    rows.append((R["params"]["trainable"], R["run_name"], R["params"]["trainable_pct"], R["training"]["steps"],
                 R["training"]["hours"], fb.get("cell_acc"), fb.get("puzzle_acc"), ft["cell_acc"], ft["blank_cell_acc"],
                 ft["puzzle_acc"], ft["puzzle_acc_ci95"], ft["q_halt_acc"], te.get("puzzle_acc")))
rows.sort()
na = lambda v: "n/a" if v is None else f"{v:.2f}"
print("| run | trainable | % | steps | h | base cell | base puzzle | cell | blank cell | puzzle (95% CI) | Q-halt | test-1000 puzzle |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[1]} | {r[0]:,} | {r[2]:.2f} | {r[3]:,} | {r[4]:.2f} | {na(r[5])} | {na(r[6])} | {r[7]:.2f} | {r[8]:.2f} "
          f"| {r[9]:.2f} ({r[10][0]:.0f}-{r[10][1]:.0f}) | {r[11]:.2f} | {na(r[12])} |")
print("\n% LaTeX rows: run & trainable & steps & cell & puzzle & Q-halt")
for r in rows:
    print(f"{r[1].replace('_', chr(92) + '_')} & {r[0]:,} & {r[3]:,} & {r[7]:.2f}\\% & {r[9]:.2f}\\% & {r[11]:.2f}\\% \\\\")
