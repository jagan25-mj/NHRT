# NHRT: LoRA fine-tuning of HRM on 6x6 Sudoku

This fork fine-tunes the pretrained HRM (ACT, 27.3M parameters, `sapientinc/HRM-checkpoint-sudoku-extreme`)
on 6x6 Sudoku with LoRA, on a single Kaggle T4.

* `lora_hrm.py`: one script for data, base-checkpoint loading, frozen-base evaluation, LoRA / full fine-tuning
  under a wall-clock budget, and final evaluation (cell, blank-cell, puzzle with 95% CI, Q-halt, ACT halting).
* `notebooks/kaggle/`: 8 ready-to-run Kaggle notebooks (regenerate with `python notebooks/build_notebooks.py`).
* `notebooks/collect_results.py`: merges the 8 `results.json` files into one table.
* `notebooks/paper_runs/`: the two notebooks behind the paper's current numbers (scratch HRB, ACT-2 LoRA).
* `pretrain.py` + `config/arch/hrm_hrb_v1.yaml`: the scratch HRB baseline.

| # | Configuration | Trainable params | % of base | Training budget | Est. steps |
|---|---|---|---|---|---|
| 1 | LoRA rank 4, alpha 8, attention only (qkv, o), + embed/head | 107,522 | 0.39% | 1.5 h | ~2,454 |
| 2 | LoRA rank 8, alpha 16, attention only (qkv, o), + embed/head | 205,826 | 0.75% | 2.5 h | ~4,090 |
| 3 | LoRA rank 8, alpha 16, all four projections, + embed/head | 566,274 | 2.08% | 3.75 h | ~6,136 |
| 4 | LoRA rank 16, alpha 32, all four projections, + embed/head | 1,123,330 | 4.12% | 5 h | ~8,181 |
| 5 | LoRA rank 32, alpha 64, all four projections, + embed/head | 2,237,442 | 8.20% | 6.5 h | ~10,636 |
| 6 | LoRA rank 64, alpha 128, all four projections, + embed/head | 4,465,666 | 16.37% | 8 h | ~13,090 |
| 7 | LoRA rank 128, alpha 256, all four projections, + embed/head | 8,922,114 | 32.72% | 9.5 h | ~15,545 |
| 8 | Full fine-tuning (all weights trainable, upper bound) | 27,272,194 | 100.00% | 10.75 h | ~17,590 |

Quick local run: `python lora_hrm.py --run_name lora_r8_all --rank 8 --train_io --lr 3e-4 --weight_decay 0.1 --train_hours 3.75`

## Robot path planning on occupancy maps (journal extension)

Adapts the public HRM maze checkpoint to shortest-path planning on 30x30 occupancy maps, in simulation.
Training maps come from city streets and rooms (Moving AI benchmark) and generated warehouses. Game maps, mazes and
random obstacles are kept for testing on unseen map types. No source map is shared between splits.

* `planning/maps.py`: map download, cropping, splits, and labels that mark every cell on a shortest path.
* `planning/run.py`: train and evaluate one configuration (LoRA, full fine-tuning, HRM from scratch, U-Net, VIN).
* `planning/search.py`: A*, and search inside the predicted corridor with an A* fallback.
* `planning/cost.py`: latency, memory and power on the host it runs on.
* `notebooks/kaggle_planning/`: Kaggle notebooks (regenerate with `python notebooks/build_planning_notebooks.py`).
* `notebooks/colab_planning/`: Google Colab versions of notebooks 04, 05, 07 and 08 (add `--colab`). They use one T4, keep results on Google Drive and continue after a disconnect.
* `tests/test_planning.py`: offline tests, `python -m pytest tests/test_planning.py`.

---

# Hierarchical Reasoning Model

![](./assets/hrm.png)

Reasoning, the process of devising and executing complex goal-oriented action sequences, remains a critical challenge in AI.
Current large language models (LLMs) primarily employ Chain-of-Thought (CoT) techniques, which suffer from brittle task decomposition, extensive data requirements, and high latency. Inspired by the hierarchical and multi-timescale processing in the human brain, we propose the Hierarchical Reasoning Model (HRM), a novel recurrent architecture that attains significant computational depth while maintaining both training stability and efficiency.
HRM executes sequential reasoning tasks in a single forward pass without explicit supervision of the intermediate process, through two interdependent recurrent modules: a high-level module responsible for slow, abstract planning, and a low-level module handling rapid, detailed computations. With only 27 million parameters, HRM achieves exceptional performance on complex reasoning tasks using only 1000 training samples. The model operates without pre-training or CoT data, yet achieves nearly perfect performance on challenging tasks including complex Sudoku puzzles and optimal path finding in large mazes.
Furthermore, HRM outperforms much larger models with significantly longer context windows on the Abstraction and Reasoning Corpus (ARC), a key benchmark for measuring artificial general intelligence capabilities.
These results underscore HRM’s potential as a transformative advancement toward universal computation and general-purpose reasoning systems.

Read Our Paper: [https://arxiv.org/abs/2506.21734](https://arxiv.org/abs/2506.21734)

**Join Our Discord Community: [https://discord.gg/sapient](https://discord.gg/sapient)**


## Quick Start Guide 🚀

### Prerequisites ⚙️

Ensure PyTorch and CUDA are installed. The repo needs CUDA extensions to be built. If not present, run the following commands:

```bash
# Install CUDA 12.6
CUDA_URL=https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_560.35.05_linux.run

wget -q --show-progress --progress=bar:force:noscroll -O cuda_installer.run $CUDA_URL
sudo sh cuda_installer.run --silent --toolkit --override

export CUDA_HOME=/usr/local/cuda-12.6

# Install PyTorch with CUDA 12.6
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu126

pip3 install torch torchvision torchaudio --index-url $PYTORCH_INDEX_URL

# Additional packages for building extensions
pip3 install packaging ninja wheel setuptools setuptools-scm
```

Then install FlashAttention. For Hopper GPUs, install FlashAttention 3

```bash
git clone git@github.com:Dao-AILab/flash-attention.git
cd flash-attention/hopper
python setup.py install
```

For Ampere or earlier GPUs, install FlashAttention 2

```bash
pip3 install flash-attn
```

## Install Python Dependencies 🐍

```bash
pip install -r requirements.txt
```

## W&B Integration 📈

This project uses [Weights & Biases](https://wandb.ai/) for experiment tracking and metric visualization. Ensure you're logged in:

```bash
wandb login
```

## Run Experiments

### Quick Demo: Sudoku Solver 💻🗲

Train a master-level Sudoku AI capable of solving extremely difficult puzzles on a modern laptop GPU. 🧩

```bash
# Download and build Sudoku dataset
python dataset/build_sudoku_dataset.py --output-dir data/sudoku-extreme-1k-aug-1000  --subsample-size 1000 --num-aug 1000

# Start training (single GPU, smaller batch size)
OMP_NUM_THREADS=8 python pretrain.py data_path=data/sudoku-extreme-1k-aug-1000 epochs=20000 eval_interval=2000 global_batch_size=384 lr=7e-5 puzzle_emb_lr=7e-5 weight_decay=1.0 puzzle_emb_weight_decay=1.0
```

Runtime: ~10 hours on a RTX 4070 laptop GPU

## Trained Checkpoints 🚧

 - [ARC-AGI-2](https://huggingface.co/sapientinc/HRM-checkpoint-ARC-2)
 - [Sudoku 9x9 Extreme (1000 examples)](https://huggingface.co/sapientinc/HRM-checkpoint-sudoku-extreme)
 - [Maze 30x30 Hard (1000 examples)](https://huggingface.co/sapientinc/HRM-checkpoint-maze-30x30-hard)

To use the checkpoints, see Evaluation section below.

## Full-scale Experiments 🔵

Experiments below assume an 8-GPU setup.

### Dataset Preparation

```bash
# Initialize submodules
git submodule update --init --recursive

# ARC-1
# ARC builders were removed from this fork; see the upstream HRM repo
# ARC-2

# Sudoku-Extreme
python dataset/build_sudoku_dataset.py  # Full version
python dataset/build_sudoku_dataset.py --output-dir data/sudoku-extreme-1k-aug-1000  --subsample-size 1000 --num-aug 1000  # 1000 examples

# Maze
python dataset/build_maze_dataset.py  # 1000 examples
```

### Dataset Visualization

Explore the puzzles visually:

* Open `puzzle_visualizer.html` in your browser.
* Upload the generated dataset folder located in `data/...`.

## Launch experiments

### Small-sample (1K)

ARC-1:

```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py 
```

*Runtime:* ~24 hours

ARC-2:

```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py data_path=data/arc-2-aug-1000
```

*Runtime:* ~24 hours (checkpoint after 8 hours is often sufficient)

Sudoku Extreme (1k):

```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py data_path=data/sudoku-extreme-1k-aug-1000 epochs=20000 eval_interval=2000 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0
```

*Runtime:* ~10 minutes

Maze 30x30 Hard (1k):

```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py data_path=data/maze-30x30-hard-1k epochs=20000 eval_interval=2000 lr=1e-4 puzzle_emb_lr=1e-4 weight_decay=1.0 puzzle_emb_weight_decay=1.0
```

*Runtime:* ~1 hour

### Full Sudoku-Hard

```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 pretrain.py data_path=data/sudoku-hard-full epochs=100 eval_interval=10 lr_min_ratio=0.1 global_batch_size=2304 lr=3e-4 puzzle_emb_lr=3e-4 weight_decay=0.1 puzzle_emb_weight_decay=0.1 arch.loss.loss_type=softmax_cross_entropy arch.L_cycles=8 arch.halt_max_steps=8 arch.pos_encodings=learned
```

*Runtime:* ~2 hours

## Evaluation

Evaluate your trained models:

* Check `eval/exact_accuracy` in W&B.
* For ARC-AGI, follow these additional steps:

```bash
OMP_NUM_THREADS=8 torchrun --nproc-per-node 8 evaluate.py checkpoint=<CHECKPOINT_PATH>
```

* Then use the provided `arc_eval.ipynb` notebook to finalize and inspect your results.

## Notes

 - Small-sample learning typically exhibits accuracy variance of around ±2 points.
 - For Sudoku-Extreme (1,000-example dataset), late-stage overfitting may cause numerical instability during training and Q-learning. It is advisable to use early stopping once the training accuracy approaches 100%.

## Citation 📜

```bibtex
@misc{wang2025hierarchicalreasoningmodel,
      title={Hierarchical Reasoning Model}, 
      author={Guan Wang and Jin Li and Yuhao Sun and Xing Chen and Changling Liu and Yue Wu and Meng Lu and Sen Song and Yasin Abbasi Yadkori},
      year={2025},
      eprint={2506.21734},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
}
```

## 🗓️ Work Log & Evaluation Results

| Date | Puzzle Type | Work Done / Model | Evaluation Results (Accuracy) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **July 13, 2026** | **9x9 Sudoku** | LoRA Fine-Tuning (base HRM checkpoint) | *Failed (12h Timeout)* | Kaggle timed out at 43200s (Exit 137). Root cause: dataset build (1000×1000 aug) consumed all 12h before training started |
| **July 14, 2026** | **9x9 Sudoku** | LoRA Fine-Tuning (optimized) | *Pending — run `kaggle_finetune_9x9.ipynb`* | Reduced dataset to 500×100 aug. LoRA rank=8, 4 epochs, batch=8. Est. runtime: ~3-4h. OOB bug fixed. |
| **July 16, 2026** | **6x6 Sudoku** | Training from Scratch (27M params) | **Cell: 92.22% · Puzzle: 53.00%** | 1000 train puzzles, 5000 epochs (78,125 steps), batch=64. Runtime: 9h17m on T4 GPU. CUDA OOB bug in eval padding fixed. |
| **July 28, 2026** | **6x6 Sudoku** | ACT-2 LoRA Fine-Tuning | **Cell: 82.94% · Puzzle: 11.00%** | Fine-tuned base model using LoRA (rank 8). Completed 6,248 steps. Q-Halt Acc: 86%. LM Loss: 0.564. Fixed CPU/CUDA device mismatches in evaluate script. |

