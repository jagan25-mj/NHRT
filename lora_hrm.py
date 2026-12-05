"""LoRA fine-tuning and evaluation of a pretrained HRM (ACT) model on 6x6 Sudoku.

One script does the whole experiment for one configuration:

  1. builds a deterministic 6x6 Sudoku dataset (train / val / test, no overlap),
  2. loads the pretrained 9x9 HRM checkpoint and checks that its weights really loaded,
  3. evaluates the frozen base model (no training) on 6x6,
  4. adds LoRA adapters (or unfreezes everything for full fine-tuning) and trains
     until a step limit or a wall-clock budget is reached,
  5. evaluates the fine-tuned model and writes results.json plus per-puzzle results.

Metrics follow models/losses.py (ACTLossHead):
  cell_acc        fraction of correct cells over all 36 cells (the metric behind the paper's numbers)
  blank_cell_acc  fraction of correct cells over the blank cells only (the paper's formal definition)
  puzzle_acc      fraction of puzzles with every cell correct
  q_halt_acc      how often (q_halt_logit >= 0) agrees with "the puzzle is solved"
  act_*           the same, read at the step where the Q-head first chooses to halt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.layers import CastedLinear  # noqa: E402
from models.hrm.hrm_act_v1 import HierarchicalReasoningModel_ACTV1  # noqa: E402
from models.losses import ACTLossHead  # noqa: E402

# Token layout shared by the 9x9 checkpoint and the 6x6 data: 0 = PAD, 1 = blank, digit d -> d + 1.
PAD_ID, BLANK_ID = 0, 1
GRID, BOX_R, BOX_C = 6, 2, 3
SEQ_LEN, VOCAB_6x6 = GRID * GRID, GRID + 2

ARCH_DEFAULTS = dict(
    H_cycles=2, L_cycles=2, H_layers=4, L_layers=4,
    hidden_size=512, num_heads=8, expansion=4,
    puzzle_emb_ndim=512, pos_encodings="rope",
    halt_max_steps=16, halt_exploration_prob=0.1,
)
ARCH_KEYS = list(ARCH_DEFAULTS) + ["rms_norm_eps", "rope_theta"]
ALL_TARGETS = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
HF_REPO = "sapientinc/HRM-checkpoint-sudoku-extreme"


# --------------------------------------------------------------------------- data

def _valid(b, r, c, v):
    if v in b[r] or v in b[:, c]:
        return False
    br, bc = BOX_R * (r // BOX_R), BOX_C * (c // BOX_C)
    return v not in b[br:br + BOX_R, bc:bc + BOX_C]


def _fill(b, rng):
    for r in range(GRID):
        for c in range(GRID):
            if b[r, c] == 0:
                for v in rng.permutation(GRID) + 1:
                    if _valid(b, r, c, v):
                        b[r, c] = v
                        if _fill(b, rng):
                            return True
                        b[r, c] = 0
                return False
    return True


def build_dataset(out_dir: str, n_train: int = 1000, n_val: int = 100, n_test: int = 1000,
                  holes: int = 20, seed: int = 0) -> str:
    """Write train / test (=val, 100 puzzles as in the paper) / test1000 splits.

    Same file format as dataset/build_6x6_sudoku_dataset.py, so pretrain.py can read it too.
    Generation is seeded, so every notebook sees the identical dataset. Puzzles are unique
    across all splits (no puzzle grid appears twice).
    """
    marker = os.path.join(out_dir, "build_info.json")
    info = dict(n_train=n_train, n_val=n_val, n_test=n_test, holes=holes, seed=seed)
    if os.path.exists(marker) and json.load(open(marker)) == info:
        return out_dir

    rng = np.random.default_rng(seed)
    seen = set()
    splits = {"train": n_train, "test": n_val, "test1000": n_test}
    for split, n in splits.items():
        inputs, labels = [], []
        while len(inputs) < n:
            sol = np.zeros((GRID, GRID), dtype=np.int64)
            _fill(sol, rng)
            puz = sol.copy()
            idx = rng.permutation(SEQ_LEN)[:holes]
            puz.reshape(-1)[idx] = 0
            key = puz.tobytes()
            if key in seen:
                continue
            seen.add(key)
            inputs.append(puz.reshape(-1) + 1)
            labels.append(sol.reshape(-1) + 1)
        d = os.path.join(out_dir, split)
        os.makedirs(d, exist_ok=True)
        arrays = {
            "inputs": np.array(inputs, dtype=np.int32),
            "labels": np.array(labels, dtype=np.int32),
            "puzzle_identifiers": np.zeros(n, dtype=np.int32),
            "puzzle_indices": np.arange(n + 1, dtype=np.int32),
            "group_indices": np.arange(n + 1, dtype=np.int32),
        }
        for k, v in arrays.items():
            np.save(os.path.join(d, f"all__{k}.npy"), v)
        meta = dict(seq_len=SEQ_LEN, vocab_size=VOCAB_6x6, pad_id=PAD_ID, ignore_label_id=0,
                    blank_identifier_id=1, num_puzzle_identifiers=1, total_groups=n,
                    mean_puzzle_examples=1, sets=["all"])
        with open(os.path.join(d, "dataset.json"), "w") as f:
            json.dump(meta, f)
    with open(os.path.join(out_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)
    with open(marker, "w") as f:
        json.dump(info, f)
    return out_dir


def load_split(data_dir: str, split: str) -> Dict[str, torch.Tensor]:
    d = os.path.join(data_dir, split)
    return {
        "inputs": torch.from_numpy(np.load(os.path.join(d, "all__inputs.npy")).astype(np.int32)),
        "labels": torch.from_numpy(np.load(os.path.join(d, "all__labels.npy")).astype(np.int32)),
        "puzzle_identifiers": torch.from_numpy(np.load(os.path.join(d, "all__puzzle_identifiers.npy")).astype(np.int32)),
    }


def random_symmetry(rng: np.random.Generator):
    """A random validity-preserving transform of a 6x6 Sudoku (2x3 boxes).

    Rows: shuffle the 3 bands of 2 rows, and the 2 rows inside each band.
    Columns: shuffle the 2 stacks of 3 columns, and the 3 columns inside each stack.
    Digits: relabel 1-6 with a random permutation. (Transpose is not valid: 2x3 boxes would become 3x2.)
    Returns (position permutation of the 36 cells, token map over the 8-token vocabulary).
    """
    rows = np.concatenate([b * BOX_R + rng.permutation(BOX_R) for b in rng.permutation(GRID // BOX_R)])
    cols = np.concatenate([s * BOX_C + rng.permutation(BOX_C) for s in rng.permutation(GRID // BOX_C)])
    pos = (rows[:, None] * GRID + cols[None, :]).reshape(-1)
    tok = np.concatenate([[PAD_ID, BLANK_ID], rng.permutation(GRID) + 2])
    return pos, tok


def train_batches(data: Dict[str, torch.Tensor], batch_size: int, seed: int, augment: bool = True):
    """Endless stream of shuffled batches (one permutation per epoch, drop the ragged tail).

    With augment=True every sample gets a fresh random symmetry, so the 1,000 training puzzles act
    like millions of distinct puzzles (HRM's own Sudoku recipe uses 1,000 augmentations per puzzle).
    """
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = data["inputs"].shape[0]
    while True:
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - batch_size + 1, batch_size):
            idx = perm[i:i + batch_size]
            batch = {k: v[idx].clone() for k, v in data.items()}
            if augment:
                inp, lab = batch["inputs"].numpy(), batch["labels"].numpy()
                for j in range(inp.shape[0]):
                    pos, tok = random_symmetry(rng)
                    inp[j] = tok[inp[j][pos]]
                    lab[j] = tok[lab[j][pos]]
            yield batch


# --------------------------------------------------------------------------- model

def read_arch_from_checkpoint(ckpt_dir: Optional[str]) -> dict:
    arch = dict(ARCH_DEFAULTS)
    cfg_path = os.path.join(ckpt_dir, "all_config.yaml") if ckpt_dir else None
    if cfg_path and os.path.exists(cfg_path):
        import yaml
        cfg = yaml.safe_load(open(cfg_path))
        for k in ARCH_KEYS:
            if k in cfg.get("arch", {}):
                arch[k] = cfg["arch"][k]
        print(f"[arch] read from {cfg_path}")
    return arch


def build_model(arch: dict, batch_size: int, device: str, dtype: str, halt_max_steps: Optional[int] = None):
    cfg = dict(arch, batch_size=batch_size, seq_len=SEQ_LEN, vocab_size=VOCAB_6x6,
               num_puzzle_identifiers=1, causal=False, forward_dtype=dtype)
    if halt_max_steps is not None:
        cfg["halt_max_steps"] = halt_max_steps
    with torch.device(device):
        model = ACTLossHead(HierarchicalReasoningModel_ACTV1(cfg), loss_type="stablemax_cross_entropy")
    return model


def download_checkpoint(local_dir: str) -> str:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=HF_REPO, local_dir=local_dir)
    return local_dir


def find_checkpoint_file(ckpt_dir: str) -> str:
    for name in ("checkpoint", "checkpoint.pt", "model.pt"):
        p = os.path.join(ckpt_dir, name)
        if os.path.isfile(p):
            return p
    cands = [f for f in os.listdir(ckpt_dir) if f.startswith("step_") and "all_preds" not in f]
    if cands:
        return os.path.join(ckpt_dir, max(cands, key=lambda f: int(f.split("_")[1])))
    raise FileNotFoundError(f"no checkpoint file in {ckpt_dir}")


def load_base_weights(model: nn.Module, ckpt_file: str) -> dict:
    """Load a pretrained HRM checkpoint into the (uncompiled) 6x6 model.

    * strips the torch.compile prefix "_orig_mod." from checkpoint keys,
    * keeps the first 8 rows of the token embedding and LM head (PAD, blank, digits 1-6),
      which have the same meaning in the 9x9 vocabulary,
    * copies the shared puzzle embedding row,
    * raises if any reasoning-layer weight did not load (the old finetune_lora.py loaded
      nothing at all when the model was compiled, without any error).
    """
    raw = torch.load(ckpt_file, map_location="cpu", weights_only=True)
    src = {k.replace("_orig_mod.", ""): v for k, v in raw.items()}
    target = model.state_dict()
    new_sd, loaded, adapted, missing = {}, [], [], []
    for k, t in target.items():
        if k not in src:
            missing.append(k)
            continue
        s = src[k]
        if s.shape == t.shape:
            new_sd[k] = s.to(t.dtype)
            loaded.append(k)
        elif s.ndim == t.ndim and s.shape[1:] == t.shape[1:] and s.shape[0] >= t.shape[0]:
            new_sd[k] = s[:t.shape[0]].to(t.dtype)  # vocab rows / puzzle-embedding rows
            adapted.append(f"{k} {tuple(s.shape)}->{tuple(t.shape)}")
        else:
            raise RuntimeError(f"cannot map {k}: checkpoint {tuple(s.shape)} vs model {tuple(t.shape)}")
    must_have = [k for k in target if (".H_level." in k or ".L_level." in k)]
    absent = [k for k in must_have if k not in new_sd]
    if absent:
        raise RuntimeError(f"{len(absent)} reasoning-layer weights missing from checkpoint, e.g. {absent[:3]}")
    model.load_state_dict(new_sd, strict=False)
    report = dict(file=ckpt_file, loaded=len(loaded), adapted=adapted, missing=missing,
                  unused=sorted(set(src) - set(target)))
    print(f"[base] loaded {len(loaded)} tensors as-is, adapted {len(adapted)}: {adapted}")
    if missing:
        print(f"[base] not in checkpoint (kept at init): {missing}")
    return report


class LoRALinear(nn.Module):
    """y = W0 x (+ b) + (alpha / r) * B A x, with W0 frozen. Computes in float32 like CastedLinear on bf16."""

    def __init__(self, base: CastedLinear, r: int, alpha: float):
        super().__init__()
        self.base = base
        out_f, in_f = base.weight.shape
        self.lora_A = nn.Parameter(torch.empty(r, in_f, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        xf = x.to(torch.float32) if x.dtype == torch.bfloat16 else x
        delta = F.linear(F.linear(xf, self.lora_A.to(xf.dtype)), self.lora_B.to(xf.dtype)) * self.scaling
        return y + delta.to(y.dtype)


def configure_trainable(model: nn.Module, mode: str, rank: int, alpha: float, targets: List[str],
                        train_q_head: bool = True, train_io: bool = False) -> Dict[str, int]:
    """mode = 'lora' (frozen base + adapters) or 'full' (every weight trainable)."""
    for p in model.parameters():
        p.requires_grad = mode == "full"
    if mode == "lora":
        swaps = [(name, mod) for name, mod in model.named_modules()
                 if isinstance(mod, CastedLinear) and name.split(".")[-1] in targets]
        for name, mod in swaps:
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[1], LoRALinear(mod, rank, alpha))
        for n, p in model.named_parameters():
            if (train_q_head and ".q_head." in n) or (train_io and (".embed_tokens." in n or ".lm_head." in n)):
                p.requires_grad = True
    total = sum(p.numel() for p in model.parameters())
    total_base = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = dict(trainable=trainable, base_params=total_base, total_params=total,
                trainable_pct=100.0 * trainable / total_base)
    print(f"[params] trainable {trainable:,} / base {total_base:,} ({info['trainable_pct']:.2f}%)")
    return info


# --------------------------------------------------------------------------- evaluation

def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


@torch.no_grad()
def evaluate(model: nn.Module, data: Dict[str, torch.Tensor], device: str, batch_size: int = 256) -> dict:
    """Run every puzzle for halt_max_steps steps (as the original eval does) and record each step."""
    model.eval()
    n = data["inputs"].shape[0]
    cell, blank, solved, qhalt = [], [], [], []
    act_cell, act_solved, act_steps = [], [], []
    for i in range(0, n, batch_size):
        batch = {k: v[i:i + batch_size].to(device) for k, v in data.items()}
        labels, blanks = batch["labels"].long(), batch["inputs"] == BLANK_ID
        with torch.device(device):
            carry = model.initial_carry(batch)
        B = labels.shape[0]
        halt_step = torch.full((B,), -1, dtype=torch.long, device=device)
        act_pred = torch.zeros_like(labels)
        step = 0
        while True:
            step += 1
            carry, _, _, out, done = model(carry=carry, batch=batch,
                                           return_keys=["logits", "q_halt_logits", "q_continue_logits"])
            pred = out["logits"].argmax(-1)
            wants_halt = (out["q_halt_logits"] > out["q_continue_logits"]) & (halt_step < 0)
            halt_step = torch.where(wants_halt, step, halt_step)
            act_pred = torch.where(wants_halt[:, None], pred, act_pred)
            if done:
                break
        never = halt_step < 0
        halt_step = torch.where(never, step, halt_step)
        act_pred = torch.where(never[:, None], pred, act_pred)

        correct = pred == labels
        is_solved = correct.all(-1)
        cell.append(correct.float().mean(-1).cpu())
        blank.append(((correct & blanks).sum(-1).float() / blanks.sum(-1).clamp_min(1)).cpu())
        solved.append(is_solved.cpu())
        qhalt.append(((out["q_halt_logits"] >= 0) == is_solved).cpu())
        act_correct = act_pred == labels
        act_cell.append(act_correct.float().mean(-1).cpu())
        act_solved.append(act_correct.all(-1).cpu())
        act_steps.append(halt_step.float().cpu())

    solved_t = torch.cat(solved)
    k = int(solved_t.sum())
    res = dict(
        n=n, max_steps=step,
        cell_acc=100 * torch.cat(cell).mean().item(),
        blank_cell_acc=100 * torch.cat(blank).mean().item(),
        puzzle_acc=100 * k / n, puzzle_acc_ci95=wilson(k, n),
        q_halt_acc=100 * torch.cat(qhalt).float().mean().item(),
        act_cell_acc=100 * torch.cat(act_cell).mean().item(),
        act_puzzle_acc=100 * torch.cat(act_solved).float().mean().item(),
        act_mean_steps=torch.cat(act_steps).mean().item(),
        per_puzzle_solved=solved_t.int().tolist(),
    )
    return res


def fmt(m: dict) -> str:
    lo, hi = m["puzzle_acc_ci95"]
    return (f"cell {m['cell_acc']:.2f}% | blank-cell {m['blank_cell_acc']:.2f}% | puzzle {m['puzzle_acc']:.2f}% "
            f"[{lo:.0f}-{hi:.0f}] | Q-halt {m['q_halt_acc']:.2f}% | ACT: puzzle {m['act_puzzle_acc']:.2f}% "
            f"in {m['act_mean_steps']:.1f} steps (n={m['n']})")


# --------------------------------------------------------------------------- training

def lr_at(step: int, base: float, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return base * step / max(1, warmup)
    if min_ratio >= 1.0 or total <= warmup:
        return base
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def run(args) -> dict:
    t_start = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[env] device={device} ({gpu}) torch={torch.__version__}")

    build_dataset(args.data_dir, args.n_train, args.n_val, args.n_test, args.holes, args.data_seed)
    train = load_split(args.data_dir, "train")
    evals = {"val100": load_split(args.data_dir, "test")}
    if args.n_test > 0:
        evals["test1000"] = load_split(args.data_dir, "test1000")

    ckpt_dir = args.base_checkpoint
    if ckpt_dir is None and not args.random_base:
        ckpt_dir = download_checkpoint(os.path.join(args.cache_dir, "HRM-checkpoint-sudoku-extreme"))
    arch = read_arch_from_checkpoint(ckpt_dir)
    model = build_model(arch, args.batch_size, device, args.dtype)
    base_report = None
    if not args.random_base:
        base_report = load_base_weights(model, find_checkpoint_file(ckpt_dir))

    results = dict(run_name=args.run_name, args=vars(args), arch=arch, gpu=gpu, base_load=base_report)

    # ---- frozen base model, no training
    if not args.skip_base_eval:
        results["frozen_base"] = {}
        for name, d in evals.items():
            m = evaluate(model, d, device, args.eval_batch_size)
            results["frozen_base"][name] = m
            print(f"[frozen base | {name}] {fmt(m)}")

    # ---- trainable parameters
    results["params"] = configure_trainable(model, args.mode, args.rank, args.alpha or 2 * args.rank,
                                            args.targets, train_q_head=not args.freeze_q_head,
                                            train_io=args.train_io)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    fwd = torch.compile(model) if args.compile else model

    # ---- train until max_steps or the time budget runs out
    budget_s = args.train_hours * 3600
    stream = train_batches(train, args.batch_size, args.seed, augment=not args.no_augment)
    curve, carry, step, t_train = [], None, 0, time.time()
    running = dict(loss=0.0, acc=0.0, exact=0.0, qhalt=0.0, steps=0.0, count=0.0, k=0)
    model.train()
    stop_reason = "max_steps"
    while step < args.max_steps:
        if time.time() - t_train > budget_s:
            stop_reason = "time_budget"
            break
        step += 1
        batch = {k: v.to(device, non_blocking=True) for k, v in next(stream).items()}
        if carry is None:
            with torch.device(device):
                carry = model.initial_carry(batch)
        carry, loss, metrics, _, _ = fwd(carry=carry, batch=batch, return_keys=[])
        (loss / args.batch_size).backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        lr = lr_at(step, args.lr, args.warmup_steps, args.max_steps, args.lr_min_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)

        running["loss"] += loss.item() / args.batch_size
        running["count"] += metrics["count"].item()
        running["acc"] += metrics["accuracy"].item()
        running["exact"] += metrics["exact_accuracy"].item()
        running["qhalt"] += metrics["q_halt_accuracy"].item()
        running["steps"] += metrics["steps"].item()
        running["k"] += 1
        if step % args.log_every == 0:
            c = max(running["count"], 1)
            el = time.time() - t_train
            print(f"[train] step {step} | {el / step:.2f}s/step | {el / 3600:.2f}h | lr {lr:.2e} | "
                  f"loss {running['loss'] / running['k']:.4f} | cell {100 * running['acc'] / c:.1f}% | "
                  f"puzzle {100 * running['exact'] / c:.1f}% | Q-halt {100 * running['qhalt'] / c:.1f}% | "
                  f"steps {running['steps'] / c:.1f}", flush=True)
            running = {k: 0.0 if k != "k" else 0 for k in running}
        if args.eval_every and step % args.eval_every == 0:
            m = evaluate(model, evals["val100"], device, args.eval_batch_size)
            curve.append(dict(step=step, hours=(time.time() - t_train) / 3600,
                              **{k: v for k, v in m.items() if k != "per_puzzle_solved"}))
            print(f"[eval  step {step}] {fmt(m)}", flush=True)
            model.train()
    train_s = time.time() - t_train
    results["training"] = dict(steps=step, hours=train_s / 3600, sec_per_step=train_s / max(step, 1),
                               stop_reason=stop_reason, puzzle_states=step * args.batch_size, curve=curve)
    print(f"[train] stopped after {step} steps, {train_s / 3600:.2f}h ({stop_reason})")

    # ---- final evaluation
    results["finetuned"] = {}
    for name, d in evals.items():
        m = evaluate(model, d, device, args.eval_batch_size)
        results["finetuned"][name] = m
        print(f"[fine-tuned | {name}] {fmt(m)}")

    # ---- save
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}
    torch.save(sd, os.path.join(out_dir, "adapter.pt" if args.mode == "lora" else "model.pt"))
    per_puzzle = {f"{tag}_{name}": np.array(results[tag][name].pop("per_puzzle_solved"), dtype=np.int8)
                  for tag in ("frozen_base", "finetuned") if tag in results for name in results[tag]}
    np.savez(os.path.join(out_dir, "per_puzzle_solved.npz"), **per_puzzle)
    results["total_hours"] = (time.time() - t_start) / 3600
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] wrote {out_dir}/results.json ({results['total_hours']:.2f}h total)")
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", default="lora_r8_all")
    p.add_argument("--mode", choices=["lora", "full"], default="lora")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=None, help="default 2*rank (paper: r=8, alpha=16)")
    p.add_argument("--targets", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS)
    p.add_argument("--freeze_q_head", action="store_true")
    p.add_argument("--train_io", action="store_true", help="also train token embedding + LM head (8,192 params on 6x6)")
    p.add_argument("--no_augment", action="store_true", help="disable Sudoku symmetry augmentation (paper runs had none)")
    p.add_argument("--train_hours", type=float, default=3.5, help="wall-clock budget for the training loop")
    p.add_argument("--max_steps", type=int, default=10**9)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=7e-5)
    p.add_argument("--lr_min_ratio", type=float, default=1.0, help="1.0 = constant after warmup (paper setup)")
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--weight_decay", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--eval_batch_size", type=int, default=250)
    p.add_argument("--data_dir", default="data/sudoku-6x6-nhrt")
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--n_train", type=int, default=1000)
    p.add_argument("--n_val", type=int, default=100)
    p.add_argument("--n_test", type=int, default=1000)
    p.add_argument("--holes", type=int, default=20)
    p.add_argument("--base_checkpoint", default=None, help="folder with checkpoint + all_config.yaml; default: download from HF")
    p.add_argument("--random_base", action="store_true", help="skip loading pretrained weights (ablation / testing)")
    p.add_argument("--skip_base_eval", action="store_true")
    p.add_argument("--cache_dir", default="checkpoints")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
