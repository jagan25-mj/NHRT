"""Train and evaluate one path-planning configuration on 30x30 occupancy maps.

  python -m planning.run --run_name lora_r16_s0 --model hrm --mode lora --rank 16 --seed 0

--model hrm starts from the public HRM maze checkpoint (or from scratch with --random_base). --model unet / vin
trains a convolutional baseline. Training stops at --max_steps or --train_hours, whichever comes first, and the
checkpoint with the best validation optimal rate is evaluated (ties: verified rate, then IoU).

Rates reported per test map (all after blocked cells are removed from the prediction):
  exact      predicted path cells equal the set of all cells on shortest paths
  connected  the predicted corridor joins start and goal
  optimal    the corridor contains a path of the shortest possible length
  sound      no predicted cell lies off the shortest paths
  verified   optimal and sound
  iou        overlap between predicted path cells and the cells on shortest paths (mean per map)
  collision  predicted path cells that fall on obstacles, as a share of predicted path cells
Search effort is the number of A* expansions inside the corridor, plus a full A* search when it is disconnected.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lora_hrm import ALL_TARGETS, configure_trainable, find_checkpoint_file, load_base_weights, \
    read_arch_from_checkpoint, wilson  # noqa: E402
from models.hrm.hrm_act_v1 import HierarchicalReasoningModel_ACTV1  # noqa: E402
from models.losses import stablemax_cross_entropy  # noqa: E402
from planning import maps as M  # noqa: E402
from planning.baselines import BASELINES  # noqa: E402
from planning.search import astar, plan_with_corridor  # noqa: E402

HF_REPO = "sapientinc/HRM-checkpoint-maze-30x30-hard"


# --------------------------------------------------------------------------- checks on the device

def flood(corridor: torch.Tensor, start: torch.Tensor, goal: torch.Tensor, max_steps: int = M.SEQ_LEN) -> torch.Tensor:
    """Length of the shortest start-goal path inside a corridor, per map (-1 = not connected).

    corridor, start, goal: (B, 900) bool, with start and goal inside the corridor.
    """
    def grid(x):
        return x.view(-1, 1, M.SIDE, M.SIDE).float()
    region, reached, goal = grid(corridor), grid(start), grid(goal)
    length = torch.full((corridor.shape[0],), -1, dtype=torch.long, device=corridor.device)
    count = reached.sum()
    for step in range(1, max_steps + 1):
        grown = torch.maximum(F.max_pool2d(reached, (3, 1), 1, (1, 0)), F.max_pool2d(reached, (1, 3), 1, (0, 1)))
        reached = grown * region
        hit = (reached * goal).sum((1, 2, 3)) > 0
        length = torch.where(hit & (length < 0), step, length)
        if step % 8 == 0:  # the reached area can only grow, so an unchanged size means it is finished
            new = reached.sum()
            if new == count:
                break
            count = new
    return length


@torch.no_grad()
def check(pred: torch.Tensor, batch: Dict[str, torch.Tensor], max_steps: int = M.SEQ_LEN) -> Dict[str, torch.Tensor]:
    inputs, on_set = batch["inputs"], batch["labels_set"] == M.PATH
    marked = pred == M.PATH
    start, goal = inputs == M.START, inputs == M.GOAL
    path = marked & (inputs == M.FREE)
    length = flood(path | start | goal, start, goal, max_steps)
    optimal = length == batch["opt_len"]
    sound = ~(path & ~on_set).any(-1)
    return dict(exact=(path == on_set).all(-1), connected=length > 0, optimal=optimal, sound=sound,
                verified=optimal & sound, length=length,
                iou=(path & on_set).sum(-1) / (path | on_set).sum(-1).clamp_min(1), corridor=path.sum(-1),
                marked=marked.sum(-1), collisions=(marked & (inputs == M.WALL)).sum(-1))


# --------------------------------------------------------------------------- models

class HRMPlanner(nn.Module):
    """HRM (ACT) with the maze vocabulary and a choice of halting target.

    halt_target "exact" is HRM's own rule: halting is correct when the output equals the label.
    halt_target "verified" asks the planning question: the corridor holds a shortest path and no other cell.
    """

    def __init__(self, arch: dict, batch_size: int, dtype: str, halt_target: str):
        super().__init__()
        cfg = dict(arch, batch_size=batch_size, seq_len=M.SEQ_LEN, vocab_size=M.VOCAB, num_puzzle_identifiers=1,
                   causal=False, forward_dtype=dtype)
        self.model = HierarchicalReasoningModel_ACTV1(cfg)
        self.halt_target = halt_target

    def step(self, carry, batch):
        carry, out = self.model(carry=carry, batch=batch)
        return carry, out

    def losses(self, carry, out):
        data = carry.current_data
        labels = data["labels"].long()
        lm = stablemax_cross_entropy(out["logits"], labels).mean(-1).sum()
        with torch.no_grad():
            pred = out["logits"].argmax(-1)
            if self.halt_target == "exact":
                good = (pred == labels).all(-1)
            else:
                good = check(pred, data, int(data["opt_len"].max()))["verified"]
        q = F.binary_cross_entropy_with_logits(out["q_halt_logits"], good.float(), reduction="sum")
        if "target_q_continue" in out:
            q = q + F.binary_cross_entropy_with_logits(out["q_continue_logits"], out["target_q_continue"],
                                                       reduction="sum")
        return lm + 0.5 * q, good


def initial_carry(planner: HRMPlanner, batch, device):
    with torch.device(device):
        return planner.model.initial_carry(batch)


# --------------------------------------------------------------------------- data on the device

class Batches:
    """Shuffled training batches with a random map symmetry per sample."""

    def __init__(self, data: Dict[str, np.ndarray], labels: str, batch_size: int, device: str, seed: int,
                 augment: bool):
        self.t = to_device(data, labels, device)
        self.n, self.bs, self.device, self.augment = len(data["opt_len"]), batch_size, device, augment
        self.perms = torch.from_numpy(M.dihedral_permutations()).to(device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long, device=device)

    def next(self) -> Dict[str, torch.Tensor]:
        while len(self.order) < self.bs:
            self.order = torch.cat([self.order, torch.randperm(self.n, generator=self.gen, device=self.device)])
        idx, self.order = self.order[:self.bs], self.order[self.bs:]
        batch = {k: v[idx] for k, v in self.t.items()}
        if self.augment:
            perm = self.perms[torch.randint(8, (self.bs,), generator=self.gen, device=self.device)]
            for k in ("inputs", "labels", "labels_set"):
                batch[k] = batch[k].gather(1, perm)
        return batch


def to_device(data: Dict[str, np.ndarray], labels: str, device: str) -> Dict[str, torch.Tensor]:
    t = {"inputs": data["inputs"], "labels": data[f"labels_{labels}"], "labels_set": data["labels_set"],
         "opt_len": data["opt_len"], "puzzle_identifiers": np.zeros(len(data["opt_len"]))}
    return {k: torch.from_numpy(v.astype(np.int32)).to(device) for k, v in t.items()}


# --------------------------------------------------------------------------- evaluation

@torch.no_grad()
def predict(model: nn.Module, batch: Dict[str, torch.Tensor], device: str):
    """Yield (prediction, halt?, q-halt logit) after every reasoning step; one step for the baselines."""
    if not isinstance(model, HRMPlanner):
        yes = torch.ones(len(batch["inputs"]), dtype=torch.bool, device=device)
        yield model(batch["inputs"]).argmax(-1), yes, yes.float()
        return
    carry = initial_carry(model, batch, device)
    while True:
        carry, out = model.step(carry, batch)
        yield out["logits"].argmax(-1), out["q_halt_logits"] > out["q_continue_logits"], out["q_halt_logits"]
        if carry.halted.all():
            return


@torch.no_grad()
def evaluate(model: nn.Module, data: Dict[str, np.ndarray], device: str, batch_size: int = 100) -> dict:
    """Per-map outcomes at the last step ("full") and at the step chosen by the Q-head ("act")."""
    model.eval()
    parts, curve, n = [], {}, len(data["opt_len"])
    for i in range(0, n, batch_size):
        batch = to_device({k: v[i:i + batch_size] for k, v in data.items()}, "set", device)
        halt = act = None
        for step, (pred, stop, q) in enumerate(predict(model, batch, device), 1):
            if halt is None:
                halt, act = torch.zeros(len(pred), dtype=torch.long, device=device), pred.clone()
            now = stop & (halt == 0)
            act = torch.where((now | (halt == 0))[:, None], pred, act)
            halt = torch.where(now, step, halt)
            curve.setdefault(step, []).append(check(pred, batch)["optimal"].cpu())
        halt = torch.where(halt == 0, step, halt)
        full = check(pred, batch)
        row = {f"full_{k}": v for k, v in full.items()}
        row.update({f"act_{k}": v for k, v in check(act, batch).items()})
        row.update(halt_step=halt, q_correct=(q >= 0) == full["verified"], pred=pred.to(torch.uint8),
                   act_pred=act.to(torch.uint8))
        parts.append({k: v.cpu().numpy() for k, v in row.items()})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["optimal_by_step"] = np.array([100 * torch.cat(curve[s]).float().mean().item() for s in sorted(curve)])
    return out


def summarise(per: dict, data: dict, mask: Optional[np.ndarray] = None, search: Optional[dict] = None) -> dict:
    mask = np.ones(len(data["opt_len"]), dtype=bool) if mask is None else mask
    n, res = int(mask.sum()), {}
    res["n"] = n
    for tag in ("full", "act"):
        for k in ("exact", "connected", "optimal", "sound", "verified", "iou"):
            res[f"{tag}_{k}"] = 100 * float(per[f"{tag}_{k}"][mask].mean())
        res[f"{tag}_optimal_ci95"] = wilson(int(per[f"{tag}_optimal"][mask].sum()), n)
        con = mask & per[f"{tag}_connected"]
        res[f"{tag}_cost_ratio"] = float((per[f"{tag}_length"][con] / data["opt_len"][con]).mean()) if con.any() else None
        res[f"{tag}_collision"] = 100 * float(per[f"{tag}_collisions"][mask].sum() / max(1, per[f"{tag}_marked"][mask].sum()))
    res["halt_step"] = float(per["halt_step"][mask].mean())
    res["q_correct"] = 100 * float(per["q_correct"][mask].mean())
    if search is not None:
        res["astar_expanded"] = float(search["astar"][mask].mean())
        res["planner_expanded"] = float(search["planner"][mask].mean())
        res["expansion_ratio"] = float((search["planner"][mask] / search["astar"][mask]).mean())
        res["fallback_rate"] = 100 * float(search["fallback"][mask].mean())
        res["planner_optimal"] = 100 * float((search["length"][mask] == data["opt_len"][mask]).mean())
        res["planner_cost_ratio"] = float((search["length"][mask] / data["opt_len"][mask]).mean())
    return res


def search_effort(per: dict, data: dict) -> dict:
    """Corridor search with fallback (always returns a valid path) against A* on the full map."""
    rows = []
    for inp, pred in zip(data["inputs"], per["act_pred"]):
        s, g = int(np.flatnonzero(inp == M.START)[0]), int(np.flatnonzero(inp == M.GOAL)[0])
        p = plan_with_corridor(inp, pred)
        rows.append((astar(inp != M.WALL, s, g)[1], p["expanded"], p["fallback"], p["length"]))
    a = np.array(rows)
    return dict(astar=a[:, 0], planner=a[:, 1], fallback=a[:, 2].astype(bool), length=a[:, 3])


def report(per: dict, data: dict) -> dict:
    search = search_effort(per, data)
    out = {"all": summarise(per, data, None, search)}
    for fam in sorted(set(data["family"])):
        out[fam] = summarise(per, data, data["family"] == fam, search)
    out["optimal_by_step"] = per["optimal_by_step"].tolist()
    per.update({f"search_{k}": v for k, v in search.items()})
    return out


def fmt(m: dict) -> str:
    s = (f"optimal {m['full_optimal']:.1f}% | verified {m['full_verified']:.1f}% | exact {m['full_exact']:.1f}% | "
         f"connected {m['full_connected']:.1f}% | IoU {m['full_iou']:.1f}% || ACT optimal {m['act_optimal']:.1f}% in {m['halt_step']:.1f} steps")
    if "expansion_ratio" in m:
        s += f" | expansions x{m['expansion_ratio']:.2f} of A* | fallback {m['fallback_rate']:.1f}%"
    return s + f" (n={m['n']})"


# --------------------------------------------------------------------------- training

def trainable_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Trainable weights plus persistent buffers (batch-norm statistics of the baselines)."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep or k not in frozen}


class Average:
    """Exponential moving average of the trainable weights. Validation, checkpoints and tests use the average."""

    def __init__(self, params, decay: float):
        self.params, self.decay = params, decay
        self.mean = [p.detach().clone() for p in params]

    @torch.no_grad()
    def update(self, step: int):
        decay = min(self.decay, (1 + step) / (10 + step))  # a short memory at the start
        for m, p in zip(self.mean, self.params):
            m.lerp_(p.detach(), 1 - decay)

    @torch.no_grad()
    def swap(self):
        """Exchange the live weights and the average. Call it twice to go back."""
        for m, p in zip(self.mean, self.params):
            live = p.detach().clone()
            p.copy_(m)
            m.copy_(live)


def save_state(path: str, **state):
    """Write the training state in one step, so an interrupted session never leaves a half-written file."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def run(args) -> dict:
    t_start = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    out_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(out_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[env] {device} ({gpu}) torch {torch.__version__}", flush=True)

    M.build_dataset(args.data_dir, args.map_cache, args.n_train, args.n_val, args.n_test, args.data_seed,
                    args.generated_only)
    train = M.load_split(args.data_dir, "train")
    if args.train_subset:
        train = M.balanced_subset(train, args.train_subset)
    val = M.load_split(args.data_dir, "val")
    tests = {"test": M.load_split(args.data_dir, "test"), "ood": M.load_split(args.data_dir, "ood")}
    results = dict(run_name=args.run_name, args=vars(args), gpu=gpu, torch=torch.__version__,
                   n_train_queries=len(train["opt_len"]),
                   data=json.load(open(os.path.join(args.data_dir, "build_info.json")))["counts"])

    # ---- model
    if args.model == "hrm":
        ckpt = None
        if not args.random_base:
            ckpt = args.base_checkpoint or os.path.join(args.cache_dir, "HRM-checkpoint-maze-30x30-hard")
            if args.base_checkpoint is None:
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id=HF_REPO, local_dir=ckpt)
        arch = read_arch_from_checkpoint(ckpt)
        if args.arch:
            arch.update(json.loads(args.arch))
        with torch.device(device):
            model = HRMPlanner(arch, args.batch_size, args.dtype, args.halt_target)
        results["arch"] = arch
        if not args.random_base:
            results["base_load"] = load_base_weights(model, find_checkpoint_file(ckpt))
            if results["base_load"]["adapted"]:
                raise RuntimeError(f"maze checkpoint should match without slicing: {results['base_load']['adapted']}")
        if args.eval_base:
            results["frozen_base"], arrays = {}, {}
            for name, d in tests.items():
                per = evaluate(model, d, device, args.eval_batch_size)
                results["frozen_base"][name] = report(per, d)
                arrays.update({f"{name}_{k}": v for k, v in per.items()})
                print(f"[frozen base | {name}] {fmt(results['frozen_base'][name]['all'])}", flush=True)
            np.savez_compressed(os.path.join(out_dir, "per_map_base.npz"), **arrays)
        results["params"] = configure_trainable(model, args.mode, args.rank, 2 * args.rank, args.targets)
    else:
        model = BASELINES[args.model]().to(device)
        n = sum(p.numel() for p in model.parameters())
        results["params"] = dict(trainable=n, base_params=n, total_params=n, trainable_pct=100.0)
        print(f"[params] {n:,}")

    # ---- optimiser and schedule
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(device, init_scale=2.0 ** 12, enabled=args.dtype == "float16" and args.model == "hrm")
    average = Average(params, args.ema) if args.ema else None
    stream = Batches(train, args.labels, args.batch_size, device, args.seed, not args.no_augment)
    budget = args.train_hours * 3600
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    curve, carry, step, eval_time, best = [], None, 0, 0.0, (-1.0,)
    log = dict(loss=0.0, good=0.0, k=0)
    best_path = os.path.join(out_dir, "best.pt")
    last_path, spent, sessions = os.path.join(out_dir, "last.pt"), 0.0, 1
    if args.resume and os.path.exists(last_path):
        # Weights, optimiser, data order and time spent carry on. Half-finished reasoning (the ACT carry) restarts.
        old = torch.load(last_path, map_location="cpu", weights_only=True)
        _, unexpected = model.load_state_dict(old["model"], strict=False)
        assert not unexpected, unexpected
        opt.load_state_dict(old["opt"]); scaler.load_state_dict(old["scaler"])
        if average:
            average.mean = [m.to(device) for m in old["average"]]
        stream.gen.set_state(old["gen"]); stream.order = old["order"].to(device)
        step, spent, sessions = old["step"], old["spent"], old["sessions"] + 1
        curve, best = old["curve"], tuple(old["best"])
        print(f"[resume] session {sessions} from step {step}, {spent / 3600:.2f} h already trained", flush=True)
    t_train = time.time() - spent
    saved_at = time.time()
    while True:
        elapsed = time.time() - t_train - eval_time
        progress = max(step / args.max_steps, elapsed / budget)
        done = progress >= 1.0
        if (done or (step and step % args.eval_every == 0)) and not (curve and curve[-1]["step"] == step):
            t0 = time.time()
            if average:
                average.swap()
            m = summarise(evaluate(model, val, device, args.eval_batch_size), val)
            curve.append(dict(step=step, hours=elapsed / 3600, **{k: v for k, v in m.items()}))
            score = (m["full_optimal"], m["full_verified"], m["full_iou"])
            if score > best:
                best = score
                torch.save(dict(step=step, state=trainable_state(model)), best_path)
            if average:
                average.swap()
            print(f"[val step {step}] {fmt(m)}", flush=True)
            model.train()
            eval_time += time.time() - t0
        if args.resume and (done or time.time() - saved_at > 60 * args.save_minutes):
            t0 = time.time()
            save_state(last_path, model=trainable_state(model), opt=opt.state_dict(), scaler=scaler.state_dict(),
                       gen=stream.gen.get_state(), order=stream.order.cpu(), step=step, spent=elapsed, average=[m.cpu() for m in average.mean] if average else None,
                       sessions=sessions, curve=curve, best=list(best))
            saved_at = time.time()
            eval_time += saved_at - t0
        if done:
            break
        model.train()
        step += 1
        lr = args.lr * min(1.0, step / args.warmup_steps) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = lr
        batch = stream.next()
        if args.model == "hrm":
            if carry is None:
                carry = initial_carry(model, batch, device)
            carry, out = model.step(carry, batch)
            loss, good = model.losses(carry, out)
            loss = loss / args.batch_size
        else:
            logits = model(batch["inputs"])
            loss = F.cross_entropy(logits.reshape(-1, M.VOCAB), batch["labels"].long().reshape(-1))
            good = (logits.argmax(-1) == batch["labels"]).all(-1)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        scaler.step(opt)
        scaler.update()
        if average:
            average.update(step)
        opt.zero_grad(set_to_none=True)
        log["loss"] += loss.item(); log["good"] += good.float().mean().item(); log["k"] += 1
        if step % args.log_every == 0:
            el = time.time() - t_train - eval_time
            print(f"[train] step {step} | {el / step:.2f} s/step | {el / 3600:.2f} h | lr {lr:.2e} | "
                  f"loss {log['loss'] / log['k']:.4f} | solved {100 * log['good'] / log['k']:.1f}%", flush=True)
            if not math.isfinite(log["loss"]):
                raise RuntimeError("training diverged: the loss is not finite")
            log = dict(loss=0.0, good=0.0, k=0)
    train_s = time.time() - t_train - eval_time
    results["training"] = dict(steps=step, sessions=sessions, hours=train_s / 3600, sec_per_step=train_s / max(1, step),
                               stop="max_steps" if step >= args.max_steps else "time_budget", curve=curve,
                               peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else None)

    # ---- final evaluation with the best validation checkpoint
    saved = torch.load(best_path, map_location="cpu", weights_only=True)
    _, unexpected = model.load_state_dict(saved["state"], strict=False)
    assert not unexpected, unexpected
    results["best_step"] = saved["step"]
    results["finetuned"], arrays = {}, {}
    for name, d in tests.items():
        per = evaluate(model, d, device, args.eval_batch_size)
        results["finetuned"][name] = report(per, d)
        arrays.update({f"{name}_{k}": v for k, v in per.items()})
        for fam in ["all"] + sorted(set(d["family"])):
            print(f"[{args.run_name} | {name}/{fam}] {fmt(results['finetuned'][name][fam])}", flush=True)
    np.savez_compressed(os.path.join(out_dir, "per_map.npz"), **arrays)
    results["total_hours"] = (time.time() - t_start) / 3600
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] {out_dir}/results.json ({results['total_hours']:.2f} h, best step {saved['step']})")
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_name", required=True)
    p.add_argument("--model", choices=["hrm"] + list(BASELINES), default="hrm")
    p.add_argument("--mode", choices=["lora", "full"], default="lora")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--targets", nargs="+", default=ALL_TARGETS, choices=ALL_TARGETS)
    p.add_argument("--labels", choices=["set", "single"], default="set")
    p.add_argument("--halt_target", choices=["verified", "exact"], default="verified")
    p.add_argument("--random_base", action="store_true", help="train HRM from scratch")
    p.add_argument("--eval_base", action="store_true", help="also evaluate the checkpoint before training")
    p.add_argument("--base_checkpoint", default=None, help="local checkpoint folder; default: download from Hugging Face")
    p.add_argument("--arch", default=None, help="JSON overrides of the architecture (code tests)")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    p.add_argument("--no_augment", action="store_true")
    p.add_argument("--train_hours", type=float, default=4.0)
    p.add_argument("--max_steps", type=int, default=10 ** 9)
    p.add_argument("--ema", type=float, default=0.0, help="decay of the weight average used for evaluation; 0 = off")
    p.add_argument("--resume", action="store_true", help="save the training state regularly and continue from it if present")
    p.add_argument("--save_minutes", type=float, default=10.0, help="minutes between saved states with --resume")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_batch_size", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--n_train", type=int, default=1000, help="queries per map family")
    p.add_argument("--train_subset", type=int, default=0, help="use only the first k training queries per family")
    p.add_argument("--n_val", type=int, default=100)
    p.add_argument("--n_test", type=int, default=500)
    p.add_argument("--data_dir", default="data/planning-30x30")
    p.add_argument("--map_cache", default="data/movingai")
    p.add_argument("--cache_dir", default="checkpoints")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--generated_only", action="store_true", help="offline code tests only")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
