"""Inference cost on the machine it runs on: HRM steps on GPU and CPU, adapter size, and compiled A*.

Latency does not depend on the trained weights, only on the number of halting steps, so this script times one
reasoning step and the summary multiplies it by the halting steps measured in the training runs.
The numbers describe the cloud host it ran on (Kaggle or Colab). They are not measurements of a robot or an edge board.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lora_hrm import ALL_TARGETS, ARCH_DEFAULTS, LoRALinear, configure_trainable, find_checkpoint_file, \
    load_base_weights, read_arch_from_checkpoint  # noqa: E402
from planning import maps as M  # noqa: E402
from planning.baselines import BASELINES  # noqa: E402
from planning.run import HF_REPO, HRMPlanner, initial_carry, to_device  # noqa: E402
from planning.search import astar  # noqa: E402


def merge_lora(model: nn.Module) -> nn.Module:
    """Fold every adapter into its frozen weight, so inference costs the same as the base model."""
    model = copy.deepcopy(model)
    for name, mod in [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]:
        with torch.no_grad():
            mod.base.weight += mod.scaling * (mod.lora_B @ mod.lora_A)
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], mod.base)
    return model


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_steps(model, batch, device, repeats: int, warmup: int = 5) -> dict:
    """Milliseconds per reasoning step (HRM) or per forward pass (baselines)."""
    model.eval()
    hrm = isinstance(model, HRMPlanner)
    carry = initial_carry(model, batch, device) if hrm else None
    times = []
    for i in range(repeats + warmup):
        sync(device)
        t = time.perf_counter()
        if hrm:
            carry, _ = model.step(carry, batch)
        else:
            model(batch["inputs"])
        sync(device)
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - t))
    return dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)), n=len(times))


class PowerMeter:
    """Mean board power of GPU 0 from nvidia-smi while a block runs."""

    def __enter__(self):
        self.samples, self.stop = [], threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def _loop(self):
        while not self.stop.is_set():
            out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.strip()
            try:
                self.samples.append(float(out))
            except ValueError:
                pass
            time.sleep(0.2)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.mean = float(np.mean(self.samples)) if self.samples else None


def compiled_astar():
    """The same A* as planning.search, compiled with numba (array-based binary heap)."""
    import numba

    nb = np.full((M.SEQ_LEN, 4), -1, dtype=np.int64)
    for i, row in enumerate(M.NEIGHBOURS):
        nb[i, :len(row)] = row

    @numba.njit(cache=False)
    def search(free, start, goal, nb):
        side, n = M.SIDE, M.SEQ_LEN
        big = 1 << 30
        g, closed = np.full(n, big, np.int64), np.zeros(n, np.bool_)
        gr, gc = goal // side, goal % side
        heap = np.empty(4 * n + 4, np.int64)
        g[start] = 0
        # One integer key orders by f, then by larger g, then by cell.
        heap[0] = ((abs(start // side - gr) + abs(start % side - gc)) * 1000 + 999) * n + start
        size, expanded = 1, 0
        while size:
            top = heap[0]
            size -= 1
            last, i = heap[size], 0
            while 2 * i + 1 < size:
                c = 2 * i + 1
                if c + 1 < size and heap[c + 1] < heap[c]:
                    c += 1
                if heap[c] >= last:
                    break
                heap[i] = heap[c]
                i = c
            heap[i] = last
            u = top % n
            if closed[u]:
                continue
            closed[u] = True
            expanded += 1
            if u == goal:
                return g[u], expanded
            d = g[u] + 1
            for k in range(4):
                v = nb[u, k]
                if v >= 0 and free[v] and d < g[v]:
                    g[v] = d
                    key = ((d + abs(v // side - gr) + abs(v % side - gc)) * 1000 + 999 - d) * n + v
                    i = size
                    size += 1
                    while i and heap[(i - 1) // 2] > key:
                        heap[i] = heap[(i - 1) // 2]
                        i = (i - 1) // 2
                    heap[i] = key
        return -1, expanded

    return lambda free, s, g: search(free, s, g, nb)


def time_astar(data: dict, n: int = 300) -> dict:
    fast = compiled_astar()
    queries = [(inp != M.WALL, int(np.flatnonzero(inp == M.START)[0]), int(np.flatnonzero(inp == M.GOAL)[0]))
               for inp in data["inputs"][:n]]
    fast(*queries[0])  # compile
    out = {}
    for name, fn in (("python", astar), ("numba", fast)):
        times, lengths = [], []
        for q in queries:
            t = time.perf_counter()
            lengths.append(fn(*q)[0])
            times.append(1000 * (time.perf_counter() - t))
        assert (np.array(lengths) == data["opt_len"][:n]).all(), f"{name} A* is not optimal"
        out[name] = dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)), n=len(times))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ranks", type=int, nargs="+", default=[4, 16, 64])
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--cpu_repeats", type=int, default=20)
    p.add_argument("--data_dir", default="data/planning-30x30")
    p.add_argument("--map_cache", default="data/movingai")
    p.add_argument("--cache_dir", default="checkpoints")
    p.add_argument("--random_base", action="store_true", help="offline code tests only")
    p.add_argument("--arch", default=None)
    p.add_argument("--out", default="outputs/cost.json")
    a = p.parse_args(argv)
    data = M.load_split(a.data_dir, "test")
    ckpt = None
    if not a.random_base:
        from huggingface_hub import snapshot_download
        ckpt = snapshot_download(repo_id=HF_REPO, local_dir=os.path.join(a.cache_dir, "HRM-checkpoint-maze-30x30-hard"))
    arch = read_arch_from_checkpoint(ckpt) if ckpt else dict(ARCH_DEFAULTS)
    if a.arch:
        arch.update(json.loads(a.arch))
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    res = dict(cpu=cpu, cpu_threads=torch.get_num_threads(), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               astar=time_astar(data), steps=[], adapters=[])

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    for device in devices:
        dtype = "float16" if device == "cuda" else "float32"
        batches = [1, 32] if device == "cuda" else [1]
        reps = a.repeats if device == "cuda" else a.cpu_repeats

        def record(name, model):
            for bs in batches:
                batch = to_device({k: v[:bs] for k, v in data.items()}, "set", device)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    with PowerMeter() as meter:
                        t = time_steps(model, batch, device, reps)
                    t.update(power_w=meter.mean, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
                else:
                    t = time_steps(model, batch, device, reps, warmup=2)
                res["steps"].append(dict(model=name, device=device, dtype=dtype, batch=bs, **t))
                print(res["steps"][-1], flush=True)

        def fresh():
            with torch.device(device):
                m = HRMPlanner(arch, 1, dtype, "verified")
            if ckpt:
                load_base_weights(m, find_checkpoint_file(ckpt))
            return m

        record("hrm_base", fresh())
        for r in a.ranks:
            m = fresh()
            info = configure_trainable(m, "lora", r, 2 * r, ALL_TARGETS)
            record(f"hrm_lora_r{r}", m)
            if device == devices[0]:
                n = info["trainable"]
                res["adapters"].append(dict(rank=r, params=n, mb_fp16=2 * n / 2 ** 20,
                                            base_mb_fp16=2 * info["base_params"] / 2 ** 20))
            if r == a.ranks[-1]:
                record("hrm_lora_merged", merge_lora(m))
        for name, cls in BASELINES.items():
            record(name, cls().to(device))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[done] {a.out}")
    return res


if __name__ == "__main__":
    main()
