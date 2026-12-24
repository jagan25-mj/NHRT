"""Occupancy-grid path-planning data for the HRM maze checkpoint (30x30 maps, 4-connected moves).

Map families
  street     city street maps   (Moving AI benchmark), split by city
  room       8- and 16-cell room maps (Moving AI benchmark), split by map file
  warehouse  generated shelf-and-aisle layouts
Held out from training (out-of-distribution test only)
  game       Dragon Age: Origins maps (Moving AI benchmark)
  maze       corridor mazes (Moving AI benchmark)
  random     generated uniform random obstacles

A benchmark map is pooled by an integer factor and a 30x30 window is cut from it. A cell is blocked when at
least half of the pooled cells are blocked. No source map contributes to more than one split.

Labels. A start-goal query on an open map usually has many shortest paths. A single-path label marks one of
them and counts the others as errors. The default "set" label marks every cell that lies on at least one
shortest path: d(S, x) + d(x, G) = d(S, G). It is unique, and it equals the usual path label on a perfect maze.
"""
from __future__ import annotations

import collections
import hashlib
import io
import json
import os
import re
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np

SIDE = 30
SEQ_LEN = SIDE * SIDE
# Token ids of the HRM maze checkpoint: charset "# SGo" -> 1..5, 0 = PAD.
PAD, WALL, FREE, START, GOAL, PATH = range(6)
VOCAB = 6

TRAIN_FAMILIES = ("street", "room", "warehouse")
OOD_FAMILIES = ("game", "maze", "random")
MOVINGAI = {"street": "street", "room": "room", "maze": "maze", "game": "dao"}
MOVINGAI_URL = "https://movingai.com/benchmarks/{0}/{0}-map.zip"
MIN_LEN = 15


# --------------------------------------------------------------------------- shortest paths

def _neighbours() -> List[List[int]]:
    out = []
    for r in range(SIDE):
        for c in range(SIDE):
            out.append([rr * SIDE + cc for rr, cc in ((r, c + 1), (r + 1, c), (r, c - 1), (r - 1, c))
                        if 0 <= rr < SIDE and 0 <= cc < SIDE])
    return out


NEIGHBOURS = _neighbours()


def bfs(free: np.ndarray, src: int) -> np.ndarray:
    """Distance from src to every cell (-1 = unreachable). free: flat bool array."""
    ok = free.tolist()
    dist = [-1] * SEQ_LEN
    dist[src] = 0
    queue = collections.deque([src])
    while queue:
        u = queue.popleft()
        d = dist[u] + 1
        for v in NEIGHBOURS[u]:
            if ok[v] and dist[v] < 0:
                dist[v] = d
                queue.append(v)
    return np.array(dist, dtype=np.int32)


def single_path(d_goal: np.ndarray, src: int) -> List[int]:
    """One shortest path: descend the goal distance, keep the current heading when possible."""
    path, u, heading = [src], src, None
    while d_goal[u] > 0:
        options = [v for v in NEIGHBOURS[u] if d_goal[v] == d_goal[u] - 1]
        nxt = u + heading if heading is not None and u + heading in options else options[0]
        heading, u = nxt - u, nxt
        path.append(u)
    return path


# --------------------------------------------------------------------------- map sources

def parse_map(text: str) -> np.ndarray:
    """Moving AI .map file -> bool array, True = free ('.', 'G' and 'S' are passable terrain)."""
    lines = text.splitlines()
    start = lines.index("map") + 1
    height = int(next(l for l in lines if l.startswith("height")).split()[1])
    return np.array([[ch in ".GS" for ch in row] for row in lines[start:start + height]], dtype=bool)


def fetch_movingai(family: str, cache_dir: str) -> Dict[str, np.ndarray]:
    name = MOVINGAI[family]
    path = os.path.join(cache_dir, f"{name}-map.zip")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        req = urllib.request.Request(MOVINGAI_URL.format(name), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            blob = r.read()
        with open(path + ".part", "wb") as f:
            f.write(blob)
        os.replace(path + ".part", path)
    maps = {}
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            if member.endswith(".map"):
                maps[os.path.basename(member)[:-4]] = parse_map(
                    io.TextIOWrapper(z.open(member), encoding="latin-1").read())
    if not maps:
        raise RuntimeError(f"no .map files in {path}")
    return maps


def select_maps(family: str, maps: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], List[int]]:
    """The maps used from a benchmark family and the pooling factors applied to them."""
    keep = {"street": lambda n: n.endswith("_256"),
            "room": lambda n: n.startswith(("8room", "16room")),
            "maze": lambda n: n.startswith(("maze512-1-", "maze512-2-")),
            "game": lambda n: True}[family]
    chosen = {n: m for n, m in maps.items() if keep(n) and min(m.shape) >= SIDE}
    if not chosen:
        raise RuntimeError(f"no usable {family} maps among {list(maps)[:5]}")
    # Pooling would erase one-cell walls, so rooms and mazes keep their native resolution.
    return chosen, {"street": [2, 4], "room": [1], "maze": [1], "game": [1, 2]}[family]


def group_of(family: str, name: str) -> str:
    """Maps that must stay in the same split: all variants of one city share a group."""
    return re.sub(r"_\d+_\d+$", "", name) if family == "street" else name


def split_groups(groups: List[str], seed: int) -> Dict[str, List[str]]:
    groups = sorted(set(groups))
    order = np.random.default_rng(seed).permutation(len(groups))
    shuffled = [groups[i] for i in order]
    n_test, n_val = max(1, round(0.25 * len(groups))), max(1, round(0.1 * len(groups)))
    return {"test": shuffled[:n_test], "val": shuffled[n_test:n_test + n_val], "train": shuffled[n_test + n_val:]}


def crop(source: np.ndarray, factor: int, rng) -> Optional[np.ndarray]:
    size = SIDE * factor
    if min(source.shape) < size:
        return None
    r, c = rng.integers(source.shape[0] - size + 1), rng.integers(source.shape[1] - size + 1)
    blocked = ~source[r:r + size, c:c + size]
    return blocked.reshape(SIDE, factor, SIDE, factor).mean((1, 3)) < 0.5


def warehouse(rng) -> np.ndarray:
    """Shelf blocks separated by aisles, with a few blocked aisle cells and missing shelves."""
    free = np.ones((SIDE, SIDE), dtype=bool)
    depth, length = rng.integers(1, 3), rng.integers(4, 11)
    aisle, cross = rng.integers(1, 3), rng.integers(1, 3)
    r = rng.integers(0, 3)
    while r < SIDE:
        c = rng.integers(0, 3)
        while c < SIDE:
            if rng.random() > 0.05:
                free[r:r + depth, c:c + length] = False
            c += length + cross
        r += depth + aisle
    free &= rng.random((SIDE, SIDE)) >= rng.uniform(0.0, 0.06)
    return free if rng.random() < 0.5 else free.T.copy()


def random_obstacles(rng) -> np.ndarray:
    return rng.random((SIDE, SIDE)) >= rng.uniform(0.2, 0.35)


# --------------------------------------------------------------------------- queries

def sample_query(free: np.ndarray, rng, min_ratio: float) -> Optional[dict]:
    """Start and goal with path length >= MIN_LEN and length / Manhattan distance >= min_ratio."""
    flat = free.reshape(-1)
    cells = np.flatnonzero(flat)
    if len(cells) < 0.15 * SEQ_LEN:
        return None
    for _ in range(4):
        s = int(rng.choice(cells))
        ds = bfs(flat, s)
        man = np.abs(np.arange(SEQ_LEN) // SIDE - s // SIDE) + np.abs(np.arange(SEQ_LEN) % SIDE - s % SIDE)
        goals = np.flatnonzero((ds >= MIN_LEN) & (ds >= min_ratio * man))
        if not len(goals):
            continue
        g = int(rng.choice(goals))
        dg = bfs(flat, g)
        length = int(ds[g])
        base = np.where(flat, FREE, WALL)
        base[s], base[g] = START, GOAL
        on_set = (ds >= 0) & (ds + dg == length)
        label_set, label_single = base.copy(), base.copy()
        label_set[on_set] = PATH
        label_single[single_path(dg, s)] = PATH
        for lab in (label_set, label_single):
            lab[s], lab[g] = START, GOAL
        return dict(inputs=base, labels_set=label_set, labels_single=label_single,
                    opt_len=length, ratio=length / int(man[g]))
    return None


def build_split(families: Dict[str, dict], split: str, n_per_family: int, rng, seen: set) -> dict:
    rows = []
    for fam, src in families.items():
        made = tries = 0
        while made < n_per_family:
            tries += 1
            if tries > 400 * n_per_family:
                raise RuntimeError(f"cannot sample enough {fam}/{split} queries ({made}/{n_per_family})")
            if src["maps"] is None:
                free, name = src["make"](rng), f"{fam}-generated"
            else:
                name = str(rng.choice(src["names"][split]))
                free = crop(src["maps"][name], int(rng.choice(src["factors"])), rng)
                if free is None:
                    continue
            # 70% of the queries need a real detour; the rest are unconstrained.
            q = sample_query(free, rng, 1.05 if rng.random() < 0.7 else 1.0)
            if q is None:
                continue
            key = hashlib.sha1(q["inputs"].astype(np.uint8).tobytes()).digest()
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(q, family=fam, source=name))
            made += 1
    out = {k: np.stack([r[k] for r in rows]).astype(np.uint8) for k in ("inputs", "labels_set", "labels_single")}
    out["opt_len"] = np.array([r["opt_len"] for r in rows], dtype=np.int32)
    out["ratio"] = np.array([r["ratio"] for r in rows], dtype=np.float32)
    out["family"] = np.array([r["family"] for r in rows])
    out["source"] = np.array([r["source"] for r in rows])
    return out


def build_dataset(out_dir: str, cache_dir: str, n_train: int = 1000, n_val: int = 100, n_test: int = 500,
                  seed: int = 0, generated_only: bool = False) -> str:
    """Write train / val / test / ood .npz files. Sizes are per map family. Deterministic in seed.

    generated_only uses the two generated families alone. It exists for offline code tests, not for results.
    """
    info = dict(n_train=n_train, n_val=n_val, n_test=n_test, seed=seed, generated_only=generated_only, version=1)
    marker = os.path.join(out_dir, "build_info.json")
    if os.path.exists(marker) and json.load(open(marker))["config"] == info:
        return out_dir
    os.makedirs(out_dir, exist_ok=True)
    sources, groups_used = {}, {}
    for fam in TRAIN_FAMILIES + OOD_FAMILIES:
        if fam == "warehouse":
            sources[fam] = dict(maps=None, make=warehouse)
        elif fam == "random":
            sources[fam] = dict(maps=None, make=random_obstacles)
        elif not generated_only:
            maps, factors = select_maps(fam, fetch_movingai(fam, cache_dir))
            if fam in OOD_FAMILIES:
                names = {"ood": sorted(maps)}
            else:
                groups = split_groups([group_of(fam, n) for n in maps], seed)
                groups_used[fam] = groups
                names = {s: [n for n in sorted(maps) if group_of(fam, n) in set(g)] for s, g in groups.items()}
            sources[fam] = dict(maps=maps, factors=factors, names=names)
    seen: set = set()
    counts = {}
    plan = [("test", TRAIN_FAMILIES, n_test), ("ood", OOD_FAMILIES, n_test),
            ("val", TRAIN_FAMILIES, n_val), ("train", TRAIN_FAMILIES, n_train)]
    for i, (split, fams, n) in enumerate(plan):
        data = build_split({f: sources[f] for f in fams if f in sources}, split, n,
                           np.random.default_rng([seed, i]), seen)
        np.savez_compressed(os.path.join(out_dir, f"{split}.npz"), **data)
        counts[split] = {f: dict(n=int((data["family"] == f).sum()),
                                 mean_len=float(data["opt_len"][data["family"] == f].mean()),
                                 mean_ratio=float(data["ratio"][data["family"] == f].mean()),
                                 blocked=float((data["inputs"][data["family"] == f] == WALL).mean()),
                                 source_maps=len(set(data["source"][data["family"] == f])))
                         for f in sorted(set(data["family"]))}
    with open(marker, "w") as f:
        json.dump(dict(config=info, counts=counts, groups=groups_used), f, indent=2)
    return out_dir


def load_split(data_dir: str, split: str) -> Dict[str, np.ndarray]:
    with np.load(os.path.join(data_dir, f"{split}.npz")) as z:
        return {k: z[k] for k in z.files}


def balanced_subset(data: Dict[str, np.ndarray], n_per_family: int) -> Dict[str, np.ndarray]:
    """First n queries of every family (nested subsets for the data-efficiency study)."""
    idx = np.concatenate([np.flatnonzero(data["family"] == f)[:n_per_family] for f in sorted(set(data["family"]))])
    return {k: v[idx] for k, v in data.items()}


# --------------------------------------------------------------------------- symmetry augmentation

def dihedral_permutations() -> np.ndarray:
    """(8, 900) cell permutations: the rotations and reflections of the square map."""
    grid = np.arange(SEQ_LEN).reshape(SIDE, SIDE)
    perms = []
    for k in range(4):
        rot = np.rot90(grid, k)
        perms += [rot.reshape(-1), rot.T.reshape(-1)]
    return np.stack(perms).copy()
