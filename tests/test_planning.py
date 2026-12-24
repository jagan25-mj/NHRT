"""Offline tests for the path-planning code. Run: python -m pytest tests/test_planning.py -q"""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from planning import cost, maps as M, run as R  # noqa: E402
from planning.search import astar, plan_with_corridor  # noqa: E402

TINY = json.dumps(dict(hidden_size=32, num_heads=2, H_layers=1, L_layers=1, puzzle_emb_ndim=32, halt_max_steps=3))


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("maps"))
    return M.build_dataset(d, d, n_train=24, n_val=6, n_test=20, seed=0, generated_only=True)


def test_labels_and_search_agree(data_dir):
    d = M.load_split(data_dir, "test")
    for inp, lab, one, length in zip(d["inputs"], d["labels_set"], d["labels_single"], d["opt_len"]):
        s, g = np.flatnonzero(inp == M.START)[0], np.flatnonzero(inp == M.GOAL)[0]
        assert astar(inp != M.WALL, s, g)[0] == length
        assert (one == M.PATH).sum() == length - 1
        assert not ((one == M.PATH) & (lab != M.PATH)).any()       # the single path is inside the set
        assert plan_with_corridor(inp, lab)["length"] == length
        assert plan_with_corridor(inp, one) == dict(length=length, expanded=length + 1, fallback=False)
        assert plan_with_corridor(inp, inp)["fallback"]


def test_check_outcomes(data_dir):
    d = M.load_split(data_dir, "test")
    b = R.to_device(d, "set", "cpu")
    good = R.check(b["labels_set"], b)
    assert all(good[k].all() for k in ("exact", "connected", "optimal", "sound", "verified"))
    one = R.check(torch.from_numpy(d["labels_single"].astype(np.int32)), b)
    assert one["verified"].all() and not one["exact"].all()
    empty = R.check(b["inputs"], b)
    assert not empty["connected"].any() and empty["sound"].all()
    everything = R.check(torch.full_like(b["inputs"], M.PATH), b)  # marking every cell must not count as solved
    assert everything["optimal"].all() and not everything["verified"].any() and (everything["collisions"] > 0).all()


def test_symmetries_keep_labels_valid(data_dir):
    d = M.load_split(data_dir, "train")
    stream = R.Batches(d, "single", 24, "cpu", 0, True)
    for _ in range(4):
        b = stream.next()
        assert R.check(b["labels_set"], b)["exact"].all() and R.check(b["labels"], b)["verified"].all()


def test_benchmark_maps_are_split_by_source(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake(family, cache):
        def m(p):
            return rng.random((256, 256)) > p
        return {"street": {f"City{i}_{v}_256": m(0.1) for i in range(8) for v in range(2)},
                "room": {f"8room_{i:03d}": m(0.2) for i in range(8)},
                "maze": {f"maze512-1-{i}": m(0.2) for i in range(3)},
                "game": {f"arena{i}": m(0.2) for i in range(3)}}[family]
    monkeypatch.setattr(M, "fetch_movingai", fake)
    M.build_dataset(str(tmp_path), "", n_train=30, n_val=8, n_test=20)
    src = {}
    for s in ("train", "val", "test"):
        d = M.load_split(str(tmp_path), s)
        src[s] = {(f, M.group_of(f, n)) for f, n in zip(d["family"], d["source"]) if f != "warehouse"}
    assert not (src["train"] & src["val"] or src["train"] & src["test"] or src["val"] & src["test"])
    assert set(M.load_split(str(tmp_path), "ood")["family"]) == set(M.OOD_FAMILIES)


@pytest.mark.parametrize("extra", [["--mode", "lora", "--rank", "2"], ["--mode", "full", "--labels", "single",
                                   "--halt_target", "exact"], ["--model", "unet"], ["--model", "vin"],
                                  ["--mode", "lora", "--rank", "2", "--ema", "0.9", "--resume"]])
def test_training_end_to_end(data_dir, tmp_path, extra):
    args = R.parse_args(["--run_name", "t", "--random_base", "--arch", TINY, "--dtype", "float32", "--cpu",
                         "--batch_size", "4", "--max_steps", "4", "--eval_every", "2", "--log_every", "2",
                         "--n_train", "24", "--n_val", "6", "--n_test", "20", "--generated_only",
                         "--data_dir", data_dir, "--out_dir", str(tmp_path)] + extra)
    res = R.run(args)
    m = res["finetuned"]["test"]["all"]
    assert res["training"]["steps"] == 4 and m["planner_cost_ratio"] >= 1.0
    assert json.load(open(tmp_path / "t" / "results.json"))["finetuned"]["ood"]["random"]["n"] == 20


def test_interrupted_run_continues(data_dir, tmp_path):
    base = ["--run_name", "t", "--random_base", "--arch", TINY, "--dtype", "float32", "--cpu", "--rank", "2",
            "--batch_size", "4", "--eval_every", "2", "--n_train", "24", "--n_val", "6", "--n_test", "20",
            "--generated_only", "--data_dir", data_dir, "--out_dir", str(tmp_path), "--resume", "--save_minutes", "0"]
    first = R.run(R.parse_args(base + ["--max_steps", "3"]))["training"]
    second = R.run(R.parse_args(base + ["--max_steps", "6"]))["training"]
    assert (first["steps"], first["sessions"], second["steps"], second["sessions"]) == (3, 1, 6, 2)
    assert [c["step"] for c in second["curve"]] == [2, 3, 4, 6] and second["hours"] > first["hours"]
    again = R.run(R.parse_args(base + ["--max_steps", "6"]))["training"]  # stopped during the final test: no more training
    assert again["steps"] == 6 and len(again["curve"]) == 4


def test_weight_average():
    p = torch.nn.Parameter(torch.zeros(3))
    avg = R.Average([p], 0.5)
    with torch.no_grad():
        p += 1
    avg.update(100)
    avg.swap()
    assert torch.allclose(p, torch.full((3,), 0.5)) and torch.allclose(avg.mean[0], torch.ones(3))
    avg.swap()
    assert torch.allclose(p, torch.ones(3))


def test_merged_adapter_matches(data_dir):
    torch.manual_seed(0)
    from lora_hrm import ALL_TARGETS, ARCH_DEFAULTS, configure_trainable
    m = R.HRMPlanner(dict(ARCH_DEFAULTS, **json.loads(TINY)), 2, "float32", "verified")
    configure_trainable(m, "lora", 2, 4, ALL_TARGETS)
    for n, p in m.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    b = R.to_device({k: v[:2] for k, v in M.load_split(data_dir, "test").items()}, "set", "cpu")
    m.eval()
    out = [x.step(R.initial_carry(x, b, "cpu"), b)[1]["logits"] for x in (m, cost.merge_lora(m))]
    assert torch.allclose(out[0], out[1], atol=1e-4)


def test_compiled_astar_matches(data_dir):
    pytest.importorskip("numba")
    fast = cost.compiled_astar()
    for inp in M.load_split(data_dir, "ood")["inputs"]:
        q = (inp != M.WALL, int(np.flatnonzero(inp == M.START)[0]), int(np.flatnonzero(inp == M.GOAL)[0]))
        assert fast(*q)[0] == astar(*q)[0]
