"""The usage examples run end to end (with few steps)."""
import importlib.util
from pathlib import Path

import torch

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_quickstart_runs():
    q = _load("quickstart")
    assert q.train(None, steps=20) > 0
    assert q.train(0.7, steps=20) > 0


def test_noncommutative_example_runs():
    nc = _load("noncommutative")
    acc, shared = nc.accuracy("full", 4, steps=20)
    assert 0.0 <= acc <= 1.0 and shared == 4 * 4 * 9
    assert nc.accuracy("unshared", 4, steps=20)[1] == 0


def test_group_algebra_example_is_invariant():
    ga = _load("group_algebra")
    torch.manual_seed(0)
    error, change = ga.train(ga.Invariant(4), steps=20)
    assert change < 1e-5 and error > 0
