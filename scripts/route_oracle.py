"""Route oracle: strip every belt, underground and splitter from held-out
references and re-lay them with `factorion_rs.py_route_belts`, reporting per
kind how much of each reference's throughput the routed build recovers (and
its belt tiles per reference belt tile) — an upper bound for "the model places
machines, inserters and poles, a router lays the belts".

    uv run python scripts/route_oracle.py --per-kind 32 --box-frac 0.0
"""

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import factorion_rs  # noqa: E402
from factorion import LESSON_IS_TRIAL, Channel, str2ent  # noqa: E402
from sft import build_eval_factories  # noqa: E402
from training_config import SftArgs  # noqa: E402

BELTS = [str2ent(n).value for n in ("transport_belt", "underground_belt", "splitter")]


def strip_belts(world_CWH: np.ndarray) -> np.ndarray:
    """`world_CWH` without its belts, undergrounds and splitters."""
    world = np.array(world_CWH, dtype=np.int64)
    belt = np.isin(world[Channel.ENTITIES.value], BELTS)
    for ch in (Channel.ENTITIES, Channel.DIRECTION, Channel.ITEMS, Channel.MISC):
        world[ch.value][belt] = 0
    return world


def route(world_CWH: np.ndarray, seed: int = 0) -> np.ndarray | None:
    """The stripped `world_CWH` with its belts re-laid, or None."""
    routed = factorion_rs.py_route_belts(np.ascontiguousarray(world_CWH.transpose(1, 2, 0)), seed)
    return None if routed is None else routed.transpose(2, 0, 1)


def belts(world_CWH: np.ndarray) -> int:
    return int(np.isin(world_CWH[Channel.ENTITIES.value], BELTS).sum())


def throughput(world_CWH: np.ndarray) -> float:
    return factorion_rs.simulate_throughput(np.ascontiguousarray(world_CWH.transpose(1, 2, 0)))[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-kind", type=int, default=32)
    p.add_argument("--box-frac", type=float, default=0.0)
    a = p.parse_args()
    factories = build_eval_factories(SftArgs(eval_seeds_per_kind=a.per_kind, box_frac=a.box_frac))
    rows = defaultdict(list)
    for seed, kind, factory in factories:
        if LESSON_IS_TRIAL[kind]:
            continue
        world = factory.world_CWH.numpy()
        t0 = time.perf_counter()
        routed = route(strip_belts(world), seed)
        dt = time.perf_counter() - t0
        ratio = 0.0 if routed is None else throughput(routed) / throughput(world)
        tiles = np.nan if routed is None else belts(routed) / belts(world)
        rows[kind.name].append((routed is not None, ratio, tiles, dt))
    print(
        f"box_frac={a.box_frac}  {'kind':<26} {'n':>3} {'routed':>7} {'ratio':>6} {'>=.99':>6} {'belts':>6} {'ms':>6}"
    )
    total = []
    for name, r in rows.items():
        total += r
        print(_row(name, r))
    print(_row("ALL", total))


def _row(name, r):
    ok, ratio, tiles, dt = (np.array(c, dtype=float) for c in zip(*r))
    return (
        f"{'':14}{name:<26} {len(r):>3} {ok.mean():>7.2f} {ratio.mean():>6.3f} "
        f"{(ratio >= 0.99).mean():>6.2f} {np.nanmean(tiles):>6.2f} {1000 * dt.mean():>6.1f}"
    )


if __name__ == "__main__":
    main()
