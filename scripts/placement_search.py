"""Placement search: simulated annealing over where a reference's machine
units stand, with `factorion_rs.py_route_belts` laying every belt after each
move, `py_place_poles` repowering and `py_prune` trimming, scored by the
engine. A unit is an assembler (or assemblers joined by an inserter) with the
inserters working it, kept rigid; moves translate, rotate, mirror, swap and
pull units toward their markers or each other. The objective is the bounding
box of non-marker built tiles, then their count, at no less than the
reference's throughput.

    uv run python scripts/placement_search.py --per-kind 8 --seconds 30 --out results.npz
"""

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import factorion_rs  # noqa: E402
from factorion import Channel, recipes, str2ent  # noqa: E402
from route_oracle import route, throughput  # noqa: E402
from sft import build_eval_factories  # noqa: E402
from training_config import SftArgs  # noqa: E402

KINDS = ["OPPOSITE_SIDES_1IN", "REACH_OVER_2IN", "DIRECT_INSERT_2IN", "INTERMEDIATE_BELT_2IN", "RECIPE_TREE_DEPTH_2"]
MACHINES = [str2ent(n).value for n in ("assembling_machine_1", "assembling_machine_2", "assembling_machine_3")]
REACH = {str2ent("inserter").value: 1, str2ent("long_handed_inserter").value: 2}
MARKERS = [str2ent(n).value for n in ("source", "sink")]
BELT = str2ent("transport_belt").value
STEP = {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}
ITEM_NAME = {v: d["name"] for v, d in factorion_rs.py_items().items()}
E, D, IT = Channel.ENTITIES.value, Channel.DIRECTION.value, Channel.ITEMS.value


def whc(world_CWH):
    return np.ascontiguousarray(world_CWH.transpose(1, 2, 0))


def units(world):
    """The reference's machine units, each `(tiles, items)`: `tiles` maps a
    cell to its channel vector, `items` the item values its machines take or
    make."""
    ent = world[E]
    machine_of = {}
    for x, y in zip(*np.nonzero(np.isin(ent, MACHINES))):
        machine_of[(x, y)] = min(factorion_rs.py_unit_tiles(whc(world), [(int(x), int(y))]))
    parent = {m: m for m in machine_of.values()}

    def find(m):
        while parent[m] != m:
            m = parent[m]
        return m

    owner = {}
    for x, y in zip(*np.nonzero(np.isin(ent, list(REACH)))):
        dx, dy = STEP[world[D, x, y]]
        r = REACH[ent[x, y]]
        touched = [machine_of[c] for c in ((x + r * dx, y + r * dy), (x - r * dx, y - r * dy)) if c in machine_of]
        for m in touched[1:]:
            parent[find(m)] = find(touched[0])
        if touched:
            owner[(x, y)] = touched[0]
    groups = defaultdict(dict)
    for c, m in list(machine_of.items()) + list(owner.items()):
        groups[find(m)][c] = world[:, c[0], c[1]].copy()
    out = []
    for tiles in groups.values():
        products = {ITEM_NAME[int(v[IT])] for v in tiles.values() if v[E] in MACHINES}
        names = products | {i for p in products for i in recipes[p].consumes}
        out.append((tiles, names))
    return out


def transform(tiles, rot, mirror):
    """`tiles` turned `rot` quarter turns clockwise after an optional mirror
    in x, re-anchored at their bounding box's corner."""
    out = {}
    for (x, y), v in tiles.items():
        v = v.copy()
        d = int(v[D])
        if mirror:
            x, d = -x, {2: 4, 4: 2}.get(d, d)
        for _ in range(rot):
            x, y, d = -y, x, (d % 4 + 1 if d else 0)
        v[D] = d
        out[(x, y)] = v
    mx, my = min(c[0] for c in out), min(c[1] for c in out)
    return {(x - mx, y - my): v for (x, y), v in out.items()}


class Layout:
    def __init__(self, world):
        self.base = np.array(world)
        keep = np.isin(world[E], MARKERS)
        for ch in (E, D, IT, Channel.MISC.value):
            self.base[ch][~keep] = 0
        self.markers = [(x, y, ITEM_NAME[int(world[IT, x, y])]) for x, y in zip(*np.nonzero(keep))]
        self.units = []
        for tiles, items in units(world):
            ox, oy = min(c[0] for c in tiles), min(c[1] for c in tiles)
            self.units.append([{(x - ox, y - oy): v for (x, y), v in tiles.items()}, (ox, oy), items])

    def world(self):
        """The machine units stamped onto the markers, or None on a clash."""
        w = self.base.copy()
        size = w.shape[1:]
        for tiles, (ox, oy), _ in self.units:
            for (x, y), v in tiles.items():
                x, y = x + ox, y + oy
                if not (0 <= x < size[0] and 0 <= y < size[1]) or w[E, x, y] or not w[Channel.FOOTPRINT.value, x, y]:
                    return None
                w[:, x, y] = v
        return w

    def center(self, i):
        tiles, (ox, oy), _ = self.units[i]
        return np.mean([c for c in tiles], axis=0) + (ox, oy)


def build(world, target):
    """`world` powered, routed and pruned, and its throughput, or (None, 0):
    poles first (so the router scores powered machines), and if that misses
    `target`, the belts first with the poles fitted around them."""
    best, best_t = None, 0.0
    for routed in (_poles_then_belts(world), _belts_then_poles(world)):
        if routed is None:
            continue
        pruned = factorion_rs.py_prune(whc(routed)[None])[0].transpose(2, 0, 1)
        t = throughput(pruned)
        if t > best_t:
            best, best_t = pruned, t
        if t >= target:
            break
    return best, best_t


def _belts_then_poles(world):
    routed = route(world, 1)
    if routed is None:
        return None
    powered = factorion_rs.py_place_poles(whc(routed))
    return None if powered is None else powered.transpose(2, 0, 1)


def _poles_then_belts(world):
    ports = np.zeros(world.shape[1:], dtype=bool)
    ent = world[E]
    for x, y in zip(*np.nonzero(np.isin(ent, list(REACH)))):
        dx, dy = STEP[world[D, x, y]]
        r = REACH[ent[x, y]]
        for px, py in ((x + r * dx, y + r * dy), (x - r * dx, y - r * dy)):
            if 0 <= px < ent.shape[0] and 0 <= py < ent.shape[1] and ent[px, py] == 0:
                ports[px, py] = True
    # Poles stand before the belts so routing scores powered machines, but off
    # the tiles inserters work, which the belts need.
    held = np.array(world)
    held[E][ports] = BELT
    powered = factorion_rs.py_place_poles(whc(held))
    if powered is None:
        return None
    powered = powered.transpose(2, 0, 1).copy()
    for ch in (E, D, IT, Channel.MISC.value):
        powered[ch][ports] = world[ch][ports]
    return route(powered, 0)


def compactness(world):
    """(bounding-box area, tiles) of the non-marker built tiles."""
    built = (world[E] != 0) & ~np.isin(world[E], MARKERS)
    xs, ys = np.nonzero(built)
    return (int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)), int(built.sum())) if len(xs) else (0, 0)


def machine_box(world):
    xs, ys = np.nonzero(np.isin(world[E], MACHINES + list(REACH)))
    return int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))


def propose(lay, rng):
    """A neighbour of `lay` (its units list replaced), or None."""
    n = len(lay.units)
    new = [list(u) for u in lay.units]
    i = int(rng.integers(n))
    tiles, (ox, oy), items = new[i]
    move = rng.choice(["translate", "translate", "turn", "swap", "pull"])
    if move == "translate":
        d = rng.integers(-2, 3, size=2)
        new[i][1] = (ox + int(d[0]), oy + int(d[1]))
    elif move == "turn":
        c = lay.center(i)
        rot, mirror = int(rng.integers(4)), bool(rng.integers(2))
        if not rot and not mirror:
            return None
        t = transform(tiles, rot, mirror)
        half = np.max(list(t), axis=0) / 2
        new[i][0], new[i][1] = t, tuple(int(v) for v in np.round(c - half))
    elif move == "swap":
        if n < 2:
            return None
        j = int(rng.integers(n - 1))
        j += j >= i
        ci, cj = lay.center(i), lay.center(j)
        new[i][1] = tuple(int(v) for v in np.round(np.array((ox, oy)) + cj - ci))
        new[j][1] = tuple(int(v) for v in np.round(np.array(new[j][1]) + ci - cj))
    else:
        feeds = [(x, y) for x, y, item in lay.markers if item in items]
        others = [lay.center(j) for j in range(n) if j != i]
        target = np.mean(feeds, axis=0) if feeds and (not others or rng.random() < 0.5) else np.mean(others, axis=0)
        step = np.sign(np.round(target - lay.center(i))).astype(int) * int(rng.integers(1, 3))
        if not step.any():
            return None
        new[i][1] = (ox + int(step[0]), oy + int(step[1]))
    return new


def search(job):
    seed, kind, world, seconds = job
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    target = throughput(world) * (1 - 1e-9)
    ref = compactness(world)
    lay = Layout(world)

    def energy(w, t):
        area, tiles = compactness(w)
        return area + 0.2 * tiles + 2 * ref[0] * max(0.0, 1 - t / target)

    cur, cur_t = build(lay.world(), target)
    cur_e = math.inf if cur is None else energy(cur, cur_t)
    # Re-routing and pruning in place, before any move: what the search must beat.
    base = compactness(cur) if cur is not None and cur_t >= target else ref
    best, best_key = (cur, base) if base < ref else (None, ref)
    evals = 0
    temp0 = 0.05 * ref[0]
    while (el := time.perf_counter() - t0) < seconds:
        cand = propose(lay, rng)
        if cand is None:
            continue
        old, lay.units = lay.units, cand
        w = lay.world()
        if w is None:
            lay.units = old
            continue
        built, t = build(w, target)
        evals += 1
        if built is None:
            lay.units = old
            continue
        e = energy(built, t)
        temp = temp0 * (0.02 ** (el / seconds))
        if e <= cur_e or rng.random() < math.exp((cur_e - e) / temp):
            cur, cur_t, cur_e = built, t, e
            if t >= target and compactness(built) < best_key:
                best, best_key = built, compactness(built)
        else:
            lay.units = old
    found = world if best is None else best
    return dict(
        seed=seed,
        kind=kind,
        ref=world,
        found=found,
        improved=best is not None,
        box=compactness(found)[0] / ref[0],
        tiles=compactness(found)[1] / ref[1],
        thput=throughput(found) / throughput(world),
        base_box=base[0] / ref[0],
        base_tiles=base[1] / ref[1],
        beat_base=compactness(found) < base,
        mbox=machine_box(found) / machine_box(world),
        evals=evals,
        seconds=time.perf_counter() - t0,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-kind", type=int, default=8)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    jobs = [
        (s, k.name, f.world_CWH.numpy().astype(np.int64), a.seconds)
        for s, k, f in build_eval_factories(SftArgs(eval_seeds_per_kind=a.per_kind, box_frac=0.0))
        if k.name in KINDS
    ]
    with Pool(a.workers) as pool:
        res = pool.map(search, jobs, chunksize=1)
    cols = ("improved", "box", "tiles", "thput", "base_box", "base_tiles", "beat_base", "mbox", "evals", "seconds")
    print(f"{'kind':<24} {'n':>3} " + " ".join(f"{c:>10}" for c in cols))
    for kind in KINDS:
        r = [x for x in res if x["kind"] == kind]
        print(f"{kind:<24} {len(r):>3} " + " ".join(f"{np.mean([x[c] for x in r]):>10.3f}" for c in cols))
    if a.out:
        np.save(a.out, np.array(res, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
