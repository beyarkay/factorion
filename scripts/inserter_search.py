"""Inserter search: `placement_search`'s annealing with the inserters
re-planned one at a time. Besides the rigid unit moves it adds, removes and
moves single inserters (plain or long-handed, input or output, on any side of
a machine), moves a machine with its inserters re-placed instead of carried,
and links two machines whose recipes chain by placing them within one
inserter's reach of each other with that inserter between them. Every move
runs the same pipeline (route, re-power, prune, score) and the state carries
on from the pruned build. Runs `placement_search.search` on the same
factories at the same budget for comparison.

    uv run python scripts/inserter_search.py --per-kind 8 --seconds 90 --out results.npy
"""

import argparse
import math
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

import factorion_rs  # noqa: E402
import placement_search as ps  # noqa: E402
from factorion import POLE_ENT_IDS, Channel, recipes, str2ent  # noqa: E402
from placement_search import D, E, IT, ITEM_NAME, MACHINES, MARKERS, REACH, STEP, build, compactness, whc  # noqa: E402
from route_oracle import BELTS, throughput  # noqa: E402
from sft import build_eval_factories  # noqa: E402
from training_config import SftArgs  # noqa: E402

KINDS = ["REACH_OVER_2IN", "DIRECT_INSERT_2IN", "INTERMEDIATE_BELT_2IN", "RECIPE_TREE_DEPTH_2", "SHARED_BELT_2IN"]
INS, LONG = str2ent("inserter").value, str2ent("long_handed_inserter").value
BACK = {1: 3, 3: 1, 2: 4, 4: 2}
FP = Channel.FOOTPRINT.value
MOVES = ["unit", "ins_add", "ins_remove", "ins_move", "replan", "link"]
WEIGHTS = [0.3, 0.15, 0.1, 0.15, 0.15, 0.15]


def strip(world):
    """`world` without belts and poles: its markers, machines and inserters."""
    w = np.array(world)
    gone = np.isin(w[E], BELTS + list(POLE_ENT_IDS))
    for ch in (E, D, IT, Channel.MISC.value):
        w[ch][gone] = 0
    return w


def machines(w):
    """Top-left tile of each machine."""
    tiles = zip(*np.nonzero(np.isin(w[E], MACHINES)))
    return sorted({min(factorion_rs.py_unit_tiles(whc(w), [(int(x), int(y))])) for x, y in tiles})


def ends(w, x, y):
    """(pick, drop) tiles of the inserter at (x, y)."""
    dx, dy = STEP[w[D, x, y]]
    r = REACH[w[E, x, y]]
    return (x - r * dx, y - r * dy), (x + r * dx, y + r * dy)


def inside(c, m):
    return m[0] <= c[0] < m[0] + 3 and m[1] <= c[1] < m[1] + 3


def attached(w, m):
    """(cell, works-inward) of each inserter taking from or giving to machine `m`."""
    out = []
    for x, y in zip(*np.nonzero(np.isin(w[E], list(REACH)))):
        pick, drop = ends(w, x, y)
        if inside(drop, m) or inside(pick, m):
            out.append(((int(x), int(y)), inside(drop, m)))
    return out


def free(w, c):
    n = w.shape[1]
    return 0 <= c[0] < n and 0 <= c[1] < n and w[E, c[0], c[1]] == 0 and w[FP, c[0], c[1]] == 1


def put_inserter(w, c, kind, d):
    """Place an inserter at `c` if it is free and both its ends are in the grid."""
    n = w.shape[1]
    if not free(w, c):
        return False
    dx, dy = STEP[d]
    r = REACH[kind]
    if not all(0 <= c[0] + s * r * dx < n and 0 <= c[1] + s * r * dy < n for s in (-1, 1)):
        return False
    w[E, c[0], c[1]], w[D, c[0], c[1]] = kind, d
    return True


def slot(m, rng, inward):
    """A random inserter (cell, kind, direction) working machine `m`."""
    d = int(rng.integers(1, 5))
    dx, dy = STEP[d]
    k = int(rng.integers(3))
    bx = m[0] + (2 if dx > 0 else 0 if dx < 0 else k)
    by = m[1] + (2 if dy > 0 else 0 if dy < 0 else k)
    kind, off = [(INS, 1), (LONG, 1), (LONG, 2)][int(rng.integers(3))]
    return (bx + dx * off, by + dy * off), kind, BACK[d] if inward else d


def remove(w, cells):
    for x, y in cells:
        w[E, x, y] = w[D, x, y] = w[IT, x, y] = 0


def place_machine(w, tiles, m):
    for (dx, dy), v in tiles.items():
        if not free(w, (m[0] + dx, m[1] + dy)):
            return False
    for (dx, dy), v in tiles.items():
        w[:, m[0] + dx, m[1] + dy] = v
    return True


def lift(w, m):
    """Remove machine `m` and its inserters: (its tiles, the inserters as
    (offset from `m`, kind, direction, works-inward))."""
    tiles = {(dx, dy): w[:, m[0] + dx, m[1] + dy].copy() for dx in range(3) for dy in range(3)}
    ins = [((c[0] - m[0], c[1] - m[1]), int(w[E, c[0], c[1]]), int(w[D, c[0], c[1]]), inward) for c, inward in attached(w, m)]
    remove(w, [(m[0] + dx, m[1] + dy) for dx, dy in tiles])
    remove(w, [(m[0] + o[0], m[1] + o[1]) for o, *_ in ins])
    return tiles, ins


def replan(w, m, ins, rng):
    """Re-place `ins` around machine `m`, each at its old offset half the
    time, else at a random slot of the same direction of work."""
    for off, kind, d, inward in ins:
        if rng.random() < 0.5 and put_inserter(w, (m[0] + off[0], m[1] + off[1]), kind, d):
            continue
        for _ in range(30):
            if put_inserter(w, *slot(m, rng, inward)):
                break


def chains(a, b):
    """Whether machine product `a` is an ingredient of `b`'s recipe."""
    return ITEM_NAME[a] in recipes[ITEM_NAME[b]].consumes


def propose(w, markers, rng):
    """(move name, a neighbour of state `w`) or None."""
    move = rng.choice(MOVES, p=WEIGHTS)
    ms = machines(w)
    if not ms:
        return None
    w = w.copy()
    ins = [(int(x), int(y)) for x, y in zip(*np.nonzero(np.isin(w[E], list(REACH))))]
    if move == "unit":
        lay = ps.Layout(w)
        cand = ps.propose(lay, rng)
        if cand is None:
            return None
        lay.units = cand
        w = lay.world()
    elif move == "ins_add":
        m = ms[int(rng.integers(len(ms)))]
        if not put_inserter(w, *slot(m, rng, bool(rng.integers(2)))):
            return None
    elif move == "ins_remove":
        if not ins:
            return None
        remove(w, [ins[int(rng.integers(len(ins)))]])
    elif move == "ins_move":
        if not ins:
            return None
        c = ins[int(rng.integers(len(ins)))]
        pick, drop = ends(w, *c)
        owner = [(m, inside(drop, m)) for m in ms if inside(drop, m) or inside(pick, m)]
        if not owner:
            return None
        m, inward = owner[int(rng.integers(len(owner)))]
        remove(w, [c])
        if not put_inserter(w, *slot(m, rng, inward)):
            return None
    elif move == "replan":
        m = ms[int(rng.integers(len(ms)))]
        tiles, held = lift(w, m)
        if rng.random() < 0.5:
            to = np.array(m) + rng.integers(-3, 4, size=2)
        else:
            items = {ITEM_NAME[int(v[IT])] for v in tiles.values()}
            items |= {i for p in items for i in recipes[p].consumes}
            goal = [c[:2] for c in markers if c[2] in items] + [o for o in ms if o != m]
            target = np.array(goal[int(rng.integers(len(goal)))]) if goal else np.array(m)
            to = np.array(m) + np.sign(target - np.array(m)) * rng.integers(1, 3)
        to = (int(to[0]), int(to[1]))
        if to == m or not place_machine(w, tiles, to):
            return None
        replan(w, to, held, rng)
    else:
        item = {m: int(w[IT, m[0], m[1]]) for m in ms}
        pairs = [(a, b) for a in ms for b in ms if a != b and chains(item[a], item[b])]
        if not pairs:
            return None
        src, dst = pairs[int(rng.integers(len(pairs)))]
        fixed, mover = (src, dst) if rng.random() < 0.5 else (dst, src)
        d = int(rng.integers(1, 5))
        dx, dy = STEP[d]
        gap, o = int(rng.integers(1, 4)), int(rng.integers(-2, 3))
        to = (fixed[0] + dx * (3 + gap) + (o if dx == 0 else 0), fixed[1] + dy * (3 + gap) + (o if dy == 0 else 0))
        tiles, held = lift(w, mover)
        if not place_machine(w, tiles, to):
            return None
        # The link: an inserter in the gap whose ends land in the two machines.
        kind = INS if gap == 1 else LONG
        r = REACH[kind]
        across = 1 if dx else 0
        lat = int(rng.integers(max(fixed[across], to[across]), min(fixed[across], to[across]) + 3))
        steps = [j for j in range(1, gap + 1) if r >= max(j, gap + 1 - j)]
        j = steps[int(rng.integers(len(steps)))]
        along = fixed[1 - across] + (2 if dx + dy > 0 else 0) + (dx + dy) * j
        c = (along, lat) if dx else (lat, along)
        if not put_inserter(w, c, kind, d if fixed == src else BACK[d]):
            return None
        replan(w, to, held, rng)
    return None if w is None else (str(move), w)


def motifs(world):
    """Counts of the dense motifs in `world`: inserters handing machine to
    machine, long-handed inserters reaching over a belt, and tiles worked by
    two inserters from opposite sides."""
    ent = np.pad(world[E], 2)
    belt = np.isin(ent, BELTS)
    direct = over = 0
    worked = set()
    for x, y in zip(*np.nonzero(np.isin(ent, list(REACH)))):
        dx, dy = STEP[world[D, x - 2, y - 2]]
        r = REACH[ent[x, y]]
        pick, drop = (x - r * dx, y - r * dy), (x + r * dx, y + r * dy)
        direct += bool(ent[pick] in MACHINES and ent[drop] in MACHINES)
        over += bool(r == 2 and (belt[x + dx, y + dy] or belt[x - dx, y - dy]))
        worked |= {(c, (x - c[0]) // r, (y - c[1]) // r) for c in (pick, drop) if belt[c]}
    shared = sum((c, -u, -v) in worked for c, u, v in worked) // 2
    return dict(direct=direct, over=over, shared=shared)


def search(job):
    seed, kind, world, seconds = job
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    target = throughput(world) * (1 - 1e-9)
    ref = compactness(world)
    markers = [(int(x), int(y), ITEM_NAME[int(world[IT, x, y])]) for x, y in zip(*np.nonzero(np.isin(world[E], MARKERS)))]

    def energy(w, t):
        area, tiles = compactness(w)
        return area + 0.2 * tiles + 2 * ref[0] * max(0.0, 1 - t / target)

    state = strip(world)
    cur, cur_t = build(state, target)
    cur_e = math.inf if cur is None else energy(cur, cur_t)
    if cur is not None:
        state = strip(cur)
    base = compactness(cur) if cur is not None and cur_t >= target else ref
    best, best_key = (cur, base) if base < ref else (None, ref)
    evals, accepted, improved = 0, Counter(), Counter()
    temp0 = 0.05 * ref[0]
    while (el := time.perf_counter() - t0) < seconds:
        prop = propose(state, markers, rng)
        if prop is None:
            continue
        move, cand = prop
        built, t = build(cand, target)
        evals += 1
        if built is None:
            continue
        e = energy(built, t)
        temp = temp0 * (0.02 ** (el / seconds))
        if e <= cur_e or rng.random() < math.exp((cur_e - e) / temp):
            if e < cur_e:
                accepted[move] += 1
            cur, cur_t, cur_e, state = built, t, e, strip(built)
            if t >= target and compactness(built) < best_key:
                best, best_key = built, compactness(built)
                improved[move] += 1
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
        evals=evals,
        seconds=time.perf_counter() - t0,
        accepted=accepted,
        moves=improved,
        motifs_ref=motifs(world),
        motifs_found=motifs(found),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-kind", type=int, default=8)
    p.add_argument("--seconds", type=float, default=90.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    jobs = [
        (s, k.name, f.world_CWH.numpy().astype(np.int64), a.seconds)
        for s, k, f in build_eval_factories(SftArgs(eval_seeds_per_kind=a.per_kind, box_frac=0.0))
        if k.name in KINDS
    ]
    with Pool(a.workers) as pool:
        mine = pool.map(search, jobs, chunksize=1)
        units = pool.map(ps.search, jobs, chunksize=1)
    cols = ("improved", "box", "tiles", "thput", "evals", "seconds")
    print(f"{'kind':<24} {'n':>3} {'search':>9} " + " ".join(f"{c:>9}" for c in cols))
    for kind in KINDS:
        for name, res in (("units", units), ("inserter", mine)):
            r = [x for x in res if x["kind"] == kind]
            print(f"{kind:<24} {len(r):>3} {name:>9} " + " ".join(f"{np.mean([x[c] for x in r]):>9.3f}" for c in cols))
    for kind in KINDS:
        r = [x for x in mine if x["kind"] == kind]
        moves = sum((x["moves"] for x in r), Counter())
        ref = sum((Counter(x["motifs_ref"]) for x in r), Counter())
        found = sum((Counter(x["motifs_found"]) for x in r), Counter())
        print(f"{kind:<24} best-improving moves {dict(moves)}  motifs ref {dict(ref)} -> found {dict(found)}")
    if a.out:
        np.save(a.out, np.array([mine, units], dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
