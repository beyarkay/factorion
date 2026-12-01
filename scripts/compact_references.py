"""Compact held-out lesson references with `factorion_rs.py_compact` and
report, per kind, how much smaller they get at no loss of throughput.

    uv run python scripts/compact_references.py --seeds-per-kind 8 --renders 3
    uv run python scripts/compact_references.py --box-frac 0 --fixtures compact.json

`--fixtures` writes the most-improved factories, before and after, in the
parity harness's fixture format (`factorion_server.parity --fixtures`).
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import factorion_rs  # noqa: E402
from denoise import built_tiles  # noqa: E402
from factorion import LESSON_IS_TRIAL, Channel, Footprint, count_unpowered, render_factory, str2ent  # noqa: E402
from sft import build_eval_factories  # noqa: E402
from training_config import SftArgs  # noqa: E402


def bbox_area(world_CWH: torch.Tensor) -> int:
    """Area of the box around the tiles `built_tiles` counts."""
    ent = world_CWH[Channel.ENTITIES.value]
    markers = (ent == str2ent("source").value) | (ent == str2ent("sink").value)
    fixed = world_CWH[Channel.FOOTPRINT.value] == Footprint.UNAVAILABLE.value
    xs, ys = torch.nonzero((ent != 0) & ~markers & ~fixed, as_tuple=True)
    return int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) if len(xs) else 0


def whc(world_CWH: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(world_CWH.permute(1, 2, 0).numpy().astype(np.int64))


def compact(world_CWH: torch.Tensor) -> tuple[torch.Tensor, float]:
    start = time.perf_counter()
    out = factorion_rs.py_compact(whc(world_CWH))
    return torch.from_numpy(out).permute(2, 0, 1), time.perf_counter() - start


def pruned(world_CWH: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(factorion_rs.py_prune(whc(world_CWH)[None])[0]).permute(2, 0, 1)


def thput(world_CWH: torch.Tensor) -> float:
    return factorion_rs.simulate_throughput(whc(world_CWH))[0]


def side_by_side(a: str, b: str) -> str:
    return "\n".join(f"{x}   {y}" for x, y in zip(a.splitlines(), b.splitlines()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds-per-kind", type=int, default=8)
    ap.add_argument("--box-frac", type=float, default=SftArgs.box_frac)
    ap.add_argument("--renders", type=int, default=3, help="Before/after renders per kind, most improved first.")
    ap.add_argument("--fixtures", default=None, help="Write the most-improved factories here for parity.")
    ap.add_argument("--num-fixtures", type=int, default=20)
    cli = ap.parse_args()

    args = SftArgs()
    args.eval_seeds_per_kind, args.box_frac = cli.seeds_per_kind, cli.box_frac
    refs = [(s, k, f.world_CWH) for s, k, f in build_eval_factories(args) if not LESSON_IS_TRIAL[k]]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        done = list(pool.map(compact, [w for _, _, w in refs]))

    rows = []
    for (seed, kind, before), (after, seconds) in zip(refs, done):
        t0, t1 = built_tiles(before), built_tiles(after)
        a0, a1 = bbox_area(before), bbox_area(after)
        lean = pruned(before)
        rows.append(
            dict(
                kind=kind.name,
                seed=seed,
                before=before,
                after=after,
                tiles=1 - t1 / t0,
                prune_tiles=1 - built_tiles(lean) / t0,
                prune_area=1 - bbox_area(lean) / a0,
                area=1 - a1 / a0,
                improved=(t1, a1) < (t0, a0),
                ratio=thput(after) / thput(before),
                unpowered=count_unpowered(after),
                seconds=seconds,
            )
        )

    # The prune columns are what py_prune alone (one sweep) takes off.
    print(
        f"{'kind':24} {'n':>3} {'improved':>8} {'tiles -%':>8} {'prune':>6} {'box -%':>7} {'prune':>6}"
        f" {'thput min':>9} {'unpow':>5} {'s/fac':>6}"
    )
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    for kind in [*kinds, "ALL"]:
        rs = [r for r in rows if kind in ("ALL", r["kind"])]
        pct = lambda key: 100 * float(np.mean([r[key] for r in rs]))  # noqa: E731
        print(
            f"{kind:24} {len(rs):3d} {pct('improved'):7.0f}% {pct('tiles'):8.1f} {pct('prune_tiles'):6.1f}"
            f" {pct('area'):7.1f} {pct('prune_area'):6.1f}"
            f" {min(r['ratio'] for r in rs):9.3f} {sum(r['unpowered'] for r in rs):5d} {np.mean([r['seconds'] for r in rs]):6.2f}"
        )

    by_gain = sorted(rows, key=lambda r: (r["tiles"], r["area"]), reverse=True)
    for kind in kinds:
        for r in [r for r in by_gain if r["kind"] == kind and r["improved"]][: cli.renders]:
            print(
                f"\n{kind} seed {r['seed']}: tiles {built_tiles(r['before'])} -> {built_tiles(r['after'])},"
                f" box {bbox_area(r['before'])} -> {bbox_area(r['after'])}, thput x{r['ratio']:.3f}"
            )
            print(side_by_side(render_factory(r["before"]), render_factory(r["after"])))

    if cli.fixtures:
        # Round-robin over kinds so the sample spans them.
        ranked = {k: [r for r in by_gain if r["kind"] == k and r["improved"]] for k in kinds}
        picked = []
        while len(picked) < cli.num_fixtures and any(ranked.values()):
            picked += [ranked[k].pop(0) for k in kinds if ranked[k]][: cli.num_fixtures - len(picked)]
        fixtures = [
            dict(file=f"{r['kind']}-{tag}", doc=r["seed"], world=w.permute(1, 2, 0).flatten().tolist(),
                 w=w.shape[1], h=w.shape[2], c=w.shape[0])
            for r in picked
            for tag, w in (("ref", r["before"]), ("compact", r["after"]))
        ]
        with open(cli.fixtures, "w") as f:
            json.dump(fixtures, f)
        print(f"\nwrote {len(fixtures)} fixtures ({len(picked)} before/after pairs) to {cli.fixtures}")


if __name__ == "__main__":
    main()
