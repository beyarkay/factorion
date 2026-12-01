"""Two-stage factories from a model that only builds one stage at a time.

A recipe-tree trial whose sink item P needs one ingredient X that no source
provides is cut in two single-stage tasks: the sources of X's ingredients
feeding a sink for X on the cut, and a source of X on the cut plus the
sources of P's other ingredients feeding the real sink. Built apart and joined by a belt where that sink and source meet, the
two halves are a factory for the whole trial — with the intermediate machine
the lessons' recipes never taught the model to place.
"""

import random
from typing import Callable, Optional

import numpy as np
import torch

from factorion import Channel, Direction, Footprint, items, recipes, refresh_power, str2ent

_ENT, _DIR, _ITEM, _FOOT = (c.value for c in (Channel.ENTITIES, Channel.DIRECTION, Channel.ITEMS, Channel.FOOTPRINT))
_SOURCE, _SINK, _BELT = (str2ent(n).value for n in ("source", "sink", "transport_belt"))
_NAME = {i.value: i.name for i in items.values()}
_ID = {i.name: i.value for i in items.values()}
_FACING = {(1, 0): Direction.EAST.value, (-1, 0): Direction.WEST.value, (0, 1): Direction.SOUTH.value, (0, -1): Direction.NORTH.value}

Join = Callable[[np.ndarray, np.ndarray], np.ndarray]


def decompose(world_CWH: np.ndarray, rng: random.Random) -> Optional[tuple[np.ndarray, np.ndarray, Join]]:
    """(stage one's task, stage two's task, join) for a trial of markers only,
    or None when it has no single missing ingredient or a source would have to
    feed both stages. The stages take the two sides of a straight line where
    one separates their markers, else each tile goes to the nearer marker's.
    `join(build_one, build_two)` is the trial's world holding both builds."""
    w = np.asarray(world_CWH, dtype=np.int64)
    ent, held = w[_ENT], w[_ITEM]
    sources = {(int(x), int(y)): _NAME[int(held[x, y])] for x, y in zip(*np.nonzero(ent == _SOURCE))}
    sink = tuple(int(v) for v in np.argwhere(ent == _SINK)[0])
    product = _NAME[int(held[sink])]
    missing = [i for i in recipes[product].consumes if i not in sources.values()]
    if len(missing) != 1 or missing[0] not in recipes:
        return None
    first, second = set(recipes[missing[0]].consumes), set(recipes[product].consumes) - {missing[0]}
    if first & second or not first <= set(sources.values()):
        return None
    one = [p for p, name in sources.items() if name in first]
    two = [p for p, name in sources.items() if name in second] + [sink]
    W, H = ent.shape
    free = (ent == 0) & (w[_FOOT] != Footprint.UNAVAILABLE.value)
    # Straight lines first: a box is the room the model builds in best.
    lines = []
    for axis, length, across in ((0, W, H), (1, H, W)):
        a, b = [p[axis] for p in one], [p[axis] for p in two]
        coord = np.arange(W)[:, None] if axis == 0 else np.arange(H)[None, :]
        for c in range(3, length - 3):
            for one_is_low in (True, False):
                if (max(a) < c <= min(b)) if one_is_low else (max(b) < c <= min(a)):
                    t = rng.randrange(1, across - 1)
                    near, far = ((c - 1, t), (c, t)) if one_is_low else ((c, t), (c - 1, t))
                    near, far = (near, far) if axis == 0 else (near[::-1], far[::-1])
                    lines.append((np.broadcast_to((coord < c) == one_is_low, (W, H)), near, far))
    rng.shuffle(lines)
    # Otherwise each tile goes to the stage with the nearer marker.
    xs, ys = np.indices((W, H))
    closer = np.min([abs(xs - x) + abs(ys - y) for x, y in one], axis=0) < np.min(
        [abs(xs - x) + abs(ys - y) for x, y in two], axis=0
    )
    borders = [
        (closer, (int(x), int(y)), (int(x) + dx, int(y) + dy))
        for x, y in zip(*np.nonzero(closer))
        for dx, dy in _FACING
        if 0 <= x + dx < W and 0 <= y + dy < H and not closer[x + dx, y + dy]
    ]
    rng.shuffle(borders)
    for side, near, far in lines + borders:
        if not (free[near] and free[far]):
            continue
        facing = _FACING[(far[0] - near[0], far[1] - near[1])]

        def task(markers, region, at, marker):
            s = np.zeros_like(w)
            s[_FOOT] = np.where(region, w[_FOOT], Footprint.UNAVAILABLE.value)
            for p in markers:
                s[:, p[0], p[1]] = w[:, p[0], p[1]]
            s[:, at[0], at[1]] = 0
            s[_ENT][at], s[_DIR][at], s[_ITEM][at], s[_FOOT][at] = marker, facing, _ID[missing[0]], w[_FOOT][at]
            refresh_power(torch.from_numpy(s))
            return s

        def join(build_one: np.ndarray, build_two: np.ndarray) -> np.ndarray:
            whole = np.where(side[None], build_one, build_two)
            whole[_FOOT] = w[_FOOT]
            for p in (near, far):
                whole[:4, p[0], p[1]] = (_BELT, facing, 0, 0)
            refresh_power(torch.from_numpy(whole))
            return whole

        return task(one, side, near, _SINK), task(two, ~side, far, _SOURCE), join
    return None
