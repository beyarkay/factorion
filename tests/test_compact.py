"""py_compact: a factory rebuilt on fewer tiles without losing throughput."""

import numpy as np
import torch

from helpers import Direction, LessonKind, build_factory, make_world, rs_throughput, set_entity
import factorion_rs
from denoise import built_tiles
from factorion import count_unpowered


def _compact(world_WHC: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(factorion_rs.py_compact(world_WHC.numpy().astype(np.int64)))


def test_compact_straightens_a_detour():
    # S> b> b^ ... a belt line bulging two tiles up between source and sink.
    w = make_world(10)
    set_entity(w, 0, 5, "source", Direction.EAST, "copper_cable")
    detour = [(1, 5, "E"), (2, 5, "N"), (2, 4, "N"), (2, 3, "E"), (3, 3, "E"), (4, 3, "S"), (4, 4, "S"), (4, 5, "E"), (5, 5, "E")]
    for x, y, d in detour:
        set_entity(w, x, y, "transport_belt", {"N": Direction.NORTH, "E": Direction.EAST, "S": Direction.SOUTH}[d])
    set_entity(w, 6, 5, "sink", Direction.EAST, "copper_cable")

    lean = _compact(w)
    assert built_tiles(lean.permute(2, 0, 1)) == 5
    assert rs_throughput(lean)[0] >= rs_throughput(w)[0] > 0


def test_compact_keeps_a_reference_powered_and_fed():
    f = build_factory(18, LessonKind.OPPOSITE_SIDES_1IN, seed=1)
    assert f is not None
    world = f.world_CWH.permute(1, 2, 0)
    lean = _compact(world)
    assert built_tiles(lean.permute(2, 0, 1)) < built_tiles(f.world_CWH)
    assert rs_throughput(lean)[0] >= rs_throughput(world)[0] * (1 - 1e-9)
    assert count_unpowered(lean.permute(2, 0, 1)) == 0
