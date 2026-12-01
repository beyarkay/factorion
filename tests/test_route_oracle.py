"""The belt router (`factorion_rs.py_route_belts`) re-lays a two-stage
reference's belts, stripped from it, to the reference's full throughput."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from factorion import LessonKind, build_factory  # noqa: E402
from route_oracle import route, strip_belts, throughput  # noqa: E402


@pytest.mark.parametrize(
    "kind", [LessonKind.DIRECT_INSERT_2IN, LessonKind.INTERMEDIATE_BELT_2IN, LessonKind.RECIPE_TREE_DEPTH_2]
)
def test_stripped_two_stage_reference_reroutes_to_full_throughput(kind):
    factory = build_factory(18, kind, seed=1)
    assert factory is not None
    reference = factory.world_CWH.numpy()
    stripped = strip_belts(reference)
    assert throughput(stripped) == 0
    routed = route(stripped)
    assert routed is not None
    assert throughput(routed) >= 0.99 * throughput(reference)
