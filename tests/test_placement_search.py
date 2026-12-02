"""The placement search returns a layout at least as compact as the reference
and at no less than its throughput."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from factorion import LessonKind, build_factory  # noqa: E402
from placement_search import compactness, search  # noqa: E402
from route_oracle import throughput  # noqa: E402


def test_search_keeps_throughput_and_never_grows():
    factory = build_factory(18, LessonKind.INTERMEDIATE_BELT_2IN, seed=1)
    assert factory is not None
    reference = factory.world_CWH.numpy()
    out = search((1, "INTERMEDIATE_BELT_2IN", reference, 3.0))
    assert out["evals"] > 0
    assert throughput(out["found"]) >= throughput(reference) * (1 - 1e-9)
    assert compactness(out["found"]) <= compactness(reference)
