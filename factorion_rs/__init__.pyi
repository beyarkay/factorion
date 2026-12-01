"""Type stubs for the `factorion_rs` PyO3 extension. Signatures only — the
docs live with the implementations (`src/lib.rs`) and callers (`factorion.py`).
"""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

SOURCE_HASH: str

class ItemProps(TypedDict):
    name: str
    is_placeable: bool
    width: int
    height: int
    flow: float

class RecipeData(TypedDict):
    consumes: dict[str, float]
    produces: dict[str, float]
    crafting_time: float
    produced_by: list[str]
    total_raw: dict[str, float]
    total_raw_time: float

def simulate_throughput(world: NDArray[np.int64]) -> tuple[float, int]: ...
def py_sink_deliveries(
    world: NDArray[np.int64],
) -> list[tuple[int, int, str | None, float]]: ...
def py_power_map(worlds: NDArray[np.int64]) -> NDArray[np.bool_]: ...
def py_build_graph(
    world: NDArray[np.int64],
) -> tuple[list[str], list[tuple[int, int]]]: ...
def py_place_poles(world: NDArray[np.int64]) -> NDArray[np.int64] | None: ...
def py_prune(worlds: NDArray[np.int64]) -> NDArray[np.int64]: ...
def py_route_belts(world: NDArray[np.int64], seed: int) -> NDArray[np.int64] | None: ...
def py_entity_tiles(
    x: int, y: int, direction: int, width: int, height: int
) -> list[tuple[int, int]] | None: ...
def py_unit_tiles(
    world: NDArray[np.int64], tiles: list[tuple[int, int]]
) -> list[tuple[int, int]]: ...
def py_items() -> dict[int, ItemProps]: ...
def py_recipes() -> dict[str, RecipeData]: ...
def py_lesson_kinds() -> dict[str, int]: ...
def py_lesson_allows_orphans() -> dict[str, bool]: ...
def py_lesson_is_trial() -> dict[str, bool]: ...
def build_factory(
    size: int,
    kind: int,
    seed: int,
    random_item: bool = True,
) -> tuple[NDArray[np.int64], int, list[tuple[int, int]], float] | None: ...
def render_factory(world: NDArray[np.int64]) -> str: ...
