//! Procedural generation of complete, valid training factories.
//!
//! [`build_factory`] builds a known-correct factory of a given [`LessonKind`]
//! — laying sources, sinks, transport/underground belts, splitters and
//! assemblers onto a grid so items flow from every source to every sink — by
//! randomized rejection sampling: it places a candidate layout, checks it
//! carries positive throughput (via the [`crate::throughput`] engine), and on
//! failure retries until one succeeds or the per-kind attempt budget is
//! exhausted, returning `None` in that case. Layouts are checked with every
//! tile powered; [`finish`] then places the medium poles that power them.
//!
//! All layout randomness is drawn from [`crate::rng`], a fast deterministic
//! generator seeded once per call, so the same `(size, kind, seed)` always
//! produces the same factory. Each [`LessonKind`] is a different entity/layout
//! pattern; the result is a [`BuiltFactory`] (the world tensor plus the
//! blanking bookkeeping a training lesson needs).

use crate::graph::{build_graph, unit_anchors};
use crate::power::{Outside, PlacedPole, PowerMap};
use crate::rng::Rng;
use crate::throughput::{calc_throughput, factory_score, power_mean, FACTORY_SCORE_P};
use crate::types::{all_items, all_recipes, get_recipe, Channel, Direction, Item, Misc, Recipe};
use crate::world::World;
use nonempty::NonEmpty;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};
use std::num::NonZeroUsize;

/// The lesson kinds. This is the single source of truth for the kind set:
/// Python's `LessonKind` enum is built from [`all_lesson_kinds`] via the PyO3
/// `py_lesson_kinds` binding, so the two can't drift. The integer values are
/// non-contiguous for historical reasons (removed kinds left gaps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LessonKind {
    MoveOneItem = 0,
    SplitterSplit = 3,
    SplitterMergeSideloaded = 4,
    MoveViaUgBelt = 6,
    Memorise1IngredientRecipes = 8,
    MoveOneItemChaos = 9,
    CrossUnderBelt = 10,
    Memorise2IngredientRecipes = 11,
    Memorise3IngredientRecipes = 12,
    Memorise4IngredientRecipes = 13,
    OppositeSides1In = 15,
    TrialRecipeTreeDepth1 = 16,
    TrialRecipeTreeDepth2 = 17,
    TrialRecipeTreeDepth3 = 18,
    ReachOver3In = 20,
    ReachOver4In = 21,
    ReachOver2In = 22,
    SharedBelt2In = 23,
    UgWeave2In = 24,
    SameSide1In = 25,
    Splitter1In = 26,
    OppositeFeeds2In = 27,
    DirectInsert2In = 28,
    IntermediateBelt2In = 29,
    Mirrored1In = 30,
    Mirrored2In = 31,
    RouteBelts = 32,
    RouteBeltsBus = 33,
    RecipeTreeDepth2 = 34,
    RecipeTreeDepth3 = 35,
    RecipeTreeDepth4 = 36,
    TwoFactories1In = 37,
    SharedSource1In = 38,
    TrialTwoProducts = 39,
    SharedIntermediate2Out = 40,
}

impl LessonKind {
    pub fn from_i64(v: i64) -> Option<Self> {
        match v {
            0 => Some(LessonKind::MoveOneItem),
            3 => Some(LessonKind::SplitterSplit),
            4 => Some(LessonKind::SplitterMergeSideloaded),
            6 => Some(LessonKind::MoveViaUgBelt),
            8 => Some(LessonKind::Memorise1IngredientRecipes),
            9 => Some(LessonKind::MoveOneItemChaos),
            10 => Some(LessonKind::CrossUnderBelt),
            11 => Some(LessonKind::Memorise2IngredientRecipes),
            12 => Some(LessonKind::Memorise3IngredientRecipes),
            13 => Some(LessonKind::Memorise4IngredientRecipes),
            15 => Some(LessonKind::OppositeSides1In),
            16 => Some(LessonKind::TrialRecipeTreeDepth1),
            17 => Some(LessonKind::TrialRecipeTreeDepth2),
            18 => Some(LessonKind::TrialRecipeTreeDepth3),
            20 => Some(LessonKind::ReachOver3In),
            21 => Some(LessonKind::ReachOver4In),
            22 => Some(LessonKind::ReachOver2In),
            23 => Some(LessonKind::SharedBelt2In),
            24 => Some(LessonKind::UgWeave2In),
            25 => Some(LessonKind::SameSide1In),
            26 => Some(LessonKind::Splitter1In),
            27 => Some(LessonKind::OppositeFeeds2In),
            28 => Some(LessonKind::DirectInsert2In),
            29 => Some(LessonKind::IntermediateBelt2In),
            30 => Some(LessonKind::Mirrored1In),
            31 => Some(LessonKind::Mirrored2In),
            32 => Some(LessonKind::RouteBelts),
            33 => Some(LessonKind::RouteBeltsBus),
            34 => Some(LessonKind::RecipeTreeDepth2),
            35 => Some(LessonKind::RecipeTreeDepth3),
            36 => Some(LessonKind::RecipeTreeDepth4),
            37 => Some(LessonKind::TwoFactories1In),
            38 => Some(LessonKind::SharedSource1In),
            39 => Some(LessonKind::TrialTwoProducts),
            40 => Some(LessonKind::SharedIntermediate2Out),
            _ => None,
        }
    }

    /// Whether this kind is a *trial*: a scenario with no known solution.
    /// A trial's built world holds only the source/sink markers — the layout
    /// in between is the agent's to discover through RL reward, never to
    /// imitate — so `total_entities == 0`, it contributes no SFT pairs, and
    /// its `max_throughput` is an analytic ceiling rather than the simulated
    /// rate of a reference solution.
    pub fn is_trial(self) -> bool {
        matches!(
            self,
            LessonKind::TrialRecipeTreeDepth1
                | LessonKind::TrialRecipeTreeDepth2
                | LessonKind::TrialRecipeTreeDepth3
                | LessonKind::TrialTwoProducts
        )
    }

    /// The canonical SCREAMING_SNAKE_CASE name — the identifier the Python
    /// `LessonKind` enum member takes.
    pub fn name(self) -> &'static str {
        match self {
            LessonKind::MoveOneItem => "MOVE_ONE_ITEM",
            LessonKind::SplitterSplit => "SPLITTER_SPLIT",
            LessonKind::SplitterMergeSideloaded => "SPLITTER_MERGE_SIDELOADED",
            LessonKind::MoveViaUgBelt => "MOVE_VIA_UG_BELT",
            LessonKind::Memorise1IngredientRecipes => "MEMORISE_1_INGREDIENT_RECIPES",
            LessonKind::Memorise2IngredientRecipes => "MEMORISE_2_INGREDIENT_RECIPES",
            LessonKind::Memorise3IngredientRecipes => "MEMORISE_3_INGREDIENT_RECIPES",
            LessonKind::Memorise4IngredientRecipes => "MEMORISE_4_INGREDIENT_RECIPES",
            LessonKind::MoveOneItemChaos => "MOVE_ONE_ITEM_CHAOS",
            LessonKind::CrossUnderBelt => "CROSS_UNDER_BELT",
            LessonKind::RouteBelts => "ROUTE_BELTS",
            LessonKind::RouteBeltsBus => "ROUTE_BELTS_BUS",
            LessonKind::OppositeSides1In => "OPPOSITE_SIDES_1IN",
            LessonKind::ReachOver3In => "REACH_OVER_3IN",
            LessonKind::ReachOver4In => "REACH_OVER_4IN",
            LessonKind::ReachOver2In => "REACH_OVER_2IN",
            LessonKind::SharedBelt2In => "SHARED_BELT_2IN",
            LessonKind::UgWeave2In => "UG_WEAVE_2IN",
            LessonKind::SameSide1In => "SAME_SIDE_1IN",
            LessonKind::Splitter1In => "SPLITTER_1IN",
            LessonKind::OppositeFeeds2In => "OPPOSITE_FEEDS_2IN",
            LessonKind::DirectInsert2In => "DIRECT_INSERT_2IN",
            LessonKind::IntermediateBelt2In => "INTERMEDIATE_BELT_2IN",
            LessonKind::Mirrored1In => "MIRRORED_1IN",
            LessonKind::TwoFactories1In => "TWO_FACTORIES_1IN",
            LessonKind::SharedSource1In => "SHARED_SOURCE_1IN",
            LessonKind::Mirrored2In => "MIRRORED_2IN",
            LessonKind::SharedIntermediate2Out => "SHARED_INTERMEDIATE_2OUT",
            LessonKind::RecipeTreeDepth2 => "RECIPE_TREE_DEPTH_2",
            LessonKind::RecipeTreeDepth3 => "RECIPE_TREE_DEPTH_3",
            LessonKind::RecipeTreeDepth4 => "RECIPE_TREE_DEPTH_4",
            LessonKind::TrialRecipeTreeDepth1 => "TRIAL_RECIPE_TREE_DEPTH_1",
            LessonKind::TrialRecipeTreeDepth2 => "TRIAL_RECIPE_TREE_DEPTH_2",
            LessonKind::TrialRecipeTreeDepth3 => "TRIAL_RECIPE_TREE_DEPTH_3",
            LessonKind::TrialTwoProducts => "TRIAL_TWO_PRODUCTS",
        }
    }

    /// Whether this lesson may leave orphan (unreachable) tiles in its solved
    /// factory. Almost every lesson must not (the no-orphan invariant), but
    /// `SPLITTER_MERGE_SIDELOADED` deliberately places protected empty "decoy"
    /// belts whose only job is to force a source to side-load; a decoy carries
    /// nothing and lies on no source→sink path, so it is an intended orphan.
    /// The ROUTE_BELTS lessons leave sources whose item no sink takes
    /// unconnected.
    pub fn allows_orphans(self) -> bool {
        matches!(
            self,
            LessonKind::SplitterMergeSideloaded
                | LessonKind::RouteBelts
                | LessonKind::RouteBeltsBus
        )
    }
}

/// Every [`LessonKind`], in the order the Python enum lists them (which fixes
/// `list(LessonKind)` iteration — the lesson sampler relies on it).
pub fn all_lesson_kinds() -> &'static [LessonKind] {
    &[
        LessonKind::MoveOneItem,
        LessonKind::SplitterSplit,
        LessonKind::SplitterMergeSideloaded,
        LessonKind::MoveViaUgBelt,
        LessonKind::Memorise1IngredientRecipes,
        LessonKind::Memorise2IngredientRecipes,
        LessonKind::Memorise3IngredientRecipes,
        LessonKind::Memorise4IngredientRecipes,
        LessonKind::MoveOneItemChaos,
        LessonKind::CrossUnderBelt,
        LessonKind::RouteBelts,
        LessonKind::RouteBeltsBus,
        LessonKind::OppositeSides1In,
        LessonKind::SameSide1In,
        LessonKind::Splitter1In,
        LessonKind::Mirrored1In,
        LessonKind::TwoFactories1In,
        LessonKind::SharedSource1In,
        LessonKind::ReachOver2In,
        LessonKind::SharedBelt2In,
        LessonKind::UgWeave2In,
        LessonKind::OppositeFeeds2In,
        LessonKind::DirectInsert2In,
        LessonKind::IntermediateBelt2In,
        LessonKind::Mirrored2In,
        LessonKind::SharedIntermediate2Out,
        LessonKind::ReachOver3In,
        LessonKind::ReachOver4In,
        LessonKind::RecipeTreeDepth2,
        LessonKind::RecipeTreeDepth3,
        LessonKind::RecipeTreeDepth4,
        LessonKind::TrialRecipeTreeDepth1,
        LessonKind::TrialRecipeTreeDepth2,
        LessonKind::TrialRecipeTreeDepth3,
        LessonKind::TrialTwoProducts,
    ]
}

/// The non-NONE directions in `Direction` enum order — the exact list
/// `[d for d in Direction if d != Direction.NONE]` that every
/// `random.choice(dirs)` indexes into.
pub(crate) const DIRS: [Direction; 4] = [
    Direction::North,
    Direction::East,
    Direction::South,
    Direction::West,
];

/// Neighbour deltas in `list(DIR_TO_DELTA.values())` order: N, E, S, W.
/// BFS expands and records parents in this order, which fixes the order of
/// the enumerated paths (and therefore the shuffle that consumes them).
const BFS_DELTAS: [(i64, i64); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

/// Inverse of `BFS_DELTAS`: a one-step (dx, dy) → belt direction. Returns
/// `None` for non-unit deltas.
fn delta_to_dir(dx: i64, dy: i64) -> Option<Direction> {
    match (dx, dy) {
        (0, -1) => Some(Direction::North),
        (1, 0) => Some(Direction::East),
        (0, 1) => Some(Direction::South),
        (-1, 0) => Some(Direction::West),
        _ => None,
    }
}

/// The pool a factory's transported item is chosen from: every `Item` in
/// `all_items()` order, as raw channel values.
fn item_pool() -> Vec<i64> {
    all_items().iter().map(|&i| i as i64).collect()
}

/// The 12 non-corner perimeter slots around a 3×3 assembler anchored at
/// `(ax, ay)`, as `(offset_x, offset_y, input_inserter_dir, output_inserter_dir)`.
/// The slot order is load-bearing: the inserter/source/sink sampling indexes
/// into it, so reordering changes which factory a seed produces.
const PERIM_SLOTS: [(i64, i64, Direction, Direction); 12] = [
    // North side (ddy = -1)
    (0, -1, Direction::South, Direction::North),
    (1, -1, Direction::South, Direction::North),
    (2, -1, Direction::South, Direction::North),
    // South side (ddy = 3)
    (0, 3, Direction::North, Direction::South),
    (1, 3, Direction::North, Direction::South),
    (2, 3, Direction::North, Direction::South),
    // West side (ddx = -1)
    (-1, 0, Direction::East, Direction::West),
    (-1, 1, Direction::East, Direction::West),
    (-1, 2, Direction::East, Direction::West),
    // East side (ddx = 3)
    (3, 0, Direction::West, Direction::East),
    (3, 1, Direction::West, Direction::East),
    (3, 2, Direction::West, Direction::East),
];

/// Throughput score of a fully-placed world: build its flow graph and return
/// the achieved-throughput score across its sinks.
fn world_throughput(world: &World) -> f64 {
    let graph = build_graph(world);
    let (deliveries, _) = calc_throughput(&graph);
    factory_score(&deliveries)
}

pub(crate) type Cell = (i64, i64);

/// Whether a route may tunnel under blocked cells, and how it may begin.
pub(crate) enum Underground {
    /// Belt-only: a plain shortest belt search; tunnels are never used.
    Off,
    /// Tunnels may clear blocked cells. `Some(dir)` also lets the route open with
    /// a tunnel entrance on `start` itself (source → UG_DOWN facing `dir`).
    On(Option<Direction>),
}

/// Which minimal-cost routes to return. There are ~`C(2n, n)` of them on an
/// `n`×`n` grid (1.7e10 at `n = 20` — every monotone staircase is one), so
/// neither variant can collect them all.
enum Routes<'a> {
    /// The first `n` the backtrack reaches, in its own fixed order.
    First(NonZeroUsize),
    /// One route, taking a random predecessor at each step back: arbitrary
    /// rather than uniform, and O(route length) instead of enumerate-and-shuffle.
    Sampled(&'a mut Rng),
}

/// Tie-breaks among routes of equal length, against a belt step's 16: each 90°
/// turn costs `TURN_COST` and each belt orthogonally beside a `hug` cell saves
/// `HUG_DISCOUNT`, so routes come out straight and laid side by side. Hugging
/// outweighs a turn, so a route may turn to stay beside a belt, while a
/// two-tile detour still needs 16 more hugging tiles to pay for itself.
const TURN_COST: u64 = 1;
const HUG_DISCOUNT: u64 = 2;

/// Minimal-cost routes from `start` to `end` as selected by `routes`, each a
/// `Vec<UgPlacement>` laying exactly one entity per cell from `start` through
/// `end` (which faces `end_dir`).
///
/// A weighted Dijkstra over `(x, y, arrival_dir)` states: a belt step costs 16 and
/// a `span`-tile tunnel costs `20 * (span + 1)` (an integral 1.25×/tile penalty),
/// so tunnels only ever clear blocked cells, with minimal span, and [`TURN_COST`]
/// and [`HUG_DISCOUNT`] break ties. Tunnels run straight; 180° reversals and
/// self-overlapping routes are rejected. See [`Underground`] for the tunnel
/// options; `Underground::Off` reduces this to a plain uniform-cost belt search.
#[allow(clippy::too_many_arguments)]
fn find_belt_paths(
    start: Cell,
    end: Cell,
    end_dir: Direction,
    size: i64,
    blocked: &HashSet<Cell>,
    underground: Underground,
    routes: Routes,
    hug: &HashSet<Cell>,
) -> Vec<Vec<UgPlacement>> {
    ROUTE_SCRATCH.with_borrow_mut(|scratch| {
        find_belt_paths_in(
            scratch,
            start,
            end,
            end_dir,
            size,
            blocked,
            underground,
            routes,
            hug,
        )
    })
}

/// A search state `(x, y, arrival_dir_value)`; arrival_dir 0 == "free" (the start).
type RouteState = (i64, i64, i64);

/// `find_belt_paths`' tables, kept between calls: a generator routes hundreds
/// of times per factory, and allocating them afresh dominated the search.
#[derive(Default)]
struct RouteScratch {
    blocked: Vec<bool>,
    seen: Vec<bool>,
    hugging: Vec<bool>,
    dist: Vec<u64>,
    preds: Vec<Vec<RouteState>>,
    pq: Vec<VecDeque<RouteState>>,
}

thread_local! {
    static ROUTE_SCRATCH: std::cell::RefCell<RouteScratch> = Default::default();
}

/// `v` holding `n` copies of `value`, reusing its allocation.
fn refill<T: Clone>(v: &mut Vec<T>, n: usize, value: T) {
    v.clear();
    v.resize(n, value);
}

#[allow(clippy::too_many_arguments)]
fn find_belt_paths_in(
    scratch: &mut RouteScratch,
    start: Cell,
    end: Cell,
    end_dir: Direction,
    size: i64,
    blocked: &HashSet<Cell>,
    underground: Underground,
    routes: Routes,
    hug: &HashSet<Cell>,
) -> Vec<Vec<UgPlacement>> {
    let RouteScratch {
        blocked: blocked_grid,
        seen,
        hugging: hugging_grid,
        dist,
        preds,
        pq,
    } = scratch;
    let in_bounds = |c: Cell| 0 <= c.0 && c.0 < size && 0 <= c.1 && c.1 < size;
    if !in_bounds(start) || !in_bounds(end) || blocked.contains(&start) || blocked.contains(&end) {
        return vec![];
    }

    let turn_cost = |from: i64, to: Direction| {
        if from != 0 && from != to as i64 {
            TURN_COST
        } else {
            0
        }
    };

    // Whether tunnels are allowed, and the direction (if any) the route opens a
    // tunnel toward on `start` itself.
    let (allow_underground, start_adir) = match underground {
        Underground::Off => (false, 0),
        Underground::On(start_dir) => (true, start_dir.map_or(0, |d| d as i64)),
    };

    type State = RouteState;
    let start_state: State = (start.0, start.1, start_adir);

    // Flat per-cell/per-state tables: hashing dominated the search on big grids.
    let cell = |x: i64, y: i64| (x * size + y) as usize;
    let idx = |(x, y, a): State| cell(x, y) * 5 + a as usize;
    refill(blocked_grid, (size * size) as usize, false);
    for &c in blocked.iter().filter(|&&c| in_bounds(c)) {
        blocked_grid[cell(c.0, c.1)] = true;
    }
    let is_blocked = |c: Cell| blocked_grid[cell(c.0, c.1)];
    // Rejection sampling often walls `end` into a pocket, which the search
    // below would only rule out after exhausting the grid. A backward flood
    // fill over cells, blind to arrival direction (so a superset of the
    // search's moves), rules it out in a few steps.
    let open = |c: Cell| in_bounds(c) && !is_blocked(c);
    refill(seen, (size * size) as usize, false);
    seen[cell(end.0, end.1)] = true;
    let mut stack = vec![end];
    loop {
        let Some(c) = stack.pop() else {
            return vec![];
        };
        if c == start {
            break;
        }
        for d in DIRS {
            let (dx, dy) = d.delta();
            let back = |k: i64| (c.0 - dx * k, c.1 - dy * k);
            // A tunnel entering `k` tiles back surfaces past its exit at
            // `back(1)`, or exits straight onto `end`. Its entrance was itself
            // arrived at along `d`, unless it is the start.
            let tunnels = (2..=UNDERGROUND_MAX_OFFSET + 1).filter(|&k| {
                allow_underground
                    && (open(back(k + 1)) || back(k) == start)
                    && ((k > 2 && open(back(1)))
                        || (k <= UNDERGROUND_MAX_OFFSET && c == end && d == end_dir))
            });
            for f in std::iter::once(1).chain(tunnels).map(back) {
                if open(f) && !seen[cell(f.0, f.1)] {
                    seen[cell(f.0, f.1)] = true;
                    stack.push(f);
                }
            }
        }
    }
    refill(hugging_grid, (size * size) as usize, false);
    for &(hx, hy) in hug {
        for (dx, dy) in BFS_DELTAS {
            let c = (hx - dx, hy - dy);
            if in_bounds(c) {
                hugging_grid[cell(c.0, c.1)] = true;
            }
        }
    }

    refill(dist, (size * size * 5) as usize, u64::MAX);
    // Every min-cost incoming edge of a state, as its predecessor state, so all
    // shortest routes can enumerate. A list is cleared when this search first
    // reaches its state, so a previous search's lists are never read.
    if preds.len() < dist.len() {
        preds.resize_with(dist.len(), Vec::new);
    }
    dist[idx(start_state)] = 0;
    // Dial's bucket queue: a ring of FIFO buckets, one per cost modulo its
    // length, pops in (cost, push order) like a heap but in O(1). Every queued
    // cost lies within one maximal edge cost of the one being popped.
    const RING: u64 = 20 * (UNDERGROUND_MAX_OFFSET as u64 + 1) + 1;
    pq.resize_with(RING as usize, VecDeque::new);
    pq.iter_mut().for_each(VecDeque::clear);
    let mut queued: usize = 1;
    pq[0].push_back(start_state);
    let mut d_so_far: u64 = 0;

    // Record a min-cost edge into `ns`: reset predecessors on a strict
    // improvement, accumulate on a tie (equal-cost edges enumerate alternatives).
    let relax = |dist: &mut Vec<u64>,
                 preds: &mut Vec<Vec<State>>,
                 pq: &mut Vec<VecDeque<State>>,
                 queued: &mut usize,
                 ns: State,
                 nd: u64,
                 from: State| {
        let i = idx(ns);
        if nd < dist[i] {
            dist[i] = nd;
            preds[i].clear();
            preds[i].push(from);
            pq[(nd % RING) as usize].push_back(ns);
            *queued += 1;
        } else if nd == dist[i] {
            preds[i].push(from);
        }
    };
    // The placement(s) an edge `from` → `to` emits: a belt on `from` for a
    // one-tile step, else a tunnel from `from` surfacing just short of `to`.
    fn edge(from: State, to: State) -> Vec<UgPlacement> {
        let d = Direction::from_i64(to.2);
        if (to.0 - from.0).abs() + (to.1 - from.1).abs() == 1 {
            return vec![(from.0, from.1, d, Misc::None)];
        }
        let (dx, dy) = d.delta();
        vec![
            (from.0, from.1, d, Misc::UndergroundDown),
            (to.0 - dx, to.1 - dy, d, Misc::UndergroundUp),
        ]
    }

    // Cheapest arrival(s) onto `end`: the state to backtrack from and the
    // entity/entities covering `end` itself (a belt facing `end_dir`, or a
    // UG_DOWN/UG_UP tunnel pair surfacing onto `end`).
    let mut goal_cost: u64 = u64::MAX;
    let mut goal_arrivals: Vec<(State, Vec<UgPlacement>)> = Vec::new();

    while queued > 0 {
        let Some(state) = pq[(d_so_far % RING) as usize].pop_front() else {
            d_so_far += 1;
            continue;
        };
        queued -= 1;
        if d_so_far > dist[idx(state)] {
            continue;
        }
        // All equal-cost arrivals pop before any strictly costlier state, so once
        // we pop past `goal_cost` every minimal route has been recorded.
        if d_so_far > goal_cost {
            break;
        }
        let (cx, cy, adir) = state;
        if (cx, cy) == end {
            // Reached on the surface: `end` becomes a belt facing `end_dir`.
            let cost = d_so_far + turn_cost(adir, end_dir);
            if cost < goal_cost {
                goal_cost = cost;
                goal_arrivals.clear();
            }
            if cost == goal_cost {
                goal_arrivals.push((state, vec![(end.0, end.1, end_dir, Misc::None)]));
            }
            continue;
        }

        let back: Option<(i64, i64)> = if adir != 0 {
            let (dx, dy) = Direction::from_i64(adir).delta();
            Some((-dx, -dy))
        } else {
            None
        };

        // Normal surface belt step (no 180° reversal): this cell becomes a belt.
        let hugging = hugging_grid[cell(cx, cy)];
        for d in DIRS {
            let (dx, dy) = d.delta();
            if back == Some((dx, dy)) {
                continue;
            }
            let n = (cx + dx, cy + dy);
            if !in_bounds(n) || is_blocked(n) {
                continue;
            }
            let ns: State = (n.0, n.1, d as i64);
            let nd = d_so_far + 16 + turn_cost(adir, d) - if hugging { HUG_DISCOUNT } else { 0 };
            relax(dist, preds, pq, &mut queued, ns, nd, state);
        }

        // Underground tunnel, continuing straight in the arrival direction.
        if allow_underground && adir != 0 {
            let d = Direction::from_i64(adir);
            let (dx, dy) = d.delta();
            for span in 2..=UNDERGROUND_MAX_OFFSET {
                let exit_cell = (cx + dx * span, cy + dy * span);
                if !in_bounds(exit_cell) || is_blocked(exit_cell) {
                    continue;
                }
                // Surface straight onto `end` (UG_UP → sink), no trailing belt.
                // Charged like a normal tunnel, so used only when the obstruction
                // reaches the sink.
                if exit_cell == end && d == end_dir {
                    let cost = d_so_far + 20 * (span as u64 + 1);
                    if cost < goal_cost {
                        goal_cost = cost;
                        goal_arrivals.clear();
                    }
                    if cost == goal_cost {
                        goal_arrivals.push((
                            state,
                            vec![
                                (cx, cy, d, Misc::UndergroundDown),
                                (end.0, end.1, d, Misc::UndergroundUp),
                            ],
                        ));
                    }
                    continue;
                }
                let surface = (cx + dx * (span + 1), cy + dy * (span + 1));
                if !in_bounds(surface) || is_blocked(surface) {
                    continue;
                }
                let ns: State = (surface.0, surface.1, d as i64);
                let nd = d_so_far + 20 * (span as u64 + 1);
                relax(dist, preds, pq, &mut queued, ns, nd, state);
            }
        }
    }

    if goal_arrivals.is_empty() {
        return vec![];
    }

    // Walk predecessor chains from a goal arrival back to `start_state`,
    // emitting start→end routes, until enough valid ones are collected.
    let limit = match routes {
        Routes::First(n) => n.get(),
        // Every recorded edge lies on a minimal route, so following one random
        // predecessor per step always lands on `start_state`.
        Routes::Sampled(rng) => {
            let (mut state, tail) =
                goal_arrivals.swap_remove(rng.choice_index(goal_arrivals.len()));
            let mut rev: Vec<UgPlacement> = Vec::new();
            while state != start_state {
                let ps = &preds[idx(state)];
                if ps.is_empty() {
                    return vec![];
                }
                let pstate = ps[rng.choice_index(ps.len())];
                rev.extend(edge(pstate, state).into_iter().rev());
                state = pstate;
            }
            let mut path: Vec<UgPlacement> = rev.into_iter().rev().collect();
            path.extend(tail);
            return if no_tile_reuse(&path) {
                vec![path]
            } else {
                vec![]
            };
        }
    };
    fn walk(
        state: State,
        start_state: State,
        preds: &[Vec<State>],
        idx: &dyn Fn(State) -> usize,
        acc: &mut Vec<UgPlacement>,
        tail: &[UgPlacement],
        results: &mut Vec<Vec<UgPlacement>>,
        limit: usize,
    ) {
        if results.len() >= limit {
            return;
        }
        if state == start_state {
            let mut path: Vec<UgPlacement> = acc.iter().rev().copied().collect();
            path.extend_from_slice(tail);
            if no_tile_reuse(&path) {
                results.push(path);
            }
            return;
        }
        for &pstate in &preds[idx(state)] {
            if results.len() >= limit {
                return;
            }
            let emit = edge(pstate, state);
            acc.extend(emit.iter().rev());
            walk(pstate, start_state, preds, idx, acc, tail, results, limit);
            acc.truncate(acc.len() - emit.len());
        }
    }

    let mut results: Vec<Vec<UgPlacement>> = Vec::new();
    for (gstate, tail) in &goal_arrivals {
        if results.len() >= limit {
            break;
        }
        let mut acc: Vec<UgPlacement> = Vec::new();
        walk(
            *gstate,
            start_state,
            preds,
            &idx,
            &mut acc,
            tail,
            &mut results,
            limit,
        );
    }
    results
}

/// One entity per tile: `false` for a self-overlapping (reorienting) detour.
fn no_tile_reuse(path: &[UgPlacement]) -> bool {
    let mut seen: HashSet<Cell> = HashSet::new();
    path.iter().all(|&(x, y, _, _)| seen.insert((x, y)))
}

/// Convert a cell run into belt placements, last belt taking `end_dir`.
fn path_to_belts(path: &[Cell], end_dir: Direction) -> Vec<UgPlacement> {
    let mut belts: Vec<UgPlacement> = Vec::new();
    for w in path.windows(2) {
        let (r1, c1) = w[0];
        let (r2, c2) = w[1];
        if let Some(d) = delta_to_dir(r2 - r1, c2 - c1) {
            belts.push((r1, c1, d, Misc::None));
        }
    }
    if let Some(&(lx, ly)) = path.last() {
        belts.push((lx, ly, end_dir, Misc::None));
    }
    belts
}

/// The single shortest route from `start` to `end`, or `None` — a thin wrapper
/// over [`find_belt_paths`] for the common "just one path" case.
pub(crate) fn find_belt_path(
    start: Cell,
    end: Cell,
    end_dir: Direction,
    size: i64,
    blocked: &HashSet<Cell>,
    underground: Underground,
) -> Option<Vec<UgPlacement>> {
    let one = Routes::First(NonZeroUsize::MIN);
    find_belt_paths(
        start,
        end,
        end_dir,
        size,
        blocked,
        underground,
        one,
        &HashSet::new(),
    )
    .into_iter()
    .next()
}

/// The `(x, y)` cells of a belt run (dropping directions).
fn belt_cells(belts: &[UgPlacement]) -> Vec<Cell> {
    belts.iter().map(|&(x, y, _, _)| (x, y)).collect()
}

/// The `(x, y)` cells of a belt run as a set.
fn belt_cell_set(belts: &[UgPlacement]) -> HashSet<Cell> {
    belts.iter().map(|&(x, y, _, _)| (x, y)).collect()
}

/// The result of a successful `build_factory`: a complete world plus the
/// bookkeeping a training lesson needs to blank it — the removable-entity
/// count and the positions that must never be blanked.
pub struct BuiltFactory {
    pub world: World,
    pub total_entities: usize,
    pub protected_positions: Vec<(usize, usize)>,
    /// The items/s reference the training loop normalizes achieved throughput
    /// by (so a "perfect" build scores 1.0): the simulated rate of the solved
    /// world for kinds with a known solution, an analytic ceiling for trial
    /// kinds (which have no reference solution to simulate — see
    /// [`LessonKind::is_trial`]).
    pub max_throughput: f64,
}

/// Lay a route into `world`: plain belts, and underground tunnel ends for any
/// `Misc`-tagged placement.
pub(crate) fn place_belts(world: &mut World, belts: &[UgPlacement]) {
    for &(x, y, d, m) in belts {
        if m == Misc::None {
            world.set(
                x as usize,
                y as usize,
                Channel::Entities,
                Item::TransportBelt as i64,
            );
            world.set(x as usize, y as usize, Channel::Direction, d as i64);
        } else {
            world.place_underground(x as usize, y as usize, d, m);
        }
    }
}

/// Build a complete, valid factory of the given lesson `kind` on a
/// `size × size` grid, seeding the RNG from `seed`. `random_item` picks a
/// random transported item (vs a fixed default). Returns `None` when
/// rejection sampling is exhausted.
pub fn build_factory(
    size: usize,
    kind: LessonKind,
    seed: u64,
    random_item: bool,
) -> Option<BuiltFactory> {
    let mut rng = Rng::seeded(seed);
    match kind {
        LessonKind::MoveOneItem => build_move_one_item(size, &mut rng, random_item),
        LessonKind::MoveOneItemChaos => build_move_one_item_chaos(size, &mut rng, random_item),
        LessonKind::SplitterSplit => build_splitter_split(size, &mut rng, random_item),
        LessonKind::SplitterMergeSideloaded => {
            build_splitter_merge_sideloaded(size, &mut rng, random_item)
        }
        LessonKind::MoveViaUgBelt => build_move_via_ug_belt(size, &mut rng, random_item),
        LessonKind::Memorise1IngredientRecipes => {
            build_memorise_recipes(size, &mut rng, 1, MEMORISE_MAX_ARM_BELTS)
        }
        LessonKind::Memorise2IngredientRecipes => {
            build_memorise_recipes(size, &mut rng, 2, MEMORISE_MAX_ARM_BELTS)
        }
        LessonKind::Memorise3IngredientRecipes => {
            build_memorise_recipes(size, &mut rng, 3, MEMORISE_MAX_ARM_BELTS)
        }
        LessonKind::Memorise4IngredientRecipes => {
            build_memorise_recipes(size, &mut rng, 4, MEMORISE_MAX_ARM_BELTS)
        }
        LessonKind::CrossUnderBelt => build_cross_under_belt(size, &mut rng, random_item),
        LessonKind::RouteBelts => build_route_belts(size, &mut rng, false),
        LessonKind::RouteBeltsBus => build_route_belts(size, &mut rng, true),
        LessonKind::OppositeSides1In => build_factory_1_ingredient(size, &mut rng, false),
        LessonKind::SameSide1In => build_factory_1_ingredient(size, &mut rng, true),
        LessonKind::Splitter1In => build_splitter_1in(size, &mut rng),
        LessonKind::TwoFactories1In => build_two_products(size, &mut rng, Shared::Nothing),
        LessonKind::SharedSource1In => build_two_products(size, &mut rng, Shared::Source),
        LessonKind::SharedIntermediate2Out => {
            build_two_products(size, &mut rng, Shared::Intermediate)
        }
        LessonKind::OppositeFeeds2In => build_opposite_feeds_2in(size, &mut rng),
        LessonKind::DirectInsert2In => build_direct_insert_2in(size, &mut rng),
        LessonKind::IntermediateBelt2In => build_intermediate_belt_2in(size, &mut rng),
        LessonKind::Mirrored1In => build_mirrored(size, &mut rng, false),
        LessonKind::Mirrored2In => build_mirrored(size, &mut rng, true),
        LessonKind::ReachOver2In => build_factory_2_ingredients(size, &mut rng, Feed::ReachOver),
        LessonKind::SharedBelt2In => build_factory_2_ingredients(size, &mut rng, Feed::Shared),
        LessonKind::UgWeave2In => build_factory_2_ingredients(size, &mut rng, Feed::Weave),
        LessonKind::ReachOver3In => build_factory_n_ingredients(size, &mut rng, 3),
        LessonKind::ReachOver4In => build_factory_n_ingredients(size, &mut rng, 4),
        LessonKind::RecipeTreeDepth2 => build_recipe_tree(size, &mut rng, 2),
        LessonKind::RecipeTreeDepth3 => build_recipe_tree(size, &mut rng, 3),
        LessonKind::RecipeTreeDepth4 => build_recipe_tree(size, &mut rng, 4),
        LessonKind::TrialRecipeTreeDepth1 => build_recipe_tree_trial(size, &mut rng, 1),
        LessonKind::TrialRecipeTreeDepth2 => build_recipe_tree_trial(size, &mut rng, 2),
        LessonKind::TrialRecipeTreeDepth3 => build_recipe_tree_trial(size, &mut rng, 3),
        LessonKind::TrialTwoProducts => build_two_products_trial(size, &mut rng),
    }
}

/// `(x, y)` is within a `size x size` grid.
pub(crate) fn in_grid(c: Cell, size: i64) -> bool {
    0 <= c.0 && c.0 < size && 0 <= c.1 && c.1 < size
}

/// The free cells (those not in `reserved`) that a lesson samples its
/// source/sink positions from, in x-outer/y-inner order. The order is
/// load-bearing — sampling indexes into it.
fn available_cells(s: i64, reserved: &HashSet<Cell>) -> Vec<Cell> {
    let mut available = Vec::new();
    for x in 0..s {
        for y in 0..s {
            if !reserved.contains(&(x, y)) {
                available.push((x, y));
            }
        }
    }
    available
}

/// Rotate a direction 90° clockwise (North→East→South→West→North). `None`
/// stays `None`.
fn rotate_dir_cw(d: Direction) -> Direction {
    match d {
        Direction::North => Direction::East,
        Direction::East => Direction::South,
        Direction::South => Direction::West,
        Direction::West => Direction::North,
        Direction::None => Direction::None,
    }
}

/// Rotate a square world 90° clockwise: cell `(x, y)` → `(s-1-y, x)`, every
/// entity's facing turned with it. Multi-tile entities (splitters) stay valid
/// because each occupied tile is remapped independently — for any facing the
/// downstream anchor is still the first tile visited in scan order. Empty
/// cells keep their `World::empty` defaults.
fn rotate_world_cw(world: &World) -> World {
    let s = world.width();
    debug_assert_eq!(s, world.height(), "rotation assumes a square grid");
    let mut out = World::empty(s, s);
    for x in 0..s {
        for y in 0..s {
            if world.entity_at(x, y).is_none() {
                continue;
            }
            let (nx, ny) = (s - 1 - y, x);
            out.set(
                nx,
                ny,
                Channel::Entities,
                world.get(x, y, Channel::Entities),
            );
            let ndir = rotate_dir_cw(world.direction_at(x, y));
            out.set(nx, ny, Channel::Direction, ndir as i64);
            out.set(nx, ny, Channel::Items, world.get(x, y, Channel::Items));
            out.set(nx, ny, Channel::Misc, world.get(x, y, Channel::Misc));
        }
    }
    out
}

/// Mirror a square world left-right: cell `(x, y)` → `(s-1-x, y)` with
/// East/West facings swapped. Together with [`rotate_world_cw`] this reaches
/// all 8 grid symmetries of a canonical layout.
fn flip_world_x(world: &World) -> World {
    let s = world.width();
    debug_assert_eq!(s, world.height(), "flip assumes a square grid");
    let mut out = World::empty(s, s);
    for x in 0..s {
        for y in 0..s {
            if world.entity_at(x, y).is_none() {
                continue;
            }
            let nx = s - 1 - x;
            out.set(nx, y, Channel::Entities, world.get(x, y, Channel::Entities));
            let ndir = match world.direction_at(x, y) {
                Direction::East => Direction::West,
                Direction::West => Direction::East,
                d => d,
            };
            out.set(nx, y, Channel::Direction, ndir as i64);
            out.set(nx, y, Channel::Items, world.get(x, y, Channel::Items));
            out.set(nx, y, Channel::Misc, world.get(x, y, Channel::Misc));
        }
    }
    out
}

/// Place a splitter's tiles (entity + facing) into the world.
fn place_splitter(world: &mut World, tiles: &[Cell], dir: Direction) {
    for &(tx, ty) in tiles {
        world.set(
            tx as usize,
            ty as usize,
            Channel::Entities,
            Item::Splitter as i64,
        );
        world.set(tx as usize, ty as usize, Channel::Direction, dir as i64);
    }
}

/// The in-bounds tiles of all 12 assembler perimeter slots for anchor
/// `(ax, ay)` — the cells a source/sink must avoid so it isn't treated as an
/// inserter feeding the assembler.
fn all_perim_set(ax: i64, ay: i64, s: i64) -> HashSet<Cell> {
    PERIM_SLOTS
        .iter()
        .map(|&(ddx, ddy, _, _)| (ax + ddx, ay + ddy))
        .filter(|&c| in_grid(c, s))
        .collect()
}

/// Place a source or sink marker (entity + facing + carried item).
fn place_marker(world: &mut World, pos: Cell, ent: Item, dir: Direction, item_value: i64) {
    let (x, y) = (pos.0 as usize, pos.1 as usize);
    world.set(x, y, Channel::Entities, ent as i64);
    world.set(x, y, Channel::Direction, dir as i64);
    world.set(x, y, Channel::Items, item_value);
}

/// Place a 3×3 assembler anchored at `(ax, ay)`, every tile facing North and
/// tagged with the recipe item.
fn place_assembler(world: &mut World, ax: i64, ay: i64, recipe_item_value: i64) {
    for dx in 0..3 {
        for dy in 0..3 {
            let (x, y) = ((ax + dx) as usize, (ay + dy) as usize);
            world.set(x, y, Channel::Entities, Item::AssemblingMachine1 as i64);
            world.set(x, y, Channel::Direction, Direction::North as i64);
            world.set(x, y, Channel::Items, recipe_item_value);
        }
    }
}

/// Place an inserter-family entity (`kind`: plain or long-handed) at `pos`
/// facing `dir`.
fn place_inserter(world: &mut World, pos: Cell, dir: Direction, kind: Item) {
    let (x, y) = (pos.0 as usize, pos.1 as usize);
    world.set(x, y, Channel::Entities, kind as i64);
    world.set(x, y, Channel::Direction, dir as i64);
}

/// The source/sink draw shared by MOVE_ONE_ITEM and its CHAOS variant: two
/// distinct random tiles (`pos1 == pos2` is rejected as `None`), each with a
/// random facing, plus the transported item.
struct SourceSink {
    source_wh: Cell,
    sink_wh: Cell,
    source_dir: Direction,
    sink_dir: Direction,
    item_value: i64,
}

fn draw_source_sink(
    rng: &mut Rng,
    size: usize,
    pool: &[i64],
    random_item: bool,
) -> Option<SourceSink> {
    let s = size as i64;
    let pos1 = rng.randrange((size * size) as u64) as i64;
    let pos2 = rng.randrange((size * size) as u64) as i64;
    if pos1 == pos2 {
        return None;
    }
    // divmod(pos, W) with W = size
    let source_wh = (pos1 / s, pos1 % s);
    let sink_wh = (pos2 / s, pos2 % s);
    let source_dir = DIRS[rng.choice_index(4)];
    let sink_dir = DIRS[rng.choice_index(4)];
    let item_value = if random_item {
        pool[rng.choice_index(pool.len())]
    } else {
        Item::ElectronicCircuit as i64
    };
    Some(SourceSink {
        source_wh,
        sink_wh,
        source_dir,
        sink_dir,
        item_value,
    })
}

fn build_move_one_item(size: usize, rng: &mut Rng, random_item: bool) -> Option<BuiltFactory> {
    let s = size as i64;
    let pool = item_pool();
    let mut count = (500).max(size * size * 4);
    while count > 0 {
        count -= 1;
        let SourceSink {
            source_wh,
            sink_wh,
            source_dir,
            sink_dir,
            item_value,
        } = match draw_source_sink(rng, size, &pool, random_item) {
            Some(ss) => ss,
            None => continue,
        };

        let mut world = World::empty(size, size);
        place_marker(&mut world, source_wh, Item::Source, source_dir, item_value);
        place_marker(&mut world, sink_wh, Item::Sink, sink_dir, item_value);

        // Route from the source's output cell to the sink's input cell, keeping
        // the markers themselves clear (a random shortest belt path, so the
        // lesson varies seed to seed; no tunnels).
        let (dr_s, dc_s) = source_dir.delta();
        let start = (source_wh.0 + dr_s, source_wh.1 + dc_s);
        let (dr_k, dc_k) = sink_dir.delta();
        let end = (sink_wh.0 - dr_k, sink_wh.1 - dc_k);
        let mut blocked: HashSet<Cell> = HashSet::new();
        blocked.insert(source_wh);
        blocked.insert(sink_wh);
        let sampled = Routes::Sampled(rng);
        let paths = find_belt_paths(
            start,
            end,
            sink_dir,
            s,
            &blocked,
            Underground::Off,
            sampled,
            &HashSet::new(),
        );
        let Some(chosen) = paths.into_iter().next() else {
            continue;
        };

        place_belts(&mut world, &chosen);
        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        if world_throughput(&world) <= 0.0 {
            continue;
        }

        let total_entities = chosen.len();
        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

fn build_move_one_item_chaos(
    size: usize,
    rng: &mut Rng,
    random_item: bool,
) -> Option<BuiltFactory> {
    let s = size as i64;
    let pool = item_pool();
    let mut count = (500).max(size * size * 4);
    while count > 0 {
        count -= 1;
        let SourceSink {
            source_wh,
            sink_wh,
            source_dir,
            sink_dir,
            item_value,
        } = match draw_source_sink(rng, size, &pool, random_item) {
            Some(ss) => ss,
            None => continue,
        };

        let ds = source_dir.delta();
        let dk = sink_dir.delta();
        let start = (source_wh.0 + ds.0, source_wh.1 + ds.1);
        let end = (sink_wh.0 - dk.0, sink_wh.1 - dk.1);

        let fixed: HashSet<Cell> = [source_wh, sink_wh].into_iter().collect();
        if !(0 <= start.0 && start.0 < s && 0 <= start.1 && start.1 < s) {
            continue;
        }
        if !(0 <= end.0 && end.0 < s && 0 <= end.1 && end.1 < s) {
            continue;
        }
        if fixed.contains(&start) || fixed.contains(&end) || start == end {
            continue;
        }

        // mid candidates in `for x in range(W) for y in range(H)` order.
        let mut reserved = fixed.clone();
        reserved.insert(start);
        reserved.insert(end);
        let mut mid_candidates: Vec<Cell> = Vec::new();
        for x in 0..s {
            for y in 0..s {
                if !reserved.contains(&(x, y)) {
                    mid_candidates.push((x, y));
                }
            }
        }
        if mid_candidates.is_empty() {
            continue;
        }
        let mid = mid_candidates[rng.choice_index(mid_candidates.len())];

        // Segment A: source output → intermediate (protected later).
        let mut blocked_a = fixed.clone();
        blocked_a.insert(end);
        let belts_a = match find_belt_path(start, mid, source_dir, s, &blocked_a, Underground::Off)
        {
            Some(b) => b,
            None => continue,
        };
        let cells_a = belt_cells(&belts_a);

        // Segment B: intermediate → sink input (removable).
        let mut blocked_b = fixed.clone();
        for &c in &cells_a {
            if c != mid {
                blocked_b.insert(c);
            }
        }
        let belts_b = match find_belt_path(mid, end, sink_dir, s, &blocked_b, Underground::Off) {
            Some(b) => b,
            None => continue,
        };
        let cells_b = belt_cells(&belts_b);

        // Stitch (mid shared) and recompute directions over the whole chain.
        let mut full_cells = cells_a.clone();
        full_cells.extend_from_slice(&cells_b[1..]);
        let full_belts = path_to_belts(&full_cells, sink_dir);

        let mut world = World::empty(size, size);
        place_marker(&mut world, source_wh, Item::Source, source_dir, item_value);
        place_marker(&mut world, sink_wh, Item::Sink, sink_dir, item_value);
        place_belts(&mut world, &full_belts);

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        if world_throughput(&world) <= 0.0 {
            continue;
        }

        let total_entities = full_belts.len();
        // Protect the source→intermediate stub.
        let protected: Vec<(usize, usize)> = cells_a
            .iter()
            .map(|&(x, y)| (x as usize, y as usize))
            .collect();
        if let Some(f) = finish(world, total_entities + poles, protected, count) {
            return Some(f);
        }
    }
    None
}

/// Rebuild the entity placements of a run from just its ordered cells (the
/// inverse of [`placement_cells`]). Adjacent cells become a belt facing the
/// step; two colinear cells that are >1 apart become an underground pair
/// (DOWN at the first, UP at the second) tunnelling between them. The final
/// belt takes `end_dir`. Because a run is rebuilt purely from cell adjacency,
/// reversing the cell list yields a valid reversed run — corners re-orient
/// correctly and tunnels flip (DOWN↔UP, direction 180°) for free.
fn path_to_placements(cells: &[Cell], end_dir: Direction) -> Option<Vec<UgPlacement>> {
    let mut out: Vec<UgPlacement> = Vec::new();
    let mut i = 0;
    while i < cells.len() {
        let (x, y) = cells[i];
        match cells.get(i + 1) {
            Some(&(nx, ny)) if (nx - x).abs() + (ny - y).abs() == 1 => {
                out.push((x, y, delta_to_dir(nx - x, ny - y)?, Misc::None));
                i += 1;
            }
            Some(&(nx, ny)) => {
                // Colinear span-apart cells: a straight tunnel between them.
                let d = delta_to_dir((nx - x).signum(), (ny - y).signum())?;
                out.push((x, y, d, Misc::UndergroundDown));
                out.push((nx, ny, d, Misc::UndergroundUp));
                i += 2;
            }
            None => {
                out.push((x, y, end_dir, Misc::None));
                i += 1;
            }
        }
    }
    Some(out)
}

/// A candidate wiring: `(total placements, stem, arm→prong1, arm→prong2)`.
type Wiring = (usize, Vec<Cell>, Vec<Cell>, Vec<Cell>);

/// A wired splitter Y in canonical (pre-rotation) orientation: a north-facing
/// splitter with a base marker below it and two prong markers above, plus the
/// runs connecting them (belts, and undergrounds where an arm tunnels under an
/// obstruction). Runs are stored as cell sequences in split flow order (base →
/// splitter, splitter → prong), which SPLITTER_SPLIT places as-is (source →
/// splitter → 2 sinks).
struct SplitterYPlan {
    item_value: i64,
    tiles: Vec<Cell>,
    base_pos: Cell,
    base_dir_split: Direction,
    prong1_pos: Cell,
    prong1_dir_split: Direction,
    prong2_pos: Cell,
    prong2_dir_split: Direction,
    stem: Vec<Cell>,
    arm1: Vec<Cell>,
    arm2: Vec<Cell>,
    total_entities: usize,
}

/// Draw one prong (a sink) in the north region, facing *away* from the
/// splitter — so as a fed sink its input faces back toward the splitter.
/// The splitter sits at row `sy`, columns `sx..=sx+1`, strictly south of the
/// prong, so north is always an away-facing; add the horizontal away-facing
/// when the prong is off to one side. Returns `(pos, split-facing, input cell)`.
fn draw_prong(rng: &mut Rng, s: i64, sy: i64, sx: i64) -> Option<(Cell, Direction, Cell)> {
    let px = rng.randint(0, s - 1);
    let py = rng.randint(0, sy - 2);
    let mut away = vec![Direction::North];
    if px < sx {
        away.push(Direction::West); // splitter is east → face west
    } else if px > sx + 1 {
        away.push(Direction::East); // splitter is west → face east
    }
    let dir = away[rng.choice_index(away.len())];
    let d = dir.delta();
    let input = (px - d.0, py - d.1);
    if !in_grid(input, s) {
        return None;
    }
    Some(((px, py), dir, input))
}

/// Wire two splitter outputs to two prong inputs in a given order, the second
/// path routed around the first. Returns the two runs mapped to (prong1, prong2)
/// regardless of the order they were pathed in.
#[allow(clippy::too_many_arguments)]
fn wire_arms(
    s: i64,
    first_out: Cell,
    first_in: Cell,
    first_dir: Direction,
    first_is_prong1: bool,
    second_out: Cell,
    second_in: Cell,
    second_dir: Direction,
    base_blocked: &HashSet<Cell>,
) -> Option<(Vec<Cell>, Vec<Cell>)> {
    let mut b1 = base_blocked.clone();
    b1.extend([second_out, second_in]);
    let p1 = belt_cells(&find_belt_path(
        first_out,
        first_in,
        first_dir,
        s,
        &b1,
        Underground::On(None),
    )?);
    let mut b2 = base_blocked.clone();
    b2.extend(p1.iter().copied());
    b2.insert(first_out);
    let p2 = belt_cells(&find_belt_path(
        second_out,
        second_in,
        second_dir,
        s,
        &b2,
        Underground::On(None),
    )?);
    if first_is_prong1 {
        Some((p1, p2))
    } else {
        Some((p2, p1))
    }
}

/// Build a canonical (pre-rotation) splitter Y: a north-facing splitter with
/// the source ("base") just below it — a short straight stem — and two sinks
/// ("prongs") forward of it, facing outward. Among the choices of which
/// splitter input the stem uses and which output feeds which prong (in which
/// order), keep the wiring with the fewest placements, so no arm wraps the long
/// way around. Arms may tunnel under an obstruction via undergrounds. Returns
/// the plan, or `None` if this draw can't be wired.
fn canonical_split(size: usize, rng: &mut Rng, item_value: i64) -> Option<SplitterYPlan> {
    let s = size as i64;
    // Need ≥2 rows above the splitter for prongs and ≥2 below for the base.
    if s < 5 {
        return None;
    }
    let dd = Direction::North.delta(); // (0, -1)

    // Splitter: a horizontal 2-tile pair facing north.
    let sy = rng.randint(2, s - 3);
    let sx = rng.randint(0, s - 2);
    let tiles = vec![(sx, sy), (sx + 1, sy)];
    let tile_set: HashSet<Cell> = tiles.iter().copied().collect();
    let inputs: Vec<Cell> = tiles.iter().map(|&(x, y)| (x - dd.0, y - dd.1)).collect();
    let outputs: Vec<Cell> = tiles.iter().map(|&(x, y)| (x + dd.0, y + dd.1)).collect();

    // Base source under one of the splitter tiles, facing inward (north).
    let bx = sx + rng.randint(0, 1);
    let by = rng.randint(sy + 2, s - 1);
    let base_pos = (bx, by);
    let base_dir = Direction::North;
    let base_output = (base_pos.0, base_pos.1 - 1);

    // Two prong sinks forward of the base, facing away from the splitter.
    let (prong1_pos, prong1_dir, prong1_in) = draw_prong(rng, s, sy, sx)?;
    let (prong2_pos, prong2_dir, prong2_in) = draw_prong(rng, s, sy, sx)?;

    // Distinctness / bounds of markers and their connection cells.
    let markers = [base_pos, prong1_pos, prong2_pos];
    let all_fixed: HashSet<Cell> = tile_set.iter().copied().chain(markers).collect();
    if all_fixed.len() != tile_set.len() + 3 {
        return None;
    }
    let conns = [base_output, prong1_in, prong2_in];
    if conns.iter().any(|&c| !in_grid(c, s)) {
        return None;
    }
    let conn_set: HashSet<Cell> = conns.iter().copied().collect();
    if conn_set.len() != conns.len() || conn_set.iter().any(|c| all_fixed.contains(c)) {
        return None;
    }

    // Cells on the far side of each prong (the side it faces) are blocked so no
    // belt sneaks up behind a sink.
    let prong_backs: Vec<Cell> = [(prong1_pos, prong1_dir), (prong2_pos, prong2_dir)]
        .iter()
        .map(|&((px, py), d)| (px + d.delta().0, py + d.delta().1))
        .collect();

    // Search wiring combinations, keeping the one with the fewest placements.
    let mut best: Option<Wiring> = None;
    for stem_i in 0..2usize {
        let stem_in = inputs[stem_i];
        let other_in = inputs[1 - stem_i];
        let mut blocked_stem = all_fixed.clone();
        blocked_stem.extend(outputs.iter().copied());
        blocked_stem.extend([other_in, prong1_in, prong2_in]);
        blocked_stem.extend(prong_backs.iter().copied());
        let stem = match find_belt_path(
            base_output,
            stem_in,
            Direction::North,
            s,
            &blocked_stem,
            Underground::On(None),
        ) {
            Some(b) => belt_cells(&b),
            None => continue,
        };

        let mut base_blocked = all_fixed.clone();
        base_blocked.extend(stem.iter().copied());
        base_blocked.extend(inputs.iter().copied());
        base_blocked.extend(prong_backs.iter().copied());

        // Both output→prong assignments, both pathing orders.
        for &(o1, o2) in &[(0usize, 1usize), (1usize, 0usize)] {
            for &prong1_first in &[true, false] {
                let arms = if prong1_first {
                    wire_arms(
                        s,
                        outputs[o1],
                        prong1_in,
                        prong1_dir,
                        true,
                        outputs[o2],
                        prong2_in,
                        prong2_dir,
                        &base_blocked,
                    )
                } else {
                    wire_arms(
                        s,
                        outputs[o2],
                        prong2_in,
                        prong2_dir,
                        false,
                        outputs[o1],
                        prong1_in,
                        prong1_dir,
                        &base_blocked,
                    )
                };
                if let Some((arm1, arm2)) = arms {
                    let total = stem.len() + arm1.len() + arm2.len();
                    if best.as_ref().is_none_or(|(bt, ..)| total < *bt) {
                        best = Some((total, stem.clone(), arm1, arm2));
                    }
                }
            }
        }
    }

    let (total_belts, stem, arm1, arm2) = best?;
    let total_entities = total_belts + 1; // + splitter

    Some(SplitterYPlan {
        item_value,
        tiles,
        base_pos,
        base_dir_split: base_dir,
        prong1_pos,
        prong1_dir_split: prong1_dir,
        prong2_pos,
        prong2_dir_split: prong2_dir,
        stem,
        arm1,
        arm2,
        total_entities,
    })
}

/// Realise a [`SplitterYPlan`] as a SPLITTER_SPLIT factory: the base source
/// feeds a north-facing splitter, which feeds the two prong sinks.
fn place_plan(plan: &SplitterYPlan, size: usize) -> Option<World> {
    let mut world = World::empty(size, size);
    place_marker(
        &mut world,
        plan.base_pos,
        Item::Source,
        plan.base_dir_split,
        plan.item_value,
    );
    place_marker(
        &mut world,
        plan.prong1_pos,
        Item::Sink,
        plan.prong1_dir_split,
        plan.item_value,
    );
    place_marker(
        &mut world,
        plan.prong2_pos,
        Item::Sink,
        plan.prong2_dir_split,
        plan.item_value,
    );
    place_splitter(&mut world, &plan.tiles, Direction::North);

    // Lay each belt run as-is, ending in the given direction (corner facings
    // are recomputed from the path sequence by `path_to_placements`).
    place_belts(
        &mut world,
        &path_to_placements(&plan.stem, Direction::North)?,
    );
    place_belts(
        &mut world,
        &path_to_placements(&plan.arm1, plan.prong1_dir_split)?,
    );
    place_belts(
        &mut world,
        &path_to_placements(&plan.arm2, plan.prong2_dir_split)?,
    );
    Some(world)
}

/// Build a SPLITTER_SPLIT lesson: a base source wired through a splitter to two
/// prong sinks, from one canonical (base-toward-south-edge, north-facing)
/// layout that a random number of 90° rotations then orients. The splitter is
/// left removable (no protected positions) so the policy learns to place it.
fn build_splitter_split(size: usize, rng: &mut Rng, random_item: bool) -> Option<BuiltFactory> {
    let pool = item_pool();
    let mut count = (500).max(size * size * 10);

    // The item is drawn ONCE before the loop.
    let item_value = if random_item {
        pool[rng.choice_index(pool.len())]
    } else {
        Item::ElectronicCircuit as i64
    };

    while count > 0 {
        count -= 1;
        let plan = match canonical_split(size, rng, item_value) {
            Some(p) => p,
            None => continue,
        };
        let mut world = match place_plan(&plan, size) {
            Some(w) => w,
            None => continue,
        };
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }
        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // Reject dead builds and any orphan tiles (a tunnel could otherwise
        // strand a belt off every source→sink path).
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }
        if let Some(f) = finish(world, plan.total_entities + poles, Vec::new(), count) {
            return Some(f);
        }
    }
    None
}

/// A north-flowing side-load gadget: everything it places into `world`, plus
/// the cells it touched, the protected decoy belt, and the output cell (the
/// north neighbour of the side-load tile) where the arm belt begins.
struct SideloadGadget {
    cells: Vec<Cell>,
    decoy: Cell,
    source: Cell,
    out_cell: Cell,
    /// Removable belts placed (the side-load tile; the decoy is protected).
    belts: usize,
}

/// Place a north-flowing side-load gadget whose output belt carries exactly
/// half a belt (7.5 i/s). A saturated source normally floods both lanes of the
/// belt it feeds; side-loading fills only the near lane, but *only while the
/// target belt has another belt-connectable input*. An empty "decoy" belt
/// supplies that second input permanently, so the 7.5 cap survives even a
/// one-arm build — a lone side feed would otherwise curve back to a full 15,
/// which is exactly the hack the old SPLITTER_MERGE allowed. The decoy carries
/// nothing and sits on no source→sink path, so it is an intentional protected
/// orphan (see `LessonKind::allows_orphans`).
///
/// `t = (tx, ty)` is the side-load tile (a north-facing belt). `source_side`
/// (−1 = source to the west, +1 = east) places the source perpendicular to
/// `t`. `layout` picks the two wiki side-load shapes:
///   0 (opposing): source and decoy feed `t` from opposite sides.
///   1 (inline):   the decoy feeds `t` in-line from the south; source from the
///                 side.
/// Returns `None` if any tile is off-grid or collides with `blocked`.
fn place_sideload_gadget(
    world: &mut World,
    t: Cell,
    source_side: i64,
    layout: usize,
    item_value: i64,
    s: i64,
    blocked: &HashSet<Cell>,
) -> Option<SideloadGadget> {
    let (tx, ty) = t;
    let out_cell = (tx, ty - 1); // t faces north → hands its flow here
    let source = (tx + source_side, ty);
    let source_dir = if source_side < 0 {
        Direction::East
    } else {
        Direction::West
    };
    let (decoy, decoy_dir) = if layout == 0 {
        // Opposing: decoy on the far side from the source, facing into `t`.
        (
            (tx - source_side, ty),
            if source_side < 0 {
                Direction::West
            } else {
                Direction::East
            },
        )
    } else {
        // Inline: decoy south of `t`, facing north into it.
        ((tx, ty + 1), Direction::North)
    };

    let touched = [t, out_cell, source, decoy];
    if touched.iter().any(|&c| !in_grid(c, s)) {
        return None;
    }
    let uniq: HashSet<Cell> = touched.iter().copied().collect();
    if uniq.len() != touched.len() || touched.iter().any(|c| blocked.contains(c)) {
        return None;
    }

    place_marker(world, source, Item::Source, source_dir, item_value);
    place_belts(
        world,
        &[
            (tx, ty, Direction::North, Misc::None),
            (decoy.0, decoy.1, decoy_dir, Misc::None),
        ],
    );

    Some(SideloadGadget {
        cells: vec![source, t, decoy, out_cell],
        decoy,
        source,
        out_cell,
        belts: 1,
    })
}

/// Build a SPLITTER_MERGE_SIDELOADED lesson: two sources, each capped to 7.5
/// i/s by a side-load gadget, merged through a splitter onto a single 15 i/s
/// output belt to one sink. Unlike the old SPLITTER_MERGE — whose single sink
/// was saturated by *either* source alone, so half the factory earned full
/// credit — both arms are throughput-necessary here (drop one and the sink
/// falls to 7.5). The two decoy belts are protected orphans; everything else
/// (splitter included) stays removable so the policy learns to place it.
fn build_splitter_merge_sideloaded(
    size: usize,
    rng: &mut Rng,
    random_item: bool,
) -> Option<BuiltFactory> {
    let s = size as i64;
    // Room for: sink + output belt north of the splitter, and gadgets +
    // arms south of it.
    if s < 7 {
        return None;
    }
    let pool = item_pool();
    let item_value = if random_item {
        pool[rng.choice_index(pool.len())]
    } else {
        Item::ElectronicCircuit as i64
    };

    let mut count = (500).max(size * size * 10);
    while count > 0 {
        count -= 1;

        let mut world = World::empty(size, size);

        // North-facing splitter: 2 tiles side by side, inputs on the south
        // edge, two candidate output tiles on the north edge. The output is
        // wired from whichever candidate reaches the sink in fewer belts.
        let sx = rng.randint(1, s - 3);
        let sy = rng.randint(3, s - 3);
        let tiles = [(sx, sy), (sx + 1, sy)];
        let inputs = [(sx, sy + 1), (sx + 1, sy + 1)];
        let outputs = [(sx, sy - 1), (sx + 1, sy - 1)];

        place_splitter(&mut world, &tiles, Direction::North);

        // Reserve the fixed core so gadgets/arms can't overwrite it. Both
        // output tiles are reserved; the unused one stays clear so all 15 i/s
        // flows to the wired output.
        let mut reserved: HashSet<Cell> = tiles.iter().copied().collect();
        reserved.extend(inputs);
        reserved.extend(outputs);

        // Place both side-load gadgets in the region south of the splitter;
        // their positions don't depend on which splitter input they feed.
        let mut belts = 0;
        let mut gadgets: Vec<SideloadGadget> = Vec::new();
        let mut ok = true;
        for _ in 0..2 {
            let layout = rng.choice_index(2);
            let source_side = if rng.choice_index(2) == 0 { -1 } else { 1 };
            let tx = rng.randint(1, s - 2);
            let ty = rng.randint(sy + 2, s - 2);
            match place_sideload_gadget(
                &mut world,
                (tx, ty),
                source_side,
                layout,
                item_value,
                s,
                &reserved,
            ) {
                Some(g) => {
                    reserved.extend(g.cells.iter().copied());
                    belts += g.belts;
                    gadgets.push(g);
                }
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }

        // Route the two 7.5 arms up into the splitter inputs. Try both
        // source→input assignments and keep whichever uses fewer belts, so
        // neither arm takes a needless roundabout path. Belts only (no tunnels)
        // so the arms stay simple and independent (the second is routed around
        // the first).
        let mut best_arms: Option<(usize, Vec<UgPlacement>, Vec<UgPlacement>)> = None;
        for &(a, b) in &[(0usize, 1usize), (1usize, 0usize)] {
            let mut b0 = reserved.clone();
            b0.remove(&gadgets[0].out_cell);
            b0.remove(&inputs[a]);
            let Some(p0) = find_belt_path(
                gadgets[0].out_cell,
                inputs[a],
                Direction::North,
                s,
                &b0,
                Underground::Off,
            ) else {
                continue;
            };
            let mut b1 = reserved.clone();
            b1.extend(belt_cell_set(&p0));
            b1.remove(&gadgets[1].out_cell);
            b1.remove(&inputs[b]);
            let Some(p1) = find_belt_path(
                gadgets[1].out_cell,
                inputs[b],
                Direction::North,
                s,
                &b1,
                Underground::Off,
            ) else {
                continue;
            };
            let total = p0.len() + p1.len();
            if best_arms.as_ref().is_none_or(|(bt, ..)| total < *bt) {
                best_arms = Some((total, p0, p1));
            }
        }
        let Some((_, arm0, arm1)) = best_arms else {
            continue;
        };
        place_belts(&mut world, &arm0);
        place_belts(&mut world, &arm1);
        belts += arm0.len() + arm1.len();
        reserved.extend(belt_cell_set(&arm0));
        reserved.extend(belt_cell_set(&arm1));
        let decoys: Vec<Cell> = gadgets.iter().map(|g| g.decoy).collect();
        let sources: Vec<Cell> = gadgets.iter().map(|g| g.source).collect();

        // Wire the splitter output to a sink in the half-plane in FRONT of the
        // splitter (north of it, pre-rotation), facing away, at a random
        // location. The two sources sit in the half behind the splitter, so a
        // line through the splitter cleanly separates sources from sink and the
        // whole factory reads as one forward Y (sources → splitter → sink)
        // rather than doubling back. Route from whichever of the two splitter
        // outputs reaches the sink in fewer belts (the other stays clear).
        let sink_dir = Direction::North;
        let sd = sink_dir.delta();
        let front: Vec<Cell> = available_cells(s, &reserved)
            .into_iter()
            .filter(|&(_, y)| y <= sy - 2)
            .collect();
        if front.is_empty() {
            continue;
        }
        let sink_pos = front[rng.choice_index(front.len())];
        let sink_input = (sink_pos.0 - sd.0, sink_pos.1 - sd.1);
        if !in_grid(sink_input, s) || reserved.contains(&sink_input) {
            continue;
        }
        let mut best_out: Option<Vec<UgPlacement>> = None;
        for &oc in &outputs {
            let mut blocked = reserved.clone();
            blocked.insert(sink_pos);
            blocked.remove(&oc); // the path starts here
            if let Some(p) = find_belt_path(oc, sink_input, sink_dir, s, &blocked, Underground::Off)
            {
                if best_out.as_ref().is_none_or(|b| p.len() < b.len()) {
                    best_out = Some(p);
                }
            }
        }
        let Some(out_path) = best_out else {
            continue;
        };
        place_marker(&mut world, sink_pos, Item::Sink, sink_dir, item_value);
        place_belts(&mut world, &out_path);
        belts += out_path.len();

        let total_entities = belts + 1; // + splitter

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // The full build must merge both 7.5 arms to a saturated (15) sink,
        // and the only orphans may be the two protected decoys.
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) < 14.9 || unreachable != decoys.len() {
            continue;
        }
        // Anti-hack: removing either source must drop the sink well below full.
        // A degenerate draw where an arm curves to a full belt (or the two arms
        // interact) would let one source alone saturate the sink — the exact
        // failure of the old SPLITTER_MERGE. Reject unless both arms are load-
        // bearing.
        let one_arm_saturates = sources.iter().any(|&(sx0, sy0)| {
            let mut w2 = world.clone();
            w2.set(
                sx0 as usize,
                sy0 as usize,
                Channel::Entities,
                Item::TransportBelt as i64,
            );
            let (d2, _) = calc_throughput(&build_graph(&w2));
            factory_score(&d2) > 9.0
        });
        if one_arm_saturates {
            continue;
        }

        // Random 90° rotations; the protected decoy coords rotate with the
        // world (rotate_world_cw maps (x, y) → (s − 1 − y, x)).
        let mut protected = decoys;
        let rotations = rng.choice_index(4);
        for _ in 0..rotations {
            world = rotate_world_cw(&world);
            for p in protected.iter_mut() {
                *p = (s - 1 - p.1, p.0);
            }
        }

        let protected_positions: Vec<(usize, usize)> = protected
            .iter()
            .map(|&(x, y)| (x as usize, y as usize))
            .collect();
        if let Some(f) = finish(world, total_entities + poles, protected_positions, count) {
            return Some(f);
        }
    }
    None
}

fn build_move_via_ug_belt(size: usize, rng: &mut Rng, random_item: bool) -> Option<BuiltFactory> {
    let s = size as i64;
    let pool = item_pool();
    let mut count = (500).max(size * size * 8);

    let item_value = if random_item {
        pool[rng.choice_index(pool.len())]
    } else {
        Item::ElectronicCircuit as i64
    };

    while count > 0 {
        count -= 1;
        let flow_dir = DIRS[rng.choice_index(4)];
        let is_horizontal = matches!(flow_dir, Direction::East | Direction::West);
        let flow_span = s; // W if horizontal else H — square grid
        let perp_span = s;

        // `fp_to_xy`: flow/perp coords → (x, y).
        let fp_to_xy = |fc: i64, pc: i64| -> Cell {
            if is_horizontal {
                (fc, pc)
            } else {
                (pc, fc)
            }
        };

        let max_wall = 4.min(flow_span - 2);
        let wall_thickness = rng.randint(1, max_wall);
        let wall_lo = rng.randint(1, flow_span - 1 - wall_thickness);
        let wall_hi = wall_lo + wall_thickness - 1;

        let forward = matches!(flow_dir, Direction::East | Direction::South);
        let (ug_down_flow, ug_up_flow, src_lo, src_hi, snk_lo, snk_hi) = if forward {
            (
                wall_lo - 1,
                wall_hi + 1,
                0,
                wall_lo - 1,
                wall_hi + 1,
                flow_span - 1,
            )
        } else {
            (
                wall_hi + 1,
                wall_lo - 1,
                wall_hi + 1,
                flow_span - 1,
                0,
                wall_lo - 1,
            )
        };

        let ug_perp = rng.randint(0, perp_span - 1);
        let ug_down_pos = fp_to_xy(ug_down_flow, ug_perp);
        let ug_up_pos = fp_to_xy(ug_up_flow, ug_perp);

        let mut wall_tiles: HashSet<Cell> = HashSet::new();
        for fc in wall_lo..=wall_hi {
            for pc in 0..perp_span {
                wall_tiles.insert(fp_to_xy(fc, pc));
            }
        }

        let mut source_cells: Vec<Cell> = Vec::new();
        for fc in src_lo..=src_hi {
            for pc in 0..perp_span {
                let cell = fp_to_xy(fc, pc);
                if cell != ug_down_pos {
                    source_cells.push(cell);
                }
            }
        }
        let mut sink_cells: Vec<Cell> = Vec::new();
        for fc in snk_lo..=snk_hi {
            for pc in 0..perp_span {
                let cell = fp_to_xy(fc, pc);
                if cell != ug_up_pos {
                    sink_cells.push(cell);
                }
            }
        }
        if source_cells.is_empty() || sink_cells.is_empty() {
            continue;
        }

        let source_pos = source_cells[rng.choice_index(source_cells.len())];
        let sink_pos = sink_cells[rng.choice_index(sink_cells.len())];
        let source_dir = DIRS[rng.choice_index(4)];
        let sink_dir = DIRS[rng.choice_index(4)];

        let ds = source_dir.delta();
        let dk = sink_dir.delta();
        let source_drop = (source_pos.0 + ds.0, source_pos.1 + ds.1);
        let sink_input = (sink_pos.0 - dk.0, sink_pos.1 - dk.1);

        if !in_grid(source_drop, s) || !in_grid(sink_input, s) {
            continue;
        }

        if wall_tiles.contains(&source_drop) {
            continue;
        }
        if source_drop == ug_up_pos || source_drop == sink_pos {
            continue;
        }
        let sd_flow = if is_horizontal {
            source_drop.0
        } else {
            source_drop.1
        };
        if !((src_lo..=src_hi).contains(&sd_flow) || source_drop == ug_down_pos) {
            continue;
        }

        if wall_tiles.contains(&sink_input) {
            continue;
        }
        if sink_input == ug_down_pos || sink_input == source_pos {
            continue;
        }
        let si_flow = if is_horizontal {
            sink_input.0
        } else {
            sink_input.1
        };
        if !((snk_lo..=snk_hi).contains(&si_flow) || sink_input == ug_up_pos) {
            continue;
        }

        let flow_delta = flow_dir.delta();

        // Path 1: source_drop → UG_DOWN input (on the source side).
        let path1: Vec<UgPlacement> = if source_drop == ug_down_pos {
            vec![]
        } else {
            let ug_down_input = (ug_down_pos.0 - flow_delta.0, ug_down_pos.1 - flow_delta.1);
            let mut blocked1: HashSet<Cell> = wall_tiles.clone();
            blocked1.extend([source_pos, sink_pos, ug_down_pos, ug_up_pos, sink_input]);
            for fc in snk_lo..=snk_hi {
                for pc in 0..perp_span {
                    blocked1.insert(fp_to_xy(fc, pc));
                }
            }
            if blocked1.contains(&source_drop) || blocked1.contains(&ug_down_input) {
                continue;
            }
            match find_belt_path(
                source_drop,
                ug_down_input,
                flow_dir,
                s,
                &blocked1,
                Underground::Off,
            ) {
                Some(p) => p,
                None => continue,
            }
        };

        // Path 2: UG_UP drop → sink_input (on the sink side).
        let path2: Vec<UgPlacement> = if sink_input == ug_up_pos {
            vec![]
        } else {
            let ug_up_drop = (ug_up_pos.0 + flow_delta.0, ug_up_pos.1 + flow_delta.1);
            let path1_cells = belt_cell_set(&path1);
            let mut blocked2: HashSet<Cell> = wall_tiles.clone();
            blocked2.extend([source_pos, sink_pos, ug_down_pos, ug_up_pos, source_drop]);
            blocked2.extend(path1_cells.iter().copied());
            for fc in src_lo..=src_hi {
                for pc in 0..perp_span {
                    blocked2.insert(fp_to_xy(fc, pc));
                }
            }
            if blocked2.contains(&ug_up_drop) || blocked2.contains(&sink_input) {
                continue;
            }
            match find_belt_path(
                ug_up_drop,
                sink_input,
                sink_dir,
                s,
                &blocked2,
                Underground::Off,
            ) {
                Some(p) => p,
                None => continue,
            }
        };

        let mut world = World::empty(size, size);
        place_marker(&mut world, source_pos, Item::Source, source_dir, item_value);
        place_marker(&mut world, sink_pos, Item::Sink, sink_dir, item_value);
        world.place_underground(
            ug_down_pos.0 as usize,
            ug_down_pos.1 as usize,
            flow_dir,
            Misc::UndergroundDown,
        );
        world.place_underground(
            ug_up_pos.0 as usize,
            ug_up_pos.1 as usize,
            flow_dir,
            Misc::UndergroundUp,
        );
        place_belts(&mut world, &path1);
        place_belts(&mut world, &path2);

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        if world_throughput(&world) <= 0.0 {
            continue;
        }

        let total_entities = 2 + path1.len() + path2.len();

        // Mark only the wall as UNAVAILABLE; every other tile is buildable.
        for &(wx, wy) in &wall_tiles {
            world.set(wx as usize, wy as usize, Channel::Footprint, 0);
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

/// The most belts a MEMORISE arm may carry between its marker and its inserter.
const MEMORISE_MAX_ARM_BELTS: i64 = 5;

/// Build a MEMORISE_`N`_INGREDIENT_RECIPES factory: a single assembler fed and
/// drained by one arm per ingredient and per product — every item travels
/// `source → belts → inserter → assembler → inserter → belts → sink`. The recipe
/// is drawn at random from the [`all_recipes`] entries that consume exactly
/// `n_ingredients` items, so the number of input arms equals `n_ingredients`
/// (one source per input) and there is one output arm per product. Each arm's
/// inserter sits on a randomly-chosen, non-corner assembler perimeter slot; its
/// belt count is drawn per arm from `0..=max_arm_belts` and the marker sits at
/// the far end of a shortest (straight or single-L) run of that many belts. The
/// assembler anchor itself is random.
///
/// Splitting the memorise lesson by ingredient count lets each lesson drill a
/// fixed input-arm count in isolation. The lesson teaches the policy to
/// *memorise* which items a recipe consumes and produces (and the assembler's
/// recipe tag); the arm length varies so the layout itself cannot be memorised
/// as a fixed motif and stamped at every marker (#371).
fn memorise_recipe_pool(n_ingredients: usize) -> Vec<(Item, Recipe)> {
    all_recipes()
        .into_iter()
        .filter(|(_, recipe)| {
            recipe.consumes.len() == n_ingredients
                && recipe.produced_by.contains(&Item::AssemblingMachine1)
        })
        .collect()
}

fn build_memorise_recipes(
    size: usize,
    rng: &mut Rng,
    n_ingredients: usize,
    max_arm_belts: i64,
) -> Option<BuiltFactory> {
    let s = size as i64;
    // Eligible recipes have exactly `n_ingredients` inputs (the lesson drills
    // memorising recipe identity at a fixed input-arm count) and must be
    // craftable by the assembling machine 1 this lesson places — otherwise the
    // machine would be tagged with a recipe it can't make. If nothing matches
    // (an ingredient count the table never uses) there is nothing to build, so
    // reject immediately.
    let recipes = memorise_recipe_pool(n_ingredients);
    if recipes.is_empty() {
        return None;
    }
    let mut count = (500).max(size * size * 16);

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = recipes[rng.choice_index(recipes.len())].clone();
        let recipe_item_value = recipe_key as i64;
        // One arm per ingredient (inputs) and one per product (outputs).
        // Shuffle the ingredients so a recipe's items aren't always bound to
        // the same perimeter slots across seeds.
        let mut input_items: Vec<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
        rng.shuffle(&mut input_items);
        let output_items: Vec<Item> = recipe.produces.iter().map(|&(i, _)| i).collect();
        let n_in = input_items.len();
        let n_arms = n_in + output_items.len();

        // Need one distinct perimeter slot per arm. With at most 5 ingredients
        // + 1 product this is always <= 12 = PERIM_SLOTS.len(), but guard
        // anyway so a future many-input recipe rejects cleanly.
        if n_arms > PERIM_SLOTS.len() {
            continue;
        }

        let ax = rng.randint(0, s - 3);
        let ay = rng.randint(0, s - 3);
        let asm_tiles: HashSet<Cell> = (0..3)
            .flat_map(|dx| (0..3).map(move |dy| (ax + dx, ay + dy)))
            .collect();
        // Source/sink markers must never sit on the assembler perimeter: a
        // source/sink there would be read as an inserter feeding/draining the
        // assembler directly, bypassing this arm's belts+inserter.
        let perim = all_perim_set(ax, ay, s);

        let slots = rng.sample(&PERIM_SLOTS, n_arms);

        // Each arm's inserter and its FAR cell (an input inserter's pickup cell,
        // an output inserter's drop cell) are pinned by the slot, so reserve
        // them all up front — a long arm must not be able to take a cell some
        // later arm has no alternative to.
        let mut occupied: HashSet<Cell> = asm_tiles.clone();
        let mut inserters: Vec<(Cell, Direction, Cell)> = Vec::with_capacity(n_arms);
        let mut ok = true;
        for (idx, &(off_x, off_y, in_dir, out_dir)) in slots.iter().enumerate() {
            let inserter_pos = (ax + off_x, ay + off_y);
            // Inserter faces INTO the assembler for inputs, OUT for outputs.
            let inserter_dir = if idx < n_in { in_dir } else { out_dir };
            let dd = inserter_dir.delta();
            let far = if idx < n_in {
                (inserter_pos.0 - dd.0, inserter_pos.1 - dd.1)
            } else {
                (inserter_pos.0 + dd.0, inserter_pos.1 + dd.1)
            };
            if !in_grid(inserter_pos, s)
                || !in_grid(far, s)
                || !occupied.insert(inserter_pos)
                || !occupied.insert(far)
            {
                ok = false;
                break;
            }
            inserters.push((inserter_pos, inserter_dir, far));
        }
        if !ok {
            continue;
        }

        // Route every arm, reserving cells as we go so arms can't overlap. Any
        // arm that can't be placed rejects the whole candidate.
        let mut belts: Vec<UgPlacement> = Vec::new();
        // (position, direction, carried-item, is_source)
        let mut markers: Vec<(Cell, Direction, i64, bool)> = Vec::with_capacity(n_arms);
        for (idx, &(inserter_pos, _, far)) in inserters.iter().enumerate() {
            let is_input = idx < n_in;

            // Cells of the shortest marker→far walk that bends at `corner`,
            // both ends included.
            let walk_to_far = |marker: Cell, corner: Cell| {
                let mut cells = vec![marker];
                let mut cur = marker;
                for target in [corner, far] {
                    while cur != target {
                        cur = if cur.0 != target.0 {
                            (cur.0 + (target.0 - cur.0).signum(), cur.1)
                        } else {
                            (cur.0, cur.1 + (target.1 - cur.1).signum())
                        };
                        cells.push(cur);
                    }
                }
                cells
            };
            // The belts fill that walk, so the marker sits exactly `belt_count`
            // steps from the far cell; a zero-belt arm puts it ON the far cell
            // (sources and sinks connect like belts, so the inserter picks up
            // straight off a source / drops straight onto a sink). Trying both
            // rectangle corners is the same straight walk twice for a marker in
            // line with the far cell, which keeps every candidate marker equally
            // likely either way. On a crowded or tiny grid the draw clamps down
            // to the longest length that does fit, so an arm short of room still
            // routes.
            let mut walks: Vec<Vec<Cell>> = Vec::new();
            for belt_count in (0..=rng.randint(0, max_arm_belts)).rev() {
                for mx in far.0 - belt_count..=far.0 + belt_count {
                    for my in far.1 - belt_count..=far.1 + belt_count {
                        let marker = (mx, my);
                        if (mx - far.0).abs() + (my - far.1).abs() != belt_count {
                            continue;
                        }
                        if !in_grid(marker, s) || perim.contains(&marker) {
                            continue;
                        }
                        if marker != far && occupied.contains(&marker) {
                            continue;
                        }
                        for corner in [(mx, far.1), (far.0, my)] {
                            let walk = walk_to_far(marker, corner);
                            if walk[1..].iter().any(|c| *c != far && occupied.contains(c)) {
                                continue;
                            }
                            walks.push(walk);
                        }
                    }
                }
                if !walks.is_empty() {
                    break;
                }
            }
            if walks.is_empty() {
                ok = false;
                break;
            }

            // Items flow marker → belts → inserter on an input arm, and
            // inserter → belts → marker on an output one; either way the belts
            // are the interior of the flow and the marker one of its ends.
            let mut flow = walks.swap_remove(rng.choice_index(walks.len()));
            if is_input {
                flow.push(inserter_pos);
            } else {
                flow.reverse();
                flow.insert(0, inserter_pos);
            }
            let last = flow.len() - 1;
            let step = |a: Cell, b: Cell| delta_to_dir(b.0 - a.0, b.1 - a.1);
            let (Some(first_step), Some(end_step)) =
                (step(flow[0], flow[1]), step(flow[last - 1], flow[last]))
            else {
                ok = false;
                break;
            };
            belts.extend(path_to_belts(&flow[1..last], end_step));
            occupied.extend(flow[1..last].iter().copied());

            // A source faces the arm so it drops its item onto it; a sink faces
            // away so it pulls the item off — both are the flow direction of the
            // step at the marker's own end.
            let (marker_pos, marker_dir, item_value, is_source) = if is_input {
                (flow[0], first_step, input_items[idx] as i64, true)
            } else {
                (flow[last], end_step, output_items[idx - n_in] as i64, false)
            };
            markers.push((marker_pos, marker_dir, item_value, is_source));
            occupied.insert(marker_pos);
        }
        if !ok {
            continue;
        }

        // Removable units: belts + inserters + the assembler (sources/sinks
        // are env-spawned and never blanked, so they don't count).
        let total_entities = inserters.len() + belts.len() + 1;

        let mut world = World::empty(size, size);
        place_assembler(&mut world, ax, ay, recipe_item_value);
        for &(pos, dir, _) in &inserters {
            place_inserter(&mut world, pos, dir, Item::Inserter);
        }
        place_belts(&mut world, &belts);
        for &(pos, dir, item_value, is_source) in &markers {
            let ent = if is_source { Item::Source } else { Item::Sink };
            place_marker(&mut world, pos, ent, dir, item_value);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // An arm's belts are only reachable if its own inserter drains them, and
        // nothing about the layout guarantees that, so check the no-orphan
        // invariant instead of trusting it.
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

/// Whether any underground tunnel in these routes is severed by a crossing:
/// the engine pairs an entrance with the FIRST underground tile it meets
/// ahead — whatever that tile's facing — so any other UG tile strictly inside
/// a tunnel's span breaks the pair and orphans the downstream side. Routes
/// must satisfy [`find_belt_paths`]' guarantee that each tunnel's Down
/// placement is immediately followed by its Up; `fixed` placements only
/// contribute their UG tiles to the crossing set (their own tunnels can't be
/// crossed — every route is blocked from their surface spans).
pub(crate) fn tunnels_crossed(routes: &[&[UgPlacement]], fixed: &[UgPlacement]) -> bool {
    let ug_tiles: HashSet<Cell> = routes
        .iter()
        .copied()
        .chain([fixed])
        .flat_map(|p| p.iter())
        .filter(|&&(.., m)| m != Misc::None)
        .map(|&(x, y, ..)| (x, y))
        .collect();
    for path in routes {
        for pair in path.windows(2) {
            let (x, y, d, m) = pair[0];
            if m != Misc::UndergroundDown {
                continue;
            }
            let (ex, ey, ..) = pair[1];
            let (dx, dy) = d.delta();
            let (mut cx, mut cy) = (x + dx, y + dy);
            while (cx, cy) != (ex, ey) {
                if ug_tiles.contains(&(cx, cy)) {
                    return true;
                }
                cx += dx;
                cy += dy;
            }
        }
    }
    false
}

/// The recipes an assembling machine 1 can actually craft (its `produced_by`
/// lists tier 1) with exactly `n_ingredients` inputs and a single product —
/// the pool the assembler-column/row lessons draw from. `None` when no recipe has that
/// ingredient count, so a non-empty pool is guaranteed by the type.
fn am1_recipes(n_ingredients: usize) -> Option<NonEmpty<(Item, Recipe)>> {
    NonEmpty::from_vec(
        all_recipes()
            .into_iter()
            .filter(|(_, r)| {
                r.consumes.len() == n_ingredients
                    && r.produces.len() == 1
                    && r.produced_by.contains(&Item::AssemblingMachine1)
            })
            .collect(),
    )
}

/// Build an OPPOSITE_SIDES_1IN factory: a row of as many assemblers as the
/// grid fits, all crafting the same 1-in-1-out recipe, fed from a shared
/// input belt lane along one side and drained onto a shared output lane
/// along the other — the classic lined-up production-row layout. Unlike the
/// MEMORISE lessons (whose source/sink hug the assembler), the source and
/// sink sit at semi-arbitrary free cells on OPPOSITE sides of the row — the
/// row splits the world in two and the source lands in the input-lane half,
/// the sink in the output-lane half — wired to the lane ends by the UG-aware
/// belt router, so routing distance varies per seed.
///
/// The row is always packed to capacity and every machine has at least two
/// inserters per side, so the reference rate strictly exceeds what a single
/// well-inserted assembler can reach — the composition gap pays in every
/// episode (#410; `test_factory_1_ingredient_needs_every_assembler`).
/// Throughput still varies: the per-assembler input/output inserter counts
/// (2-3 each) and the recipe's crafting time combine so a given factory may
/// be input-inserter limited, recipe-speed limited, or output-inserter
/// limited — giving the critic both good and bad layouts to rank. Dead or orphan-tile candidates
/// are prevented constructively (the sink's faced cell stays empty so the sink never feeds
/// a belt and closes a cycle; crossed tunnels are rejected before placement);
/// the final throughput/orphan gate remains as a safety net.
///
/// Built in a canonical orientation — a horizontal assembler row, input lane
/// north, output lane south — then the whole world is rotated by a random
/// number of 90° turns. All four facings of each marker and both flow
/// directions of its lane are tried, keeping the combination with the
/// shortest route (ties random): a player rotates the source/sink and feeds
/// the lane from whichever end gives the shortest belt line.
///
/// With `same_side` it builds SAME_SIDE_1IN instead: both lanes run along the
/// north side, the output lane beyond the input lane. Each machine's three
/// north-face slots split between 1-2 plain inserters taking from the input
/// lane and 1-2 long-handed inserters reaching from the machine over the
/// input lane onto the output lane; the sink sits beyond the output lane.
fn build_factory_1_ingredient(size: usize, rng: &mut Rng, same_side: bool) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 7 rows: input lane, input inserters, 3 assembler
    // rows, output inserters, output lane.
    if s < 7 {
        return None;
    }
    let recipes = am1_recipes(1)?;
    let mut count = (500).max(size * size * 16);

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = recipes[rng.choice_index(recipes.len())].clone();
        let input_item_value = recipe.consumes.first().0 as i64;
        let output_item_value = recipe.produces.first().0 as i64;
        let recipe_item_value = recipe_key as i64;

        // Assembler row: as many 3×3 machines as fit with `gap` empty columns
        // between neighbours (3n + gap(n-1) <= s).
        let gap = rng.randint(0, 1);
        let n_asm = (s + gap) / (3 + gap);
        let row_w = 3 * n_asm + gap * (n_asm - 1);
        let ax0 = rng.randint(0, s - row_w);
        let ay = if same_side {
            rng.randint(3, s - 3)
        } else {
            rng.randint(2, s - 5)
        };
        let in_lane_y = ay - 2;
        let out_lane_y = if same_side { ay - 3 } else { ay + 4 };

        // Per assembler: 2-3 input inserters on the north side (facing south,
        // into the machine) and 2-3 output inserters on the south side (facing
        // south, away from it). Their pickup/drop cells fix the lane extents.
        let mut asm_tiles: HashSet<Cell> = HashSet::new();
        let mut inserters: Vec<(Cell, Direction, Item)> = Vec::new();
        let mut pickup_xs: Vec<i64> = Vec::new();
        let mut drop_xs: Vec<i64> = Vec::new();
        let mut anchors: Vec<i64> = Vec::new();
        for i in 0..n_asm {
            let ax = ax0 + i * (3 + gap);
            anchors.push(ax);
            asm_tiles.extend((0..3).flat_map(|dx| (0..3).map(move |dy| (ax + dx, ay + dy))));
            let cols = [ax, ax + 1, ax + 2];
            if same_side {
                let k_in = rng.randint(1, 2);
                let k_out = rng.randint(1, 3 - k_in);
                let picked = rng.sample(&cols, (k_in + k_out) as usize);
                for (idx, &x) in picked.iter().enumerate() {
                    if (idx as i64) < k_in {
                        inserters.push(((x, ay - 1), Direction::South, Item::Inserter));
                        pickup_xs.push(x);
                    } else {
                        inserters.push(((x, ay - 1), Direction::North, Item::LongHandedInserter));
                        drop_xs.push(x);
                    }
                }
                continue;
            }
            let k_in = rng.randint(2, 3) as usize;
            for &x in &rng.sample(&cols, k_in) {
                inserters.push(((x, ay - 1), Direction::South, Item::Inserter));
                pickup_xs.push(x);
            }
            let k_out = rng.randint(2, 3) as usize;
            for &x in &rng.sample(&cols, k_out) {
                inserters.push(((x, ay + 3), Direction::South, Item::Inserter));
                drop_xs.push(x);
            }
        }

        // The lanes span exactly their pickup/drop cells — no belt may extend
        // past the last pickup or the exit, or it would strand items (orphan
        // tiles). The input lane's head is fed by the source route; the output
        // lane's exit cell starts the sink route.
        // Both sides have >= 1 inserter per assembler, so min/max exist.
        let span = |xs: &[i64]| Some((*xs.iter().min()?, *xs.iter().max()?));
        let Some((in_lo, in_hi)) = span(&pickup_xs) else {
            continue;
        };
        let Some((out_lo, out_hi)) = span(&drop_xs) else {
            continue;
        };

        // Cells no route or marker may take: machines, inserters, both lanes.
        let mut reserved: HashSet<Cell> = asm_tiles.clone();
        reserved.extend(inserters.iter().map(|&(c, ..)| c));
        reserved.extend((in_lo..=in_hi).map(|x| (x, in_lane_y)));
        reserved.extend((out_lo..=out_hi).map(|x| (x, out_lane_y)));

        // Source and sink sit on OPPOSITE sides of the assembler line: the row
        // splits the world in two and the source is drawn from the input-lane
        // half (at or beyond the input lane row), the sink from the output-lane
        // half. The random rotation below spreads the split over left/right as
        // well as top/bottom. (No assembler-perimeter exclusion is needed:
        // every perimeter cell lies strictly between the two bands.) Same-side
        // puts the sink beyond the output lane instead, so the bands overlap.
        let free = available_cells(s, &reserved);
        let src_band: Vec<Cell> = free
            .iter()
            .copied()
            .filter(|&(_, y)| y <= in_lane_y)
            .collect();
        let snk_band: Vec<Cell> = free
            .iter()
            .copied()
            .filter(|&(_, y)| {
                if same_side {
                    y <= out_lane_y
                } else {
                    y >= out_lane_y
                }
            })
            .collect();
        if src_band.is_empty() || snk_band.is_empty() {
            continue;
        }
        let source_pos = src_band[rng.choice_index(src_band.len())];
        let sink_pos = snk_band[rng.choice_index(snk_band.len())];
        if sink_pos == source_pos {
            continue;
        }

        // Fixed obstacles common to every route search; lane cells are added
        // per direction below (a route-owned head/exit cell must stay open).
        let mut fixed: HashSet<Cell> = asm_tiles.clone();
        fixed.extend(inserters.iter().map(|&(c, ..)| c));
        fixed.extend([source_pos, sink_pos]);

        // Route 1: source drop → input lane head, arriving in the lane's flow
        // direction (the source feeds the start head-on, so the route may open
        // with a tunnel entrance). All four source facings and both lane flow
        // directions are tried, keeping the shortest route (ties broken by the
        // shuffles): a player rotates the source and feeds the lane from
        // whichever end gives the shortest belt line.
        //
        // Route 1 also keeps clear of the sink's whole neighbourhood — the
        // sink's facing is only chosen during route 2, so any neighbour may
        // yet become its feed cell (which route 2 needs open) or its faced
        // cell (which must stay empty: sinks connect like belts, so a sink
        // pointing into a belt would FEED it, and output items leaking back
        // close a cycle the throughput engine scores as a dead factory).
        let mut facing_choices = DIRS;
        rng.shuffle(&mut facing_choices);
        let mut dir_choices = [Direction::East, Direction::West];
        rng.shuffle(&mut dir_choices);
        let sink_zone: Vec<Cell> = BFS_DELTAS
            .iter()
            .map(|&(dx, dy)| (sink_pos.0 + dx, sink_pos.1 + dy))
            .collect();

        // (source_dir, in_dir, head, overshoot, route)
        let mut best1: Option<(Direction, Direction, Cell, Cell, Vec<UgPlacement>)> = None;
        for &f in &facing_choices {
            let df = f.delta();
            let source_out = (source_pos.0 + df.0, source_pos.1 + df.1);
            if !in_grid(source_out, s) {
                continue;
            }
            for &d in &dir_choices {
                let dd = d.delta();
                let (head, tail) = if d == Direction::East {
                    ((in_lo, in_lane_y), (in_hi, in_lane_y))
                } else {
                    ((in_hi, in_lane_y), (in_lo, in_lane_y))
                };
                // The source may drop straight onto the lane head (the ideal
                // hookup, a zero-belt feed) but onto no other placed cell.
                if source_out != head && reserved.contains(&source_out) {
                    continue;
                }
                // The lane's tail belt points one past the lane (the overshoot
                // cell): an entity there would siphon the input items off the
                // lane, so it must stay empty for this combination to work.
                let overshoot = (tail.0 + dd.0, tail.1 + dd.1);
                if overshoot == source_pos || overshoot == source_out {
                    continue;
                }
                let mut blocked = fixed.clone();
                blocked.extend(sink_zone.iter().copied());
                blocked.extend(
                    (in_lo..=in_hi)
                        .map(|x| (x, in_lane_y))
                        .filter(|&c| c != head),
                );
                blocked.extend((out_lo..=out_hi).map(|x| (x, out_lane_y)));
                blocked.insert(overshoot);
                if let Some(p) =
                    find_belt_path(source_out, head, d, s, &blocked, Underground::On(Some(f)))
                {
                    if best1.as_ref().is_none_or(|(.., bp)| p.len() < bp.len()) {
                        best1 = Some((f, d, head, overshoot, p));
                    }
                }
            }
        }
        let Some((source_dir, in_dir, in_head, overshoot, path1)) = best1 else {
            continue;
        };
        let path1_cells = belt_cell_set(&path1);

        // Route 2: output lane exit → sink input, searching all four sink
        // facings and both lane directions for the shortest route. Items
        // arrive on the exit cell travelling the lane direction (from the
        // lane belt behind it, or dropped by the inserter above it), which
        // also rules out a 180° reversal.
        rng.shuffle(&mut facing_choices);
        rng.shuffle(&mut dir_choices);
        // (sink_dir, out_dir, exit, route)
        let mut best2: Option<(Direction, Direction, Cell, Vec<UgPlacement>)> = None;
        for &f in &facing_choices {
            let df = f.delta();
            let sink_in = (sink_pos.0 - df.0, sink_pos.1 - df.1);
            let sink_face = (sink_pos.0 + df.0, sink_pos.1 + df.1);
            if !in_grid(sink_in, s) || path1_cells.contains(&sink_in) {
                continue;
            }
            // The faced cell must stay empty (see route 1's note); a faced
            // cell off the grid is fine — there is nothing there to feed.
            if in_grid(sink_face, s)
                && (reserved.contains(&sink_face) || path1_cells.contains(&sink_face))
            {
                continue;
            }
            for &d in &dir_choices {
                let exit = if d == Direction::East {
                    (out_hi, out_lane_y)
                } else {
                    (out_lo, out_lane_y)
                };
                // The sink may pull straight off the lane exit (the ideal
                // hookup, a zero-belt drain) but off no other placed cell.
                if sink_in != exit && reserved.contains(&sink_in) {
                    continue;
                }
                let mut blocked = fixed.clone();
                blocked.insert(sink_face);
                blocked.extend((in_lo..=in_hi).map(|x| (x, in_lane_y)));
                blocked.extend(
                    (out_lo..=out_hi)
                        .map(|x| (x, out_lane_y))
                        .filter(|&c| c != exit),
                );
                blocked.insert(overshoot);
                blocked.extend(path1_cells.iter().copied());
                if let Some(p) =
                    find_belt_path(exit, sink_in, f, s, &blocked, Underground::On(Some(d)))
                {
                    if best2.as_ref().is_none_or(|(.., bp)| p.len() < bp.len()) {
                        best2 = Some((f, d, exit, p));
                    }
                }
            }
        }
        let Some((sink_dir, out_dir, out_exit, path2)) = best2 else {
            continue;
        };

        // The two routes are pathed independently, so one's tunnel may pass
        // under the other's underground tile — which severs the tunnel (the
        // engine pairs an entrance with the FIRST UG tile ahead, whatever its
        // facing) and orphans everything downstream. Reject such crossings.
        if tunnels_crossed(&[&path1, &path2], &[]) {
            continue;
        }

        // Lane belts, minus the two route-owned cells (head/exit).
        let mut lane_belts: Vec<UgPlacement> = Vec::new();
        for x in in_lo..=in_hi {
            if (x, in_lane_y) != in_head {
                lane_belts.push((x, in_lane_y, in_dir, Misc::None));
            }
        }
        for x in out_lo..=out_hi {
            if (x, out_lane_y) != out_exit {
                lane_belts.push((x, out_lane_y, out_dir, Misc::None));
            }
        }

        // Every assembler counts as ONE removable unit (matching
        // blank_entities), as do inserters, lane belts and route placements.
        let total_entities =
            lane_belts.len() + path1.len() + path2.len() + inserters.len() + n_asm as usize;

        let mut world = World::empty(size, size);
        for &ax in &anchors {
            place_assembler(&mut world, ax, ay, recipe_item_value);
        }
        for &(pos, dir, kind) in &inserters {
            place_inserter(&mut world, pos, dir, kind);
        }
        place_belts(&mut world, &lane_belts);
        place_belts(&mut world, &path1);
        place_belts(&mut world, &path2);
        place_marker(
            &mut world,
            source_pos,
            Item::Source,
            source_dir,
            input_item_value,
        );
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            output_item_value,
        );

        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // Reject dead builds and orphan tiles; anything slower-but-flowing is
        // kept on purpose (the lesson wants a throughput spread).
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── SPLITTER_1IN: one input split both ways along a packed row ──────────────

/// Build a SPLITTER_1IN factory: OPPOSITE_SIDES_1IN's packed row, but the
/// source feeds a splitter set over the input lane and the lane runs away
/// from it both ways — the splitter's two outputs curve into a west half and
/// an east half, so the row is fed from its middle rather than one end. The
/// splitter sits over any column boundary with a tap on either side, so
/// neither half dead-ends. Each machine takes 2-3 input and 2-3 output
/// inserters, and the output lane runs under the whole row to the sink.
///
/// The source sits anywhere above the splitter and the sink anywhere below
/// the output lane, wired up by the UG-aware router (the sink route tries
/// both output-lane directions); the world is then randomly rotated.
fn build_splitter_1in(size: usize, rng: &mut Rng) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 9 rows: the splitter's feed tile, the splitter,
    // input lane, input inserters, 3 assembler rows, output inserters, output
    // lane.
    if s < 9 {
        return None;
    }
    let recipes = am1_recipes(1)?;
    let mut count = (500).max(size * size * 16);

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = recipes[rng.choice_index(recipes.len())].clone();
        let gap = rng.randint(0, 1);
        let n_asm = (s + gap) / (3 + gap);
        let row_w = 3 * n_asm + gap * (n_asm - 1);
        let ax0 = rng.randint(0, s - row_w);
        let in_y = rng.randint(2, s - 7);
        let ay = in_y + 2;
        let out_y = in_y + 6;

        let mut asm_tiles: HashSet<Cell> = HashSet::new();
        let mut inserters: Vec<Cell> = Vec::new();
        let (mut pickup_xs, mut drop_xs): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
        let mut anchors: Vec<i64> = Vec::new();
        for i in 0..n_asm {
            let ax = ax0 + i * (3 + gap);
            anchors.push(ax);
            asm_tiles.extend((0..3).flat_map(|dx| (0..3).map(move |dy| (ax + dx, ay + dy))));
            let cols = [ax, ax + 1, ax + 2];
            let k_in = rng.randint(2, 3) as usize;
            for &x in &rng.sample(&cols, k_in) {
                inserters.push((x, in_y + 1));
                pickup_xs.push(x);
            }
            let k_out = rng.randint(2, 3) as usize;
            for &x in &rng.sample(&cols, k_out) {
                inserters.push((x, ay + 3));
                drop_xs.push(x);
            }
        }
        let (Some(&in_lo), Some(&in_hi)) = (pickup_xs.iter().min(), pickup_xs.iter().max()) else {
            continue;
        };
        let (Some(&out_lo), Some(&out_hi)) = (drop_xs.iter().min(), drop_xs.iter().max()) else {
            continue;
        };
        if in_lo == in_hi {
            continue;
        }
        let sx = rng.randint(in_lo, in_hi - 1);
        let splitter = [(sx, in_y - 1), (sx + 1, in_y - 1)];
        let feeds = [(sx, in_y - 2), (sx + 1, in_y - 2)];

        let mut in_lane: Vec<UgPlacement> = Vec::new();
        for x in in_lo..=in_hi {
            let dir = if x <= sx {
                Direction::West
            } else {
                Direction::East
            };
            in_lane.push((x, in_y, dir, Misc::None));
        }
        // An entity one past either half's tail would siphon its items.
        let keepout = [(in_lo - 1, in_y), (in_hi + 1, in_y)];

        let mut structure: HashSet<Cell> = asm_tiles;
        structure.extend(inserters.iter().copied());
        structure.extend(belt_cells(&in_lane));
        structure.extend(splitter);
        structure.extend((out_lo..=out_hi).map(|x| (x, out_y)));
        let mut reserved = structure.clone();
        reserved.extend(keepout);
        reserved.extend(feeds);

        // Every assembler-perimeter cell lies strictly between the bands.
        let free = available_cells(s, &reserved);
        let src_band: Vec<Cell> = free
            .iter()
            .copied()
            .filter(|&(_, y)| y <= in_y - 2)
            .collect();
        let snk_band: Vec<Cell> = free.iter().copied().filter(|&(_, y)| y >= out_y).collect();
        if src_band.is_empty() || snk_band.is_empty() {
            continue;
        }
        let source_pos = src_band[rng.choice_index(src_band.len())];
        let sink_pos = snk_band[rng.choice_index(snk_band.len())];

        let nbhd = |c: Cell| BFS_DELTAS.iter().map(move |&(dx, dy)| (c.0 + dx, c.1 + dy));
        let mut fixed = structure;
        fixed.extend(keepout);
        fixed.extend([source_pos, sink_pos]);

        // Source → either of the splitter's feed tiles, arriving head-on.
        let mut heads = feeds;
        rng.shuffle(&mut heads);
        let mut best1: Option<(Direction, Vec<UgPlacement>)> = None;
        for (k, &head) in heads.iter().enumerate() {
            let mut blocked = fixed.clone();
            blocked.insert(heads[1 - k]);
            blocked.extend(nbhd(sink_pos));
            if let Some((f, p)) =
                route_source_to_head(rng, source_pos, head, Direction::South, s, &blocked)
            {
                if best1.as_ref().is_none_or(|(_, bp)| p.len() < bp.len()) {
                    best1 = Some((f, p));
                }
            }
        }
        let Some((source_dir, path1)) = best1 else {
            continue;
        };

        // Output lane exit → the cell behind the sink, both lane directions
        // and all four sink facings tried, shortest kept. The faced cell must
        // stay empty (a sink pointing into a belt would FEED it).
        let mut taken = fixed;
        taken.extend(feeds);
        taken.extend(belt_cells(&path1));
        let mut dir_choices = [Direction::East, Direction::West];
        rng.shuffle(&mut dir_choices);
        let mut facings = DIRS;
        rng.shuffle(&mut facings);
        let mut best2: Option<(Direction, Direction, Cell, Vec<UgPlacement>)> = None;
        for &d in &dir_choices {
            let exit = if d == Direction::East {
                (out_hi, out_y)
            } else {
                (out_lo, out_y)
            };
            for &f in &facings {
                let df = f.delta();
                let sink_in = (sink_pos.0 - df.0, sink_pos.1 - df.1);
                let sink_face = (sink_pos.0 + df.0, sink_pos.1 + df.1);
                if !in_grid(sink_in, s) || (sink_in != exit && taken.contains(&sink_in)) {
                    continue;
                }
                if in_grid(sink_face, s) && taken.contains(&sink_face) {
                    continue;
                }
                let mut blocked = taken.clone();
                blocked.remove(&exit);
                blocked.insert(sink_face);
                if let Some(p) =
                    find_belt_path(exit, sink_in, f, s, &blocked, Underground::On(Some(d)))
                {
                    if best2.as_ref().is_none_or(|(.., bp)| p.len() < bp.len()) {
                        best2 = Some((f, d, exit, p));
                    }
                }
            }
        }
        let Some((sink_dir, out_dir, exit, path2)) = best2 else {
            continue;
        };
        if tunnels_crossed(&[&path1, &path2], &[]) {
            continue;
        }
        let out_lane: Vec<UgPlacement> = (out_lo..=out_hi)
            .filter(|&x| (x, out_y) != exit)
            .map(|x| (x, out_y, out_dir, Misc::None))
            .collect();

        // The splitter and every assembler each count as ONE removable unit
        // (matching blank_entities).
        let total_entities = in_lane.len()
            + 1
            + out_lane.len()
            + path1.len()
            + path2.len()
            + inserters.len()
            + n_asm as usize;

        let mut world = World::empty(size, size);
        for &ax in &anchors {
            place_assembler(&mut world, ax, ay, recipe_key as i64);
        }
        for &pos in &inserters {
            place_inserter(&mut world, pos, Direction::South, Item::Inserter);
        }
        place_splitter(&mut world, &splitter, Direction::South);
        place_belts(&mut world, &in_lane);
        place_belts(&mut world, &out_lane);
        place_belts(&mut world, &path1);
        place_belts(&mut world, &path2);
        place_marker(
            &mut world,
            source_pos,
            Item::Source,
            source_dir,
            recipe.consumes.first().0 as i64,
        );
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            recipe.produces.first().0 as i64,
        );

        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── TWO_FACTORIES_1IN / SHARED_SOURCE_1IN / SHARED_INTERMEDIATE_2OUT: two
// products on one grid ──────────────────────────────────────────────────────

/// Slowest sink a two-product reference may have, in items/s: any slower and
/// a build could out-produce the reference many times over.
const MIN_SINK_RATE: f64 = 0.05;

/// OPPOSITE_SIDES_1IN's packed row (2-3 input and 2-3 output inserters per
/// machine, a lane along each face spanning exactly its taps) at a random
/// spot and quarter-turn, each lane flowing either way. A `mixed` row's input
/// lane carries one ingredient per belt lane: it starts a tile early, on a
/// belt side-loaded from both flanks.
struct Row {
    /// Each machine's north-west tile.
    anchors: Vec<Cell>,
    inserters: Vec<(Cell, Direction)>,
    /// Both lanes, less the route-owned `heads` and `exit`.
    belts: Vec<UgPlacement>,
    /// The input lane's first tile, or the two tiles side-loading onto a
    /// mixed lane's, each with its flow.
    heads: Vec<(Cell, Direction)>,
    /// The output lane's last tile, and its flow.
    exit: (Cell, Direction),
    /// The tile past the input lane's last: an entity there would siphon it.
    keepout: Cell,
}

impl Row {
    fn cells(&self) -> HashSet<Cell> {
        let mut cells: HashSet<Cell> = self
            .anchors
            .iter()
            .flat_map(|&(ax, ay)| {
                (0..3).flat_map(move |dx| (0..3).map(move |dy| (ax + dx, ay + dy)))
            })
            .collect();
        cells.extend(self.inserters.iter().map(|&(c, _)| c));
        cells.extend(belt_cells(&self.belts));
        cells.extend(self.heads.iter().map(|&(c, _)| c));
        cells.insert(self.exit.0);
        cells
    }

    /// Twice the mean machine centre.
    fn centre(&self) -> Cell {
        let n = self.anchors.len() as i64;
        let (sx, sy) = self
            .anchors
            .iter()
            .fold((0, 0), |(sx, sy), a| (sx + a.0, sy + a.1));
        (sx * 2 / n + 2, sy * 2 / n + 2)
    }
}

fn draw_row(rng: &mut Rng, s: i64, n_asm: i64, mixed: bool) -> Row {
    let gap = rng.randint(0, 1);
    let w = 3 * n_asm + gap * (n_asm - 1);
    let turns = rng.choice_index(4);
    let (bw, bh) = if turns.is_multiple_of(2) {
        (w, 7)
    } else {
        (7, w)
    };
    let (ox, oy) = (rng.randint(0, s - bw), rng.randint(0, s - bh));
    // The canonical frame is `w`×7: the input lane on row 0, machines on rows
    // 2-4, the output lane on row 6.
    let at = |(mut x, mut y): Cell| {
        let mut h = 7;
        for _ in 0..turns {
            (x, y, h) = (h - 1 - y, x, w + 7 - h);
        }
        (ox + x, oy + y)
    };
    let face = |d: Direction| (0..turns).fold(d, |d, _| rotate_dir_cw(d));

    let (mut anchors, mut inserters) = (Vec::new(), Vec::new());
    let mut taps: [Vec<i64>; 2] = Default::default();
    for i in 0..n_asm {
        let ax = i * (3 + gap);
        let centre = at((ax + 1, 3));
        anchors.push((centre.0 - 1, centre.1 - 1));
        for (xs, y) in taps.iter_mut().zip([1, 5]) {
            let k = rng.randint(2, 3) as usize;
            for x in rng.sample(&[ax, ax + 1, ax + 2], k) {
                inserters.push((at((x, y)), face(Direction::South)));
                xs.push(x);
            }
        }
    }
    let mut belts: Vec<UgPlacement> = Vec::new();
    // Each lane's (first, last) column in flow order, and its flow.
    let mut ends = Vec::new();
    for (xs, y) in taps.iter().zip([0, 6]) {
        let (lo, hi) = xs
            .iter()
            .fold((i64::MAX, i64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let dir = [Direction::East, Direction::West][rng.choice_index(2)];
        let (first, last) = if dir == Direction::East {
            (lo, hi)
        } else {
            (hi, lo)
        };
        let route_owned = if y == 0 { first } else { last };
        belts.extend((lo..=hi).filter(|&x| x != route_owned).map(|x| {
            let c = at((x, y));
            (c.0, c.1, face(dir), Misc::None)
        }));
        ends.push((first, last, dir));
    }
    let (in_first, in_last, in_dir) = ends[0];
    let (_, out_last, out_dir) = ends[1];
    let heads = if mixed {
        let mx = in_first - in_dir.delta().0;
        belts.extend([in_first, mx].map(|x| {
            let c = at((x, 0));
            (c.0, c.1, face(in_dir), Misc::None)
        }));
        let mut flanks = vec![
            (at((mx, -1)), face(Direction::South)),
            (at((mx, 1)), face(Direction::North)),
        ];
        rng.shuffle(&mut flanks);
        flanks
    } else {
        vec![(at((in_first, 0)), face(in_dir))]
    };
    Row {
        anchors,
        inserters,
        belts,
        heads,
        exit: (at((out_last, 6)), face(out_dir)),
        keepout: at((in_last + in_dir.delta().0, 0)),
    }
}

/// What the two product rows of a two-product lesson share.
#[derive(Clone, Copy, PartialEq)]
enum Shared {
    Nothing,
    Source,
    Intermediate,
}

/// Build a TWO_FACTORIES_1IN factory: two [`Row`]s crafting different recipes
/// off different raw items, each with its own source and sink, sharing one
/// grid. Each marker mostly sits beyond the other row from its own, so the
/// four routes — laid one after another by the UG-aware router — have to
/// weave around the other factory and tunnel under its belts.
///
/// [`Shared::Source`] builds SHARED_SOURCE_1IN instead: both recipes take the
/// same raw item from ONE source, which feeds a splitter (mostly from behind
/// it) whose two outputs are routed to the two input lanes.
///
/// [`Shared::Intermediate`] builds SHARED_INTERMEDIATE_2OUT: a third row
/// crafts an intermediate, its output lane drains into the splitter, and the
/// two products are single machines on mixed lanes crafting different
/// two-ingredient recipes from it, each with a source of its own for its
/// other ingredient. Its markers sit anywhere.
fn build_two_products(size: usize, rng: &mut Rng, shared: Shared) -> Option<BuiltFactory> {
    let s = size as i64;
    // Two rows of two machines, 7×6 each, and a tile to route in.
    if s < 14 {
        return None;
    }
    let recipes = am1_recipes(1)?;
    // A product's mixed lane carries the intermediate and one other
    // ingredient, and the intermediate row's lane one: each such pair, its
    // intermediate's recipe and that other ingredient.
    let staged: NonEmpty<(TwoStage, Recipe, Item)> = NonEmpty::from_vec(
        two_stage_recipes()?
            .into_iter()
            .filter_map(|t| {
                match (t.raw, t.others) {
                    (Cargo::One(_), Cargo::One(other)) => Some((get_recipe(t.x_key)?, other)),
                    _ => None,
                }
                .map(|(x, other)| (t, x, other))
            })
            .collect(),
    )?;
    let raw = |r: &Recipe| r.consumes.first().0;
    let sold = |r: &Recipe| r.produces.first().0;
    let max_n = ((s - 6) / 4).clamp(2, 4);
    let mut count = (500).max(size * size * 16);

    'attempt: while count > 0 {
        count -= 1;

        // Each row's recipe, the two products' first, and the products'
        // ingredients the intermediate row doesn't make. No source carries
        // what a sink takes.
        let (made, extras): (Vec<(Item, &Recipe)>, Vec<Item>) = if shared == Shared::Intermediate {
            let (a, x, a_other) = &staged[rng.choice_index(staged.len())];
            let others: Vec<&(TwoStage, Recipe, Item)> = staged
                .iter()
                .filter(|(b, ..)| b.x_key == a.x_key && b.product_key != a.product_key)
                .filter(|(b, _, b_other)| {
                    *b_other != sold(&a.product) && *a_other != sold(&b.product)
                })
                .collect();
            if others.is_empty() {
                continue;
            }
            let (b, _, b_other) = others[rng.choice_index(others.len())];
            (
                vec![
                    (a.product_key, &a.product),
                    (b.product_key, &b.product),
                    (a.x_key, x),
                ],
                vec![*a_other, *b_other],
            )
        } else {
            let a = &recipes[rng.choice_index(recipes.len())];
            let others: Vec<&(Item, Recipe)> = recipes
                .iter()
                .filter(|b| b.0 != a.0 && (raw(&b.1) == raw(&a.1)) == (shared == Shared::Source))
                .collect();
            if others.is_empty() {
                continue;
            }
            let b = others[rng.choice_index(others.len())];
            (vec![(a.0, &a.1), (b.0, &b.1)], vec![])
        };

        let mut rows: Vec<Row> = Vec::new();
        let mut reserved: HashSet<Cell> = HashSet::new();
        for i in 0..made.len() {
            // Half an intermediate row's output is about what one product
            // machine takes.
            let mixed = i < extras.len();
            let n_asm = if mixed { 1 } else { rng.randint(2, max_n) };
            let row = draw_row(rng, s, n_asm, mixed);
            let cells = row.cells();
            if cells
                .iter()
                .any(|c| !in_grid(*c, s) || reserved.contains(c))
            {
                continue 'attempt;
            }
            reserved.extend(cells);
            rows.push(row);
        }
        if rows.iter().any(|r| reserved.contains(&r.keepout)) {
            continue;
        }
        reserved.extend(rows.iter().map(|r| r.keepout));
        let perim: HashSet<Cell> = rows
            .iter()
            .flat_map(|r| &r.anchors)
            .flat_map(|&(ax, ay)| all_perim_set(ax, ay, s))
            .collect();
        let centres = [rows[0].centre(), rows[1].centre()];
        // Row `i`'s markers go beyond the other row from it; three rows leave
        // no room for the detours.
        let beyond = |i: usize| {
            let (own, other) = (centres[i], centres[1 - i]);
            extras
                .is_empty()
                .then_some((other, (own.0 - other.0, own.1 - other.1)))
        };

        // The splitter `(tiles, facing, fed input, outputs in row order)`:
        // anywhere its tiles and the tiles behind and ahead of them are free,
        // facing whichever way both lane heads lie furthest ahead.
        let splitter = if shared != Shared::Nothing {
            let spots: Vec<(Direction, [[Cell; 2]; 3])> = available_cells(s, &reserved)
                .into_iter()
                .filter_map(|(ax, ay)| {
                    let ahead = |d: &Direction| {
                        let (fx, fy) = d.delta();
                        let along =
                            |r: &Row| (r.heads[0].0 .0 - ax) * fx + (r.heads[0].0 .1 - ay) * fy;
                        along(&rows[0]).min(along(&rows[1]))
                    };
                    let dir = DIRS.into_iter().max_by_key(ahead)?;
                    let (fx, fy) = dir.delta();
                    let (px, py) = rotate_dir_cw(dir).delta();
                    let tiles = [(ax, ay), (ax + px, ay + py)];
                    let ins = tiles.map(|(x, y)| (x - fx, y - fy));
                    let outs = tiles.map(|(x, y)| (x + fx, y + fy));
                    let spot = [tiles, ins, outs];
                    spot.iter()
                        .flatten()
                        .all(|c| in_grid(*c, s) && !reserved.contains(c))
                        .then_some((dir, spot))
                })
                .collect();
            if spots.is_empty() {
                continue;
            }
            let (dir, [tiles, ins, outs]) = spots[rng.choice_index(spots.len())];
            reserved.extend([tiles, ins, outs].iter().flatten());
            let outs = pair_nearest([rows[0].heads[0].0, rows[1].heads[0].0], outs);
            Some((tiles, dir, ins[rng.choice_index(2)], outs))
        } else {
            None
        };

        // A marker `(cell, facing, port)`, given a `side` three times in
        // four on the far side of its origin (doubled) from where its vector
        // points, turned so its port (the tile a source feeds, or a `sink`
        // pulls from) is as near `target` as its neighbours allow. The tile a
        // sink faces stays empty: a sink feeds a belt it points at.
        let mut draw_marker =
            |rng: &mut Rng, side: Option<(Cell, Cell)>, target: Cell, sink: bool| {
                let far = side.filter(|_| rng.choice_index(4) != 0);
                let free: Vec<Cell> = available_cells(s, &reserved)
                    .into_iter()
                    .filter(|c| !perim.contains(c))
                    .filter(|c| {
                        far.is_none_or(|(origin, toward)| {
                            (2 * c.0 - origin.0) * toward.0 + (2 * c.1 - origin.1) * toward.1 < 0
                        })
                    })
                    .collect();
                if free.is_empty() {
                    return None;
                }
                let pos = free[rng.choice_index(free.len())];
                let mut facings = DIRS;
                rng.shuffle(&mut facings);
                let (dir, port, face) = facings
                    .iter()
                    .map(|&f| {
                        let (dx, dy) = f.delta();
                        let (ahead, behind) = ((pos.0 + dx, pos.1 + dy), (pos.0 - dx, pos.1 - dy));
                        if sink {
                            (f, behind, Some(ahead))
                        } else {
                            (f, ahead, None)
                        }
                    })
                    .filter(|&(_, port, face)| {
                        in_grid(port, s)
                            && (port == target || !reserved.contains(&port))
                            && !face.is_some_and(|c| reserved.contains(&c))
                    })
                    .min_by_key(|&(_, port, _)| manhattan(port, target))?;
                reserved.extend([pos, port]);
                reserved.extend(face);
                Some((pos, dir, port))
            };

        // Every route as `(start, end, end_dir, flow onto start)`.
        let mut segments: Vec<(Cell, Cell, Direction, Direction)> = Vec::new();
        let mut markers: Vec<(Cell, Item, Direction, Item)> = Vec::new();
        // A source's (side to sit on, tile it feeds and the flow there, item).
        type Feed = (Option<(Cell, Cell)>, (Cell, Direction), Item);
        let mut feeds: Vec<Feed> = Vec::new();
        for (i, row) in rows.iter().take(2).enumerate() {
            let Some(snk) = draw_marker(rng, beyond(i), row.exit.0, true) else {
                continue 'attempt;
            };
            segments.push((row.exit.0, snk.2, snk.1, row.exit.1));
            markers.push((snk.0, Item::Sink, snk.1, sold(made[i].1)));
            let (head, flow) = row.heads[0];
            match splitter {
                Some((_, dir, _, outs)) => segments.push((outs[i], head, flow, dir)),
                None => feeds.push((beyond(i), row.heads[0], raw(made[i].1))),
            }
            if let Some(&extra) = extras.get(i) {
                feeds.push((beyond(i), row.heads[1], extra));
            }
        }
        if let Some((tiles, dir, feed, _)) = splitter {
            match rows.get(2) {
                Some(row) => {
                    segments.push((row.exit.0, feed, dir, row.exit.1));
                    feeds.push((None, row.heads[0], raw(made[2].1)));
                }
                None => {
                    let behind = ((2 * tiles[0].0, 2 * tiles[0].1), dir.delta());
                    feeds.push((Some(behind), (feed, dir), raw(made[0].1)));
                }
            }
        }
        for (side, (feed, flow), item) in feeds {
            let Some(src) = draw_marker(rng, side, feed, false) else {
                continue 'attempt;
            };
            segments.push((src.2, feed, flow, src.1));
            markers.push((src.0, Item::Source, src.1, item));
        }
        rng.shuffle(&mut segments);

        let mut laid: HashSet<Cell> = HashSet::new();
        let mut routes: Vec<Vec<UgPlacement>> = Vec::new();
        for (start, end, end_dir, flow) in segments {
            let mut blocked: HashSet<Cell> = reserved.union(&laid).copied().collect();
            blocked.remove(&start);
            blocked.remove(&end);
            let Some(route) = find_belt_paths(
                start,
                end,
                end_dir,
                s,
                &blocked,
                Underground::On(Some(flow)),
                Routes::Sampled(&mut *rng),
                &laid,
            )
            .pop() else {
                continue 'attempt;
            };
            laid.extend(belt_cells(&route));
            routes.push(route);
        }
        let refs: Vec<&[UgPlacement]> = routes.iter().map(Vec::as_slice).collect();
        if tunnels_crossed(&refs, &[]) {
            continue;
        }

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let mut total_entities = laid.len();
        let mut world = World::empty(size, size);
        for (row, &(recipe, _)) in rows.iter().zip(&made) {
            for &(ax, ay) in &row.anchors {
                place_assembler(&mut world, ax, ay, recipe as i64);
            }
            for &(pos, dir) in &row.inserters {
                place_inserter(&mut world, pos, dir, Item::Inserter);
            }
            place_belts(&mut world, &row.belts);
            total_entities += row.anchors.len() + row.inserters.len() + row.belts.len();
        }
        for route in &routes {
            place_belts(&mut world, route);
        }
        for &(pos, ent, dir, item) in &markers {
            place_marker(&mut world, pos, ent, dir, item as i64);
        }
        if let Some((tiles, dir, ..)) = splitter {
            place_splitter(&mut world, &tiles, dir);
            total_entities += 1;
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if unreachable != 0 || deliveries.iter().any(|d| d.achieved < MIN_SINK_RATE) {
            continue;
        }
        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── REACH_OVER_2IN / SHARED_BELT_2IN / UG_WEAVE_2IN: a column of tightly-stacked assemblers fed two
// ingredients along one flank ────────────────────────────────────────────────

/// One tile of the weave's shared column (indexed bottom-up): a `d`/`u`
/// underground end where ingredient B is at surface level, or a plain-belt
/// run tile carrying ingredient A across B's tunnel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WeaveTile {
    Down,
    Up,
    Run,
}

/// How a two-ingredient column delivers its ingredients — one lesson each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Feed {
    ReachOver,
    Weave,
    Shared,
}

/// Shortest belt route from a `source` marker to a lane `head` (arriving
/// along `end_dir` — the lane's flow direction, or pointing into a shared
/// lane's head from its flank), trying all four source facings in shuffled
/// order and keeping the shortest — OPPOSITE_SIDES_1IN's route-1 logic for
/// a fixed arrival. The source may drop straight onto the head (a zero-belt
/// feed) but onto no other blocked cell; the route may open with a tunnel
/// entrance on the drop cell itself. Returns the winning facing and route.
fn route_source_to_head(
    rng: &mut Rng,
    source: Cell,
    head: Cell,
    end_dir: Direction,
    s: i64,
    blocked: &HashSet<Cell>,
) -> Option<(Direction, Vec<UgPlacement>)> {
    let mut facings = DIRS;
    rng.shuffle(&mut facings);
    let mut best: Option<(Direction, Vec<UgPlacement>)> = None;
    for &f in &facings {
        let df = f.delta();
        let out = (source.0 + df.0, source.1 + df.1);
        if !in_grid(out, s) || (out != head && blocked.contains(&out)) {
            continue;
        }
        if let Some(p) = find_belt_path(out, head, end_dir, s, blocked, Underground::On(Some(f))) {
            if best.as_ref().is_none_or(|(_, bp)| p.len() < bp.len()) {
                best = Some((f, p));
            }
        }
    }
    best
}

/// Build a two-ingredient column factory: a column of as many tightly-stacked
/// 3×3 assemblers as the grid fits, all crafting one random two-ingredient
/// recipe, both ingredients
/// delivered up the west flank and the product drained to an east output lane
/// ending in the sink (the whole world is then randomly flipped/rotated, so
/// every orientation appears), delivered by `feed`:
///
/// * **Reach-over** (REACH_OVER_2IN): two side-by-side belts. Each assembler taps the near
///   belt with 1-2 plain inserters and reaches OVER it to the far belt with
///   1-2 long-handed inserters (reach is exactly 2, skipping the near belt).
/// * **Weave** (UG_WEAVE_2IN): ONE shared column carries both ingredients. B dives
///   underground exactly where A occupies the surface — runs of belt fed and
///   drained sideways by a helper column of curves — and is back at surface
///   level at every `d`/`u` mouth between runs. The topmost mouth may be an
///   unpaired entrance: a stopper that just parks B for its inserter.
/// * **Shared** (SHARED_BELT_2IN): ONE dual-lane belt carries both ingredients — each source
///   route ends beside the lane head and side-loads its item onto its own
///   lane — and every assembler pulls its mix with 2-3 plain inserters (an
///   inserter's pickup splits fairly across lanes, so each one feeds both
///   ingredients).
///
/// Each assembler taps both ingredient lines on distinct rows of its own
/// 3-row span and drains through 2-3 output inserters; every dead-end belt
/// tile is tapped (no orphans). Like OPPOSITE_SIDES_1IN, the markers sit at
/// semi-arbitrary free cells — the two sources anywhere below the block, the
/// sink beyond the output exit — wired to the lane heads / drained from the
/// exit by the UG-aware belt router, all four facings tried per marker and
/// the shortest route kept. Tap counts, run lengths, the output-lane
/// direction, and the routes all vary per seed, so throughput deliberately
/// varies too.
fn build_factory_2_ingredients(size: usize, rng: &mut Rng, feed: Feed) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 8 columns: ingredient-A lane (far belt / weave
    // helper), ingredient-B lane (near belt / weave column), input inserters,
    // 3 assembler columns, output inserters, output lane.
    if s < 8 {
        return None;
    }
    let recipes = am1_recipes(2)?;
    let mut count = (500).max(size * size * 16);

    // The output-lane direction is drawn ONCE, outside the rejection loop —
    // its distribution is the lesson spec, and rerolling it per attempt would
    // skew the realized mix toward whichever rejects least.
    let north_sink = rng.choice_index(2) == 1;
    let head = i64::from(north_sink);
    // The column is packed to capacity (one row below for the source band,
    // one above for a north exit), so every reference strictly needs all of
    // its machines (#410).
    let n_asm = (s - 1 - head) / 3;

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = &recipes[rng.choice_index(recipes.len())];
        let mut ingredients: Vec<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
        rng.shuffle(&mut ingredients);
        let (item_a, item_b) = (ingredients[0], ingredients[1]);
        let output_item = recipe.produces.first().0;

        // Vertical extent: 3n assembler rows, one row below for the source
        // band, and (for a north sink) one row above for the exit. The weave
        // gadget may float `slack` rows below the block (string-alignment
        // freedom); its two feed heads sit directly under it.
        let y0 = rng.randint(head, s - 3 * n_asm - 1);
        let bot = y0 + 3 * n_asm;
        let slack = rng.randint(0, (s - 1 - bot).min(1));
        let src_row = bot + slack;
        let x0 = rng.randint(0, s - 8);
        let (col_a, col_b, col_in, ax) = (x0, x0 + 1, x0 + 2, x0 + 3);
        let (col_out_i, col_out) = (x0 + 6, x0 + 7);

        let mut belts: Vec<UgPlacement> = Vec::new();
        let mut inserters: Vec<(Cell, Item)> = Vec::new();
        // Cells no route or marker may take beyond the structure itself: an
        // entity one past a dead-end lane top would siphon its items, and a
        // UG tile within an unpaired stopper's forward reach would falsely
        // pair with it.
        let mut keepout: HashSet<Cell> = HashSet::new();
        let (head_a, head_b): (Cell, Cell);
        // The direction each source route arrives at its head: the lane flow
        // for a lane of its own, or pointing in from the flank for the
        // shared lane's two side-loads.
        let (arrive_a, arrive_b): (Direction, Direction);

        if feed == Feed::Weave {
            // The shared column, bottom-up from the tile above head_b
            // (t = 0 ↔ row src_row-1; the assembler j spans t = slack+3j ..
            // slack+3j+2). Grown as [run, up] groups over a leading `d` until
            // the top assembler's span holds both a mouth and a run tile; a
            // `d` that never gets its `u` is a stopper, optionally carrying a
            // short dead-end run above it.
            let max_t = 3 * n_asm + slack;
            let top_lo = slack + 3 * (n_asm - 1);
            let mut tiles = vec![WeaveTile::Down];
            loop {
                let remaining = max_t - tiles.len() as i64;
                // Below the top assembler always keep pairing (a full group
                // needs run(2+) + up = 3 rows); inside it, pair or stop 50/50.
                if remaining >= 3 && ((tiles.len() as i64) < top_lo || rng.choice_index(2) == 0) {
                    for _ in 0..rng.randint(2, (remaining - 1).min(4)) {
                        tiles.push(WeaveTile::Run);
                    }
                    tiles.push(WeaveTile::Up);
                    // The group's run at len-2 and `u` at len-1 put both tile
                    // kinds in the top assembler's span once the string is
                    // tall enough.
                    if tiles.len() as i64 >= top_lo + 2 {
                        break;
                    }
                    tiles.push(WeaveTile::Down);
                } else {
                    for _ in 0..rng.randint(0, remaining.min(2)) {
                        tiles.push(WeaveTile::Run);
                    }
                    break;
                }
            }

            // The two dead ends — the topmost mouth (a final `u`, or an
            // unpaired stopper `d`) and the topmost run tile — strand items
            // unless tapped, so each is pinned to the assembler whose span
            // holds it. Every assembler taps one mouth and one run tile.
            let len = tiles.len() as i64;
            let is_mouth = |t: i64| tiles[t as usize] != WeaveTile::Run;
            let (Some(dead_run), Some(dead_mouth)) = (
                (0..len)
                    .rev()
                    .find(|&t| tiles[t as usize] == WeaveTile::Run),
                (0..len).rev().find(|&t| is_mouth(t)),
            ) else {
                continue;
            };
            let window_of = |t: i64| {
                let j = (t - slack).div_euclid(3);
                (0..n_asm).contains(&j).then_some(j)
            };
            let (Some(jm), Some(jr)) = (window_of(dead_mouth), window_of(dead_run)) else {
                continue;
            };
            let mut ok = true;
            for j in 0..n_asm {
                let window = slack + 3 * j..(slack + 3 * j + 3).min(len);
                let mouths: Vec<i64> = window.clone().filter(|&t| is_mouth(t)).collect();
                let runs: Vec<i64> = window.filter(|&t| !is_mouth(t)).collect();
                if mouths.is_empty() || runs.is_empty() {
                    ok = false;
                    break;
                }
                let tm = if j == jm {
                    dead_mouth
                } else {
                    mouths[rng.choice_index(mouths.len())]
                };
                let tr = if j == jr {
                    dead_run
                } else {
                    runs[rng.choice_index(runs.len())]
                };
                for t in [tm, tr] {
                    inserters.push(((col_in, src_row - 1 - t), Item::Inserter));
                }
            }
            if !ok {
                continue;
            }

            // Emit the column. A run's top tile turns off west — its `b<`
            // hands A to the helper, or dead-ends for the topmost run —
            // unless the run is a single tile (a west-facing tile would
            // refuse the helper's head-on feed).
            for t in 0..len {
                let row = src_row - 1 - t;
                match tiles[t as usize] {
                    WeaveTile::Down => {
                        belts.push((col_b, row, Direction::North, Misc::UndergroundDown))
                    }
                    WeaveTile::Up => {
                        belts.push((col_b, row, Direction::North, Misc::UndergroundUp))
                    }
                    WeaveTile::Run => {
                        let top = t + 1 >= len || tiles[t as usize + 1] != WeaveTile::Run;
                        let bottom = is_mouth(t - 1);
                        let dir = if top && !bottom {
                            Direction::West
                        } else {
                            Direction::North
                        };
                        belts.push((col_b, row, dir, Misc::None));
                    }
                }
            }
            // Helper column: A climbs it between runs — north from head_a
            // (or the previous run's turnoff) to each run's curve-in `b>`.
            let mut lower_end = src_row - 1;
            let mut t = 1;
            while t < len {
                if tiles[t as usize] == WeaveTile::Run {
                    let bot_row = src_row - 1 - t;
                    belts.push((col_a, bot_row, Direction::East, Misc::None));
                    for r in bot_row + 1..=lower_end {
                        belts.push((col_a, r, Direction::North, Misc::None));
                    }
                    while t < len && tiles[t as usize] == WeaveTile::Run {
                        t += 1;
                    }
                    lower_end = src_row - t;
                } else {
                    t += 1;
                }
            }
            head_a = (col_a, src_row);
            head_b = (col_b, src_row);
            (arrive_a, arrive_b) = (Direction::North, Direction::North);
            keepout.insert((col_b, src_row - len - 1));
            if tiles[dead_run as usize - 1] == WeaveTile::Run {
                keepout.insert((col_a, src_row - 1 - dead_run));
            }
            if tiles[dead_mouth as usize] == WeaveTile::Down {
                let d_row = src_row - 1 - dead_mouth;
                for k in 1..=UNDERGROUND_MAX_OFFSET {
                    keepout.insert((col_b, d_row - k));
                }
            }
        } else if feed == Feed::ReachOver {
            // Reach-over: per assembler 1-2 long-handed (far belt) and 1-2
            // plain (near belt) input inserters, on distinct rows.
            let (mut a_taps, mut b_taps): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
            for i in 0..n_asm {
                let ry = y0 + 3 * i;
                let rows = [ry, ry + 1, ry + 2];
                let k_far = rng.randint(1, 2);
                let k_near = rng.randint(1, 3 - k_far);
                let picked = rng.sample(&rows, (k_far + k_near) as usize);
                for (idx, &r) in picked.iter().enumerate() {
                    if (idx as i64) < k_far {
                        inserters.push(((col_in, r), Item::LongHandedInserter));
                        a_taps.push(r);
                    } else {
                        inserters.push(((col_in, r), Item::Inserter));
                        b_taps.push(r);
                    }
                }
            }
            // Each belt spans exactly its taps; the route feeds its head, the
            // tile one below its bottommost tap.
            let (Some(&a_top), Some(&a_bot)) = (a_taps.iter().min(), a_taps.iter().max()) else {
                continue;
            };
            let (Some(&b_top), Some(&b_bot)) = (b_taps.iter().min(), b_taps.iter().max()) else {
                continue;
            };
            for (col, top, bottom) in [(col_a, a_top, a_bot), (col_b, b_top, b_bot)] {
                for r in top..=bottom {
                    belts.push((col, r, Direction::North, Misc::None));
                }
            }
            head_a = (col_a, a_bot + 1);
            head_b = (col_b, b_bot + 1);
            (arrive_a, arrive_b) = (Direction::North, Direction::North);
            keepout.insert((col_a, a_top - 1));
            keepout.insert((col_b, b_top - 1));
        } else {
            // Shared: every assembler pulls both ingredients off ONE
            // dual-lane belt with 2-3 plain inserters. The lane ends in a
            // head tile fed from BOTH flanks — two side feeds, so each
            // side-loads its route's item onto its own lane.
            let mut taps: Vec<i64> = Vec::new();
            for i in 0..n_asm {
                let ry = y0 + 3 * i;
                let rows = [ry, ry + 1, ry + 2];
                let k = rng.randint(2, 3) as usize;
                for &r in &rng.sample(&rows, k) {
                    inserters.push(((col_in, r), Item::Inserter));
                    taps.push(r);
                }
            }
            let (Some(&top), Some(&bottom)) = (taps.iter().min(), taps.iter().max()) else {
                continue;
            };
            for r in top..=bottom + 1 {
                belts.push((col_b, r, Direction::North, Misc::None));
            }
            head_a = (col_a, bottom + 1);
            head_b = (col_in, bottom + 1);
            (arrive_a, arrive_b) = (Direction::East, Direction::West);
            keepout.insert((col_b, top - 1));
        }

        // Output: 2-3 east-side inserters per assembler onto the output lane,
        // which flows down or up ("the belts can go up or down") to its exit
        // cell — the route to the sink starts there.
        let mut drop_rows: Vec<i64> = Vec::new();
        for i in 0..n_asm {
            let ry = y0 + 3 * i;
            let rows = [ry, ry + 1, ry + 2];
            let k_out = rng.randint(2, 3) as usize;
            for &r in &rng.sample(&rows, k_out) {
                inserters.push(((col_out_i, r), Item::Inserter));
                drop_rows.push(r);
            }
        }
        let (Some(&drop_lo), Some(&drop_hi)) = (drop_rows.iter().min(), drop_rows.iter().max())
        else {
            continue;
        };
        let (out_dir, exit) = if north_sink {
            (Direction::North, (col_out, drop_lo - 1))
        } else {
            (Direction::South, (col_out, drop_hi + 1))
        };
        for r in drop_lo..=drop_hi {
            belts.push((col_out, r, out_dir, Misc::None));
        }

        // Markers sit at semi-arbitrary free cells: sources anywhere below
        // the block, the sink beyond the exit. They keep off the structure,
        // the route heads/exit, the keepout cells, and every assembler's
        // perimeter ring (a marker there would couple to the machine like an
        // inserter).
        let mut structure: HashSet<Cell> = belt_cell_set(&belts);
        structure.extend(inserters.iter().map(|&(c, _)| c));
        structure.extend((0..n_asm).flat_map(|i| {
            (0..3).flat_map(move |dx| (0..3).map(move |dy| (ax + dx, y0 + 3 * i + dy)))
        }));
        let mut reserved = structure.clone();
        reserved.extend(keepout.iter().copied());
        reserved.extend([head_a, head_b, exit]);
        for i in 0..n_asm {
            reserved.extend(all_perim_set(ax, y0 + 3 * i, s));
        }
        let free = available_cells(s, &reserved);
        let src_band: Vec<Cell> = free.iter().copied().filter(|&(_, y)| y >= bot).collect();
        if src_band.len() < 2 {
            continue;
        }
        // A uniform distinct pair without `Rng::sample`'s whole-band copy.
        let i = rng.choice_index(src_band.len());
        let mut j = rng.choice_index(src_band.len() - 1);
        if j >= i {
            j += 1;
        }
        let (source_a, source_b) = (src_band[i], src_band[j]);
        let snk_band: Vec<Cell> = free
            .iter()
            .copied()
            .filter(|&c| {
                c != source_a
                    && c != source_b
                    && if north_sink {
                        c.1 <= exit.1
                    } else {
                        c.1 >= exit.1
                    }
            })
            .collect();
        if snk_band.is_empty() {
            continue;
        }
        let sink_pos = snk_band[rng.choice_index(snk_band.len())];

        // Route each source to its head, earlier routes blocking later ones.
        // An unrouted marker's whole neighbourhood stays clear — any neighbor
        // may yet become its feed or faced cell.
        let nbhd = |c: Cell| BFS_DELTAS.iter().map(move |&(dx, dy)| (c.0 + dx, c.1 + dy));
        let mut fixed = structure;
        fixed.extend(keepout.iter().copied());
        fixed.extend([source_a, source_b, sink_pos]);

        let mut blocked = fixed.clone();
        blocked.extend([head_b, exit]);
        blocked.extend(nbhd(source_b));
        blocked.extend(nbhd(sink_pos));
        let Some((dir_a, path_a)) =
            route_source_to_head(rng, source_a, head_a, arrive_a, s, &blocked)
        else {
            continue;
        };
        let path_a_cells = belt_cell_set(&path_a);

        let mut blocked = fixed.clone();
        blocked.insert(exit);
        blocked.extend(nbhd(sink_pos));
        blocked.extend(path_a_cells.iter().copied());
        let Some((dir_b, path_b)) =
            route_source_to_head(rng, source_b, head_b, arrive_b, s, &blocked)
        else {
            continue;
        };

        // Sink route: exit → the cell behind the sink, all four sink facings
        // tried, shortest kept. The faced cell must stay empty (a sink
        // pointing into a belt would FEED it, and output items leaking back
        // close a cycle the throughput engine scores as a dead factory).
        // Neither path ever takes the exit cell, so `sink_in == exit` stays
        // exempt from the taken-cell check.
        let mut taken = fixed;
        taken.extend(path_a_cells);
        taken.extend(belt_cells(&path_b));
        let mut facings = DIRS;
        rng.shuffle(&mut facings);
        let mut best: Option<(Direction, Vec<UgPlacement>)> = None;
        for &f in &facings {
            let df = f.delta();
            let sink_in = (sink_pos.0 - df.0, sink_pos.1 - df.1);
            let sink_face = (sink_pos.0 + df.0, sink_pos.1 + df.1);
            if !in_grid(sink_in, s) || (sink_in != exit && taken.contains(&sink_in)) {
                continue;
            }
            if in_grid(sink_face, s) && (taken.contains(&sink_face) || sink_face == exit) {
                continue;
            }
            let mut blocked = taken.clone();
            blocked.insert(sink_face);
            if let Some(p) = find_belt_path(
                exit,
                sink_in,
                f,
                s,
                &blocked,
                Underground::On(Some(out_dir)),
            ) {
                if best.as_ref().is_none_or(|(_, bp)| p.len() < bp.len()) {
                    best = Some((f, p));
                }
            }
        }
        let Some((sink_dir, path_k)) = best else {
            continue;
        };

        // A route tunnel spanning any other UG tile — a weave mouth included
        // — severs a pair.
        if tunnels_crossed(&[&path_a, &path_b, &path_k], &belts) {
            continue;
        }

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let total_entities = belts.len()
            + path_a.len()
            + path_b.len()
            + path_k.len()
            + inserters.len()
            + n_asm as usize;

        let mut world = World::empty(size, size);
        for i in 0..n_asm {
            place_assembler(&mut world, ax, y0 + 3 * i, *recipe_key as i64);
        }
        for &(pos, kind) in &inserters {
            place_inserter(&mut world, pos, Direction::East, kind);
        }
        place_belts(&mut world, &belts);
        place_belts(&mut world, &path_a);
        place_belts(&mut world, &path_b);
        place_belts(&mut world, &path_k);
        place_marker(&mut world, source_a, Item::Source, dir_a, item_a as i64);
        place_marker(&mut world, source_b, Item::Source, dir_b, item_b as i64);
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            output_item as i64,
        );

        if rng.choice_index(2) == 1 {
            world = flip_world_x(&world);
        }
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // Reject dead builds and orphan tiles; anything slower-but-flowing is
        // kept on purpose (the lesson wants a throughput spread).
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

/// Wire a fixed layout's markers: route each source to its head (arriving in
/// the paired direction), earlier routes blocking later ones, then the output
/// `exit` to the cell behind the sink, all four sink facings tried and the
/// shortest kept. `taken` holds every occupied or keep-clear cell, markers
/// included; no route's tunnel may span another route's or `ug`'s
/// underground tiles. Returns each source's facing, the routes (the sink's
/// last) and the sink's facing, or `None` when any route fails.
#[allow(clippy::too_many_arguments)]
fn wire_markers(
    rng: &mut Rng,
    s: i64,
    mut taken: HashSet<Cell>,
    sources: &[Cell],
    heads: &[(Cell, Direction)],
    sink_pos: Cell,
    exit: Cell,
    out_dir: Direction,
    ug: &[UgPlacement],
) -> Option<(Vec<Direction>, Vec<Vec<UgPlacement>>, Direction)> {
    // An unrouted marker's whole neighbourhood stays clear — any neighbour
    // may yet become its feed or faced cell.
    let nbhd = |c: Cell| BFS_DELTAS.iter().map(move |&(dx, dy)| (c.0 + dx, c.1 + dy));
    let mut paths: Vec<Vec<UgPlacement>> = Vec::new();
    let mut source_dirs: Vec<Direction> = Vec::new();
    for (k, &(head, arrive)) in heads.iter().enumerate() {
        let mut blocked = taken.clone();
        blocked.insert(exit);
        blocked.extend(nbhd(sink_pos));
        blocked.extend(heads[k + 1..].iter().map(|&(c, _)| c));
        blocked.extend(sources[k + 1..].iter().flat_map(|&c| nbhd(c)));
        let (dir, path) = route_source_to_head(rng, sources[k], head, arrive, s, &blocked)?;
        taken.extend(belt_cells(&path));
        paths.push(path);
        source_dirs.push(dir);
    }

    // The faced cell must stay empty (a sink pointing into a belt would FEED
    // it and close a cycle).
    let mut facings = DIRS;
    rng.shuffle(&mut facings);
    let mut best: Option<(Direction, Vec<UgPlacement>)> = None;
    for &f in &facings {
        let df = f.delta();
        let sink_in = (sink_pos.0 - df.0, sink_pos.1 - df.1);
        let sink_face = (sink_pos.0 + df.0, sink_pos.1 + df.1);
        if !in_grid(sink_in, s) || (sink_in != exit && taken.contains(&sink_in)) {
            continue;
        }
        if in_grid(sink_face, s) && (taken.contains(&sink_face) || sink_face == exit) {
            continue;
        }
        let mut blocked = taken.clone();
        blocked.insert(sink_face);
        if let Some(p) = find_belt_path(
            exit,
            sink_in,
            f,
            s,
            &blocked,
            Underground::On(Some(out_dir)),
        ) {
            if best.as_ref().is_none_or(|(_, bp)| p.len() < bp.len()) {
                best = Some((f, p));
            }
        }
    }
    let (sink_dir, path_k) = best?;
    paths.push(path_k);

    let routes: Vec<&[UgPlacement]> = paths.iter().map(Vec::as_slice).collect();
    if tunnels_crossed(&routes, ug) {
        return None;
    }
    Some((source_dirs, paths, sink_dir))
}

// ── OPPOSITE_FEEDS_2IN: a packed row fed one ingredient from each side ──────

/// Build an OPPOSITE_FEEDS_2IN factory: a row of as many assemblers as the
/// grid fits, all crafting one random two-ingredient recipe, with ingredient
/// A on a lane along the north face and B on a lane along the south face.
/// The south face also drains the machines: its three slots split between
/// 1-2 plain inserters taking B and 1-2 long-handed inserters reaching from
/// the machine over B's lane onto an output lane beyond it. Each machine
/// takes A through 2-3 plain inserters.
///
/// Each lane's flow direction is drawn per seed and every lane spans exactly
/// its taps, its upstream tile fed by a source route (the output lane's
/// downstream tile starts the sink route). The
/// sources and sink sit at any free cells, wired up by [`wire_markers`]; the
/// world is then randomly flipped/rotated.
fn build_opposite_feeds_2in(size: usize, rng: &mut Rng) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 8 rows: A lane, A inserters, 3 assembler rows,
    // the south-face inserters, B lane, output lane.
    if s < 8 {
        return None;
    }
    let recipes = am1_recipes(2)?;
    let mut count = (500).max(size * size * 16);

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = &recipes[rng.choice_index(recipes.len())];
        let mut ingredients: Vec<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
        rng.shuffle(&mut ingredients);

        let gap = rng.randint(0, 1);
        let n_asm = (s + gap) / (3 + gap);
        let row_w = 3 * n_asm + gap * (n_asm - 1);
        let ax0 = rng.randint(0, s - row_w);
        let ay = rng.randint(2, s - 6);
        let (a_y, b_y, out_y) = (ay - 2, ay + 4, ay + 5);

        let mut asm_tiles: HashSet<Cell> = HashSet::new();
        let mut inserters: Vec<(Cell, Direction, Item)> = Vec::new();
        let (mut a_xs, mut b_xs, mut out_xs): (Vec<i64>, Vec<i64>, Vec<i64>) =
            (Vec::new(), Vec::new(), Vec::new());
        let mut anchors: Vec<i64> = Vec::new();
        for i in 0..n_asm {
            let ax = ax0 + i * (3 + gap);
            anchors.push(ax);
            asm_tiles.extend((0..3).flat_map(|dx| (0..3).map(move |dy| (ax + dx, ay + dy))));
            let cols = [ax, ax + 1, ax + 2];
            let k_a = rng.randint(2, 3) as usize;
            for &x in &rng.sample(&cols, k_a) {
                inserters.push(((x, ay - 1), Direction::South, Item::Inserter));
                a_xs.push(x);
            }
            let k_b = rng.randint(1, 2);
            let k_out = rng.randint(1, 3 - k_b);
            let picked = rng.sample(&cols, (k_b + k_out) as usize);
            for (idx, &x) in picked.iter().enumerate() {
                if (idx as i64) < k_b {
                    inserters.push(((x, ay + 3), Direction::North, Item::Inserter));
                    b_xs.push(x);
                } else {
                    inserters.push(((x, ay + 3), Direction::South, Item::LongHandedInserter));
                    out_xs.push(x);
                }
            }
        }

        // (lane row, flow direction, lo, hi) for A, B and the output lane.
        let mut lanes: Vec<(i64, Direction, i64, i64)> = Vec::new();
        for (y, xs) in [(a_y, &a_xs), (b_y, &b_xs), (out_y, &out_xs)] {
            let (Some(&lo), Some(&hi)) = (xs.iter().min(), xs.iter().max()) else {
                break;
            };
            let dir = [Direction::East, Direction::West][rng.choice_index(2)];
            lanes.push((y, dir, lo, hi));
        }
        if lanes.len() < 3 {
            continue;
        }
        // A lane's first tile is its head (the last tile of a source route)
        // and its last tile the output exit (the first of the sink route); the
        // cell past an input lane's last tile is its overshoot.
        let ends = |&(y, dir, lo, hi): &(i64, Direction, i64, i64)| {
            if dir == Direction::East {
                ((lo, y), (hi, y), (hi + 1, y))
            } else {
                ((hi, y), (lo, y), (lo - 1, y))
            }
        };
        let (a_head, _, a_over) = ends(&lanes[0]);
        let (b_head, _, b_over) = ends(&lanes[1]);
        let (_, exit, _) = ends(&lanes[2]);
        let belts: Vec<UgPlacement> = lanes
            .iter()
            .flat_map(|&(y, dir, lo, hi)| (lo..=hi).map(move |x| (x, y, dir, Misc::None)))
            .filter(|&(x, y, ..)| ![a_head, b_head, exit].contains(&(x, y)))
            .collect();
        // An entity one past an input lane's tail would siphon its items.
        let keepout = [a_over, b_over];

        let mut structure: HashSet<Cell> = asm_tiles;
        structure.extend(inserters.iter().map(|&(c, ..)| c));
        structure.extend(belt_cells(&belts));
        let mut reserved = structure.clone();
        reserved.extend(keepout);
        reserved.extend([a_head, b_head, exit]);
        for &ax in &anchors {
            reserved.extend(all_perim_set(ax, ay, s));
        }
        let free = available_cells(s, &reserved);
        if free.len() < 3 {
            continue;
        }
        let markers = rng.sample(&free, 3);
        let (sources, sink_pos) = (&markers[..2], markers[2]);

        let mut taken = structure;
        taken.extend(keepout);
        taken.extend(markers.iter().copied());
        let Some((source_dirs, paths, sink_dir)) = wire_markers(
            rng,
            s,
            taken,
            sources,
            &[(a_head, lanes[0].1), (b_head, lanes[1].1)],
            sink_pos,
            exit,
            lanes[2].1,
            &[],
        ) else {
            continue;
        };

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let total_entities = belts.len()
            + paths.iter().map(Vec::len).sum::<usize>()
            + inserters.len()
            + n_asm as usize;

        let mut world = World::empty(size, size);
        for &ax in &anchors {
            place_assembler(&mut world, ax, ay, *recipe_key as i64);
        }
        for &(pos, dir, kind) in &inserters {
            place_inserter(&mut world, pos, dir, kind);
        }
        place_belts(&mut world, &belts);
        for path in &paths {
            place_belts(&mut world, path);
        }
        for ((&item, &pos), &dir) in ingredients.iter().zip(sources).zip(&source_dirs) {
            place_marker(&mut world, pos, Item::Source, dir, item as i64);
        }
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            recipe.produces.first().0 as i64,
        );

        if rng.choice_index(2) == 1 {
            world = flip_world_x(&world);
        }
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

/// What an input lane carries: one ingredient, or two side-loaded one per
/// lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cargo {
    One(Item),
    Two(Item, Item),
}

impl Cargo {
    fn of(items: &[Item]) -> Option<Self> {
        match *items {
            [a] => Some(Cargo::One(a)),
            [a, b] => Some(Cargo::Two(a, b)),
            _ => None,
        }
    }

    fn is_two(self) -> bool {
        matches!(self, Cargo::Two(..))
    }

    /// `(ingredient, head, arrival direction)` per source route feeding a
    /// lane along a row that flows `dir` from its first tile `first`: a lone
    /// ingredient's route ends on that tile, two arrive at its flanks (which
    /// ingredient at which is drawn per call).
    fn feeds(self, rng: &mut Rng, first: Cell, dir: Direction) -> Vec<(Item, Cell, Direction)> {
        match self {
            Cargo::One(item) => vec![(item, first, dir)],
            Cargo::Two(a, b) => {
                let mut items = [a, b];
                rng.shuffle(&mut items);
                vec![
                    (items[0], (first.0, first.1 - 1), Direction::South),
                    (items[1], (first.0, first.1 + 1), Direction::North),
                ]
            }
        }
    }
}

/// Pair each side-loaded lane's two sources with its flanks north to south.
/// Which ingredient takes which flank is random already, so the pairing costs
/// no variety, and the two routes less often have to cross.
fn uncross(feeds: &[(Item, Cell, Direction)], sources: &mut [Cell]) {
    for k in 1..sources.len() {
        let flanks = feeds[k - 1].2 == Direction::South && feeds[k].2 == Direction::North;
        if flanks && sources[k - 1].1 > sources[k].1 {
            sources.swap(k - 1, k);
        }
    }
}

/// A two- or three-ingredient product (tier-1 craftable) with an ingredient
/// `x` that is itself crafted from one or two ingredients.
struct TwoStage {
    product_key: Item,
    product: Recipe,
    x_key: Item,
    /// What `x` is crafted from.
    raw: Cargo,
    /// The product's ingredients other than `x`.
    others: Cargo,
}

/// Every [`TwoStage`] recipe pair, one per eligible `x`; `None` when there
/// are none.
fn two_stage_recipes() -> Option<NonEmpty<TwoStage>> {
    let ingredients = |r: &Recipe| -> Vec<Item> { r.consumes.iter().map(|&(i, _)| i).collect() };
    let intermediates: HashMap<Item, (Item, Cargo)> = (1..=2)
        .filter_map(am1_recipes)
        .flatten()
        .filter_map(|(key, r)| Some((r.produces.first().0, (key, Cargo::of(&ingredients(&r))?))))
        .collect();
    NonEmpty::from_vec(
        (2..=3)
            .filter_map(am1_recipes)
            .flatten()
            .flat_map(|(key, r)| {
                let ings = ingredients(&r);
                let intermediates = &intermediates;
                (0..ings.len()).filter_map(move |k| {
                    let &(x_key, raw) = intermediates.get(&ings[k])?;
                    let mut others = ings.clone();
                    others.remove(k);
                    Some(TwoStage {
                        product_key: key,
                        product: r.clone(),
                        x_key,
                        raw,
                        others: Cargo::of(&others)?,
                    })
                })
            })
            .collect(),
    )
}

// ── DIRECT_INSERT_2IN: an intermediate machine inserting straight into its
// product machine ─────────────────────────────────────────────────────────

/// Build a DIRECT_INSERT_2IN factory — two crafting stages. A random
/// [`TwoStage`] recipe — a product with an ingredient X that is itself
/// crafted — is built as a row of as many (X machine, product machine)
/// pairs as the grid fits: each X machine hands X straight to the product
/// machine beside it through 1-3 inserters across the one-column gap. Each
/// pair faces either way, so neighbouring pairs may put like machines side
/// by side (X P P X, P X X P) or alternate (X P X P). Where the grid is at
/// least 12 tall, half the seeds stack instead: a packed row of X machines
/// directly above a row of product machines, each handing down through 1-3
/// inserters. X's ingredients arrive on a lane along the north face of the
/// X machines (2-3 plain inserters each); the product's other ingredients on
/// a lane along the south face of the product machines, whose three slots
/// split between 1-2 plain inserters taking them and 1-2 long-handed inserters
/// reaching over that lane onto an output lane beyond. A lane with two
/// ingredients carries one per belt lane: it opens a tile before its first
/// tap with a head side-loaded from both flanks, one source route each, and
/// the output lane beside one runs the same way, exiting clear of its feeds.
///
/// Lane directions are drawn per seed, the sources and sink sit at any free
/// cells wired up by [`wire_markers`], and the world is then randomly
/// flipped/rotated.
fn build_direct_insert_2in(size: usize, rng: &mut Rng) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 8 rows (raw lane, its inserters, 3 machine
    // rows, the product machines' south face, other-ingredient lane, output
    // lane) by 7 columns per pair; stacking adds the handoff row and the
    // product machines' 3 rows.
    if s < 8 {
        return None;
    }
    let pool = two_stage_recipes()?;
    let mut count = (500).max(size * size * 16);
    // Drawn once, outside the rejection loop, so the realised mix is the
    // lesson spec rather than whichever arrangement rejects least.
    let stacked = s >= 12 && rng.choice_index(2) == 1;

    while count > 0 {
        count -= 1;

        let stages = &pool[rng.choice_index(pool.len())];
        let TwoStage {
            product_key: p_key,
            product: p_recipe,
            x_key,
            raw,
            others,
        } = stages;
        // A side-loaded lane's head needs a free column past either end of
        // the row, and the raw lane's a row north of it for its outer flank.
        let margin = i64::from(raw.is_two() || others.is_two());
        let north = i64::from(raw.is_two());
        let n_pairs = (s - 2 * margin) / 7;

        // (anchor x, anchor y, recipe) per machine.
        let mut asm: Vec<(i64, i64, Item)> = Vec::new();
        let mut inserters: Vec<(Cell, Direction, Item)> = Vec::new();
        let (mut raw_xs, mut other_xs, mut out_xs): (Vec<i64>, Vec<i64>, Vec<i64>) =
            (Vec::new(), Vec::new(), Vec::new());
        // The raw lane's row and the row of the product machines' south face.
        let (raw_y, face_y);
        if stacked {
            let gap = rng.randint(0, 1);
            let n = (s - 2 * margin + gap) / (3 + gap);
            let ax0 = rng.randint(margin, s - margin - 3 * n - gap * (n - 1));
            let y0 = rng.randint(north, s - 12);
            for i in 0..n {
                let ax = ax0 + i * (3 + gap);
                let cols = [ax, ax + 1, ax + 2];
                asm.push((ax, y0 + 2, *x_key));
                asm.push((ax, y0 + 6, *p_key));
                let k_raw = rng.randint(2, 3) as usize;
                for &x in &rng.sample(&cols, k_raw) {
                    inserters.push(((x, y0 + 1), Direction::South, Item::Inserter));
                    raw_xs.push(x);
                }
                let k_direct = rng.randint(1, 3) as usize;
                for &x in &rng.sample(&cols, k_direct) {
                    inserters.push(((x, y0 + 5), Direction::South, Item::Inserter));
                }
            }
            (raw_y, face_y) = (y0, y0 + 9);
        } else {
            let ax0 = rng.randint(margin, s - margin - 7 * n_pairs);
            let ay = rng.randint(2 + north, s - 6);
            for i in 0..n_pairs {
                let base = ax0 + 7 * i;
                let (xx, px, handoff) = if rng.choice_index(2) == 0 {
                    (base, base + 4, Direction::East)
                } else {
                    (base + 4, base, Direction::West)
                };
                asm.push((xx, ay, *x_key));
                asm.push((px, ay, *p_key));
                let k_raw = rng.randint(2, 3) as usize;
                for &x in &rng.sample(&[xx, xx + 1, xx + 2], k_raw) {
                    inserters.push(((x, ay - 1), Direction::South, Item::Inserter));
                    raw_xs.push(x);
                }
                let k_direct = rng.randint(1, 3) as usize;
                for &y in &rng.sample(&[ay, ay + 1, ay + 2], k_direct) {
                    inserters.push(((base + 3, y), handoff, Item::Inserter));
                }
            }
            (raw_y, face_y) = (ay - 2, ay + 3);
        }
        let (other_y, out_y) = (face_y + 1, face_y + 2);
        let products: Vec<i64> = asm
            .iter()
            .filter(|&&(.., key)| key == *p_key)
            .map(|&(ax, ..)| ax)
            .collect();
        for &px in &products {
            let k_other = rng.randint(1, 2);
            let k_out = rng.randint(1, 3 - k_other);
            let picked = rng.sample(&[px, px + 1, px + 2], (k_other + k_out) as usize);
            for (idx, &x) in picked.iter().enumerate() {
                if (idx as i64) < k_other {
                    inserters.push(((x, face_y), Direction::North, Item::Inserter));
                    other_xs.push(x);
                } else {
                    inserters.push(((x, face_y), Direction::South, Item::LongHandedInserter));
                    out_xs.push(x);
                }
            }
        }

        // (lane row, flow direction, lo, hi) for the raw, other and output
        // lanes; each spans exactly its taps.
        let mut lanes: Vec<(i64, Direction, i64, i64)> = Vec::new();
        for (y, xs) in [(raw_y, &raw_xs), (other_y, &other_xs), (out_y, &out_xs)] {
            let (Some(&lo), Some(&hi)) = (xs.iter().min(), xs.iter().max()) else {
                break;
            };
            let dir = [Direction::East, Direction::West][rng.choice_index(2)];
            lanes.push((y, dir, lo, hi));
        }
        if lanes.len() < 3 {
            continue;
        }
        // A side-loaded other lane's outer flank feed lands in the output
        // lane's row, so the output runs away from it: an exit beside that
        // feed often leaves the sink route no way out.
        if others.is_two() {
            lanes[2].1 = lanes[1].1;
        }
        // A side-loaded lane gains a head tile upstream of its first tap. The
        // other lane's flanks are the product machines' face and the output
        // lane's row, so its head clears the output taps too.
        let (.., out_lo, out_hi) = lanes[2];
        for (lane, two, lo_past, hi_past) in [
            (0, raw.is_two(), i64::MAX, i64::MIN),
            (1, others.is_two(), out_lo, out_hi),
        ] {
            let (_, dir, lo, hi) = &mut lanes[lane];
            if two && *dir == Direction::East {
                *lo = (*lo).min(lo_past) - 1;
            } else if two {
                *hi = (*hi).max(hi_past) + 1;
            }
        }
        // A lane's first tile is its head (the last tile of a lone source
        // route) and its last tile the output exit (the first of the sink
        // route); the cell past an input lane's last tile is its overshoot.
        let ends = |&(y, dir, lo, hi): &(i64, Direction, i64, i64)| {
            if dir == Direction::East {
                ((lo, y), (hi, y), (hi + 1, y))
            } else {
                ((hi, y), (lo, y), (lo - 1, y))
            }
        };
        let (raw_head, _, raw_over) = ends(&lanes[0]);
        let (other_head, _, other_over) = ends(&lanes[1]);
        let (_, exit, _) = ends(&lanes[2]);
        let mut lane_feeds = raw.feeds(rng, raw_head, lanes[0].1);
        lane_feeds.extend(others.feeds(rng, other_head, lanes[1].1));
        let heads: Vec<(Cell, Direction)> = lane_feeds.iter().map(|&(_, c, d)| (c, d)).collect();
        let belts: Vec<UgPlacement> = lanes
            .iter()
            .flat_map(|&(y, dir, lo, hi)| (lo..=hi).map(move |x| (x, y, dir, Misc::None)))
            .filter(|&(x, y, ..)| (x, y) != exit && heads.iter().all(|&(c, _)| c != (x, y)))
            .collect();
        let keepout = [raw_over, other_over];

        let mut structure: HashSet<Cell> = asm
            .iter()
            .flat_map(|&(ax, ay, _)| {
                (0..3).flat_map(move |dx| (0..3).map(move |dy| (ax + dx, ay + dy)))
            })
            .collect();
        structure.extend(inserters.iter().map(|&(c, ..)| c));
        structure.extend(belt_cells(&belts));
        let mut reserved = structure.clone();
        reserved.extend(keepout);
        reserved.extend(heads.iter().map(|&(c, _)| c));
        reserved.insert(exit);
        for &(ax, ay, _) in &asm {
            reserved.extend(all_perim_set(ax, ay, s));
        }
        let free = available_cells(s, &reserved);
        if free.len() <= heads.len() {
            continue;
        }
        let mut markers = rng.sample(&free, heads.len() + 1);
        uncross(&lane_feeds, &mut markers[..heads.len()]);
        let (sources, sink_pos) = (&markers[..heads.len()], markers[heads.len()]);

        let mut taken = structure;
        taken.extend(keepout);
        taken.extend(markers.iter().copied());
        let Some((source_dirs, paths, sink_dir)) = wire_markers(
            rng,
            s,
            taken,
            sources,
            &heads,
            sink_pos,
            exit,
            lanes[2].1,
            &[],
        ) else {
            continue;
        };

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let total_entities =
            belts.len() + paths.iter().map(Vec::len).sum::<usize>() + inserters.len() + asm.len();

        let mut world = World::empty(size, size);
        for &(ax, ay, recipe_key) in &asm {
            place_assembler(&mut world, ax, ay, recipe_key as i64);
        }
        for &(pos, dir, kind) in &inserters {
            place_inserter(&mut world, pos, dir, kind);
        }
        place_belts(&mut world, &belts);
        for path in &paths {
            place_belts(&mut world, path);
        }
        for ((&(item, ..), &pos), &dir) in lane_feeds.iter().zip(sources).zip(&source_dirs) {
            place_marker(&mut world, pos, Item::Source, dir, item as i64);
        }
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            p_recipe.produces.first().0 as i64,
        );

        if rng.choice_index(2) == 1 {
            world = flip_world_x(&world);
        }
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── INTERMEDIATE_BELT_2IN: an intermediate carried by belt to its product
// machines ─────────────────────────────────────────────────────────────────

/// Build an INTERMEDIATE_BELT_2IN factory — two crafting stages joined by a
/// belt. A [`TwoStage`] recipe is built as one packed row: 1..n-1 machines
/// crafting the intermediate X, then the product machines. Along the north
/// face, a lane carries X's ingredients to the X machines and a second
/// lane the product's other ingredients to the product machines (2-3 plain
/// inserters each); a lane with two ingredients carries one per belt lane,
/// from a head at its outer end of the row side-loaded from both flanks, one
/// source route each. Along the south face, the X machines drop X through 1-3
/// inserters onto a belt running on under the product machines, whose three
/// south slots split between 1-2 plain inserters taking X and 1-2
/// long-handed inserters reaching over the belt onto an output lane beyond.
///
/// When X's one ingredient is also the product's only other ingredient, one
/// source feeds both north lanes instead: a splitter set over the boundary
/// between the stages, its two outputs curving into lanes that run away from
/// each other over the X and the product machines.
///
/// The north and output lanes' directions are drawn per seed, the sources
/// and sink sit at any free cells wired up by [`wire_markers`], and the world
/// is then randomly flipped/rotated.
fn build_intermediate_belt_2in(size: usize, rng: &mut Rng) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 8 rows: north lanes, their inserters, 3 machine
    // rows, the south-face inserters, the intermediate belt, output lane.
    if s < 8 {
        return None;
    }
    let one_source = |t: &TwoStage| !t.raw.is_two() && t.raw == t.others;
    // Rows north of the machines: the lanes and their inserters, plus two for
    // a shared source's splitter and its feed tiles, or one for a side-loaded
    // head's outer flank.
    let north = |t: &TwoStage| {
        if one_source(t) {
            4
        } else {
            2 + i64::from(t.raw.is_two() || t.others.is_two())
        }
    };
    let fits = |t: &TwoStage| north(t) + 6 <= s;
    let pool = NonEmpty::from_vec(two_stage_recipes()?.into_iter().filter(fits).collect())?;
    let mut count = (500).max(size * size * 16);

    while count > 0 {
        count -= 1;

        let stages = &pool[rng.choice_index(pool.len())];
        let TwoStage {
            product_key,
            product,
            x_key,
            raw,
            others,
        } = stages;
        let shared = one_source(stages);
        // A side-loaded lane's head needs a free column past its end of the
        // row.
        let (west, east) = (i64::from(raw.is_two()), i64::from(others.is_two()));
        let gap = rng.randint(0, 1);
        let n_asm = (s - west - east + gap) / (3 + gap);
        if n_asm < 2 {
            continue;
        }
        let n_x = rng.randint(1, n_asm - 1);
        let row_w = 3 * n_asm + gap * (n_asm - 1);
        let ax0 = rng.randint(west, s - east - row_w);
        let ay = rng.randint(north(stages), s - 6);
        let (top_y, mid_y, out_y) = (ay - 2, ay + 4, ay + 5);

        let mut asm: Vec<(i64, Item)> = Vec::new();
        let mut inserters: Vec<(Cell, Direction, Item)> = Vec::new();
        let (mut raw_xs, mut other_xs, mut mid_xs, mut out_xs): (
            Vec<i64>,
            Vec<i64>,
            Vec<i64>,
            Vec<i64>,
        ) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..n_asm {
            let ax = ax0 + i * (3 + gap);
            let cols = [ax, ax + 1, ax + 2];
            let is_x = i < n_x;
            asm.push((ax, if is_x { *x_key } else { *product_key }));
            let k_top = rng.randint(2, 3) as usize;
            for &c in &rng.sample(&cols, k_top) {
                inserters.push(((c, ay - 1), Direction::South, Item::Inserter));
                if is_x {
                    raw_xs.push(c);
                } else {
                    other_xs.push(c);
                }
            }
            if is_x {
                let k_drop = rng.randint(1, 3) as usize;
                for &c in &rng.sample(&cols, k_drop) {
                    inserters.push(((c, ay + 3), Direction::South, Item::Inserter));
                    mid_xs.push(c);
                }
                continue;
            }
            let k_take = rng.randint(1, 2);
            let k_out = rng.randint(1, 3 - k_take);
            let picked = rng.sample(&cols, (k_take + k_out) as usize);
            for (idx, &c) in picked.iter().enumerate() {
                if (idx as i64) < k_take {
                    inserters.push(((c, ay + 3), Direction::North, Item::Inserter));
                    mid_xs.push(c);
                } else {
                    inserters.push(((c, ay + 3), Direction::South, Item::LongHandedInserter));
                    out_xs.push(c);
                }
            }
        }

        // (lane row, flow direction, lo, hi) for the raw, other and output
        // lanes; each spans exactly its taps.
        let mut lanes: Vec<(i64, Direction, i64, i64)> = Vec::new();
        for (y, xs) in [(top_y, &raw_xs), (top_y, &other_xs), (out_y, &out_xs)] {
            let (Some(&lo), Some(&hi)) = (xs.iter().min(), xs.iter().max()) else {
                break;
            };
            let dir = [Direction::East, Direction::West][rng.choice_index(2)];
            lanes.push((y, dir, lo, hi));
        }
        let (Some(&mid_lo), Some(&mid_hi)) = (mid_xs.iter().min(), mid_xs.iter().max()) else {
            continue;
        };
        if lanes.len() < 3 {
            continue;
        }
        // A side-loaded lane gains a head tile at its outer end of the row:
        // between the two lanes its flank feeds would have no way in.
        if raw.is_two() {
            lanes[0] = (top_y, Direction::East, lanes[0].2 - 1, lanes[0].3);
        }
        if others.is_two() {
            lanes[1] = (top_y, Direction::West, lanes[1].2, lanes[1].3 + 1);
        }
        // Every X machine sits west of every product machine, so any column
        // boundary between the two north lanes' taps can take the splitter.
        let splitter = shared.then(|| {
            let sx = rng.randint(lanes[0].3, lanes[1].2 - 1);
            lanes[0] = (top_y, Direction::West, lanes[0].2, sx);
            lanes[1] = (top_y, Direction::East, sx + 1, lanes[1].3);
            (
                [(sx, top_y - 1), (sx + 1, top_y - 1)],
                [(sx, top_y - 2), (sx + 1, top_y - 2)],
            )
        });
        // A lane's first tile is its head (the last tile of a lone source
        // route) and its last tile the output exit (the first of the sink
        // route); the cell past an input lane's last tile is its overshoot.
        let ends = |&(y, dir, lo, hi): &(i64, Direction, i64, i64)| {
            if dir == Direction::East {
                ((lo, y), (hi, y), (hi + 1, y))
            } else {
                ((hi, y), (lo, y), (lo - 1, y))
            }
        };
        let (raw_head, _, raw_over) = ends(&lanes[0]);
        let (other_head, _, other_over) = ends(&lanes[1]);
        let (_, exit, _) = ends(&lanes[2]);
        let mut lane_feeds = raw.feeds(rng, raw_head, lanes[0].1);
        lane_feeds.extend(others.feeds(rng, other_head, lanes[1].1));
        // The intermediate belt flows from the X machines on to the product
        // machines, which all sit east of them.
        lanes.push((mid_y, Direction::East, mid_lo, mid_hi));
        // Tiles a marker route owns; a shared source's lane heads are the
        // splitter's outputs instead.
        let route_ends: Vec<Cell> = if shared {
            vec![exit]
        } else {
            lane_feeds
                .iter()
                .map(|&(_, c, _)| c)
                .chain([exit])
                .collect()
        };
        let belts: Vec<UgPlacement> = lanes
            .iter()
            .flat_map(|&(y, dir, lo, hi)| (lo..=hi).map(move |c| (c, y, dir, Misc::None)))
            .filter(|&(c, y, ..)| !route_ends.contains(&(c, y)))
            .collect();
        let keepout = [raw_over, other_over, (mid_hi + 1, mid_y)];

        let mut structure: HashSet<Cell> = asm
            .iter()
            .flat_map(|&(ax, _)| {
                (0..3).flat_map(move |dx| (0..3).map(move |dy| (ax + dx, ay + dy)))
            })
            .collect();
        structure.extend(inserters.iter().map(|&(c, ..)| c));
        structure.extend(belt_cells(&belts));
        if let Some((tiles, _)) = splitter {
            structure.extend(tiles);
        }
        // The two north lanes share a row, so one's overshoot may land on the
        // other's tiles.
        if keepout
            .iter()
            .any(|c| structure.contains(c) || [raw_head, other_head].contains(c))
        {
            continue;
        }
        let mut reserved = structure.clone();
        reserved.extend(keepout);
        reserved.extend(&route_ends);
        if let Some((_, feeds)) = splitter {
            reserved.extend(feeds);
        }
        for &(ax, _) in &asm {
            reserved.extend(all_perim_set(ax, ay, s));
        }
        let n_sources = if shared { 1 } else { lane_feeds.len() };
        let free = available_cells(s, &reserved);
        if free.len() <= n_sources {
            continue;
        }
        let mut markers = rng.sample(&free, n_sources + 1);
        uncross(&lane_feeds, &mut markers[..n_sources]);
        let (sources, sink_pos) = (&markers[..n_sources], markers[n_sources]);

        let mut taken = structure;
        taken.extend(keepout);
        taken.extend(markers.iter().copied());
        let heads = match splitter {
            // The source feeds either splitter tile head-on; the other feed
            // tile stays clear.
            Some((_, feeds)) => {
                let k = rng.choice_index(2);
                taken.insert(feeds[1 - k]);
                vec![(feeds[k], Direction::South)]
            }
            None => lane_feeds.iter().map(|&(_, c, d)| (c, d)).collect(),
        };
        let Some((source_dirs, paths, sink_dir)) = wire_markers(
            rng,
            s,
            taken,
            sources,
            &heads,
            sink_pos,
            exit,
            lanes[2].1,
            &[],
        ) else {
            continue;
        };

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let total_entities = belts.len()
            + paths.iter().map(Vec::len).sum::<usize>()
            + inserters.len()
            + asm.len()
            + usize::from(shared);

        let mut world = World::empty(size, size);
        for &(ax, recipe_key) in &asm {
            place_assembler(&mut world, ax, ay, recipe_key as i64);
        }
        for &(pos, dir, kind) in &inserters {
            place_inserter(&mut world, pos, dir, kind);
        }
        place_belts(&mut world, &belts);
        if let Some((tiles, _)) = splitter {
            place_splitter(&mut world, &tiles, Direction::South);
        }
        for path in &paths {
            place_belts(&mut world, path);
        }
        for ((&(item, ..), &pos), &dir) in lane_feeds.iter().zip(sources).zip(&source_dirs) {
            place_marker(&mut world, pos, Item::Source, dir, item as i64);
        }
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            product.produces.first().0 as i64,
        );

        if rng.choice_index(2) == 1 {
            world = flip_world_x(&world);
        }
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── MIRRORED_1IN / MIRRORED_2IN: two rows facing a shared input belt ────────

/// Build a MIRRORED_1IN (`two_in` false) or MIRRORED_2IN factory: two packed
/// rows of assemblers crafting one recipe, facing each other across a shared
/// input belt that each machine taps with 2-3 plain inserters. For two
/// ingredients the belt carries one per lane, its head tile side-loaded from
/// both flanks. Each row drains through 2-3 inserters per machine onto an
/// output lane along its outer face; both output lanes run on into a
/// collector column beside the rows, which merges them into one belt that
/// leaves for the sink.
///
/// The input belt's direction is drawn per seed, the sources and sink sit at
/// any free cells wired up by [`wire_markers`], and the world is then
/// randomly flipped/rotated.
fn build_mirrored(size: usize, rng: &mut Rng, two_in: bool) -> Option<BuiltFactory> {
    let s = size as i64;
    // Canonical footprint is 13 rows: output lane, output inserters, 3
    // machine rows, input inserters, the shared input belt, and the same
    // mirrored below it.
    if s < 13 {
        return None;
    }
    let recipes = am1_recipes(if two_in { 2 } else { 1 })?;
    let mut count = (500).max(size * size * 16);

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = &recipes[rng.choice_index(recipes.len())];
        let mut ingredients: Vec<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
        rng.shuffle(&mut ingredients);

        // Rows are packed short of the grid's east edge, leaving the
        // collector column.
        let gap = rng.randint(0, 1);
        let n = (s - 1 + gap) / (3 + gap);
        let row_w = 3 * n + gap * (n - 1);
        let ax0 = rng.randint(0, s - 1 - row_w);
        let col = ax0 + row_w;
        let y0 = rng.randint(0, s - 13);
        let (in_y, out_a, out_b) = (y0 + 6, y0, y0 + 12);

        let mut asm: Vec<(i64, i64)> = Vec::new();
        let mut inserters: Vec<(Cell, Direction)> = Vec::new();
        let mut in_xs: Vec<i64> = Vec::new();
        let mut out_xs: [Vec<i64>; 2] = [Vec::new(), Vec::new()];
        for i in 0..n {
            let ax = ax0 + i * (3 + gap);
            let cols = [ax, ax + 1, ax + 2];
            // (anchor row, input-inserter row, output-inserter row, the
            // direction pointing away from the input belt)
            for (r, (ay, in_row, out_row, away)) in [
                (y0 + 2, y0 + 5, y0 + 1, Direction::North),
                (y0 + 8, y0 + 7, y0 + 11, Direction::South),
            ]
            .into_iter()
            .enumerate()
            {
                asm.push((ax, ay));
                let k_in = rng.randint(2, 3) as usize;
                for &x in &rng.sample(&cols, k_in) {
                    inserters.push(((x, in_row), away));
                    in_xs.push(x);
                }
                let k_out = rng.randint(2, 3) as usize;
                for &x in &rng.sample(&cols, k_out) {
                    inserters.push(((x, out_row), away));
                    out_xs[r].push(x);
                }
            }
        }
        let (Some(&in_lo), Some(&in_hi)) = (in_xs.iter().min(), in_xs.iter().max()) else {
            continue;
        };
        let in_dir = [Direction::East, Direction::West][rng.choice_index(2)];
        // For two ingredients the input belt gains a head tile before its
        // first tap, fed from both flanks; for one, its first tile is the
        // head, the last tile of the source route.
        let (lo, hi) = match (two_in, in_dir) {
            (true, Direction::East) => (in_lo - 1, in_hi),
            (true, _) => (in_lo, in_hi + 1),
            _ => (in_lo, in_hi),
        };
        let (first, over) = if in_dir == Direction::East {
            (lo, hi + 1)
        } else {
            (hi, lo - 1)
        };
        let head = (first, in_y);
        let over = (over, in_y);
        let heads: Vec<(Cell, Direction)> = if two_in {
            vec![
                ((first, in_y - 1), Direction::South),
                ((first, in_y + 1), Direction::North),
            ]
        } else {
            vec![(head, in_dir)]
        };
        let exit = (col, out_b);

        let mut belts: Vec<UgPlacement> = (lo..=hi)
            .filter(|&x| two_in || (x, in_y) != head)
            .map(|x| (x, in_y, in_dir, Misc::None))
            .collect();
        // Both output lanes run east from their first tap into the
        // collector, which carries the north lane's items south to the exit.
        for (y, xs) in [(out_a, &out_xs[0]), (out_b, &out_xs[1])] {
            let first_drop = xs.iter().copied().min().unwrap_or(col);
            belts.extend((first_drop..col).map(|x| (x, y, Direction::East, Misc::None)));
        }
        belts.extend((out_a..out_b).map(|y| (col, y, Direction::South, Misc::None)));

        let head_cells: Vec<Cell> = heads.iter().map(|&(c, _)| c).collect();
        // The input belt must stay clear of the collector and its overshoot
        // cell empty. Most draws fail this, so it scans the layout rather
        // than first hashing it into `structure`.
        let occupied = |c: &Cell| {
            asm.iter()
                .any(|&(ax, ay)| (ax..ax + 3).contains(&c.0) && (ay..ay + 3).contains(&c.1))
                || inserters.iter().any(|(p, _)| p == c)
                || belts.iter().any(|&(x, y, ..)| (x, y) == *c)
        };
        if lo < 0
            || hi >= col
            || occupied(&over)
            || head_cells.iter().any(|c| !in_grid(*c, s) || occupied(c))
        {
            continue;
        }
        let mut structure: HashSet<Cell> = asm
            .iter()
            .flat_map(|&(ax, ay)| {
                (0..3).flat_map(move |dx| (0..3).map(move |dy| (ax + dx, ay + dy)))
            })
            .collect();
        structure.extend(inserters.iter().map(|&(c, _)| c));
        structure.extend(belt_cells(&belts));
        let mut reserved = structure.clone();
        reserved.insert(over);
        reserved.extend(head_cells.iter().copied());
        reserved.insert(exit);
        for &(ax, ay) in &asm {
            reserved.extend(all_perim_set(ax, ay, s));
        }
        let n_sources = ingredients.len();
        let free = available_cells(s, &reserved);
        if free.len() <= n_sources {
            continue;
        }
        let markers = rng.sample(&free, n_sources + 1);
        let (sources, sink_pos) = (&markers[..n_sources], markers[n_sources]);

        let mut taken = structure;
        taken.insert(over);
        taken.extend(markers.iter().copied());
        let Some((source_dirs, paths, sink_dir)) = wire_markers(
            rng,
            s,
            taken,
            sources,
            &heads,
            sink_pos,
            exit,
            Direction::South,
            &[],
        ) else {
            continue;
        };

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let total_entities =
            belts.len() + paths.iter().map(Vec::len).sum::<usize>() + inserters.len() + asm.len();

        let mut world = World::empty(size, size);
        for &(ax, ay) in &asm {
            place_assembler(&mut world, ax, ay, *recipe_key as i64);
        }
        for &(pos, dir) in &inserters {
            place_inserter(&mut world, pos, dir, Item::Inserter);
        }
        place_belts(&mut world, &belts);
        for path in &paths {
            place_belts(&mut world, path);
        }
        for ((&item, &pos), &dir) in ingredients.iter().zip(sources).zip(&source_dirs) {
            place_marker(&mut world, pos, Item::Source, dir, item as i64);
        }
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            recipe.produces.first().0 as i64,
        );

        if rng.choice_index(2) == 1 {
            world = flip_world_x(&world);
        }
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── REACH_OVER_3IN / REACH_OVER_4IN: a packed column fed by
// two stacked belts ──────────────────────────────────────────────────────────

/// Build a REACH_OVER_`n`IN factory (`n` is 3 or 4): a column of as
/// many 3×3 assemblers as the grid fits, all crafting one random
/// `n`-ingredient recipe, fed from two belts stacked along the west flank and
/// drained through 2-3 east inserters per machine onto an output lane ending
/// in the sink (the whole world is then randomly flipped/rotated).
///
/// The near belt carries two ingredients, one per lane — its head tile is
/// side-loaded from both flanks — and every assembler taps it with plain
/// inserters, which pick up from both lanes. The far belt carries the rest
/// (one ingredient, or two side-loaded one per lane) and is reached OVER the
/// near belt by long-handed inserters. The near belt flows north and the far
/// belt south, so their heads sit at opposite ends of the column and neither
/// head's flank feed has to cross the other belt. Each assembler taps each
/// belt 1-2 times on distinct rows of its span, so tap counts — and with
/// them throughput — vary per seed.
///
/// The sources sit at any free cells and the sink beyond the output exit,
/// wired up by the UG-aware router as in REACH_OVER_2IN.
fn build_factory_n_ingredients(size: usize, rng: &mut Rng, n: usize) -> Option<BuiltFactory> {
    let s = size as i64;
    let recipes = am1_recipes(n)?;
    // A side-loaded far head needs a column west of the far belt for its
    // west feed, and two rows above the column so its east feed clears the
    // near belt's overshoot cell; the near head always needs one row below.
    let far_shared = n == 4;
    let (west, above) = if far_shared { (1, 2) } else { (0, 1) };
    let n_asm = (s - above - 1) / 3;
    if n_asm < 1 || s < west + 8 {
        return None;
    }
    let mut count = (500).max(size * size * 16);

    // Drawn once, outside the rejection loop, so the realised mix is the
    // lesson spec rather than whichever direction rejects least.
    let north_sink = rng.choice_index(2) == 1;

    while count > 0 {
        count -= 1;

        let (recipe_key, recipe) = &recipes[rng.choice_index(recipes.len())];
        let mut ingredients: Vec<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
        rng.shuffle(&mut ingredients);
        let output_item = recipe.produces.first().0;

        let y0 = rng.randint(above, s - 1 - 3 * n_asm);
        let x0 = rng.randint(west, s - 8);
        let (col_f, col_n, col_in, ax) = (x0, x0 + 1, x0 + 2, x0 + 3);
        let (col_out_i, col_out) = (x0 + 6, x0 + 7);

        let mut inserters: Vec<(Cell, Item)> = Vec::new();
        let (mut far_taps, mut near_taps): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
        for i in 0..n_asm {
            let ry = y0 + 3 * i;
            let rows = [ry, ry + 1, ry + 2];
            let k_far = rng.randint(1, 2);
            let k_near = rng.randint(1, 3 - k_far);
            let picked = rng.sample(&rows, (k_far + k_near) as usize);
            for (idx, &r) in picked.iter().enumerate() {
                if (idx as i64) < k_far {
                    inserters.push(((col_in, r), Item::LongHandedInserter));
                    far_taps.push(r);
                } else {
                    inserters.push(((col_in, r), Item::Inserter));
                    near_taps.push(r);
                }
            }
        }
        let (Some(&far_top), Some(&far_bot)) = (far_taps.iter().min(), far_taps.iter().max())
        else {
            continue;
        };
        let (Some(&near_top), Some(&near_bot)) = (near_taps.iter().min(), near_taps.iter().max())
        else {
            continue;
        };

        // The near head sits below both belts' last taps, clear of the far
        // belt's overshoot cell, so its west feed never touches the far belt.
        let near_head = near_bot.max(far_bot + 1) + 1;
        let far_head = if far_shared {
            (far_top - 1).min(near_top - 2)
        } else {
            far_top - 1
        };

        let mut belts: Vec<UgPlacement> = Vec::new();
        for r in near_top..=near_head {
            belts.push((col_n, r, Direction::North, Misc::None));
        }
        // A plain far belt's head is its feed route's last tile; a
        // side-loaded one is a lane tile fed from both flanks.
        let far_lane_top = if far_shared { far_head } else { far_top };
        for r in far_lane_top..=far_bot {
            belts.push((col_f, r, Direction::South, Misc::None));
        }
        // An entity one past either belt's tail would siphon its items.
        let keepout: HashSet<Cell> = [(col_n, near_top - 1), (col_f, far_bot + 1)].into();

        // (ingredient, head cell, direction the route arrives in)
        let mut heads: Vec<(Item, Cell, Direction)> = vec![
            (ingredients[0], (col_f, near_head), Direction::East),
            (ingredients[1], (col_in, near_head), Direction::West),
        ];
        if far_shared {
            heads.push((ingredients[2], (col_f - 1, far_head), Direction::East));
            heads.push((ingredients[3], (col_n, far_head), Direction::West));
        } else {
            heads.push((ingredients[2], (col_f, far_head), Direction::South));
        }

        let mut drop_rows: Vec<i64> = Vec::new();
        for i in 0..n_asm {
            let ry = y0 + 3 * i;
            let rows = [ry, ry + 1, ry + 2];
            let k_out = rng.randint(2, 3) as usize;
            for &r in &rng.sample(&rows, k_out) {
                inserters.push(((col_out_i, r), Item::Inserter));
                drop_rows.push(r);
            }
        }
        let (Some(&drop_lo), Some(&drop_hi)) = (drop_rows.iter().min(), drop_rows.iter().max())
        else {
            continue;
        };
        let (out_dir, exit) = if north_sink {
            (Direction::North, (col_out, drop_lo - 1))
        } else {
            (Direction::South, (col_out, drop_hi + 1))
        };
        for r in drop_lo..=drop_hi {
            belts.push((col_out, r, out_dir, Misc::None));
        }

        // Markers keep off the structure, the heads/exit, the keepout cells
        // and every assembler's perimeter ring (a marker there would couple
        // to the machine like an inserter).
        let mut structure: HashSet<Cell> = belt_cell_set(&belts);
        structure.extend(inserters.iter().map(|&(c, _)| c));
        structure.extend((0..n_asm).flat_map(|i| {
            (0..3).flat_map(move |dx| (0..3).map(move |dy| (ax + dx, y0 + 3 * i + dy)))
        }));
        let mut reserved = structure.clone();
        reserved.extend(keepout.iter().copied());
        reserved.extend(heads.iter().map(|&(_, c, _)| c));
        reserved.insert(exit);
        for i in 0..n_asm {
            reserved.extend(all_perim_set(ax, y0 + 3 * i, s));
        }
        let free = available_cells(s, &reserved);
        if free.len() < n {
            continue;
        }
        let sources = rng.sample(&free, n);
        let snk_band: Vec<Cell> = free
            .iter()
            .copied()
            .filter(|&c| {
                !sources.contains(&c)
                    && if north_sink {
                        c.1 <= exit.1
                    } else {
                        c.1 >= exit.1
                    }
            })
            .collect();
        if snk_band.is_empty() {
            continue;
        }
        let sink_pos = snk_band[rng.choice_index(snk_band.len())];

        let mut taken = structure;
        taken.extend(keepout.iter().copied());
        taken.extend(sources.iter().copied());
        taken.insert(sink_pos);
        let head_cells: Vec<(Cell, Direction)> = heads.iter().map(|&(_, c, d)| (c, d)).collect();
        let Some((source_dirs, paths, sink_dir)) = wire_markers(
            rng,
            s,
            taken,
            &sources,
            &head_cells,
            sink_pos,
            exit,
            out_dir,
            &belts,
        ) else {
            continue;
        };

        // Every assembler counts as ONE removable unit (matching
        // blank_entities); markers are never blanked and don't count.
        let total_entities = belts.len()
            + paths.iter().map(Vec::len).sum::<usize>()
            + inserters.len()
            + n_asm as usize;

        let mut world = World::empty(size, size);
        for i in 0..n_asm {
            place_assembler(&mut world, ax, y0 + 3 * i, *recipe_key as i64);
        }
        for &(pos, kind) in &inserters {
            place_inserter(&mut world, pos, Direction::East, kind);
        }
        place_belts(&mut world, &belts);
        for path in &paths {
            place_belts(&mut world, path);
        }
        for ((&(item, _, _), &pos), &dir) in heads.iter().zip(&sources).zip(&source_dirs) {
            place_marker(&mut world, pos, Item::Source, dir, item as i64);
        }
        place_marker(
            &mut world,
            sink_pos,
            Item::Sink,
            sink_dir,
            output_item as i64,
        );

        if rng.choice_index(2) == 1 {
            world = flip_world_x(&world);
        }
        for _ in 0..rng.choice_index(4) {
            world = rotate_world_cw(&world);
        }

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // Reject dead builds and orphan tiles; anything slower-but-flowing is
        // kept on purpose (the lesson wants a throughput spread).
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) <= 0.0 || unreachable != 0 {
            continue;
        }

        if let Some(f) = finish(world, total_entities + poles, vec![], count) {
            return Some(f);
        }
    }
    None
}

// ── CROSS_UNDER_BELT: an obstruction belt-line cut + a crossing that tunnels
// under it ──────────────────────────────────────────────────────────────────

/// Max tiles spanned by an underground tunnel (engine reach is 6, `entities.rs`).
pub(crate) const UNDERGROUND_MAX_OFFSET: i64 = 5;

/// A belt/underground placement `(x, y, facing, misc)`: `Misc::None` for a plain
/// belt, `UndergroundDown`/`UndergroundUp` for the tunnel ends.
pub(crate) type UgPlacement = (i64, i64, Direction, Misc);

/// 4-connected components of the free cells (in-grid, not in `obstruction`),
/// returned largest-first (stable on ties).
fn free_components(obstruction: &HashSet<Cell>, s: i64) -> Vec<Vec<Cell>> {
    let mut seen: HashSet<Cell> = HashSet::new();
    let mut comps: Vec<Vec<Cell>> = Vec::new();
    for x in 0..s {
        for y in 0..s {
            let cell = (x, y);
            if obstruction.contains(&cell) || seen.contains(&cell) {
                continue;
            }
            let mut stack = vec![cell];
            seen.insert(cell);
            let mut comp = vec![cell];
            while let Some((cx, cy)) = stack.pop() {
                for (dx, dy) in BFS_DELTAS {
                    let nb = (cx + dx, cy + dy);
                    if in_grid(nb, s) && !obstruction.contains(&nb) && !seen.contains(&nb) {
                        seen.insert(nb);
                        stack.push(nb);
                        comp.push(nb);
                    }
                }
            }
            comps.push(comp);
        }
    }
    comps.sort_by_key(|c| Reverse(c.len()));
    comps
}

/// A source/sink pair on the two opposite edges of one axis, with a random
/// flow direction. `span_x` spans the left/right edges (flows E or W);
/// otherwise the top/bottom edges (flows N or S).
fn edge_endpoints(rng: &mut Rng, span_x: bool, s: i64) -> (Cell, Cell, Direction) {
    let (a, b, fwd, bwd) = if span_x {
        let ay = rng.randint(0, s - 1);
        let by = rng.randint(0, s - 1);
        ((0, ay), (s - 1, by), Direction::East, Direction::West)
    } else {
        let ax = rng.randint(0, s - 1);
        let bx = rng.randint(0, s - 1);
        ((ax, 0), (bx, s - 1), Direction::South, Direction::North)
    };
    if rng.choice_index(2) == 0 {
        (a, b, fwd)
    } else {
        (b, a, bwd)
    }
}

/// Pick a random crossing endpoint inside `comp` (avoiding cells `near` the
/// obstruction) plus a facing whose belt cell — the source's drop, or the cell
/// feeding the sink — is also free in the same component. Returns
/// `(tile, facing, belt_cell)` or `None`.
fn pick_endpoint(
    rng: &mut Rng,
    comp: &[Cell],
    near: &HashSet<Cell>,
    is_source: bool,
) -> Option<(Cell, Direction, Cell)> {
    let comp_set: HashSet<Cell> = comp.iter().copied().collect();
    let mut cands: Vec<Cell> = comp.iter().copied().filter(|c| !near.contains(c)).collect();
    rng.shuffle(&mut cands);
    let mut dirs: Vec<Direction> = DIRS.to_vec();
    for &cell in &cands {
        rng.shuffle(&mut dirs);
        for &d in &dirs {
            let (dx, dy) = d.delta();
            let nb = if is_source {
                (cell.0 + dx, cell.1 + dy)
            } else {
                (cell.0 - dx, cell.1 - dy)
            };
            if comp_set.contains(&nb) {
                return Some((cell, d, nb));
            }
        }
    }
    None
}

/// CROSS_UNDER_BELT: an obstruction belt line (source → belts → sink) runs
/// between two opposite edges, forming a winding CUT that separates the grid into
/// two halves. A second source/sink pair sits one per side; the crossing that
/// joins them is routed with [`find_belt_paths`] (underground enabled), so the
/// only way across is to tunnel UNDER the cut. The two lines carry distinct
/// items, so gating on
/// `tp >= belt_flow` (both delivered) and no orphan tiles rejects a crossing that
/// fails to connect.
fn build_cross_under_belt(size: usize, rng: &mut Rng, random_item: bool) -> Option<BuiltFactory> {
    let s = size as i64;
    if s < 5 {
        return None;
    }
    let belt_flow = Item::TransportBelt.flow_rate();
    let pool = item_pool();
    let (cross_item, obs_item) = if random_item {
        let two = rng.sample(&pool, 2);
        (two[0], two[1])
    } else {
        (Item::ElectronicCircuit as i64, Item::CopperCable as i64)
    };

    let mut count = (500).max(size * size * 16);
    while count > 0 {
        count -= 1;

        // The obstruction runs between two opposite edges, forming a cut.
        let obs_span_x = rng.choice_index(2) == 0;
        let (obs_source, obs_sink, obs_dir) = edge_endpoints(rng, obs_span_x, s);
        let od = obs_dir.delta();
        let obs_start = (obs_source.0 + od.0, obs_source.1 + od.1);
        let obs_end = (obs_sink.0 - od.0, obs_sink.1 - od.1);

        // Route the obstruction (plain belts) between its two edges.
        let mut obs_blocked: HashSet<Cell> = HashSet::new();
        obs_blocked.insert(obs_source);
        obs_blocked.insert(obs_sink);
        let obs_path = match find_belt_path(
            obs_start,
            obs_end,
            obs_dir,
            s,
            &obs_blocked,
            Underground::Off,
        ) {
            Some(p) => p,
            None => continue,
        };
        let mut obstruction_tiles: HashSet<Cell> = belt_cell_set(&obs_path);
        obstruction_tiles.insert(obs_source);
        obstruction_tiles.insert(obs_sink);

        // The cut splits the remaining cells into two sides; the crossing's
        // source and sink go one on each side, so the only route between them
        // is under the cut.
        let comps = free_components(&obstruction_tiles, s);
        if comps.len() < 2 {
            continue;
        }
        let (mut comp_a, mut comp_b) = (comps[0].clone(), comps[1].clone());
        if rng.choice_index(2) == 0 {
            std::mem::swap(&mut comp_a, &mut comp_b);
        }

        // Keep at least one clear tile between each endpoint and the
        // obstruction (the source/sink have room; the belts/UG may hug it).
        let mut near: HashSet<Cell> = HashSet::new();
        for &(ox, oy) in &obstruction_tiles {
            near.insert((ox, oy));
            for (dx, dy) in BFS_DELTAS {
                near.insert((ox + dx, oy + dy));
            }
        }

        let (cross_source, source_dir, cross_start) = match pick_endpoint(rng, &comp_a, &near, true)
        {
            Some(v) => v,
            None => continue,
        };
        let (cross_sink, sink_dir, cross_end) = match pick_endpoint(rng, &comp_b, &near, false) {
            Some(v) => v,
            None => continue,
        };

        // Route the crossing UNDER the obstruction, allowing tunnels. The
        // endpoints are in different components, so the path must cross the
        // cut.
        let mut cross_blocked = obstruction_tiles.clone();
        cross_blocked.insert(cross_source);
        cross_blocked.insert(cross_sink);
        let cross_path = match find_belt_path(
            cross_start,
            cross_end,
            sink_dir,
            s,
            &cross_blocked,
            Underground::On(Some(source_dir)),
        ) {
            Some(p) => p,
            None => continue,
        };
        if !cross_path.iter().any(|&(_, _, _, m)| m != Misc::None) {
            continue;
        }

        // Build the world.
        let mut world = World::empty(size, size);
        place_marker(&mut world, obs_source, Item::Source, obs_dir, obs_item);
        place_marker(&mut world, obs_sink, Item::Sink, obs_dir, obs_item);
        place_belts(&mut world, &obs_path);
        place_marker(
            &mut world,
            cross_source,
            Item::Source,
            source_dir,
            cross_item,
        );
        place_marker(&mut world, cross_sink, Item::Sink, sink_dir, cross_item);
        place_belts(&mut world, &cross_path);

        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        // Both lines must deliver at full belt speed, and no entity may be an
        // orphan (off every source→sink path).
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        if factory_score(&deliveries) < belt_flow - 1e-6 || unreachable != 0 {
            continue;
        }

        let total_entities = cross_path.len();

        // Protect the obstruction cut so blank_entities never removes it.
        let mut protected_positions: Vec<(usize, usize)> = obstruction_tiles
            .iter()
            .map(|&(x, y)| (x as usize, y as usize))
            .collect();
        protected_positions.sort_unstable();
        if let Some(f) = finish(world, total_entities + poles, protected_positions, count) {
            return Some(f);
        }
    }
    None
}

/// Most sources, and most sinks, a ROUTE_BELTS lesson places.
const ROUTE_MAX_MARKERS: usize = 8;

/// How a ROUTE_BELTS group of same-item markers is wired. There is no merge: one
/// source already fills the belt a merge would feed, so a second arm would
/// carry nothing the sink needs.
#[derive(Clone, Copy)]
enum RouteGroup {
    /// One source belted straight to one sink.
    Direct,
    /// One source into a splitter, each output to its own sink.
    Split,
    /// A source whose item no sink takes, left unconnected.
    Unmatched,
}

impl RouteGroup {
    fn sinks(self) -> usize {
        match self {
            RouteGroup::Direct => 1,
            RouteGroup::Split => 2,
            RouteGroup::Unmatched => 0,
        }
    }
}

/// Up to [`ROUTE_MAX_MARKERS`] sinks and sources (one per group): matched
/// groups until a drawn sink count is met, then, off a `bus`, sometimes a few
/// unmatched sources (always last).
fn draw_route_groups(rng: &mut Rng, bus: bool) -> Vec<RouteGroup> {
    let want_sinks = rng.randint(1, ROUTE_MAX_MARKERS as i64) as usize;
    let mut sinks = 0;
    let mut groups = Vec::new();
    while sinks < want_sinks {
        let g = [RouteGroup::Direct, RouteGroup::Direct, RouteGroup::Split][rng.choice_index(3)];
        if sinks + g.sinks() <= want_sinks {
            sinks += g.sinks();
            groups.push(g);
        }
    }
    if !bus && groups.len() < ROUTE_MAX_MARKERS && rng.choice_index(2) == 0 {
        let n = rng.randint(1, (ROUTE_MAX_MARKERS - groups.len()).min(2) as i64);
        groups.extend((0..n).map(|_| RouteGroup::Unmatched));
    }
    groups
}

/// `n` marker slots `(pos, facing, port)` whose markers and ports (the tile a
/// source feeds, or a `sink` pulls from) avoid `reserved`, which then claims
/// them. Scattered slots are random; a `bus` facing is one contiguous line of
/// markers all facing that way, across their facing.
fn draw_marker_slots(
    rng: &mut Rng,
    s: i64,
    n: usize,
    bus: Option<Direction>,
    sink: bool,
    reserved: &mut HashSet<Cell>,
) -> Option<Vec<(Cell, Direction, Cell)>> {
    let n = n as i64;
    // A line's first marker sits where the whole line still fits the grid.
    let first = |rng: &mut Rng, axis: i64| match axis {
        0 => rng.randint(0, s - 1),
        1 => rng.randint(0, s - n),
        _ => rng.randint(n - 1, s - 1),
    };
    let line = bus.map(|dir| {
        let (ax, ay) = rotate_dir_cw(dir).delta();
        (dir, (first(rng, ax), first(rng, ay)))
    });
    let mut slots = Vec::new();
    for i in 0..n {
        let (pos, dir) = match line {
            Some((dir, (x0, y0))) => {
                let (ax, ay) = rotate_dir_cw(dir).delta();
                ((x0 + ax * i, y0 + ay * i), dir)
            }
            None => (
                (rng.randint(0, s - 1), rng.randint(0, s - 1)),
                DIRS[rng.choice_index(4)],
            ),
        };
        let (dx, dy) = dir.delta();
        let port = if sink {
            (pos.0 - dx, pos.1 - dy)
        } else {
            (pos.0 + dx, pos.1 + dy)
        };
        if [pos, port]
            .iter()
            .any(|&c| !in_grid(c, s) || reserved.contains(&c))
        {
            return None;
        }
        reserved.extend([pos, port]);
        slots.push((pos, dir, port));
    }
    Some(slots)
}

fn manhattan(a: Cell, b: Cell) -> i64 {
    (a.0 - b.0).abs() + (a.1 - b.1).abs()
}

/// The order of a splitter's two `ports` that pairs them with `cells` in the
/// least total Manhattan distance, which keeps the two arms from crossing.
fn pair_nearest(cells: [Cell; 2], ports: [Cell; 2]) -> [Cell; 2] {
    let straight = manhattan(cells[0], ports[0]) + manhattan(cells[1], ports[1]);
    let crossed = manhattan(cells[0], ports[1]) + manhattan(cells[1], ports[0]);
    if straight <= crossed {
        ports
    } else {
        [ports[1], ports[0]]
    }
}

/// Whichever of a splitter's two `ports` is nearer `cell`.
fn nearest_port(cell: Cell, ports: [Cell; 2]) -> Cell {
    if manhattan(cell, ports[0]) <= manhattan(cell, ports[1]) {
        ports[0]
    } else {
        ports[1]
    }
}

/// Build a ROUTE_BELTS lesson: belts only, no crafting. 1–8 sinks, each fed
/// by a source of its item — directly, or as one of the two outputs of a
/// splitter splitting one source. Off a `bus`, sometimes sources whose item no
/// sink takes stay unconnected (the lesson's only orphans). Several groups may
/// share an item. Every route is a randomly drawn shortest path that tunnels
/// only where it must, hugging the belts already laid. A `bus` lines the
/// sources up side by side, and the sinks likewise in the same order, and
/// routes them in line order, so they run as a tidy bundle.
fn build_route_belts(size: usize, rng: &mut Rng, bus: bool) -> Option<BuiltFactory> {
    let s = size as i64;
    let pool = item_pool();
    let full = Item::TransportBelt.flow_rate();
    let mut count = (500).max(size * size * 4);
    let mut groups = Vec::new();
    'attempt: while count > 0 {
        count -= 1;
        // A plan keeps a batch of layout attempts, or the rejections would
        // leave mostly the small plans that fit at the first try.
        if count % 100 == 0 || groups.is_empty() {
            groups = draw_route_groups(rng, bus);
        }
        // Matched groups sometimes share an earlier group's item; an unmatched
        // source always gets one no sink takes.
        let mut items: Vec<i64> = Vec::new();
        for (i, g) in groups.iter().enumerate() {
            let shared = !matches!(g, RouteGroup::Unmatched) && i > 0 && rng.choice_index(4) == 0;
            let item = if shared {
                items[rng.choice_index(i)]
            } else {
                loop {
                    let v = pool[rng.choice_index(pool.len())];
                    if !items.contains(&v) {
                        break v;
                    }
                }
            };
            items.push(item);
        }

        let mut reserved: HashSet<Cell> = HashSet::new();
        let n_sources = groups.len();
        let n_sinks = groups.iter().map(|g| g.sinks()).sum();
        // A bus runs on in its sources' facing or turns one corner, never back.
        let src_bus = bus.then(|| DIRS[rng.choice_index(4)]);
        let snk_bus = src_bus.map(|d| {
            let cw = rotate_dir_cw(d);
            [d, cw, cw.opposite()][rng.choice_index(3)]
        });
        let Some(src_slots) = draw_marker_slots(rng, s, n_sources, src_bus, false, &mut reserved)
        else {
            continue;
        };
        let Some(snk_slots) = draw_marker_slots(rng, s, n_sinks, snk_bus, true, &mut reserved)
        else {
            continue;
        };

        // Groups take their slots in one order along both lines (adjacent
        // slots on a bus), which lets a bus's belts run side by side without
        // crossing whether it runs on or turns either way.
        let mut order: Vec<usize> = (0..groups.len()).collect();
        rng.shuffle(&mut order);
        let mut srcs: Vec<Vec<(Cell, Direction, Cell)>> = vec![Vec::new(); groups.len()];
        let mut snks = srcs.clone();
        let (mut a, mut b) = (src_slots.into_iter(), snk_slots.into_iter());
        for &g in &order {
            srcs[g].extend(a.next());
            snks[g].extend(b.by_ref().take(groups[g].sinks()));
        }

        let mut world = World::empty(size, size);
        for (g, &item) in items.iter().enumerate() {
            for &(pos, dir, _) in &srcs[g] {
                place_marker(&mut world, pos, Item::Source, dir, item);
            }
            for &(pos, dir, _) in &snks[g] {
                place_marker(&mut world, pos, Item::Sink, dir, item);
            }
        }

        // Every route as `(start, end, end_dir)`, in source-line order, and
        // the delivery each sink must then see.
        let mut segments: Vec<(Cell, Cell, Direction)> = Vec::new();
        let mut expected: HashMap<(usize, usize), f64> = HashMap::new();
        let mut splitters = 0;
        for &g in &order {
            let (src, snk) = (&srcs[g], &snks[g]);
            match groups[g] {
                RouteGroup::Unmatched => {}
                RouteGroup::Direct => segments.push((src[0].2, snk[0].2, snk[0].1)),
                RouteGroup::Split => {
                    // Splitter somewhere in the group's bounding box, facing
                    // from its sources toward its sinks along the major axis.
                    let markers: Vec<Cell> = src.iter().chain(snk).map(|m| m.0).collect();
                    let (x0, x1) = markers
                        .iter()
                        .map(|c| c.0)
                        .fold((s, 0), |(lo, hi), x| (lo.min(x), hi.max(x)));
                    let (y0, y1) = markers
                        .iter()
                        .map(|c| c.1)
                        .fold((s, 0), |(lo, hi), y| (lo.min(y), hi.max(y)));
                    let mean = |ms: &[(Cell, Direction, Cell)]| {
                        let n = ms.len() as i64;
                        let (sx, sy) = ms
                            .iter()
                            .fold((0, 0), |(sx, sy), m| (sx + m.0 .0, sy + m.0 .1));
                        (sx * 2 / n, sy * 2 / n)
                    };
                    let (from, to) = (mean(src), mean(snk));
                    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
                    let dir = match (dx.abs() >= dy.abs(), dx >= 0, dy >= 0) {
                        (true, true, _) => Direction::East,
                        (true, false, _) => Direction::West,
                        (false, _, true) => Direction::South,
                        (false, _, false) => Direction::North,
                    };
                    let (fx, fy) = dir.delta();
                    let (px, py) = rotate_dir_cw(dir).delta();
                    let mut placed = None;
                    for _ in 0..20 {
                        let (ax, ay) = (rng.randint(x0, x1), rng.randint(y0, y1));
                        let tiles = [(ax, ay), (ax + px, ay + py)];
                        let ins = tiles.map(|(x, y)| (x - fx, y - fy));
                        let outs = tiles.map(|(x, y)| (x + fx, y + fy));
                        let cells: Vec<Cell> =
                            tiles.iter().chain(&ins).chain(&outs).copied().collect();
                        if cells
                            .iter()
                            .all(|&c| in_grid(c, s) && !reserved.contains(&c))
                        {
                            reserved.extend(cells);
                            placed = Some((tiles, ins, outs));
                            break;
                        }
                    }
                    let Some((tiles, ins, outs)) = placed else {
                        continue 'attempt;
                    };
                    place_splitter(&mut world, &tiles, dir);
                    splitters += 1;
                    segments.push((src[0].2, nearest_port(src[0].2, ins), dir));
                    let from = pair_nearest([snk[0].2, snk[1].2], outs);
                    segments.push((from[0], snk[0].2, snk[0].1));
                    segments.push((from[1], snk[1].2, snk[1].1));
                }
            }
            let rate = match groups[g] {
                RouteGroup::Split => full / 2.0,
                _ => full,
            };
            for &(pos, ..) in snk {
                expected.insert((pos.0 as usize, pos.1 as usize), rate);
            }
        }
        if !bus {
            rng.shuffle(&mut segments);
        }

        let mut laid: HashSet<Cell> = HashSet::new();
        let mut routes: Vec<Vec<UgPlacement>> = Vec::new();
        for (start, end, end_dir) in segments {
            let mut blocked: HashSet<Cell> = reserved.union(&laid).copied().collect();
            blocked.remove(&start);
            blocked.remove(&end);
            let Some(route) = find_belt_paths(
                start,
                end,
                end_dir,
                s,
                &blocked,
                Underground::On(None),
                Routes::Sampled(&mut *rng),
                &laid,
            )
            .pop() else {
                continue 'attempt;
            };
            laid.extend(belt_cells(&route));
            routes.push(route);
        }
        let refs: Vec<&[UgPlacement]> = routes.iter().map(|r| r.as_slice()).collect();
        if tunnels_crossed(&refs, &[]) {
            continue;
        }
        let total_entities = laid.len() + splitters;
        for route in &routes {
            place_belts(&mut world, route);
        }

        // Every sink gets exactly its group's rate (so no route leaks into
        // another), and only the unmatched sources are orphans.
        let n_unmatched = groups
            .iter()
            .filter(|g| matches!(g, RouteGroup::Unmatched))
            .count();
        let Some(poles) = place_poles(&mut world) else {
            continue;
        };
        let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
        let exact = deliveries.len() == expected.len()
            && deliveries.iter().all(|d| {
                expected
                    .get(&d.anchor)
                    .is_some_and(|&e| (e - d.achieved).abs() < 1e-9)
            });
        if !exact || unreachable != n_unmatched {
            continue;
        }
        if let Some(f) = finish(world, total_entities + poles, Vec::new(), count) {
            return Some(f);
        }
    }
    None
}

/// Longest expandable chain below `item`: 0 when `item` has no recipe
/// (nothing to expand), else 1 + the deepest of its ingredients. A
/// sink can yield a depth-`d` frontier iff its chain is at least `d` long.
fn recipe_tree_depth(item: Item, index: &HashMap<Item, Recipe>) -> usize {
    match index.get(&item) {
        None => 0,
        Some(r) => {
            1 + r
                .consumes
                .iter()
                .map(|&(i, _)| recipe_tree_depth(i, index))
                .max()
                .unwrap_or(0)
        }
    }
}

/// The inward wall normal(s) of the wall(s) `cell` lies on: one direction
/// for an edge cell, two for a corner, empty for an interior cell.
fn inward_normals(cell: Cell, s: i64) -> Vec<Direction> {
    let mut dirs = Vec::new();
    if cell.0 == 0 {
        dirs.push(Direction::East);
    }
    if cell.0 == s - 1 {
        dirs.push(Direction::West);
    }
    if cell.1 == 0 {
        dirs.push(Direction::South);
    }
    if cell.1 == s - 1 {
        dirs.push(Direction::North);
    }
    dirs
}

/// A recipe and how each of its ingredients arrives: crafted by a sub-tree,
/// or (`None`) raw from a source.
struct RecipeTree {
    item: Item,
    recipe: Recipe,
    inputs: Vec<(Item, Option<RecipeTree>)>,
}

impl RecipeTree {
    /// Walk `item`'s ingredient tree: every expandable ingredient occurrence
    /// (one with a recipe) above the depth `cap` flips a coin to be replaced
    /// by its own sub-ingredients; occurrences at the cap always stay raw.
    /// `level` is the depth of this recipe's ingredients (the sink's direct
    /// ingredients sit at level 1).
    fn sample(
        item: Item,
        level: usize,
        cap: usize,
        rng: &mut Rng,
        index: &HashMap<Item, Recipe>,
    ) -> Option<Self> {
        let recipe = index.get(&item)?.clone();
        let inputs = recipe
            .consumes
            .iter()
            .map(|&(ing, _)| {
                let expand = index.contains_key(&ing) && level < cap && rng.choice_index(2) == 0;
                let sub = expand
                    .then(|| Self::sample(ing, level + 1, cap, rng, index))
                    .flatten();
                (ing, sub)
            })
            .collect();
        Some(Self {
            item,
            recipe,
            inputs,
        })
    }

    /// The deepest raw ingredient's level, so a caller can insist the draw
    /// actually reached its target depth.
    fn depth(&self) -> usize {
        let below = self.inputs.iter().filter_map(|(_, sub)| sub.as_ref());
        1 + below.map(Self::depth).max().unwrap_or(0)
    }

    /// The raw ingredients, deduped in discovery order — one source marker
    /// per unique item.
    fn frontier(&self, frontier: &mut Vec<Item>) {
        for (ing, sub) in &self.inputs {
            match sub {
                Some(sub) => sub.frontier(frontier),
                None if !frontier.contains(ing) => frontier.push(*ing),
                None => {}
            }
        }
    }
}

/// Build a TRIAL_RECIPE_TREE_DEPTH_`depth` trial: an RL-only scenario with no
/// reference solution (see [`LessonKind::is_trial`]). A random craftable
/// item whose recipe tree is at least `depth` deep becomes the sink; its
/// ingredient tree is walked with [`RecipeTree::sample`] (capped at
/// `depth`, rejected unless the deepest leaf lands exactly on `depth`, so
/// each kind is a distinct difficulty rung), and each unique frontier item
/// becomes a source. Nothing else is placed — the factory in between is the
/// agent's to invent, so `total_entities == 0`.
///
/// Markers always sit on the grid edge working inward: a source faces an
/// inward wall normal (dropping onto the interior) and the sink faces the
/// outward normal (it pulls from the cell behind it, so its belt side is
/// interior). Every marker reserves that in-grid "working" cell and no other
/// marker may take it, so the agent always has somewhere to build against
/// every marker.
///
/// `max_throughput` is analytic: one fully-fed assembler's output rate of the
/// sink recipe, its per-craft yield at the machine's crafting speed over the
/// recipe's crafting time. That is the engine's single-machine ceiling — a
/// clean chain that saturates one final assembler scores 1.0.
/// The recipes a trial's tree expands through: every assembler recipe.
/// Smelting isn't: a trial's ceiling is an assembler's rate.
fn trial_recipes() -> HashMap<Item, Recipe> {
    all_recipes()
        .into_iter()
        .filter(|(_, r)| !r.is_smelting())
        .collect()
}

/// An edge marker: `(position, facing, carried item, is_source)`.
type Marker = (Cell, Direction, Item, bool);

/// What a recipe-tree trial of one depth draws its sink, tree and markers
/// from.
struct TrialDraw {
    s: i64,
    depth: usize,
    index: HashMap<Item, Recipe>,
    sinks: Vec<Item>,
    edge_cells: Vec<Cell>,
}

impl TrialDraw {
    fn new(s: i64, depth: usize) -> Option<Self> {
        let index = trial_recipes();
        // Deterministic candidate order: filter all_recipes() rather than
        // iterating the index (HashMap order varies run to run).
        let sinks: Vec<Item> = all_recipes()
            .iter()
            .map(|(i, _)| *i)
            .filter(|&i| recipe_tree_depth(i, &index) >= depth)
            .collect();
        // Below 2×2 an edge marker has no in-grid working cell.
        if sinks.is_empty() || s < 2 {
            return None;
        }
        Some(Self {
            s,
            depth,
            index,
            sinks,
            edge_cells: edge_cells(s),
        })
    }

    /// A random sink's recipe tree, `None` unless its deepest chain is
    /// exactly `depth` stages.
    fn tree(&self, rng: &mut Rng) -> Option<RecipeTree> {
        let sink_item = self.sinks[rng.choice_index(self.sinks.len())];
        let tree = RecipeTree::sample(sink_item, 1, self.depth, rng, &self.index)?;
        (tree.depth() == self.depth).then_some(tree)
    }

    /// The sink first, then one source per frontier item.
    fn markers(&self, rng: &mut Rng, tree: &RecipeTree) -> Option<Vec<Marker>> {
        let mut frontier: Vec<Item> = Vec::new();
        tree.frontier(&mut frontier);
        let wanted: Vec<(Item, bool)> = std::iter::once((tree.item, false))
            .chain(frontier.iter().map(|&i| (i, true)))
            .collect();
        edge_markers(self.s, rng, &self.edge_cells, &wanted)
    }
}

/// The tiles along the grid's edge.
fn edge_cells(s: i64) -> Vec<Cell> {
    available_cells(s, &HashSet::new())
        .into_iter()
        .filter(|&(x, y)| x == 0 || x == s - 1 || y == 0 || y == s - 1)
        .collect()
}

/// A marker per `wanted` `(item, is_source)`, each on its own random edge
/// tile with a free inward working cell; both cells are reserved so markers
/// never sit on (or share) each other's access. `None` when a marker finds no
/// room.
fn edge_markers(
    s: i64,
    rng: &mut Rng,
    edge_cells: &[Cell],
    wanted: &[(Item, bool)],
) -> Option<Vec<Marker>> {
    let mut occupied: HashSet<Cell> = HashSet::new();
    let mut markers: Vec<Marker> = Vec::new();
    for &(item, is_source) in wanted {
        let mut placed = false;
        for _ in 0..20 {
            let cell = edge_cells[rng.choice_index(edge_cells.len())];
            if occupied.contains(&cell) {
                continue;
            }
            let normals = inward_normals(cell, s);
            let inward = normals[rng.choice_index(normals.len())];
            let (dx, dy) = inward.delta();
            let work = (cell.0 + dx, cell.1 + dy);
            if occupied.contains(&work) {
                continue;
            }
            // A source drops onto the cell it faces; a sink pulls from
            // the cell behind it — so the source faces inward, the sink
            // outward, both working the same interior neighbour.
            let dir = if is_source { inward } else { inward.opposite() };
            occupied.insert(cell);
            occupied.insert(work);
            markers.push((cell, dir, item, is_source));
            placed = true;
            break;
        }
        if !placed {
            return None;
        }
    }
    Some(markers)
}

fn place_edge_markers(world: &mut World, markers: &[Marker]) {
    for &(pos, dir, item, is_source) in markers {
        let ent = if is_source { Item::Source } else { Item::Sink };
        place_marker(world, pos, ent, dir, item as i64);
    }
}

fn build_recipe_tree_trial(size: usize, rng: &mut Rng, depth: usize) -> Option<BuiltFactory> {
    let draw = TrialDraw::new(size as i64, depth)?;

    let mut count = (500).max(size * size * 16);
    while count > 0 {
        count -= 1;

        let Some(tree) = draw.tree(rng) else {
            continue;
        };
        let max_throughput = tree.recipe.produces_rate(tree.item).filter(|&r| r > 0.0)?
            * Item::AssemblingMachine1.flow_rate()
            / tree.recipe.crafting_time;
        let Some(markers) = draw.markers(rng, &tree) else {
            continue;
        };

        let mut world = World::empty(size, size);
        place_edge_markers(&mut world, &markers);

        // Not via finish(): there is no solved world to simulate a reference
        // from — the ceiling is the analytic one computed above. The budget
        // convention matches finish(): a success on the attempt that drove
        // count to 0 is discarded.
        if count == 0 {
            return None;
        }
        return Some(BuiltFactory {
            world,
            total_entities: 0,
            protected_positions: vec![],
            max_throughput,
        });
    }
    None
}

/// Build a TRIAL_TWO_PRODUCTS trial: two sinks of different craftable items,
/// neither an ingredient of the other, and one source per distinct direct
/// ingredient of either — shared when both recipes use it, which one build in
/// two insists on. Markers sit on the edge as in [`build_recipe_tree_trial`].
///
/// `max_throughput` is the engine's score with each sink at its
/// single-assembler rate.
fn build_two_products_trial(size: usize, rng: &mut Rng) -> Option<BuiltFactory> {
    let s = size as i64;
    let products: Vec<(Item, Recipe)> = all_recipes()
        .into_iter()
        .filter(|(_, r)| !r.is_smelting())
        .collect();
    if s < 2 {
        return None;
    }
    let edge_cells = edge_cells(s);
    let uses = |r: &Recipe, item: Item| r.consumes.iter().any(|&(i, _)| i == item);

    let mut count = (500).max(size * size * 16);
    while count > 0 {
        count -= 1;

        let a = &products[rng.choice_index(products.len())];
        let share = rng.choice_index(2) == 0;
        let others: Vec<&(Item, Recipe)> = products
            .iter()
            .filter(|b| b.0 != a.0 && !uses(&a.1, b.0) && !uses(&b.1, a.0))
            .filter(|b| !share || b.1.consumes.iter().any(|&(i, _)| uses(&a.1, i)))
            .collect();
        if others.is_empty() {
            continue;
        }
        let made = [a, others[rng.choice_index(others.len())]];

        let mut wanted: Vec<(Item, bool)> = made.iter().map(|m| (m.0, false)).collect();
        let mut rates: Vec<f64> = Vec::new();
        for (item, recipe) in made {
            rates.push(
                recipe.produces_rate(*item).filter(|&r| r > 0.0)?
                    * Item::AssemblingMachine1.flow_rate()
                    / recipe.crafting_time,
            );
            for &(ingredient, _) in recipe.consumes.iter() {
                if !wanted.contains(&(ingredient, true)) {
                    wanted.push((ingredient, true));
                }
            }
        }
        let Some(markers) = edge_markers(s, rng, &edge_cells, &wanted) else {
            continue;
        };
        let mut world = World::empty(size, size);
        place_edge_markers(&mut world, &markers);
        return Some(BuiltFactory {
            world,
            total_entities: 0,
            protected_positions: vec![],
            max_throughput: power_mean(&rates, FACTORY_SCORE_P),
        });
    }
    None
}

// ── RECIPE_TREE_DEPTH_N: a recipe-tree trial with its factory built ─────────

/// Items per second one machine's inserters bring in: what caps a stage's
/// crafting before its speed does, when sizing the stage that feeds it.
const STAGE_INPUT_RATE: f64 = 4.0;
/// Columns a row of grouped machines leaves free, for routes to pass its ends.
const ROW_MARGIN: i64 = 6;
/// Layouts tried for one drawn tree before another is drawn.
const TREE_LAYOUTS: usize = 200;
/// A reference delivers at least this share of what its machines could craft
/// flat out (at most a trial's ceiling: one machine's output of the sink
/// recipe), so no build of the same machines out-produces it many times over.
const MIN_REFERENCE_SHARE: f64 = 0.2;

/// Crafts per second of `recipe` in one assembling machine 1.
fn am1_crafts(recipe: &Recipe) -> f64 {
    Item::AssemblingMachine1.flow_rate() / recipe.crafting_time
}

/// One crafting stage of a [`RecipeTree`]: a group of machines.
struct Stage {
    item: Item,
    recipe: Recipe,
    parent: Option<usize>,
    /// The ingredients sources supply.
    raws: Vec<Item>,
    /// Crafts per craft of the root.
    ratio: f64,
    /// Machines in the group.
    count: usize,
}

impl RecipeTree {
    /// Flatten into `stages`, parents first, sizing each stage for the
    /// `need` crafts per second its parent can use.
    fn stages(&self, parent: Option<usize>, ratio: f64, need: f64, stages: &mut Vec<Stage>) {
        let per_craft: f64 = self.recipe.consumes.iter().map(|c| c.1).sum();
        let cap = am1_crafts(&self.recipe).min(STAGE_INPUT_RATE / per_craft);
        let count = ((need / cap).ceil() as usize).clamp(1, 3);
        let id = stages.len();
        stages.push(Stage {
            item: self.item,
            recipe: self.recipe.clone(),
            parent,
            raws: self
                .inputs
                .iter()
                .filter(|(_, sub)| sub.is_none())
                .map(|&(ing, _)| ing)
                .collect(),
            ratio,
            count,
        });
        let crafts = need.min(count as f64 * cap);
        for ((_, sub), &(_, qty)) in self.inputs.iter().zip(self.recipe.consumes.iter()) {
            if let Some(sub) = sub {
                let share = qty / sub.recipe.produces.first().1;
                sub.stages(Some(id), ratio * share, crafts * share, stages);
            }
        }
    }
}

/// Append `stage`'s subtree to `order` with `stage` at its east end (or its
/// west), so a stage and the last-laid of its children are neighbours.
fn arrange(kids: &[Vec<usize>], stage: usize, east: bool, rng: &mut Rng, order: &mut Vec<usize>) {
    let mut below = kids[stage].clone();
    rng.shuffle(&mut below);
    if !east {
        order.push(stage);
    }
    for child in below {
        arrange(kids, child, east, rng, order);
    }
    if east {
        order.push(stage);
    }
}

/// What a lane along the machine row carries.
#[derive(Clone, Copy)]
enum Carry {
    /// Ingredients from their sources.
    Raw(Cargo),
    /// A stage's product, to its parent's machines.
    Link(usize),
    /// The root's product, to the sink.
    Output,
}

/// A belt along the machine rows, on one of two tracks north of the first
/// row, between the rows (or south of a lone row), or south of the second:
/// `track / 2` picks the pair.
struct Lane {
    carry: Carry,
    track: usize,
    /// `(machine, column, drops)` per inserter: dropping onto the lane, or
    /// taking from it.
    taps: Vec<(usize, i64, bool)>,
    lo: i64,
    hi: i64,
}

/// Whether `lo..=hi` on `track` keeps a free tile from every lane but `skip`.
fn lane_fits(lanes: &[Lane], skip: Option<usize>, track: usize, lo: i64, hi: i64) -> bool {
    lanes
        .iter()
        .enumerate()
        .all(|(k, l)| Some(k) == skip || l.track != track || hi + 1 < l.lo || l.hi + 1 < lo)
}

/// Build a RECIPE_TREE_DEPTH_`depth` factory: a recipe-tree trial of that
/// depth (same sink, tree and edge markers, drawn by [`TrialDraw`]) with a
/// factory built for it by [`solve_recipe_tree`].
fn build_recipe_tree(size: usize, rng: &mut Rng, depth: usize) -> Option<BuiltFactory> {
    let s = size as i64;
    // A row's canonical footprint is 9 rows: far lane, near lane, inserters,
    // 3 machine rows, and the same mirrored below.
    if s < 9 {
        return None;
    }
    let draw = TrialDraw::new(s, depth)?;
    let mut count = (500).max(size * size * 16);
    while count > 0 {
        count -= 1;
        let Some(tree) = draw.tree(rng) else {
            continue;
        };
        for _ in 0..TREE_LAYOUTS.min(count) {
            count -= 1;
            let Some((world, total_entities)) = solve_recipe_tree(s, rng, &draw, &tree) else {
                continue;
            };
            if let Some(f) = finish(world, total_entities, vec![], count) {
                return Some(f);
            }
        }
    }
    None
}

/// One attempt at a factory for `tree`: the world and its removable-entity
/// count.
///
/// Every stage of the tree is a group of 1-3 machines in a row, each stage
/// beside one of its children where the tree allows. Where one row would not
/// fit (and one time in four regardless, on a grid of 16 or more) the stages
/// split into two rows facing each other across the two lanes between them.
/// A lone machine hands its product to a lone parent machine beside it
/// through 1-3 inserters across a one-column gap (three times in four);
/// every other product rides a belt lane along the rows from the machines
/// dropping it to those taking it. Each source's ingredient rides a lane past
/// every machine that takes it: alone, its route ending on the lane's first
/// tile, or as one of two ingredients, one per belt lane, side-loaded from
/// both flanks onto a head past an end of the rows. The root's product leaves
/// on a lane whose last tile starts the sink route.
///
/// Lanes run on tracks, a near and a far belt along each face tapped by plain
/// and long-handed inserters; a lane takes the first track with room, from
/// those nearest its marker. Each lane then gains inserters wherever it is
/// what holds the root back, until something that cannot grow does.
///
/// A layout is kept when it is powered, every stage's machines are needed
/// (nothing reaches the sink without them), and it delivers
/// [`MIN_REFERENCE_SHARE`] of what its machines could craft flat out.
fn solve_recipe_tree(
    s: i64,
    rng: &mut Rng,
    draw: &TrialDraw,
    tree: &RecipeTree,
) -> Option<(World, usize)> {
    let mut stages: Vec<Stage> = Vec::new();
    let root_cap = am1_crafts(&tree.recipe);
    tree.stages(None, 1.0, root_cap, &mut stages);
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); stages.len()];
    for (v, stage) in stages.iter().enumerate() {
        if let Some(p) = stage.parent {
            kids[p].push(v);
        }
    }
    let mut order: Vec<usize> = Vec::new();
    let mut around = kids[0].clone();
    rng.shuffle(&mut around);
    let west = rng.randint(0, around.len() as i64) as usize;
    for &child in &around[..west] {
        arrange(&kids, child, true, rng, &mut order);
    }
    order.push(0);
    for &child in &around[west..] {
        arrange(&kids, child, false, rng, &mut order);
    }

    // Half the groups come out smaller than the tree's rates ask for, and
    // the widest shrink until the rows leave routes room to pass their ends;
    // rows of lone machines need only fit.
    for stage in &mut stages {
        if rng.choice_index(2) == 0 {
            stage.count = rng.randint(1, stage.count as i64) as usize;
        }
    }
    let two_rows = s >= 16 && (3 * stages.len() as i64 > s || rng.choice_index(4) == 0);
    let room = if two_rows { 2 } else { 1 } * (s - ROW_MARGIN);
    while 3 * stages.iter().map(|stage| stage.count as i64).sum::<i64>() > room {
        let widest = stages.iter_mut().max_by_key(|stage| stage.count)?;
        if widest.count == 1 {
            break;
        }
        widest.count -= 1;
    }
    let wide = |part: &[usize]| 3 * part.iter().map(|&v| stages[v].count as i64).sum::<i64>();
    let mut raws: Vec<Item> = Vec::new();
    tree.frontier(&mut raws);
    // The second row starts where the fewest lanes have to serve both rows:
    // they share the two between them. Then where the rows come out most
    // alike.
    let split = if two_rows {
        (1..order.len())
            .filter(|&k| wide(&order[..k]).max(wide(&order[k..])) <= s)
            .min_by_key(|&k| {
                let south = |v: usize| order[k..].contains(&v);
                let links = (1..stages.len())
                    .filter(|&v| stages[v].parent.is_some_and(|p| south(p) != south(v)))
                    .count();
                let both = |item: &&Item| {
                    let rows = |row| {
                        (0..stages.len()).any(|v| south(v) == row && stages[v].raws.contains(item))
                    };
                    rows(false) && rows(true)
                };
                (
                    links + raws.iter().filter(both).count(),
                    wide(&order[..k]).max(wide(&order[k..])),
                )
            })?
    } else {
        order.len()
    };
    let mut spare = [s - wide(&order[..split]), s - wide(&order[split..])];
    if spare[0] < 0 || spare[1] < 0 {
        return None;
    }
    // (stage, anchor column, row) per machine, west to east, and a (west
    // machine, child stage) per pair handing off directly across a spare
    // column.
    let mut machines: Vec<(usize, i64, usize)> = Vec::new();
    let mut direct: Vec<(usize, usize)> = Vec::new();
    let mut widths = [0i64; 2];
    for (k, &v) in order.iter().enumerate() {
        let row = usize::from(k >= split);
        let u = order[k.saturating_sub(1)];
        let child = [u, v]
            .into_iter()
            .find(|&c| k != split && stages[c].parent == Some(u + v - c));
        if let Some(child) = child {
            let lone = stages[u].count == 1 && stages[v].count == 1;
            if lone && spare[row] > 0 && rng.choice_index(4) > 0 {
                direct.push((machines.len() - 1, child));
                widths[row] += 1;
                spare[row] -= 1;
            }
        }
        for _ in 0..stages[v].count {
            machines.push((v, widths[row], row));
            widths[row] += 3;
        }
    }
    let width = widths[0].max(widths[1]);
    let shift = [0usize, 1].map(|row| rng.randint(0, width - widths[row]));
    let markers = draw.markers(rng, tree)?;
    let (sink_pos, sink_dir, ..) = markers[0];
    // A source drops onto the cell it faces, and the sink takes from the
    // cell behind it.
    let works = |&((x, y), dir, _, is_source): &Marker| {
        let (dx, dy) = dir.delta();
        if is_source {
            (x + dx, y + dy)
        } else {
            (x - dx, y - dy)
        }
    };
    // The rows and their lanes stand clear of every marker and the cell it
    // works.
    let spots: Vec<Cell> = (0..=s - width)
        .flat_map(|x0| (3..=s - if two_rows { 13 } else { 6 }).map(move |ay| (x0, ay)))
        .filter(|&(x0, ay)| {
            let within = |(x, y): Cell| {
                (0..2).any(|row| {
                    let (west, north) = (x0 + shift[row], ay + 7 * row as i64);
                    (west - 1..=west + widths[row]).contains(&x)
                        && (north - 3..=north + 5).contains(&y)
                        && widths[row] > 0
                })
            };
            !markers.iter().any(|m| within(m.0) || within(works(m)))
        })
        .collect();
    let &(x0, ay) = spots.get(rng.choice_index(spots.len()))?;
    let x1 = x0 + width - 1;
    // (stage, anchor column, anchor row, row) per machine.
    let machines: &[(usize, i64, i64, usize)] = &machines
        .into_iter()
        .map(|(v, x, row)| (v, x0 + shift[row] + x, ay + 7 * row as i64, row))
        .collect::<Vec<_>>();
    let machines_of = |v: usize| (0..machines.len()).filter(move |&m| machines[m].0 == v);
    let source = |item: Item| markers.iter().find(|m| m.3 && m.2 == item);
    // The tracks' rows: a near and a far lane north of the first row, the
    // two lanes south of it (which a second row faces from the other side),
    // and a near and a far lane south of the second row.
    let track_y = [ay - 2, ay - 3, ay + 4, ay + 5, ay + 11, ay + 12];
    // Which face (north, south) of a machine a track runs along, and whether
    // it is the far lane of that face, reached by long-handed inserters.
    let face = |m: usize, track: usize| track / 2 - machines[m].3;
    let far = |m: usize, track: usize| (track % 2 == 1) != (machines[m].3 == 1 && track / 2 == 1);

    // (cargo, (machine, drops) per machine working it) per lane to lay.
    let mut nets: Vec<(Carry, Vec<(usize, bool)>)> = Vec::new();
    while !raws.is_empty() {
        let a = raws.remove(0);
        let same = |&b: &Item| {
            stages
                .iter()
                .all(|stage| stage.raws.contains(&a) == stage.raws.contains(&b))
        };
        // Two ingredients share a belt only where every machine along it
        // that uses either takes it from a source: one fed the same item by
        // a stage would take the belt's instead.
        let apart = |&b: &Item| {
            stages
                .iter()
                .filter(|stage| stage.raws.contains(&a) || stage.raws.contains(&b))
                .all(|stage| {
                    let unused = |i| stage.recipe.consumes_rate(i).is_none();
                    [a, b].iter().all(|&i| unused(i) || stage.raws.contains(&i))
                })
        };
        let takers = |items: &[Item]| -> Vec<(usize, bool)> {
            let takes = |m: &usize| {
                items
                    .iter()
                    .any(|i| stages[machines[*m].0].raws.contains(i))
            };
            (0..machines.len())
                .filter(takes)
                .map(|m| (m, false))
                .collect()
        };
        // A shared belt's head sits past an end of the rows, so sharing
        // suits ingredients taken near one: three times in four there, once
        // in four elsewhere.
        let mate = raws
            .iter()
            .position(same)
            .or_else(|| raws.iter().position(apart))
            .filter(|&k| {
                let inward = takers(&[a, raws[k]])
                    .iter()
                    .map(|&(m, _)| (machines[m].1 - x0).min(x1 - 2 - machines[m].1))
                    .min();
                let odds = if inward <= Some(3) { 3 } else { 1 };
                (x0 > 0 || x1 < s - 1) && rng.choice_index(4) < odds
            });
        let cargo = match mate {
            Some(k) => Cargo::Two(a, raws.remove(k)),
            None => Cargo::One(a),
        };
        let taps = match cargo {
            Cargo::One(a) => takers(&[a]),
            Cargo::Two(a, b) => takers(&[a, b]),
        };
        nets.push((Carry::Raw(cargo), taps));
    }
    for (v, stage) in stages.iter().enumerate().skip(1) {
        if direct.iter().all(|&(_, child)| child != v) {
            let taps = machines_of(v)
                .map(|m| (m, true))
                .chain(machines_of(stage.parent?).map(|m| (m, false)));
            nets.push((Carry::Link(v), taps.collect()));
        }
    }
    nets.push((Carry::Output, machines_of(0).map(|m| (m, true)).collect()));
    // Those with the fewest tracks to pick from first: a lane serving both
    // rows, then the longest.
    rng.shuffle(&mut nets);
    nets.sort_by_key(|(_, taps)| {
        let at = taps.iter().map(|t| machines[t.0].1);
        let rows = taps.iter().map(|t| machines[t.0].3);
        let span = at.clone().max().zip(at.min()).map(|(hi, lo)| hi - lo);
        (rows.clone().min() == rows.max(), Reverse(span))
    });

    // The free columns of each machine's north and south face.
    let mut free: Vec<[Vec<i64>; 2]> = machines
        .iter()
        .map(|&(_, x, ..)| [vec![x, x + 1, x + 2], vec![x, x + 1, x + 2]])
        .collect();
    let mut lanes: Vec<Lane> = Vec::new();
    for (carry, workers) in nets {
        // A lane runs where its marker is nearest; one between stages, down
        // the middle.
        let aim = match carry {
            Carry::Raw(Cargo::One(item) | Cargo::Two(item, _)) => source(item)?.0 .1,
            Carry::Link(_) => ay + if two_rows { 4 } else { 1 },
            Carry::Output => sink_pos.1,
        };
        let rows = workers.iter().map(|&(m, _)| machines[m].3);
        let mut faces: Vec<usize> = (rows.clone().max()?..=rows.min()? + 1).collect();
        rng.shuffle(&mut faces);
        faces.sort_by_key(|&g| (track_y[2 * g] - aim).abs());
        let level = usize::from(rng.choice_index(4) == 0);
        let tracks = faces
            .iter()
            .flat_map(|&g| [2 * g + level, 2 * g + 1 - level]);
        let lane = tracks.into_iter().find_map(|track| {
            if workers
                .iter()
                .any(|&(m, _)| free[m][face(m, track)].is_empty())
            {
                return None;
            }
            let taps: Vec<(usize, i64, bool)> = workers
                .iter()
                .map(|&(m, drops)| {
                    let columns = &free[m][face(m, track)];
                    (m, columns[rng.choice_index(columns.len())], drops)
                })
                .collect();
            let mut lo = taps.iter().map(|t| t.1).min()?;
            let mut hi = taps.iter().map(|t| t.1).max()?;
            // A side-loaded head sits past an end of the rows, where both
            // its flanks are open: the nearer, unless the face's other track
            // has its own head there.
            if let Carry::Raw(Cargo::Two(..)) = carry {
                let open = |end: i64| {
                    let headed =
                        |l: &Lane| l.track / 2 == track / 2 && (l.lo == end || l.hi == end);
                    (0..s).contains(&end) && !lanes.iter().any(headed)
                };
                match (open(x0 - 1), open(x1 + 1)) {
                    (true, east) if !east || lo - x0 <= x1 - hi => lo = x0 - 1,
                    (_, true) => hi = x1 + 1,
                    _ => return None,
                }
            }
            lane_fits(&lanes, None, track, lo, hi).then_some(Lane {
                carry,
                track,
                taps,
                lo,
                hi,
            })
        })?;
        for &(m, column, _) in &lane.taps {
            free[m][face(m, lane.track)].retain(|&c| c != column);
        }
        lanes.push(lane);
    }

    // Balance the inserters: whatever moves the most per craft of the root
    // for its capacity holds the root back, and gains an inserter until that
    // is something that can't.
    let mut hands: Vec<usize> = vec![1; direct.len()];
    let made = |v: usize| stages[v].recipe.produces.first().1;
    let reach = |m: usize, track: usize| {
        if far(m, track) {
            Item::LongHandedInserter
        } else {
            Item::Inserter
        }
    };
    loop {
        // (root crafts per second it allows, lane and machine or hand-off)
        let mut tightest: (f64, Option<(usize, usize)>, Option<usize>) =
            (f64::INFINITY, None, None);
        for stage in &stages {
            let allows = am1_crafts(&stage.recipe) * stage.count as f64 / stage.ratio;
            if allows < tightest.0 {
                tightest = (allows, None, None);
            }
        }
        for (k, lane) in lanes.iter().enumerate() {
            for &(m, ..) in &lane.taps {
                let stage = &stages[machines[m].0];
                let moved: f64 = match lane.carry {
                    Carry::Raw(Cargo::One(a)) => stage.recipe.consumes_rate(a).unwrap_or(0.0),
                    Carry::Raw(Cargo::Two(a, b)) => [a, b]
                        .iter()
                        .filter_map(|&i| stage.recipe.consumes_rate(i))
                        .sum(),
                    Carry::Link(v) if machines[m].0 != v => {
                        stage.recipe.consumes_rate(stages[v].item).unwrap_or(0.0)
                    }
                    Carry::Link(_) | Carry::Output => stage.recipe.produces.first().1,
                };
                let n = lane.taps.iter().filter(|t| t.0 == m).count();
                let allows = n as f64 * reach(m, lane.track).flow_rate() * stage.count as f64
                    / (stage.ratio * moved);
                if allows < tightest.0 {
                    tightest = (allows, Some((k, m)), None);
                }
            }
        }
        for (k, &(_, child)) in direct.iter().enumerate() {
            let allows =
                hands[k] as f64 * Item::Inserter.flow_rate() / (stages[child].ratio * made(child));
            if allows < tightest.0 {
                tightest = (allows, None, Some(k));
            }
        }
        match tightest {
            (allows, ..) if allows >= root_cap => break,
            (_, None, Some(k)) if hands[k] < 3 => hands[k] += 1,
            (_, Some((k, m)), _) => {
                let (track, lo, hi) = (lanes[k].track, lanes[k].lo, lanes[k].hi);
                let Some(column) = free[m][face(m, track)]
                    .iter()
                    .copied()
                    .filter(|&c| lane_fits(&lanes, Some(k), track, lo.min(c), hi.max(c)))
                    .min_by_key(|&c| (lo - c).max(c - hi))
                else {
                    break;
                };
                free[m][face(m, track)].retain(|&c| c != column);
                let drops = lanes[k].taps.iter().any(|t| t.0 == m && t.2);
                lanes[k].taps.push((m, column, drops));
                lanes[k].lo = lo.min(column);
                lanes[k].hi = hi.max(column);
            }
            _ => break,
        }
    }

    let mut inserters: Vec<(Cell, Direction, Item)> = Vec::new();
    let mut belts: Vec<UgPlacement> = Vec::new();
    // The cell past each dead-ended lane, which nothing may be fed from.
    let mut keepout: Vec<Cell> = Vec::new();
    // (ingredient, head, arrival direction) per source route.
    let mut feeds: Vec<(Item, Cell, Direction)> = Vec::new();
    let mut exit: Option<(Cell, Direction)> = None;
    for lane in &lanes {
        let y = track_y[lane.track];
        for &(m, column, drops) in &lane.taps {
            let north = face(m, lane.track) == 0;
            let dir = if north != drops {
                Direction::South
            } else {
                Direction::North
            };
            let slot_y = machines[m].2 + if north { -1 } else { 3 };
            inserters.push(((column, slot_y), dir, reach(m, lane.track)));
        }
        // The lane's end nearer a marker.
        let nearer = |marker: Cell| {
            if (marker.0 - lane.lo).abs() <= (marker.0 - lane.hi).abs() {
                lane.lo
            } else {
                lane.hi
            }
        };
        let columns = |drops: bool| lane.taps.iter().filter(move |t| t.2 == drops).map(|t| t.1);
        // The lane's upstream tile, and the tile a marker route lays instead.
        let (first, routed) = match lane.carry {
            Carry::Raw(Cargo::One(item)) => {
                let head = nearer(source(item)?.0);
                (head, Some(head))
            }
            Carry::Raw(Cargo::Two(..)) if lane.lo < x0 => (lane.lo, None),
            Carry::Raw(Cargo::Two(..)) => (lane.hi, None),
            Carry::Link(_) if columns(true).max()? <= columns(false).min()? => (lane.lo, None),
            Carry::Link(_) if columns(true).min()? >= columns(false).max()? => (lane.hi, None),
            // Givers and takers in different rows, their columns mixed.
            Carry::Link(_) => return None,
            Carry::Output => {
                let last = nearer(sink_pos);
                (lane.lo + lane.hi - last, Some(last))
            }
        };
        let dir = if first == lane.lo {
            Direction::East
        } else {
            Direction::West
        };
        let last = lane.lo + lane.hi - first;
        match lane.carry {
            Carry::Raw(Cargo::One(item)) => feeds.push((item, (first, y), dir)),
            // The northern source feeds the north flank, so the two routes
            // needn't cross.
            Carry::Raw(Cargo::Two(a, b)) => {
                let (a, b) = if source(a)?.0 .1 <= source(b)?.0 .1 {
                    (a, b)
                } else {
                    (b, a)
                };
                feeds.push((a, (first, y - 1), Direction::South));
                feeds.push((b, (first, y + 1), Direction::North));
            }
            Carry::Link(_) => {}
            Carry::Output => exit = Some(((last, y), dir)),
        }
        if !matches!(lane.carry, Carry::Output) {
            keepout.push((last + dir.delta().0, y));
        }
        belts.extend(
            (lane.lo..=lane.hi)
                .filter(|&x| Some(x) != routed)
                .map(|x| (x, y, dir, Misc::None)),
        );
    }
    for (&(m, child), &n) in direct.iter().zip(&hands) {
        let (stage, x, y, _) = machines[m];
        let dir = if stage == child {
            Direction::East
        } else {
            Direction::West
        };
        for y in rng.sample(&[y, y + 1, y + 2], n) {
            inserters.push(((x + 3, y), dir, Item::Inserter));
        }
    }

    let tiles = |m: usize| {
        let (_, x, y, _) = machines[m];
        (0..3).flat_map(move |dx| (0..3).map(move |dy| (x + dx, y + dy)))
    };
    let mut taken: HashSet<Cell> = (0..machines.len()).flat_map(tiles).collect();
    taken.extend(inserters.iter().map(|&(c, ..)| c));
    taken.extend(belt_cells(&belts));
    if taken.iter().any(|&c| !in_grid(c, s)) {
        return None;
    }
    taken.extend(keepout);
    if markers.iter().any(|m| taken.contains(&m.0)) {
        return None;
    }
    taken.extend(markers.iter().map(|m| m.0));

    let (exit, out_dir) = exit?;
    let sink_in = works(&markers[0]);
    // (source's faced cell, its facing, head, arrival direction) per route,
    // shortest first.
    let mut jobs: Vec<(Cell, Direction, Cell, Direction)> = Vec::new();
    for &(item, head, arrive) in &feeds {
        let from = source(item)?;
        jobs.push((works(from), from.1, head, arrive));
    }
    jobs.sort_by_key(|&(from, _, head, _)| manhattan(from, head));
    let mut paths: Vec<Vec<UgPlacement>> = Vec::new();
    for (k, &(from, facing, head, arrive)) in jobs.iter().enumerate() {
        // Every route end still to come stays clear.
        let mut blocked = taken.clone();
        blocked.extend([exit, sink_in]);
        blocked.extend(jobs[k + 1..].iter().flat_map(|j| [j.0, j.2]));
        let path = find_belt_path(
            from,
            head,
            arrive,
            s,
            &blocked,
            Underground::On(Some(facing)),
        )?;
        taken.extend(belt_cells(&path));
        paths.push(path);
    }
    paths.push(find_belt_path(
        exit,
        sink_in,
        sink_dir,
        s,
        &taken,
        Underground::On(Some(out_dir)),
    )?);
    let routes: Vec<&[UgPlacement]> = paths.iter().map(Vec::as_slice).collect();
    if tunnels_crossed(&routes, &[]) {
        return None;
    }

    let size = s as usize;
    let mut world = World::empty(size, size);
    for &(v, x, y, _) in machines {
        place_assembler(&mut world, x, y, stages[v].item as i64);
    }
    for &(pos, dir, kind) in &inserters {
        place_inserter(&mut world, pos, dir, kind);
    }
    place_belts(&mut world, &belts);
    for path in &paths {
        place_belts(&mut world, path);
    }
    place_edge_markers(&mut world, &markers);
    let poles = place_poles(&mut world)?;

    let (deliveries, unreachable) = calc_throughput(&build_graph(&world));
    // What the machines could craft flat out, were every inserter fast
    // enough.
    let crafts = stages
        .iter()
        .map(|stage| am1_crafts(&stage.recipe) * stage.count as f64 / stage.ratio)
        .fold(root_cap, f64::min);
    if unreachable != 0 || factory_score(&deliveries) < MIN_REFERENCE_SHARE * crafts * made(0) {
        return None;
    }
    // Every stage is needed: without its machines nothing reaches the sink.
    for v in 1..stages.len() {
        let mut without = world.clone();
        for (x, y) in machines_of(v).flat_map(tiles) {
            without.set(x as usize, y as usize, Channel::Entities, 0);
        }
        if world_throughput(&without) > 0.0 {
            return None;
        }
    }

    if rng.choice_index(2) == 1 {
        world = flip_world_x(&world);
    }
    for _ in 0..rng.choice_index(4) {
        world = rotate_world_cw(&world);
    }
    let total_entities = belts.len()
        + paths.iter().map(Vec::len).sum::<usize>()
        + inserters.len()
        + machines.len()
        + poles;
    Some((world, total_entities))
}

/// Wrap a finished factory, but honor the rejection-sampling budget: a
/// factory found on the very attempt that drove `count` to 0 is discarded
/// (returns `None`), so an exhausted budget always means "no factory".
fn finish(
    mut world: World,
    total_entities: usize,
    protected_positions: Vec<(usize, usize)>,
    count: usize,
) -> Option<BuiltFactory> {
    if count == 0 {
        return None;
    }
    // Protected entities are never blanked, so walling them off leaks nothing
    // about the solution, and the policy's tile mask (which sees only the
    // world) then can't propose an edit the env would reject forever.
    for &(x, y) in &protected_positions {
        world.set(x, y, Channel::Footprint, 0);
    }
    PowerMap::of(&world).write(&mut world);
    let max_throughput = world_throughput(&world);
    Some(BuiltFactory {
        world,
        total_entities,
        protected_positions,
        max_throughput,
    })
}

/// Power every entity that needs it with medium poles on free tiles, greedily
/// on the tile powering the most unpowered entities among those whose pole
/// would be live. When no live tile helps, a relay goes on the live tile
/// nearest one that would. Returns the number of poles placed, `None` when
/// some entity can't be powered (the builder then tries another layout).
pub fn place_poles(world: &mut World) -> Option<usize> {
    let kind = Item::MediumElectricPole;
    let supply = kind.pole()?.supply;
    let (w, h) = (world.width(), world.height());
    let anchor_of = unit_anchors(world);
    let units: Vec<Vec<Cell>> = (0..w)
        .flat_map(|x| (0..h).map(move |y| (x, y)))
        .filter(|t| !anchor_of.contains_key(t))
        .filter(|&(x, y)| world.entity_at(x, y).is_some_and(Item::needs_power))
        .map(|(x, y)| {
            let (ew, eh) = world.entity_at(x, y).map_or((1, 1), Item::size);
            crate::entities::entity_tiles(x, y, world.direction_at(x, y), ew, eh)
                .unwrap_or_default()
                .iter()
                .map(|p| (p.x, p.y))
                .collect()
        })
        .collect();
    let mut unpowered: Vec<&Vec<Cell>> = units.iter().collect();
    let mut placed: Vec<PlacedPole> = Vec::new();
    let outside = Outside::of(world);
    while !unpowered.is_empty() {
        let free: Vec<Cell> = (0..w as i64)
            .flat_map(|x| (0..h as i64).map(move |y| (x, y)))
            .filter(|&(x, y)| {
                world.entity_at(x as usize, y as usize).is_none()
                    && world.get(x as usize, y as usize, Channel::Footprint) != 0
            })
            .collect();
        let gain = |&(x, y): &Cell| {
            let near = |t: &Cell| (t.0 - x).abs() <= supply && (t.1 - y).abs() <= supply;
            unpowered.iter().filter(|u| u.iter().any(near)).count()
        };
        let live = |&(x, y): &Cell| {
            PlacedPole::new(kind, x, y).is_some_and(|pole| {
                outside.reached_by(&pole) || placed.iter().any(|p| p.wires_to(&pole))
            })
        };
        let scored: Vec<(Cell, usize, bool)> =
            free.iter().map(|&c| (c, gain(&c), live(&c))).collect();
        let &(best, best_gain, _) = scored
            .iter()
            .filter(|s| s.2)
            .max_by_key(|&&(c, g, _)| (g, Reverse(c)))?;
        let pick = if best_gain > 0 {
            best
        } else {
            let dist = |c: Cell| {
                scored
                    .iter()
                    .filter(|s| s.1 > 0)
                    .map(|&(t, _, _)| (t.0 - c.0).pow(2) + (t.1 - c.1).pow(2))
                    .min()
            };
            scored
                .iter()
                .filter(|s| s.2)
                .filter_map(|&(c, _, _)| Some((dist(c)?, c)))
                .min()?
                .1
        };
        world.place(
            pick.0 as usize,
            pick.1 as usize,
            kind,
            Direction::None,
            None,
        );
        placed.extend(PlacedPole::new(kind, pick.0, pick.1));
        let near = |t: &Cell| (t.0 - pick.0).abs() <= supply && (t.1 - pick.1).abs() <= supply;
        unpowered.retain(|u| !u.iter().any(near));
    }
    Some(placed.len())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn test_move_one_item_smoke() {
        // A handful of seeds should all produce positive-throughput factories.
        let mut built = 0;
        for seed in 0..50u64 {
            if let Some(f) = build_factory(10, LessonKind::MoveOneItem, seed, true) {
                assert!(world_throughput(&f.world) > 0.0, "seed={seed}");
                assert!(f.total_entities >= 1);
                built += 1;
            }
        }
        assert!(built > 40, "most seeds should build, got {built}");
    }

    #[test]
    fn test_memorise_recipe_pools_include_every_eligible_recipe() {
        let pools: Vec<_> = (1..=4).map(memorise_recipe_pool).collect();
        assert!(!pools[0].is_empty());

        for (index, pool) in pools.iter().enumerate() {
            let ingredient_count = index + 1;
            let expected: Vec<_> = all_recipes()
                .into_iter()
                .filter(|(_, recipe)| {
                    recipe.consumes.len() == ingredient_count
                        && recipe.produced_by.contains(&Item::AssemblingMachine1)
                })
                .map(|(item, _)| item)
                .collect();
            let actual: Vec<_> = pool.iter().map(|(item, _)| *item).collect();
            assert_eq!(actual, expected);
        }
        assert!(pools.windows(2).any(|pair| pair[0].len() != pair[1].len()));
    }

    const MEMORISE_KINDS: [(LessonKind, usize); 4] = [
        (LessonKind::Memorise1IngredientRecipes, 1),
        (LessonKind::Memorise2IngredientRecipes, 2),
        (LessonKind::Memorise3IngredientRecipes, 3),
        (LessonKind::Memorise4IngredientRecipes, 4),
    ];

    /// The belt cells of the arm that starts on `cell`, following each belt's
    /// facing until the run leaves the belts (at an inserter or a sink).
    fn arm_belts(world: &World, mut cell: Cell) -> Vec<Cell> {
        let s = world.width() as i64;
        let mut cells = Vec::new();
        while in_grid(cell, s)
            && world.entity_at(cell.0 as usize, cell.1 as usize) == Some(Item::TransportBelt)
        {
            cells.push(cell);
            let (dx, dy) = world.direction_at(cell.0 as usize, cell.1 as usize).delta();
            cell = (cell.0 + dx, cell.1 + dy);
        }
        cells
    }

    /// The number of 90° turns in a walk, or `None` if a step isn't one tile.
    fn walk_turns(walk: &[Cell]) -> Option<usize> {
        let steps: Option<Vec<Direction>> = walk
            .windows(2)
            .map(|w| delta_to_dir(w[1].0 - w[0].0, w[1].1 - w[0].1))
            .collect();
        Some(steps?.windows(2).filter(|d| d[0] != d[1]).count())
    }

    #[test]
    fn test_memorise_recipes_smoke() {
        // Each per-ingredient-count memorise lesson should produce
        // positive-throughput factories with one inserter per arm, exactly one
        // assembler unit, one sink, and exactly `n_ingredients` sources (one
        // input arm per ingredient).
        for (kind, n_ingredients) in MEMORISE_KINDS {
            let mut built = 0;
            for seed in 0..50u64 {
                if let Some(f) = build_factory(11, kind, seed, true) {
                    assert!(world_throughput(&f.world) > 0.0, "{kind:?} seed={seed}");

                    let mut n_inserter = 0;
                    let mut n_assembler = 0;
                    let mut n_source = 0;
                    let mut n_sink = 0;
                    for x in 0..f.world.width() {
                        for y in 0..f.world.height() {
                            match f.world.entity_at(x, y) {
                                Some(Item::Inserter) => n_inserter += 1,
                                Some(Item::AssemblingMachine1) => n_assembler += 1,
                                Some(Item::Source) => n_source += 1,
                                Some(Item::Sink) => n_sink += 1,
                                _ => {}
                            }
                        }
                    }
                    // The assembler is 3x3 → 9 tiles.
                    assert_eq!(n_assembler, 9, "{kind:?} seed={seed}: assembler not 3x3");
                    // One source per ingredient — the lesson's defining property.
                    assert_eq!(
                        n_source, n_ingredients,
                        "{kind:?} seed={seed}: source count != ingredient count"
                    );
                    assert_eq!(n_sink, 1, "{kind:?} seed={seed}: expected exactly one sink");
                    // Inserters = sources + sinks (one inserter per arm).
                    assert_eq!(
                        n_inserter,
                        n_source + n_sink,
                        "{kind:?} seed={seed}: inserter count != arm count"
                    );
                    built += 1;
                }
            }
            assert!(built > 40, "{kind:?}: most seeds should build, got {built}");
        }
    }

    #[test]
    fn test_memorise_arms_vary_in_length_and_are_shortest_walks() {
        // Arm length is drawn per arm, so across seeds the same lesson yields
        // zero-belt arms (marker straight against the inserter) as well as arms
        // several belts long — and every arm is a shortest marker→inserter walk:
        // a straight line or a single L.
        for (kind, _) in MEMORISE_KINDS {
            let mut lengths: HashSet<usize> = HashSet::new();
            for seed in 0..80u64 {
                let Some(f) = build_factory(11, kind, seed, true) else {
                    continue;
                };
                let world = &f.world;
                let s = world.width() as i64;
                for x in 0..world.width() {
                    for y in 0..world.height() {
                        let (cx, cy) = (x as i64, y as i64);
                        let (dx, dy) = world.direction_at(x, y).delta();
                        let ahead = (cx + dx, cy + dy);
                        let behind = (cx - dx, cy - dy);
                        // Both arm kinds reduce to the same marker-first walk.
                        let walk = match world.entity_at(x, y) {
                            Some(Item::Source) => {
                                let mut walk = vec![(cx, cy)];
                                walk.extend(arm_belts(world, ahead));
                                walk
                            }
                            // An output arm starts on the drop cell of the
                            // inserter that picks up from the assembler and ends
                            // at its sink, so reverse it.
                            Some(Item::Inserter)
                                if in_grid(behind, s)
                                    && world.entity_at(behind.0 as usize, behind.1 as usize)
                                        == Some(Item::AssemblingMachine1) =>
                            {
                                let mut walk = arm_belts(world, ahead);
                                let sink = walk.last().map_or(ahead, |&(bx, by)| {
                                    let (sdx, sdy) =
                                        world.direction_at(bx as usize, by as usize).delta();
                                    (bx + sdx, by + sdy)
                                });
                                walk.push(sink);
                                walk.reverse();
                                walk
                            }
                            _ => continue,
                        };
                        lengths.insert(walk.len() - 1);
                        let turns = walk_turns(&walk);
                        assert!(
                            matches!(turns, Some(0 | 1)),
                            "{kind:?} seed={seed}: arm {walk:?} is not a straight \
                             or single-L walk (turns={turns:?})"
                        );
                    }
                }
            }
            assert!(
                lengths.contains(&0),
                "{kind:?}: no zero-belt arm in 80 seeds, got {lengths:?}"
            );
            assert!(
                lengths.iter().any(|&n| n > 1),
                "{kind:?}: no arm longer than one belt in 80 seeds, got {lengths:?}"
            );
        }
    }

    #[test]
    fn test_assembler_recipes_are_am1_craftable() {
        // Every lesson that places an assembling machine 1 must tag it with a
        // recipe tier 1 can craft.
        let kinds = MEMORISE_KINDS.iter().map(|&(kind, _)| kind).chain([
            LessonKind::OppositeSides1In,
            LessonKind::SameSide1In,
            LessonKind::Splitter1In,
            LessonKind::ReachOver2In,
            LessonKind::SharedBelt2In,
            LessonKind::UgWeave2In,
            LessonKind::OppositeFeeds2In,
            LessonKind::DirectInsert2In,
            LessonKind::IntermediateBelt2In,
            LessonKind::Mirrored1In,
            LessonKind::Mirrored2In,
            LessonKind::ReachOver3In,
            LessonKind::ReachOver4In,
        ]);
        for kind in kinds {
            let mut checked = 0;
            for seed in 0..60u64 {
                let Some(f) = build_factory(15, kind, seed, true) else {
                    continue;
                };
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        if f.world.entity_at(x, y) != Some(Item::AssemblingMachine1) {
                            continue;
                        }
                        let Some(recipe_item) = f.world.item_at(x, y) else {
                            continue;
                        };
                        let recipe = crate::types::get_recipe(recipe_item).unwrap_or_else(|| {
                            panic!("{kind:?} seed={seed}: {recipe_item:?} has no recipe")
                        });
                        assert!(
                            recipe.produced_by.contains(&Item::AssemblingMachine1),
                            "{kind:?} seed={seed}: {recipe_item:?} not craftable by AM1"
                        );
                        checked += 1;
                    }
                }
            }
            assert!(checked > 0, "{kind:?}: no assembler recipes inspected");
        }
    }

    #[test]
    fn test_factory_1_ingredient_smoke() {
        // Positive throughput, exactly one source and one sink, the row
        // packed with the three 3×3 assemblers an 11-wide grid fits (with or
        // without a gap column), and per-assembler inserter counts within 2-3
        // per side (4-6 total per machine).
        let mut built = 0;
        for seed in 0..50u64 {
            let Some(f) = build_factory(11, LessonKind::OppositeSides1In, seed, true) else {
                continue;
            };
            built += 1;
            let (tp, unreachable) = tp_unreachable(&f.world);
            assert!(tp > 0.0, "seed={seed}");
            assert_eq!(unreachable, 0, "seed={seed} has orphan tiles");
            assert_eq!(count_entity(&f.world, Item::Source), 1, "seed={seed}");
            assert_eq!(count_entity(&f.world, Item::Sink), 1, "seed={seed}");
            let asm_tiles = count_entity(&f.world, Item::AssemblingMachine1);
            assert!(
                asm_tiles > 0 && asm_tiles.is_multiple_of(9),
                "seed={seed}: assembler tiles {asm_tiles} not whole 3x3 machines"
            );
            let n_asm = asm_tiles / 9;
            assert_eq!(n_asm, 3, "seed={seed}: row not packed to capacity");
            let n_inserter = count_entity(&f.world, Item::Inserter);
            assert!(
                (4 * n_asm..=6 * n_asm).contains(&n_inserter),
                "seed={seed}: {n_inserter} inserters for {n_asm} assemblers"
            );
            // The source and sink lie strictly on opposite sides of the
            // assembler line, along at least one axis.
            let (mut src, mut snk) = (None, None);
            let (mut lo, mut hi) = ((i64::MAX, i64::MAX), (i64::MIN, i64::MIN));
            for x in 0..f.world.width() {
                for y in 0..f.world.height() {
                    let c = (x as i64, y as i64);
                    match f.world.entity_at(x, y) {
                        Some(Item::Source) => src = Some(c),
                        Some(Item::Sink) => snk = Some(c),
                        Some(Item::AssemblingMachine1) => {
                            lo = (lo.0.min(c.0), lo.1.min(c.1));
                            hi = (hi.0.max(c.0), hi.1.max(c.1));
                        }
                        _ => {}
                    }
                }
            }
            let (src, snk) = (src.unwrap(), snk.unwrap());
            let opposite =
                |lo: i64, hi: i64, a: i64, b: i64| (a < lo && b > hi) || (b < lo && a > hi);
            assert!(
                opposite(lo.0, hi.0, src.0, snk.0) || opposite(lo.1, hi.1, src.1, snk.1),
                "seed={seed}: source {src:?} and sink {snk:?} not on opposite \
                 sides of the assembler row {lo:?}..{hi:?}"
            );
        }
        assert!(built > 40, "most seeds should build, got {built}");
    }

    #[test]
    fn test_factory_1_ingredient_needs_every_assembler() {
        // Every reference out-produces the best a SINGLE machine in the row
        // layout can do — three plain inserters in, three out — so a
        // one-assembler build can never match `max_throughput` (#410).
        let per_side = 3.0 * Item::Inserter.flow_rate();
        let mut checked = 0;
        for seed in 0..50u64 {
            let Some(f) = build_factory(11, LessonKind::OppositeSides1In, seed, true) else {
                continue;
            };
            let recipe_item = (0..f.world.width())
                .flat_map(|x| (0..f.world.height()).map(move |y| (x, y)))
                .find(|&(x, y)| f.world.entity_at(x, y) == Some(Item::AssemblingMachine1))
                .and_then(|(x, y)| f.world.item_at(x, y))
                .unwrap();
            let recipe = crate::types::get_recipe(recipe_item).unwrap();
            let (_, consumed) = *recipe.consumes.first();
            let (_, produced) = *recipe.produces.first();
            let single = (produced * (per_side / consumed).min(1.0)).min(per_side);
            assert!(
                f.max_throughput > single + 1e-9,
                "seed={seed}: {recipe_item:?} reference {} <= single-assembler bound {single}",
                f.max_throughput
            );
            checked += 1;
        }
        assert!(checked > 40, "most seeds should build, got {checked}");
    }

    #[test]
    fn test_factory_2_ingredients_smoke() {
        // Positive throughput, no orphans, two sources carrying the recipe's
        // two ingredients, one sink carrying its product, the column packed
        // with the three 3×3 assemblers an 11-tall grid fits, each with 4-6
        // inserters. Each lesson's feed pattern shows in its build, and the
        // markers sit at varying distances from the assembler block (the
        // routes vary).
        let (mut source_dists, mut sink_dists): (HashSet<i64>, HashSet<i64>) =
            (HashSet::new(), HashSet::new());
        for kind in [
            LessonKind::ReachOver2In,
            LessonKind::SharedBelt2In,
            LessonKind::UgWeave2In,
        ] {
            let mut built = 0;
            for seed in 0..50u64 {
                let Some(f) = build_factory(11, kind, seed, true) else {
                    continue;
                };
                built += 1;
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "seed={seed}");
                assert_eq!(unreachable, 0, "seed={seed} has orphan tiles");
                assert_eq!(count_entity(&f.world, Item::Source), 2, "seed={seed}");
                assert_eq!(count_entity(&f.world, Item::Sink), 1, "seed={seed}");
                let asm_tiles = count_entity(&f.world, Item::AssemblingMachine1);
                assert!(
                    asm_tiles > 0 && asm_tiles.is_multiple_of(9),
                    "seed={seed}: assembler tiles {asm_tiles} not whole 3x3 machines"
                );
                let n_asm = asm_tiles / 9;
                assert_eq!(n_asm, 3, "seed={seed}: column not packed to capacity");
                let long = count_entity(&f.world, Item::LongHandedInserter);
                let n_inserter = count_entity(&f.world, Item::Inserter) + long;
                assert!(
                    (4 * n_asm..=6 * n_asm).contains(&n_inserter),
                    "seed={seed}: {n_inserter} inserters for {n_asm} assemblers"
                );
                // Feed-pattern signatures: only reach-over places long-handed
                // inserters, and the weave gadget always tunnels.
                assert_eq!(
                    long > 0,
                    kind == LessonKind::ReachOver2In,
                    "{kind:?} seed={seed}"
                );
                if kind == LessonKind::UgWeave2In {
                    assert!(
                        count_entity(&f.world, Item::UndergroundBelt) > 0,
                        "seed={seed}"
                    );
                }
                // The sources carry exactly the recipe's two ingredients, the
                // sink its product.
                let mut source_items: Vec<Item> = Vec::new();
                let (mut sink_item, mut recipe_item) = (None, None);
                let (mut markers, mut asm_tile_pos): (Vec<(Item, Cell)>, Vec<Cell>) =
                    (Vec::new(), Vec::new());
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        let c = (x as i64, y as i64);
                        match f.world.entity_at(x, y) {
                            Some(Item::Source) => {
                                source_items.push(f.world.item_at(x, y).unwrap());
                                markers.push((Item::Source, c));
                            }
                            Some(Item::Sink) => {
                                sink_item = f.world.item_at(x, y);
                                markers.push((Item::Sink, c));
                            }
                            Some(Item::AssemblingMachine1) => {
                                recipe_item = f.world.item_at(x, y);
                                asm_tile_pos.push(c);
                            }
                            _ => {}
                        }
                    }
                }
                for (kind, (mx, my)) in markers {
                    let dist = asm_tile_pos
                        .iter()
                        .map(|&(x, y)| (mx - x).abs() + (my - y).abs())
                        .min()
                        .unwrap();
                    match kind {
                        Item::Source => source_dists.insert(dist),
                        _ => sink_dists.insert(dist),
                    };
                }
                let recipe = crate::types::get_recipe(recipe_item.unwrap()).unwrap();
                let consumed: HashSet<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
                assert_eq!(
                    source_items.iter().copied().collect::<HashSet<Item>>(),
                    consumed,
                    "seed={seed}: sources don't match the recipe's ingredients"
                );
                assert_eq!(
                    sink_item,
                    Some(recipe.produces.first().0),
                    "seed={seed}: sink doesn't carry the recipe's product"
                );
            }
            assert!(built > 40, "{kind:?}: most seeds should build, got {built}");
        }
        assert!(
            source_dists.len() > 1 && sink_dists.len() > 1,
            "markers should sit at varying distances from the block: \
             sources {source_dists:?}, sinks {sink_dists:?}"
        );
    }

    #[test]
    fn test_same_side_1in_smoke() {
        // Every build flows with no orphans; each machine has at least one
        // plain inserter taking from the input lane and one long-handed
        // inserter reaching over it to the output lane, three at most on the
        // shared face.
        for size in [11usize, 15] {
            for seed in 0..20u64 {
                let f = build_factory(size, LessonKind::SameSide1In, seed, true)
                    .unwrap_or_else(|| panic!("size={size} seed={seed}: no build"));
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "size={size} seed={seed}");
                assert_eq!(unreachable, 0, "size={size} seed={seed}");
                let machines = count_entity(&f.world, Item::AssemblingMachine1) / 9;
                let long = count_entity(&f.world, Item::LongHandedInserter);
                let plain = count_entity(&f.world, Item::Inserter);
                assert!(
                    long >= machines && plain >= machines,
                    "size={size} seed={seed}"
                );
                assert!(long + plain <= 3 * machines, "size={size} seed={seed}");
            }
        }
    }

    #[test]
    fn test_splitter_1in_smoke() {
        // Every build flows with no orphans through exactly one splitter, and
        // erasing the splitter zeroes throughput (the source feeds only it).
        for size in [9usize, 11, 15] {
            for seed in 0..20u64 {
                let f = build_factory(size, LessonKind::Splitter1In, seed, true)
                    .unwrap_or_else(|| panic!("size={size} seed={seed}: no build"));
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "size={size} seed={seed}");
                assert_eq!(unreachable, 0, "size={size} seed={seed}");
                assert_eq!(
                    count_entity(&f.world, Item::Splitter),
                    2,
                    "size={size} seed={seed}"
                );

                let mut no_splitter = f.world.clone();
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        if f.world.entity_at(x, y) == Some(Item::Splitter) {
                            no_splitter.set(x, y, Channel::Entities, 0);
                        }
                    }
                }
                assert_eq!(
                    tp_unreachable(&no_splitter).0,
                    0.0,
                    "size={size} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn test_two_products_smoke() {
        // Every build feeds two sinks of different items above the rate floor
        // with no orphans, and across seeds its belts tunnel. Erasing a source
        // starves the sinks it feeds and leaves any other's rate alone: one
        // sink each for two factories' sources, both for a shared source, and
        // both for a shared intermediate's source but one each for its
        // products' other ingredients.
        for (kind, sizes, starves) in [
            (LessonKind::TwoFactories1In, [15usize, 18], vec![1, 1]),
            (LessonKind::SharedSource1In, [15, 18], vec![2]),
            (LessonKind::SharedIntermediate2Out, [18, 24], vec![1, 1, 2]),
        ] {
            let mut tunnels = 0;
            for size in sizes {
                for seed in 0..30u64 {
                    let at = format!("{kind:?} size={size} seed={seed}");
                    let f = build_factory(size, kind, seed, true)
                        .unwrap_or_else(|| panic!("{at}: no build"));
                    let (deliveries, unreachable) = calc_throughput(&build_graph(&f.world));
                    assert_eq!(unreachable, 0, "{at}");
                    assert_eq!(deliveries.len(), 2, "{at}");
                    assert_ne!(deliveries[0].item, deliveries[1].item, "{at}");
                    assert!(
                        deliveries.iter().all(|d| d.achieved >= MIN_SINK_RATE),
                        "{at}"
                    );
                    tunnels += count_entity(&f.world, Item::UndergroundBelt);
                    assert_eq!(
                        count_entity(&f.world, Item::Splitter),
                        if kind == LessonKind::TwoFactories1In {
                            0
                        } else {
                            2
                        },
                        "{at}"
                    );
                    let mut starved: Vec<usize> = Vec::new();
                    for x in 0..size {
                        for y in 0..size {
                            if f.world.entity_at(x, y) != Some(Item::Source) {
                                continue;
                            }
                            let mut crippled = f.world.clone();
                            crippled.set(x, y, Channel::Entities, 0);
                            let (left, _) = calc_throughput(&build_graph(&crippled));
                            let fed = left.iter().filter(|d| d.achieved > 0.0).count();
                            assert!(
                                left.iter()
                                    .zip(&deliveries)
                                    .all(|(now, was)| [0.0, was.achieved].contains(&now.achieved)),
                                "{at}"
                            );
                            starved.push(2 - fed);
                        }
                    }
                    starved.sort();
                    assert_eq!(starved, starves, "{at}");
                }
            }
            assert!(tunnels > 0, "{kind:?}");
        }
    }

    #[test]
    fn test_opposite_feeds_2in_smoke() {
        // Every build flows with no orphans; each machine drains through at
        // least one long-handed inserter; and erasing either source zeroes
        // throughput.
        for size in [9usize, 11, 15] {
            for seed in 0..20u64 {
                let f = build_factory(size, LessonKind::OppositeFeeds2In, seed, true)
                    .unwrap_or_else(|| panic!("size={size} seed={seed}: no build"));
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "size={size} seed={seed}");
                assert_eq!(unreachable, 0, "size={size} seed={seed}");
                let machines = count_entity(&f.world, Item::AssemblingMachine1) / 9;
                assert!(count_entity(&f.world, Item::LongHandedInserter) >= machines);
                let mut sources = 0;
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        if f.world.entity_at(x, y) == Some(Item::Source) {
                            sources += 1;
                            let mut crippled = f.world.clone();
                            crippled.set(x, y, Channel::Entities, 0);
                            assert_eq!(tp_unreachable(&crippled).0, 0.0, "size={size} seed={seed}");
                        }
                    }
                }
                assert_eq!(sources, 2, "size={size} seed={seed}");
            }
        }
    }

    #[test]
    fn test_direct_insert_2in_smoke() {
        // Every build flows with no orphans through as many intermediate as
        // product machines; and erasing the intermediate machines zeroes
        // throughput — the product really is crafted in two stages.
        for size in [9usize, 11, 15] {
            for seed in 0..20u64 {
                let f = build_factory(size, LessonKind::DirectInsert2In, seed, true)
                    .unwrap_or_else(|| panic!("size={size} seed={seed}: no build"));
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "size={size} seed={seed}");
                assert_eq!(unreachable, 0, "size={size} seed={seed}");

                let mut sink_item = None;
                let mut asm_tiles: Vec<(usize, usize, Item)> = Vec::new();
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        match f.world.entity_at(x, y) {
                            Some(Item::Sink) => sink_item = f.world.item_at(x, y),
                            Some(Item::AssemblingMachine1) => {
                                asm_tiles.push((x, y, f.world.item_at(x, y).unwrap()));
                            }
                            _ => {}
                        }
                    }
                }
                let mut stage_one = f.world.clone();
                let mut erased = 0;
                for &(x, y, recipe) in &asm_tiles {
                    if Some(recipe) != sink_item {
                        stage_one.set(x, y, Channel::Entities, 0);
                        erased += 1;
                    }
                }
                assert!(
                    erased > 0 && 2 * erased == asm_tiles.len(),
                    "size={size} seed={seed}"
                );
                assert_eq!(tp_unreachable(&stage_one).0, 0.0, "size={size} seed={seed}");
            }
        }
    }

    #[test]
    fn test_intermediate_belt_2in_smoke() {
        // Every build flows with no orphans through at least one machine of
        // each stage; and erasing the intermediate machines zeroes throughput — the product really is
        // crafted in two stages. A build fed by one shared source does it
        // through a splitter, and both kinds of build occur.
        let (mut shared, mut split) = (0, 0);
        for size in [9usize, 11, 15] {
            for seed in 0..20u64 {
                let f = build_factory(size, LessonKind::IntermediateBelt2In, seed, true)
                    .unwrap_or_else(|| panic!("size={size} seed={seed}: no build"));
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "size={size} seed={seed}");
                assert_eq!(unreachable, 0, "size={size} seed={seed}");

                if count_entity(&f.world, Item::Splitter) > 0 {
                    assert_eq!(
                        count_entity(&f.world, Item::Source),
                        1,
                        "size={size} seed={seed}"
                    );
                    shared += 1;
                } else {
                    split += 1;
                }
                let mut sink_item = None;
                let mut asm_tiles: Vec<(usize, usize, Item)> = Vec::new();
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        match f.world.entity_at(x, y) {
                            Some(Item::Sink) => sink_item = f.world.item_at(x, y),
                            Some(Item::AssemblingMachine1) => {
                                asm_tiles.push((x, y, f.world.item_at(x, y).unwrap()));
                            }
                            _ => {}
                        }
                    }
                }
                let mut stage_one = f.world.clone();
                let mut erased = 0;
                for &(x, y, recipe) in &asm_tiles {
                    if Some(recipe) != sink_item {
                        stage_one.set(x, y, Channel::Entities, 0);
                        erased += 1;
                    }
                }
                assert!(
                    erased >= 9 && erased < asm_tiles.len(),
                    "size={size} seed={seed}"
                );
                assert_eq!(tp_unreachable(&stage_one).0, 0.0, "size={size} seed={seed}");
            }
        }
        assert!(shared > 0 && split > 0, "shared={shared} split={split}");
    }

    #[test]
    fn test_intermediate_belt_2in_fits_the_smallest_grid() {
        // Eight rows leave none for a splitter or a side-loaded head, so only
        // the recipes that need neither are drawn there.
        let built = (0..40u64)
            .filter(|&seed| build_factory(8, LessonKind::IntermediateBelt2In, seed, true).is_some())
            .count();
        assert!(built >= 36, "only {built}/40 built");
    }

    #[test]
    fn test_two_stage_lessons_cover_wide_recipes() {
        // Of every (product, intermediate) pair a depth-2 trial can ask for —
        // a recipe with a crafted ingredient — the two-stage lessons draw
        // those of a two- or three-ingredient product whose intermediate
        // takes one or two ingredients.
        let crafted = trial_recipes();
        let asked: HashSet<(Item, Item)> = all_recipes()
            .iter()
            .flat_map(|(key, r)| r.consumes.iter().map(move |&(i, _)| (*key, i)))
            .filter(|(_, i)| crafted.contains_key(i))
            .collect();
        let drawn: HashSet<(Item, Item)> = two_stage_recipes()
            .unwrap()
            .iter()
            .map(|t| (t.product_key, t.x_key))
            .collect();
        // (pairs, products, intermediates)
        let tally = |pairs: &HashSet<(Item, Item)>| {
            let products: HashSet<Item> = pairs.iter().map(|p| p.0).collect();
            let intermediates: HashSet<Item> = pairs.iter().map(|p| p.1).collect();
            (pairs.len(), products.len(), intermediates.len())
        };
        assert!(drawn.is_subset(&asked));
        assert_eq!(tally(&asked), (236, 124, 50));
        assert_eq!(tally(&drawn), (115, 79, 22));

        // Every build is a drawn pair that flows with no orphans, powered by
        // its own poles, from one source per ingredient of either stage (a
        // splitter standing in for the second of a shared pair); and erasing
        // any source or the intermediate machines zeroes throughput.
        for kind in [LessonKind::DirectInsert2In, LessonKind::IntermediateBelt2In] {
            // (product ingredients, intermediate ingredients) of each build.
            let mut shapes: HashSet<(usize, usize)> = HashSet::new();
            for (size, seeds) in [(18usize, 100u64), (32, 40)] {
                let mut built = 0;
                for seed in 0..seeds {
                    let Some(f) = build_factory(size, kind, seed, true) else {
                        continue;
                    };
                    built += 1;
                    let ctx = format!("{kind:?} size={size} seed={seed}");
                    let (tp, unreachable) = tp_unreachable(&f.world);
                    assert!(tp > 0.0 && f.max_throughput > 0.0, "{ctx}");
                    assert_eq!(unreachable, 0, "{ctx}");

                    let power = PowerMap::of(&f.world);
                    let anchor_of = unit_anchors(&f.world);
                    let mut sink_item = None;
                    let mut sources: Vec<(usize, usize, Item)> = Vec::new();
                    let mut asm_tiles: Vec<(usize, usize, Item)> = Vec::new();
                    for x in 0..size {
                        for y in 0..size {
                            let entity = f.world.entity_at(x, y);
                            if entity.is_some_and(Item::needs_power)
                                && !anchor_of.contains_key(&(x, y))
                            {
                                assert!(power.powers(&f.world, x, y), "{ctx} ({x},{y})");
                            }
                            let item = f.world.item_at(x, y);
                            match entity {
                                Some(Item::Sink) => sink_item = item,
                                Some(Item::Source) => sources.push((x, y, item.unwrap())),
                                Some(Item::AssemblingMachine1) => {
                                    asm_tiles.push((x, y, item.unwrap()));
                                }
                                _ => {}
                            }
                        }
                    }
                    let product = sink_item.unwrap();
                    let x_item = asm_tiles
                        .iter()
                        .map(|t| t.2)
                        .find(|&recipe| recipe != product)
                        .unwrap();
                    assert!(drawn.contains(&(product, x_item)), "{ctx}");
                    let ingredients = |item: Item| -> Vec<Item> {
                        let recipe = crate::types::get_recipe(item).unwrap();
                        recipe.consumes.iter().map(|&(i, _)| i).collect()
                    };
                    shapes.insert((ingredients(product).len(), ingredients(x_item).len()));
                    let mut expected = ingredients(x_item);
                    expected.extend(ingredients(product).into_iter().filter(|&i| i != x_item));
                    expected.sort_by_key(|&i| i as usize);
                    if count_entity(&f.world, Item::Splitter) > 0 {
                        expected.dedup();
                    }
                    let mut fed: Vec<Item> = sources.iter().map(|s| s.2).collect();
                    fed.sort_by_key(|&i| i as usize);
                    assert_eq!(fed, expected, "{ctx}");

                    for &(x, y, _) in &sources {
                        let mut crippled = f.world.clone();
                        crippled.set(x, y, Channel::Entities, 0);
                        assert_eq!(tp_unreachable(&crippled).0, 0.0, "{ctx} ({x},{y})");
                    }
                    let mut stage_one = f.world.clone();
                    for &(x, y, recipe) in &asm_tiles {
                        if recipe == x_item {
                            stage_one.set(x, y, Channel::Entities, 0);
                        }
                    }
                    assert_eq!(tp_unreachable(&stage_one).0, 0.0, "{ctx}");
                }
                assert!(
                    built * 20 >= seeds * 19,
                    "{kind:?} size={size}: only {built}/{seeds} built"
                );
            }
            assert_eq!(shapes.len(), 4, "{kind:?}: {shapes:?}");
        }
    }

    #[test]
    fn test_mirrored_smoke() {
        // Every build flows with no orphans through two equal rows of
        // machines, one source per ingredient; and erasing any source zeroes
        // throughput.
        for (kind, n_in) in [(LessonKind::Mirrored1In, 1), (LessonKind::Mirrored2In, 2)] {
            for size in [15usize] {
                let mut built = 0;
                for seed in 0..20u64 {
                    let Some(f) = build_factory(size, kind, seed, true) else {
                        continue;
                    };
                    built += 1;
                    let (tp, unreachable) = tp_unreachable(&f.world);
                    assert!(tp > 0.0, "{kind:?} size={size} seed={seed}");
                    assert_eq!(unreachable, 0, "{kind:?} size={size} seed={seed}");
                    let machines = count_entity(&f.world, Item::AssemblingMachine1) / 9;
                    assert!(
                        machines >= 2 && machines.is_multiple_of(2),
                        "{kind:?} size={size} seed={seed}"
                    );
                    let mut sources = 0;
                    for x in 0..f.world.width() {
                        for y in 0..f.world.height() {
                            if f.world.entity_at(x, y) == Some(Item::Source) {
                                sources += 1;
                                let mut crippled = f.world.clone();
                                crippled.set(x, y, Channel::Entities, 0);
                                assert_eq!(
                                    tp_unreachable(&crippled).0,
                                    0.0,
                                    "{kind:?} seed={seed}"
                                );
                            }
                        }
                    }
                    assert_eq!(sources, n_in, "{kind:?} size={size} seed={seed}");
                }
                assert!(built >= 18, "{kind:?} size={size}: only {built}/20 built");
            }
        }
    }

    #[test]
    fn test_factory_n_ingredients_smoke() {
        // Every build flows with no orphans; its n sources carry exactly the
        // recipe's ingredients and its sink the product; the column is packed
        // to capacity with each machine tapping both belts (plain inserters on
        // the near belt, long-handed over it to the far one); and erasing any
        // source zeroes throughput.
        for (kind, n, size, machines) in [
            (LessonKind::ReachOver3In, 3, 11usize, 3usize),
            (LessonKind::ReachOver3In, 3, 15, 4),
            (LessonKind::ReachOver4In, 4, 11, 2),
            (LessonKind::ReachOver4In, 4, 15, 4),
        ] {
            let mut built = 0;
            for seed in 0..20u64 {
                let Some(f) = build_factory(size, kind, seed, true) else {
                    continue;
                };
                built += 1;
                let (tp, unreachable) = tp_unreachable(&f.world);
                assert!(tp > 0.0, "{kind:?} size={size} seed={seed}");
                assert_eq!(unreachable, 0, "{kind:?} size={size} seed={seed}");
                assert_eq!(
                    count_entity(&f.world, Item::AssemblingMachine1),
                    9 * machines,
                    "{kind:?} size={size} seed={seed}: column not packed"
                );
                assert!(count_entity(&f.world, Item::LongHandedInserter) >= machines);
                assert!(count_entity(&f.world, Item::Inserter) >= 3 * machines);

                let mut sources: Vec<(usize, usize, Item)> = Vec::new();
                let (mut sink_item, mut recipe_item) = (None, None);
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        match f.world.entity_at(x, y) {
                            Some(Item::Source) => {
                                sources.push((x, y, f.world.item_at(x, y).unwrap()))
                            }
                            Some(Item::Sink) => sink_item = f.world.item_at(x, y),
                            Some(Item::AssemblingMachine1) => recipe_item = f.world.item_at(x, y),
                            _ => {}
                        }
                    }
                }
                let recipe = crate::types::get_recipe(recipe_item.unwrap()).unwrap();
                let mut want: Vec<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
                let mut got: Vec<Item> = sources.iter().map(|&(.., i)| i).collect();
                want.sort_by_key(|&i| i as i64);
                got.sort_by_key(|&i| i as i64);
                assert_eq!(got, want, "{kind:?} size={size} seed={seed}");
                assert_eq!(want.len(), n);
                assert_eq!(sink_item, Some(recipe.produces.first().0));

                for &(x, y, _) in &sources {
                    let mut crippled = f.world.clone();
                    crippled.set(x, y, Channel::Entities, 0);
                    assert_eq!(
                        tp_unreachable(&crippled).0,
                        0.0,
                        "{kind:?} size={size} seed={seed}: flows without the source at ({x},{y})"
                    );
                }
            }
            assert!(built >= 18, "{kind:?} size={size}: only {built}/20 built");
        }
    }

    #[test]
    fn test_factory_2_ingredients_both_sources_necessary() {
        // Erasing EITHER source zeroes throughput: with a two-ingredient
        // recipe the assemblers cannot craft from one ingredient alone, so
        // both delivery lines are throughput-necessary.
        let mut checked = 0;
        for kind in [
            LessonKind::ReachOver2In,
            LessonKind::SharedBelt2In,
            LessonKind::UgWeave2In,
        ] {
            for seed in 0..20u64 {
                let Some(f) = build_factory(11, kind, seed, true) else {
                    continue;
                };
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        if f.world.entity_at(x, y) != Some(Item::Source) {
                            continue;
                        }
                        let mut crippled = f.world.clone();
                        crippled.set(x, y, Channel::Entities, 0);
                        let (tp, _) = tp_unreachable(&crippled);
                        assert_eq!(
                            tp, 0.0,
                            "seed={seed}: factory still flows without the source at ({x},{y})"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0, "no factories built");
    }

    /// Every ingredient of `item`'s recipe either is a source or is itself
    /// craftable from the sources, recursively — i.e. `sources` really is a
    /// frontier of `item`'s ingredient tree.
    fn frontier_covers(item: Item, sources: &HashSet<Item>, index: &HashMap<Item, Recipe>) -> bool {
        match index.get(&item) {
            None => false,
            Some(r) => r
                .consumes
                .iter()
                .all(|&(ing, _)| sources.contains(&ing) || frontier_covers(ing, sources, index)),
        }
    }

    /// Some expansion chain of exactly `depth` crafting stages runs from
    /// `item` down to a source: every intermediate is craftable and the
    /// last hop lands on a source item.
    fn chain_reaches(
        item: Item,
        depth: usize,
        sources: &HashSet<Item>,
        index: &HashMap<Item, Recipe>,
    ) -> bool {
        let Some(r) = index.get(&item) else {
            return false;
        };
        r.consumes.iter().any(|&(ing, _)| {
            if depth == 1 {
                sources.contains(&ing)
            } else {
                chain_reaches(ing, depth - 1, sources, index)
            }
        })
    }

    #[test]
    fn test_recipe_tree_trial_smoke() {
        let index = trial_recipes();
        for (kind, depth) in [
            (LessonKind::TrialRecipeTreeDepth1, 1usize),
            (LessonKind::TrialRecipeTreeDepth2, 2),
            (LessonKind::TrialRecipeTreeDepth3, 3),
        ] {
            let mut built = 0;
            let mut expansion_seen = false;
            for seed in 0..50u64 {
                let Some(f) = build_factory(12, kind, seed, true) else {
                    continue;
                };
                built += 1;
                // Nothing to blank, nothing extra protected (markers are
                // protected unconditionally by the blanking code).
                assert_eq!(f.total_entities, 0, "{kind:?} seed={seed}");
                assert!(f.protected_positions.is_empty(), "{kind:?} seed={seed}");

                // The world holds ONLY markers: one sink, ≥1 sources, each on
                // the edge with a free interior working cell reached along
                // `inward` (a source faces it; a sink pulls from it).
                let check_edge_marker = |cell: Cell, inward: Direction, what: &str| {
                    assert!(
                        inward_normals(cell, 12).contains(&inward),
                        "{kind:?} seed={seed}: {what} not on the edge working inward"
                    );
                    let (dx, dy) = inward.delta();
                    let work = (cell.0 + dx, cell.1 + dy);
                    assert!(
                        in_grid(work, 12),
                        "{kind:?} seed={seed}: {what} works off-grid"
                    );
                    assert!(
                        f.world
                            .entity_at(work.0 as usize, work.1 as usize)
                            .is_none(),
                        "{kind:?} seed={seed}: {what}'s working cell occupied"
                    );
                };
                let mut sink: Option<Item> = None;
                let mut sources: Vec<Item> = Vec::new();
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        let dir = f.world.direction_at(x, y);
                        let cell = (x as i64, y as i64);
                        match f.world.entity_at(x, y) {
                            None => {}
                            Some(Item::Source) => {
                                sources.push(f.world.item_at(x, y).unwrap());
                                check_edge_marker(cell, dir, "source");
                            }
                            Some(Item::Sink) => {
                                assert!(sink.is_none(), "{kind:?} seed={seed}: two sinks");
                                sink = Some(f.world.item_at(x, y).unwrap());
                                check_edge_marker(cell, dir.opposite(), "sink");
                            }
                            Some(other) => {
                                panic!("{kind:?} seed={seed}: unexpected entity {other:?}")
                            }
                        }
                    }
                }
                let sink_item = sink.unwrap_or_else(|| panic!("{kind:?} seed={seed}: no sink"));
                assert!(!sources.is_empty(), "{kind:?} seed={seed}: no sources");
                let src_set: HashSet<Item> = sources.iter().copied().collect();
                assert_eq!(
                    src_set.len(),
                    sources.len(),
                    "{kind:?} seed={seed}: duplicate source items"
                );

                // The ceiling is one fully-fed assembler's output of the sink.
                let recipe = index
                    .get(&sink_item)
                    .unwrap_or_else(|| panic!("{kind:?} seed={seed}: sink has no recipe"));
                assert_eq!(
                    f.max_throughput,
                    recipe.produces_rate(sink_item).unwrap() * Item::AssemblingMachine1.flow_rate()
                        / recipe.crafting_time,
                    "{kind:?} seed={seed}"
                );

                // The sources are a real frontier of the sink's ingredient
                // tree, and its deepest chain hits the kind's target depth.
                assert!(
                    frontier_covers(sink_item, &src_set, &index),
                    "{kind:?} seed={seed}: sources {src_set:?} don't resolve {sink_item:?}"
                );
                assert!(
                    chain_reaches(sink_item, depth, &src_set, &index),
                    "{kind:?} seed={seed}: no depth-{depth} chain to a source"
                );
                let direct: HashSet<Item> = recipe.consumes.iter().map(|&(i, _)| i).collect();
                if depth == 1 {
                    assert_eq!(
                        src_set, direct,
                        "{kind:?} seed={seed}: depth 1 must use the direct ingredients"
                    );
                } else {
                    expansion_seen |= src_set != direct;
                }
            }
            assert!(built > 40, "{kind:?}: most seeds should build, got {built}");
            if depth >= 2 {
                assert!(expansion_seen, "{kind:?}: no seed ever expanded the tree");
            }
        }
    }

    #[test]
    fn test_recipe_tree_smoke() {
        // Every build is a recipe-tree trial of its depth with a factory in
        // it: edge markers working inward, one source per frontier item, a
        // chain of `depth` machines down to a source, and every placed
        // recipe's ingredients sourced or crafted. It flows with no orphans,
        // and erasing any source or any one recipe's machines zeroes
        // throughput. Grids of 16 and up see both one row and two.
        fn stages_deep(
            item: Item,
            crafted: &HashSet<Item>,
            index: &HashMap<Item, Recipe>,
        ) -> usize {
            let below = index[&item].consumes.iter().map(|&(i, _)| i);
            let below = below.filter(|i| crafted.contains(i));
            1 + below
                .map(|i| stages_deep(i, crafted, index))
                .max()
                .unwrap_or(0)
        }
        let index = trial_recipes();
        for (kind, depth) in [
            (LessonKind::RecipeTreeDepth2, 2usize),
            (LessonKind::RecipeTreeDepth3, 3),
            (LessonKind::RecipeTreeDepth4, 4),
        ] {
            for (size, seeds) in [(15usize, 20u64), (18, 40), (24, 20)] {
                let mut rows_seen: HashSet<usize> = HashSet::new();
                for seed in 0..seeds {
                    let ctx = format!("{kind:?} size={size} seed={seed}");
                    let f = build_factory(size, kind, seed, true)
                        .unwrap_or_else(|| panic!("{ctx}: no build"));
                    let (tp, unreachable) = tp_unreachable(&f.world);
                    assert!(tp > 0.0, "{ctx}");
                    assert_eq!(unreachable, 0, "{ctx}");

                    let mut sink = None;
                    let mut sources: Vec<(usize, usize, Item)> = Vec::new();
                    let mut machines: Vec<(usize, usize, Item)> = Vec::new();
                    for x in 0..size {
                        for y in 0..size {
                            let cell = (x as i64, y as i64);
                            let dir = f.world.direction_at(x, y);
                            let inward = inward_normals(cell, size as i64);
                            let item = f.world.item_at(x, y);
                            match f.world.entity_at(x, y) {
                                Some(Item::Source) => {
                                    assert!(inward.contains(&dir), "{ctx}");
                                    sources.push((x, y, item.unwrap()));
                                }
                                Some(Item::Sink) => {
                                    assert!(inward.contains(&dir.opposite()), "{ctx}");
                                    sink = item;
                                }
                                Some(Item::AssemblingMachine1) => {
                                    machines.push((x, y, item.unwrap()));
                                }
                                _ => {}
                            }
                        }
                    }
                    let sink = sink.unwrap();
                    let fed: HashSet<Item> = sources.iter().map(|s| s.2).collect();
                    let crafted: HashSet<Item> = machines.iter().map(|m| m.2).collect();
                    assert_eq!(fed.len(), sources.len(), "{ctx}");
                    assert!(frontier_covers(sink, &fed, &index), "{ctx}");
                    assert!(chain_reaches(sink, depth, &fed, &index), "{ctx}");
                    assert!(stages_deep(sink, &crafted, &index) >= depth, "{ctx}");
                    for &item in &crafted {
                        let mut needs = index[&item].consumes.iter().map(|&(i, _)| i);
                        assert!(
                            needs.all(|i| fed.contains(&i) || crafted.contains(&i)),
                            "{ctx}"
                        );
                    }

                    for &(x, y, _) in &sources {
                        let mut without = f.world.clone();
                        without.set(x, y, Channel::Entities, 0);
                        assert_eq!(tp_unreachable(&without).0, 0.0, "{ctx} ({x},{y})");
                    }
                    for &item in &crafted {
                        let mut without = f.world.clone();
                        for &(x, y, _) in machines.iter().filter(|m| m.2 == item) {
                            without.set(x, y, Channel::Entities, 0);
                        }
                        assert_eq!(tp_unreachable(&without).0, 0.0, "{ctx} {item:?}");
                    }

                    let xs: HashSet<usize> = machines.iter().map(|m| m.0).collect();
                    let ys: HashSet<usize> = machines.iter().map(|m| m.1).collect();
                    rows_seen.insert(xs.len().min(ys.len()) / 3);
                }
                let expected: &[usize] = if size < 16 { &[1] } else { &[1, 2] };
                assert_eq!(
                    rows_seen,
                    expected.iter().copied().collect(),
                    "{kind:?} {size}"
                );
            }
        }
    }

    #[test]
    fn test_two_products_trial_smoke() {
        // Markers only: two sinks of different items, neither an ingredient
        // of the other, and exactly one source per distinct ingredient of
        // either; the ceiling scores both sinks at one assembler's rate; and
        // across seeds some pairs share an ingredient and some don't.
        let index = trial_recipes();
        let mut sharing = 0;
        for seed in 0..50u64 {
            let f = build_factory(18, LessonKind::TrialTwoProducts, seed, true)
                .unwrap_or_else(|| panic!("seed={seed}: no build"));
            assert_eq!(f.total_entities, 0, "seed={seed}");
            let (mut sinks, mut sources) = (Vec::new(), Vec::new());
            for x in 0..18 {
                for y in 0..18 {
                    match f.world.entity_at(x, y) {
                        None => {}
                        Some(Item::Source) => sources.push(f.world.item_at(x, y).unwrap()),
                        Some(Item::Sink) => sinks.push(f.world.item_at(x, y).unwrap()),
                        Some(other) => panic!("seed={seed}: unexpected entity {other:?}"),
                    }
                }
            }
            assert_eq!(sinks.len(), 2, "seed={seed}");
            assert_ne!(sinks[0], sinks[1], "seed={seed}");
            let ingredients: Vec<Item> = sinks
                .iter()
                .flat_map(|s| index[s].consumes.iter().map(|&(i, _)| i))
                .collect();
            let wanted: HashSet<Item> = ingredients.iter().copied().collect();
            sharing += usize::from(wanted.len() < ingredients.len());
            assert_eq!(sources.len(), wanted.len(), "seed={seed}");
            assert_eq!(
                sources.into_iter().collect::<HashSet<_>>(),
                wanted,
                "seed={seed}"
            );
            assert!(sinks.iter().all(|s| !wanted.contains(s)), "seed={seed}");
            let rates: Vec<f64> = sinks
                .iter()
                .map(|&s| {
                    index[&s].produces_rate(s).unwrap() * Item::AssemblingMachine1.flow_rate()
                        / index[&s].crafting_time
                })
                .collect();
            assert_eq!(
                f.max_throughput,
                power_mean(&rates, FACTORY_SCORE_P),
                "seed={seed}"
            );
        }
        assert!((20..50).contains(&sharing), "{sharing}/50 pairs share");
    }

    #[test]
    fn test_delta_to_dir_roundtrip() {
        for d in DIRS {
            let (dx, dy) = d.delta();
            assert_eq!(delta_to_dir(dx, dy), Some(d));
        }
        assert_eq!(delta_to_dir(2, 0), None);
    }

    fn count_entity(world: &World, item: Item) -> usize {
        let mut n = 0;
        for x in 0..world.width() {
            for y in 0..world.height() {
                if world.get(x, y, Channel::Entities) == item as i64 {
                    n += 1;
                }
            }
        }
        n
    }

    fn wall(col: i64, size: i64) -> HashSet<Cell> {
        (0..size).map(|y| (col, y)).collect()
    }

    /// Build a CROSS_UNDER_BELT factory, panicking on the rare reject.
    fn build_cub(size: usize, seed: u64) -> BuiltFactory {
        build_factory(size, LessonKind::CrossUnderBelt, seed, true)
            .unwrap_or_else(|| panic!("seed={seed} failed to build"))
    }

    /// Throughput score and orphan-tile count of a placed world.
    fn tp_unreachable(world: &World) -> (f64, usize) {
        let (deliveries, unreachable) = calc_throughput(&build_graph(world));
        (factory_score(&deliveries), unreachable)
    }

    /// The obstruction (its source/sink + belt cut) is `protected_positions`;
    /// the crossing's source/sink are everything else.
    struct Layout {
        ug_downs: Vec<Cell>,
        ug_ups: Vec<Cell>,
        flow_dir: Option<Direction>,
        obstruction: HashSet<Cell>,
        obs_source: Cell,
        obs_sink: Cell,
        cross_source: Cell,
        cross_sink: Cell,
    }

    fn layout(f: &BuiltFactory) -> Layout {
        let w = &f.world;
        let obstruction: HashSet<Cell> = f
            .protected_positions
            .iter()
            .map(|&(x, y)| (x as i64, y as i64))
            .collect();
        let (mut sources, mut sinks) = (Vec::new(), Vec::new());
        let (mut ug_downs, mut ug_ups) = (Vec::new(), Vec::new());
        for x in 0..w.width() {
            for y in 0..w.height() {
                let cell = (x as i64, y as i64);
                match w.get(x, y, Channel::Entities) {
                    e if e == Item::Source as i64 => sources.push(cell),
                    e if e == Item::Sink as i64 => sinks.push(cell),
                    e if e == Item::UndergroundBelt as i64 => {
                        match Misc::from_i64(w.get(x, y, Channel::Misc)) {
                            Misc::UndergroundDown => ug_downs.push(cell),
                            Misc::UndergroundUp => ug_ups.push(cell),
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        let flow_dir = ug_downs
            .first()
            .map(|&(x, y)| Direction::from_i64(w.get(x as usize, y as usize, Channel::Direction)));
        let find = |v: &[Cell], inside: bool| {
            *v.iter()
                .find(|c| obstruction.contains(c) == inside)
                .expect("expected one obstruction and one crossing endpoint")
        };
        Layout {
            obs_source: find(&sources, true),
            cross_source: find(&sources, false),
            obs_sink: find(&sinks, true),
            cross_sink: find(&sinks, false),
            ug_downs,
            ug_ups,
            flow_dir,
            obstruction,
        }
    }

    #[test]
    fn test_cross_under_belt_smoke() {
        let belt_flow = Item::TransportBelt.flow_rate();
        let mut built = 0;
        for seed in 0..60u64 {
            let f = match build_factory(12, LessonKind::CrossUnderBelt, seed, true) {
                Some(f) => f,
                None => continue,
            };
            built += 1;
            let (tp, unreachable) = tp_unreachable(&f.world);
            // Both lines deliver at full belt speed; nothing is orphaned.
            assert!(tp >= belt_flow - 1e-6, "seed={seed} tp={tp}");
            assert_eq!(unreachable, 0, "seed={seed} has orphan tiles");
            // One source/sink pair for the obstruction, one for the crossing.
            assert_eq!(count_entity(&f.world, Item::Source), 2, "seed={seed}");
            assert_eq!(count_entity(&f.world, Item::Sink), 2, "seed={seed}");
            // The crossing tunnels under the cut, so a UG pair is present.
            let ug = count_entity(&f.world, Item::UndergroundBelt);
            assert!(ug >= 2 && ug.is_multiple_of(2), "seed={seed} ug={ug}");
        }
        assert!(built > 50, "most seeds should build, got {built}");
    }

    #[test]
    fn test_cross_under_belt_two_distinct_items() {
        // The obstruction and crossing carry different items (independent flows).
        for seed in 0..30u64 {
            let f = match build_factory(12, LessonKind::CrossUnderBelt, seed, true) {
                Some(f) => f,
                None => continue,
            };
            let mut src_items = Vec::new();
            for x in 0..f.world.width() {
                for y in 0..f.world.height() {
                    if f.world.get(x, y, Channel::Entities) == Item::Source as i64 {
                        src_items.push(f.world.get(x, y, Channel::Items));
                    }
                }
            }
            assert_eq!(src_items.len(), 2);
            assert_ne!(src_items[0], src_items[1], "seed={seed}");
        }
    }

    #[test]
    fn test_ug_router_open_space_stays_on_surface() {
        // Nothing blocked → a tunnel is never cheaper than walking.
        let path = find_belt_path(
            (1, 4),
            (7, 4),
            Direction::East,
            9,
            &HashSet::new(),
            Underground::On(None),
        )
        .unwrap();
        assert!(path.iter().all(|&(_, _, _, m)| m == Misc::None));
    }

    #[test]
    fn test_shortest_n_caps_and_enumerates() {
        // (0,1) → (2,1) facing East with (1,1) blocked: the detours over and
        // under the block are the only shortest, fewest-turn routes, so a cap
        // above 2 returns exactly those 2.
        let free = HashSet::new();
        let block: HashSet<Cell> = [(1, 1)].into_iter().collect();
        let routes = |cap: usize| {
            let cap = Routes::First(NonZeroUsize::new(cap).unwrap());
            find_belt_paths(
                (0, 1),
                (2, 1),
                Direction::East,
                3,
                &block,
                Underground::Off,
                cap,
                &free,
            )
        };
        let all = routes(50);
        assert_eq!(all.len(), 2);
        for p in &all {
            assert_eq!(p.len(), 5);
            assert!(p.iter().all(|&(_, _, _, m)| m == Misc::None));
            assert_eq!(
                p.last().map(|&(x, y, d, _)| (x, y, d)),
                Some((2, 1, Direction::East))
            );
        }
        // A positive cap returns exactly that many; 1 matches `find_belt_path`.
        assert_eq!(routes(1).len(), 1);
        // Unreachable target → no routes, whatever the cap.
        let blocked = wall(1, 5);
        assert!(find_belt_paths(
            (0, 0),
            (2, 2),
            Direction::East,
            5,
            &blocked,
            Underground::Off,
            Routes::First(NonZeroUsize::new(50).unwrap()),
            &free,
        )
        .is_empty());
    }

    #[test]
    fn test_sampled_route_is_cheap_and_varied() {
        // Corner to corner of a 20x20 grid there are C(38,19) ~ 1.7e10 shortest
        // routes — enumerating them to pick one is what OOM-killed the
        // generator. The fewest-turn one is the single L whose last leg runs
        // the way the end faces; where routes do tie, sampling visits them all.
        let free = HashSet::new();
        let mut rng = Rng::seeded(0);
        let paths = find_belt_paths(
            (0, 0),
            (19, 19),
            Direction::East,
            20,
            &free,
            Underground::Off,
            Routes::Sampled(&mut rng),
            &free,
        );
        let want: Vec<Cell> = (0..20)
            .map(|y| (0, y))
            .chain((1..20).map(|x| (x, 19)))
            .collect();
        assert_eq!(belt_cells(&paths[0]), want);

        let block: HashSet<Cell> = [(1, 1)].into_iter().collect();
        let mut seen: HashSet<Vec<Cell>> = HashSet::new();
        for seed in 0..20u64 {
            let mut rng = Rng::seeded(seed);
            let paths = find_belt_paths(
                (0, 1),
                (2, 1),
                Direction::East,
                3,
                &block,
                Underground::Off,
                Routes::Sampled(&mut rng),
                &free,
            );
            seen.insert(belt_cells(&paths[0]));
        }
        assert_eq!(seen.len(), 2, "sampling collapsed onto one route");
    }

    #[test]
    fn test_routes_ignore_the_previous_search() {
        // The router keeps its tables between calls; a search on a bigger
        // grid in between must not leak into the next route.
        let free = HashSet::new();
        let block: HashSet<Cell> = [(1, 1)].into_iter().collect();
        let routes = || {
            let cap = Routes::First(NonZeroUsize::new(50).unwrap());
            find_belt_paths(
                (0, 1),
                (2, 1),
                Direction::East,
                3,
                &block,
                Underground::Off,
                cap,
                &free,
            )
        };
        let before = routes();
        let mut rng = Rng::seeded(0);
        find_belt_paths(
            (0, 0),
            (19, 19),
            Direction::East,
            20,
            &free,
            Underground::On(None),
            Routes::Sampled(&mut rng),
            &free,
        );
        assert_eq!(routes(), before);
    }

    #[test]
    fn test_move_one_item_stays_cheap_on_a_large_grid() {
        // Regression: `build_move_one_item` used to enumerate every shortest
        // route, which at size 20 exhausted memory within ~100 seeds.
        for seed in 0..100u64 {
            build_factory(20, LessonKind::MoveOneItem, seed, true);
        }
    }

    #[test]
    fn test_ug_router_tunnels_under_a_wall() {
        let w = wall(4, 9);
        // Plain BFS can't cross a full-height wall.
        assert!(find_belt_path((1, 4), (7, 4), Direction::East, 9, &w, Underground::Off).is_none());
        // The UG-aware router tunnels under it with one entrance/exit pair.
        let path = find_belt_path(
            (1, 4),
            (7, 4),
            Direction::East,
            9,
            &w,
            Underground::On(None),
        )
        .unwrap();
        let downs: Vec<_> = path
            .iter()
            .filter(|&&(_, _, _, m)| m == Misc::UndergroundDown)
            .collect();
        let ups: Vec<_> = path
            .iter()
            .filter(|&&(_, _, _, m)| m == Misc::UndergroundUp)
            .collect();
        assert_eq!(downs.len(), 1);
        assert_eq!(ups.len(), 1);
    }

    #[test]
    fn test_ug_router_minimal_span_hugs_the_wall() {
        let w = wall(4, 9);
        let path = find_belt_path(
            (1, 4),
            (8, 4),
            Direction::East,
            9,
            &w,
            Underground::On(None),
        )
        .unwrap();
        let down = path
            .iter()
            .find(|&&(_, _, _, m)| m == Misc::UndergroundDown)
            .unwrap();
        let up = path
            .iter()
            .find(|&&(_, _, _, m)| m == Misc::UndergroundUp)
            .unwrap();
        // Entrance just before the wall, exit just after; both face the flow.
        assert_eq!((down.0, down.1, down.2), (3, 4, Direction::East));
        assert_eq!((up.0, up.1, up.2), (5, 4, Direction::East));
    }

    #[test]
    fn test_ug_router_start_can_be_entrance() {
        // start_dir given (source feeds `start` head-on) + a wall right after
        // start → the entrance sits on `start` itself (source → UG_DOWN).
        let w = wall(2, 9);
        let path = find_belt_path(
            (1, 4),
            (5, 4),
            Direction::East,
            9,
            &w,
            Underground::On(Some(Direction::East)),
        )
        .unwrap();
        assert_eq!(path[0], (1, 4, Direction::East, Misc::UndergroundDown));
    }

    #[test]
    fn test_ug_router_surfaces_into_sink() {
        // Wall right before `end` → the exit lands on `end` (UG_UP → sink).
        let w = wall(6, 9);
        let path = find_belt_path(
            (1, 4),
            (7, 4),
            Direction::East,
            9,
            &w,
            Underground::On(None),
        )
        .unwrap();
        assert_eq!(
            *path.last().unwrap(),
            (7, 4, Direction::East, Misc::UndergroundUp)
        );
    }

    #[test]
    fn test_ug_router_never_reuses_a_tile() {
        // A wall with a gap at y==0 (a go-around exists) across several start
        // facings: whatever the router returns, every tile is distinct.
        let w: HashSet<Cell> = (1..9).map(|y| (4, y)).collect();
        for sd in [None, Some(Direction::North), Some(Direction::East)] {
            if let Some(path) =
                find_belt_path((1, 4), (7, 4), Direction::East, 9, &w, Underground::On(sd))
            {
                let mut seen = HashSet::new();
                for &(x, y, _, _) in &path {
                    assert!(seen.insert((x, y)), "tile reused with start_dir={sd:?}");
                }
            }
        }
    }

    #[test]
    fn test_cross_deterministic() {
        // Same seed → byte-identical world.
        for seed in 0..5u64 {
            let (a, b) = (build_cub(12, seed), build_cub(12, seed));
            for x in 0..a.world.width() {
                for y in 0..a.world.height() {
                    for ch in [
                        Channel::Entities,
                        Channel::Direction,
                        Channel::Items,
                        Channel::Misc,
                    ] {
                        assert_eq!(a.world.get(x, y, ch), b.world.get(x, y, ch), "seed={seed}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_cross_obstruction_is_connected_cut_between_opposite_edges() {
        for seed in 0..40u64 {
            let info = layout(&build_cub(8, seed));
            assert!(info.obstruction.contains(&info.obs_source));
            assert!(info.obstruction.contains(&info.obs_sink));
            // Spans one axis edge-to-edge.
            let span_x = {
                let xs: HashSet<i64> = [info.obs_source.0, info.obs_sink.0].into();
                xs == HashSet::from([0, 7])
            };
            let span_y = {
                let ys: HashSet<i64> = [info.obs_source.1, info.obs_sink.1].into();
                ys == HashSet::from([0, 7])
            };
            assert!(span_x || span_y, "seed={seed}: not edge-to-edge");
            let coord = |c: &Cell| if span_x { c.0 } else { c.1 };
            assert_eq!(info.obstruction.iter().map(coord).min(), Some(0));
            assert_eq!(info.obstruction.iter().map(coord).max(), Some(7));
            // 4-connected.
            let start = *info.obstruction.iter().next().unwrap();
            let mut seen = HashSet::from([start]);
            let mut stack = vec![start];
            while let Some((x, y)) = stack.pop() {
                for (dx, dy) in BFS_DELTAS {
                    let n = (x + dx, y + dy);
                    if info.obstruction.contains(&n) && seen.insert(n) {
                        stack.push(n);
                    }
                }
            }
            assert_eq!(seen, info.obstruction, "seed={seed}: cut not 4-connected");
        }
    }

    #[test]
    fn test_cross_obstruction_endpoints_are_random_and_winding() {
        let mut endpoints: HashSet<Cell> = HashSet::new();
        let mut winding = 0;
        for seed in 0..60u64 {
            let info = layout(&build_cub(10, seed));
            endpoints.insert(info.obs_source);
            endpoints.insert(info.obs_sink);
            let xs: HashSet<i64> = info.obstruction.iter().map(|c| c.0).collect();
            let ys: HashSet<i64> = info.obstruction.iter().map(|c| c.1).collect();
            if xs.len() > 1 && ys.len() > 1 {
                winding += 1;
            }
        }
        assert!(endpoints.len() > 6, "obstruction endpoints look fixed");
        assert!(winding > 0, "no winding obstruction across 60 seeds");
    }

    #[test]
    fn test_cross_no_source_adjacent_to_sink() {
        for seed in 0..40u64 {
            let info = layout(&build_cub(8, seed));
            for s in [info.obs_source, info.cross_source] {
                for k in [info.obs_sink, info.cross_sink] {
                    assert_ne!((s.0 - k.0).abs() + (s.1 - k.1).abs(), 1, "seed={seed}");
                }
            }
        }
    }

    #[test]
    fn test_cross_underground_straddles_obstruction() {
        for seed in 0..40u64 {
            let info = layout(&build_cub(8, seed));
            let (ddx, ddy) = info.flow_dir.unwrap().delta();
            for &(dx, dy) in &info.ug_downs {
                let mut between = Vec::new();
                for step in 1..6 {
                    let cell = (dx + ddx * step, dy + ddy * step);
                    if info.ug_ups.contains(&cell) {
                        assert!(
                            between.iter().any(|c| info.obstruction.contains(c)),
                            "seed={seed}: tunnel skips the obstruction"
                        );
                        break;
                    }
                    between.push(cell);
                }
            }
        }
    }

    #[test]
    fn test_cross_endpoints_clear_of_obstruction() {
        for seed in 0..40u64 {
            let info = layout(&build_cub(8, seed));
            for c in [info.cross_source, info.cross_sink] {
                let gap = info
                    .obstruction
                    .iter()
                    .map(|o| (c.0 - o.0).abs() + (c.1 - o.1).abs())
                    .min()
                    .unwrap();
                assert!(
                    gap >= 2,
                    "seed={seed}: endpoint {c:?} hugs the cut (gap {gap})"
                );
            }
        }
    }

    #[test]
    fn test_cross_endpoints_can_be_interior() {
        let mut interior = 0;
        for seed in 0..60u64 {
            let info = layout(&build_cub(12, seed));
            let on_edge = |c: &Cell| c.0 == 0 || c.0 == 11 || c.1 == 0 || c.1 == 11;
            interior += [info.cross_source, info.cross_sink]
                .iter()
                .filter(|c| !on_edge(c))
                .count();
        }
        assert!(interior > 0, "crossing endpoints are always on the edge");
    }

    #[test]
    fn test_cross_all_flow_directions_appear() {
        let mut seen: HashSet<Direction> = HashSet::new();
        for seed in 0..200u64 {
            if let Some(d) = layout(&build_cub(8, seed)).flow_dir {
                seen.insert(d);
            }
            if seen.len() == 4 {
                break;
            }
        }
        assert_eq!(seen.len(), 4, "only saw {seen:?}");
    }

    #[test]
    fn test_cross_delivers_with_obstruction_removed() {
        // The crossing is self-sufficient: clear the protected obstruction and
        // it still delivers.
        for seed in 0..30u64 {
            let f = build_cub(8, seed);
            let mut world = f.world.clone();
            for &(x, y) in &f.protected_positions {
                // Empty == channel value 0 (no `Item::Empty` variant exists).
                world.set(x, y, Channel::Entities, 0);
                world.set(x, y, Channel::Direction, Direction::None as i64);
                world.set(x, y, Channel::Items, 0);
                world.set(x, y, Channel::Misc, Misc::None as i64);
            }
            assert!(tp_unreachable(&world).0 > 0.0, "seed={seed}");
        }
    }

    #[test]
    fn test_sideloaded_merge_requires_both_arms() {
        // The point of SPLITTER_MERGE_SIDELOADED over the old SPLITTER_MERGE:
        // both source arms are throughput-necessary. A full build saturates the
        // single sink (15), the two decoys are the only orphans, and blanking
        // either source collapses the sink well below full (the old merge would
        // stay at 15 — one source alone saturated it).
        let mut built = 0;
        for seed in 0..60u64 {
            let Some(f) = build_factory(12, LessonKind::SplitterMergeSideloaded, seed, true) else {
                continue;
            };
            built += 1;
            let (dels, unreach) = calc_throughput(&build_graph(&f.world));
            assert!(factory_score(&dels) > 14.9, "seed={seed}: full merge < 15");
            assert_eq!(unreach, 2, "seed={seed}: only the 2 decoys may be orphans");
            assert_eq!(
                f.protected_positions.len(),
                2,
                "seed={seed}: 2 protected decoys"
            );

            for &(sx, sy) in f.protected_positions.iter() {
                assert_eq!(
                    f.world.entity_at(sx, sy),
                    Some(Item::TransportBelt),
                    "seed={seed}: protected decoy must be a belt"
                );
            }

            // Blank each source in turn → sink must fall below full.
            let source_cells: Vec<(usize, usize)> = (0..f.world.width())
                .flat_map(|x| (0..f.world.height()).map(move |y| (x, y)))
                .filter(|&(x, y)| f.world.entity_at(x, y) == Some(Item::Source))
                .collect();
            assert_eq!(source_cells.len(), 2, "seed={seed}: expected 2 sources");
            for &(x, y) in &source_cells {
                let mut w2 = f.world.clone();
                w2.set(x, y, Channel::Entities, Item::TransportBelt as i64);
                let (d2, _) = calc_throughput(&build_graph(&w2));
                assert!(
                    factory_score(&d2) < 14.0,
                    "seed={seed}: one-arm build scored {} — a single source saturated the sink",
                    factory_score(&d2)
                );
            }
        }
        assert!(
            built > 40,
            "only {built} sideloaded merges built across 60 seeds"
        );
    }

    /// Belt tiles between the splitter and the sink: BFS over occupied tiles
    /// from the sink to the nearest splitter tile, less the sink's own step.
    fn splitter_sink_gap(world: &World) -> Option<usize> {
        use std::collections::VecDeque;
        let (w, h) = (world.width(), world.height());
        let sink = (0..w)
            .flat_map(|x| (0..h).map(move |y| (x, y)))
            .find(|&(x, y)| world.entity_at(x, y) == Some(Item::Sink))?;
        let mut seen: HashSet<(usize, usize)> = HashSet::from([sink]);
        let mut q: VecDeque<((usize, usize), usize)> = VecDeque::from([(sink, 0)]);
        while let Some(((x, y), d)) = q.pop_front() {
            if world.entity_at(x, y) == Some(Item::Splitter) {
                return Some(d.saturating_sub(1));
            }
            for (dx, dy) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x as i64 + dx, y as i64 + dy);
                if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                    let c = (nx as usize, ny as usize);
                    if !seen.contains(&c) && world.entity_at(c.0, c.1).is_some() {
                        seen.insert(c);
                        q.push_back((c, d + 1));
                    }
                }
            }
        }
        None
    }

    #[test]
    fn test_sideloaded_merge_sink_not_always_adjacent() {
        // The splitter output is wired to a semi-arbitrary sink, so the sink is
        // not rigidly one belt from the splitter — across seeds it is sometimes
        // two or more belts away.
        let (mut built, mut far) = (0, 0);
        for seed in 0..60u64 {
            let Some(f) = build_factory(12, LessonKind::SplitterMergeSideloaded, seed, true) else {
                continue;
            };
            built += 1;
            if splitter_sink_gap(&f.world).is_some_and(|g| g >= 2) {
                far += 1;
            }
        }
        assert!(built > 40, "only {built} builds");
        assert!(
            far > 0,
            "splitter was always ≤1 belt from the sink across {built} builds"
        );
    }

    #[test]
    fn test_sideloaded_merge_uses_both_splitter_outputs() {
        // Exactly one splitter output tile is belted (the other stays clear):
        // the one that reaches the sink in fewer belts. As the sink moves, both
        // tiles get used across seeds.
        let (mut tile0, mut tile1) = (0u32, 0u32);
        for seed in 0..80u64 {
            let Some(f) = build_factory(12, LessonKind::SplitterMergeSideloaded, seed, true) else {
                continue;
            };
            let w = &f.world;
            let mut spl: Vec<(usize, usize)> = (0..w.width())
                .flat_map(|x| (0..w.height()).map(move |y| (x, y)))
                .filter(|&(x, y)| w.entity_at(x, y) == Some(Item::Splitter))
                .collect();
            spl.sort();
            assert_eq!(spl.len(), 2, "seed={seed}");
            let (dx, dy) = w.direction_at(spl[0].0, spl[0].1).delta();
            let belted: Vec<usize> = spl
                .iter()
                .enumerate()
                .filter(|(_, &(x, y))| {
                    let (ox, oy) = (x as i64 + dx, y as i64 + dy);
                    ox >= 0
                        && oy >= 0
                        && (ox as usize) < w.width()
                        && (oy as usize) < w.height()
                        && matches!(
                            w.entity_at(ox as usize, oy as usize),
                            Some(Item::TransportBelt)
                        )
                })
                .map(|(i, _)| i)
                .collect();
            assert_eq!(
                belted.len(),
                1,
                "seed={seed}: exactly one splitter output tile should carry a belt"
            );
            if belted[0] == 0 {
                tile0 += 1;
            } else {
                tile1 += 1;
            }
        }
        assert!(
            tile0 > 0 && tile1 > 0,
            "output side not randomized: tile0={tile0} tile1={tile1}"
        );
    }

    #[test]
    fn test_no_orphan_tiles_every_lesson() {
        // No lesson's solved factory may contain orphan tiles (unreachable ==
        // 0), except lessons that opt in via `allows_orphans` — there every
        // orphan must be an intentional protected tile (e.g. a side-load
        // decoy) or a source whose item no sink takes, so the orphan count
        // equals their count.
        for &kind in all_lesson_kinds() {
            // A trial's built world is only the unconnected markers — every
            // marker is off any source→sink path until the agent builds.
            if kind.is_trial() {
                continue;
            }
            let mut checked = 0;
            for seed in 0..20u64 {
                let Some(f) = build_factory(15, kind, seed, true) else {
                    continue;
                };
                checked += 1;
                let (_, unreachable) = tp_unreachable(&f.world);
                let allowed = if kind.allows_orphans() {
                    f.protected_positions.len() + unmatched_sources(&f.world)
                } else {
                    0
                };
                assert_eq!(
                    unreachable,
                    allowed,
                    "{} seed={seed}: {unreachable} orphans, expected {allowed}",
                    kind.name()
                );
            }
            assert!(checked > 0, "no {} factories built", kind.name());
        }
    }

    #[test]
    fn test_every_lesson_powers_every_entity() {
        for &kind in all_lesson_kinds() {
            for seed in 0..20u64 {
                let Some(f) = build_factory(15, kind, seed, true) else {
                    continue;
                };
                let power = PowerMap::of(&f.world);
                let anchor_of = unit_anchors(&f.world);
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        let channel = f.world.get(x, y, Channel::Power) != 0;
                        assert_eq!(channel, power.tile(x, y), "{} seed={seed}", kind.name());
                        let consumer = f.world.entity_at(x, y).is_some_and(Item::needs_power);
                        if consumer && !anchor_of.contains_key(&(x, y)) {
                            assert!(
                                power.powers(&f.world, x, y),
                                "{} seed={seed} ({x},{y})",
                                kind.name()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_place_poles_relays_power_inward() {
        // Too far from every edge for one medium pole to reach off the map.
        let mut w = World::empty(40, 40);
        w.place(20, 20, Item::Inserter, Direction::East, None);
        let poles = place_poles(&mut w).unwrap();
        assert!(poles > 1);
        assert!(PowerMap::of(&w).powers(&w, 20, 20));
    }

    /// Sources whose item no sink takes.
    fn unmatched_sources(world: &World) -> usize {
        let markers = |kind: Item| -> Vec<Option<Item>> {
            (0..world.width())
                .flat_map(|x| (0..world.height()).map(move |y| (x, y)))
                .filter(|&(x, y)| world.entity_at(x, y) == Some(kind))
                .map(|(x, y)| world.item_at(x, y))
                .collect()
        };
        let sink_items = markers(Item::Sink);
        markers(Item::Source)
            .iter()
            .filter(|item| !sink_items.contains(item))
            .count()
    }

    #[test]
    fn test_route_belts_smoke() {
        // Belts only: 1–8 sources and sinks, every sink's item has a source,
        // and across seeds both splitters and tunnels appear, as do small and
        // large route counts, and unmatched sources off the bus. A bus lines
        // its sources up side by side facing one way, and its sinks likewise.
        for (kind, bus) in [
            (LessonKind::RouteBelts, false),
            (LessonKind::RouteBeltsBus, true),
        ] {
            let (mut splitters, mut tunnels, mut unmatched) = (0, 0, 0);
            let mut sink_counts: HashSet<usize> = HashSet::new();
            for seed in 0..60u64 {
                let f = build_factory(15, kind, seed, true)
                    .unwrap_or_else(|| panic!("{kind:?} seed={seed}: not built"));
                let w = &f.world;
                let mut lines: HashMap<Item, Vec<(Cell, Direction)>> = HashMap::new();
                for x in 0..w.width() {
                    for y in 0..w.height() {
                        let Some(e) = w.entity_at(x, y) else { continue };
                        assert!(
                            matches!(
                                e,
                                Item::TransportBelt
                                    | Item::UndergroundBelt
                                    | Item::Splitter
                                    | Item::Source
                                    | Item::Sink
                            ),
                            "{kind:?} seed={seed}: {e:?} placed"
                        );
                        splitters += usize::from(e == Item::Splitter);
                        tunnels += usize::from(e == Item::UndergroundBelt);
                        if matches!(e, Item::Source | Item::Sink) {
                            let cell = (x as i64, y as i64);
                            lines
                                .entry(e)
                                .or_default()
                                .push((cell, w.direction_at(x, y)));
                        }
                    }
                }
                for (e, markers) in &lines {
                    assert!((1..=ROUTE_MAX_MARKERS).contains(&markers.len()));
                    if !bus {
                        continue;
                    }
                    let dir = markers[0].1;
                    assert!(markers.iter().all(|m| m.1 == dir), "{kind:?} seed={seed}");
                    // Markers are collected x-outer/y-inner, so a line across
                    // the facing comes out in order, one tile apart.
                    let (ax, ay) = rotate_dir_cw(dir).delta();
                    assert!(
                        markers.windows(2).all(|p| {
                            manhattan(p[0].0, p[1].0) == 1
                                && (p[1].0 .0 - p[0].0 .0).abs() == ax.abs()
                                && (p[1].0 .1 - p[0].0 .1).abs() == ay.abs()
                        }),
                        "{kind:?} seed={seed}: {e:?} not one line: {markers:?}"
                    );
                }
                let n_sinks = lines[&Item::Sink].len();
                sink_counts.insert(n_sinks);
                let n_unmatched = unmatched_sources(w);
                unmatched += n_unmatched;
                // No merges: every matched source feeds at least one sink.
                assert!(lines[&Item::Source].len() - n_unmatched <= n_sinks);
                assert!(world_throughput(w) > 0.0);
            }
            assert!(splitters > 0 && tunnels > 0, "{kind:?}");
            assert_eq!(unmatched > 0, !bus, "{kind:?}");
            assert!(
                sink_counts.contains(&1) && sink_counts.iter().any(|&n| n >= 6),
                "{kind:?}: sink counts {sink_counts:?}"
            );
        }
    }

    #[test]
    fn test_hug_picks_the_shortest_route_beside_laid_belts() {
        // A belt row along y = 3 makes y = 2 the hugging lane: of the many
        // shortest (0, 0) → (5, 2) routes, every sample drops straight to it,
        // and the discount never buys a detour.
        let free = HashSet::new();
        let hug: HashSet<Cell> = (0..10).map(|x| (x, 3)).collect();
        let want: Vec<Cell> = [(0, 0), (0, 1)]
            .into_iter()
            .chain((0..=5).map(|x| (x, 2)))
            .collect();
        for seed in 0..20u64 {
            let mut rng = Rng::seeded(seed);
            let route = find_belt_paths(
                (0, 0),
                (5, 2),
                Direction::East,
                10,
                &free,
                Underground::Off,
                Routes::Sampled(&mut rng),
                &hug,
            );
            assert_eq!(belt_cells(&route[0]), want, "seed={seed}");
        }
    }

    #[test]
    fn test_max_throughput_is_the_solved_rate_every_lesson() {
        // Every lesson normalizes by its own reference's simulated rate, so
        // rebuilding the reference scores exactly 1.
        for &kind in all_lesson_kinds() {
            if kind.is_trial() {
                continue;
            }
            for seed in 0..10u64 {
                let Some(f) = build_factory(15, kind, seed, true) else {
                    continue;
                };
                assert_eq!(
                    f.max_throughput,
                    world_throughput(&f.world),
                    "{} seed={seed}",
                    kind.name()
                );
            }
        }
    }

    #[test]
    fn test_splitter_lessons_leave_splitter_removable() {
        // The splitter must be removable (never a protected position) so the
        // policy can learn to place it; the built factory still contains it.
        // SPLITTER_MERGE_SIDELOADED does protect its decoy belts, but never the
        // splitter itself.
        for &kind in &[
            LessonKind::SplitterSplit,
            LessonKind::SplitterMergeSideloaded,
        ] {
            let mut checked = 0;
            for seed in 0..20u64 {
                let Some(f) = build_factory(12, kind, seed, true) else {
                    continue;
                };
                checked += 1;
                let protected: HashSet<(usize, usize)> =
                    f.protected_positions.iter().copied().collect();
                let mut splitter_tiles = 0;
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        if f.world.entity_at(x, y) == Some(Item::Splitter) {
                            splitter_tiles += 1;
                            assert!(
                                !protected.contains(&(x, y)),
                                "{} seed={seed}: splitter tile ({x},{y}) must be removable",
                                kind.name()
                            );
                        }
                    }
                }
                assert_eq!(
                    splitter_tiles,
                    2,
                    "{} seed={seed}: expected splitter",
                    kind.name()
                );
            }
            assert!(checked > 0, "no {} factories built", kind.name());
        }
    }

    #[test]
    fn test_splitter_y_roles() {
        // SPLITTER_SPLIT is 1 source → 2 sinks through the splitter;
        // SPLITTER_MERGE_SIDELOADED is 2 sources → 1 sink. Both build with
        // positive throughput across seeds.
        for &(kind, want_sources, want_sinks) in &[
            (LessonKind::SplitterSplit, 1, 2),
            (LessonKind::SplitterMergeSideloaded, 2, 1),
        ] {
            let mut checked = 0;
            for seed in 0..20u64 {
                let Some(f) = build_factory(12, kind, seed, true) else {
                    continue;
                };
                checked += 1;
                assert!(
                    world_throughput(&f.world) > 0.0,
                    "{} seed={seed}",
                    kind.name()
                );
                let (mut sources, mut sinks, mut splitters) = (0, 0, 0);
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        match f.world.entity_at(x, y) {
                            Some(Item::Source) => sources += 1,
                            Some(Item::Sink) => sinks += 1,
                            Some(Item::Splitter) => splitters += 1,
                            _ => {}
                        }
                    }
                }
                assert_eq!(
                    sources,
                    want_sources,
                    "{} seed={seed}: sources",
                    kind.name()
                );
                assert_eq!(sinks, want_sinks, "{} seed={seed}: sinks", kind.name());
                assert_eq!(splitters, 2, "{} seed={seed}: splitter tiles", kind.name());
            }
            assert!(checked > 0, "no {} factories built", kind.name());
        }
    }

    #[test]
    fn test_splitter_marker_facings() {
        // Sources feed the splitter → they face toward it; sinks are fed by it
        // → they face away. That's the sign of facing · (splitterCentroid −
        // markerPos), which rotation preserves. (Centroid doubled to stay in
        // integers: the two splitter tiles sum to 2·centroid.) Only SPLITTER_SPLIT
        // wires markers straight to the splitter; SPLITTER_MERGE_SIDELOADED
        // sources face their side-load tile instead, so it is excluded.
        for &kind in &[LessonKind::SplitterSplit] {
            for seed in 0..30u64 {
                let Some(f) = build_factory(12, kind, seed, true) else {
                    continue;
                };
                let (mut sx2, mut sy2, mut n) = (0i64, 0i64, 0i64);
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        if f.world.entity_at(x, y) == Some(Item::Splitter) {
                            sx2 += x as i64;
                            sy2 += y as i64;
                            n += 1;
                        }
                    }
                }
                assert_eq!(n, 2, "{} seed={seed}", kind.name());
                for x in 0..f.world.width() {
                    for y in 0..f.world.height() {
                        let ent = f.world.entity_at(x, y);
                        let (is_src, is_snk) = (ent == Some(Item::Source), ent == Some(Item::Sink));
                        if !is_src && !is_snk {
                            continue;
                        }
                        let d = f.world.direction_at(x, y).delta();
                        let (vx, vy) = (sx2 - 2 * x as i64, sy2 - 2 * y as i64);
                        let dot = d.0 * vx + d.1 * vy;
                        if is_src {
                            assert!(
                                dot > 0,
                                "{} seed={seed}: source at ({x},{y}) not facing toward splitter",
                                kind.name()
                            );
                        } else {
                            assert!(
                                dot < 0,
                                "{} seed={seed}: sink at ({x},{y}) not facing away from splitter",
                                kind.name()
                            );
                        }
                    }
                }
            }
        }
    }
}
