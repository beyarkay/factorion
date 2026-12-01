//! Rebuild a solved factory on fewer tiles in a smaller bounding box without
//! losing throughput: a first-improvement local search whose every candidate
//! is re-powered ([`place_poles`]), pruned ([`prune`]) and judged by the
//! engine. Its moves cut a row or column out of the factory ([`seam`]),
//! re-lay a run of belts along a shortest route ([`shortcuts`]), shift a
//! machine and its inserters one tile ([`shifted_machines`]), take out a
//! pole, or every pole, for re-powering to put back better, and move a pole
//! off the edge of the bounding box.

use crate::entities::entity_tiles;
use crate::factory_gen::{find_belt_path, place_belts, place_poles, Underground};
use crate::graph::{build_graph, unit_anchors};
use crate::power::PowerMap;
use crate::prune::prune;
use crate::throughput::{calc_throughput, factory_score};
use crate::types::{Channel, Direction, Item, Misc};
use crate::world::World;
use std::collections::HashSet;

/// What is built on a tile, and so moves with it.
const BUILT: [Channel; 4] = [
    Channel::Entities,
    Channel::Direction,
    Channel::Items,
    Channel::Misc,
];
const DIRS: [Direction; 4] = [
    Direction::North,
    Direction::East,
    Direction::South,
    Direction::West,
];
/// Longest belt run [`shortcuts`] tries to re-lay.
const MAX_RUN: usize = 24;

type Tile = (usize, usize);

fn score(world: &World) -> f64 {
    factory_score(&calc_throughput(&build_graph(world)).0)
}

fn tiles(world: &World) -> impl Iterator<Item = Tile> + '_ {
    (0..world.width()).flat_map(move |x| (0..world.height()).map(move |y| (x, y)))
}

fn is_marker(world: &World, (x, y): Tile) -> bool {
    matches!(world.entity_at(x, y), Some(Item::Source | Item::Sink))
}

fn buildable(world: &World, (x, y): Tile) -> bool {
    world.get(x, y, Channel::Footprint) != 0
}

/// `(built tiles, area of their bounding box)`, markers and walls aside: what
/// [`compact`] shrinks.
pub fn footprint(world: &World) -> (usize, usize) {
    let built: Vec<Tile> = tiles(world)
        .filter(|&t| world.entity_at(t.0, t.1).is_some() && !is_marker(world, t))
        .filter(|&t| buildable(world, t))
        .collect();
    let span = |axis: fn(&Tile) -> usize| {
        let lo = built.iter().map(axis).min().unwrap_or(0);
        built.iter().map(axis).max().map_or(0, |hi| hi - lo + 1)
    };
    (built.len(), span(|t| t.0) * span(|t| t.1))
}

/// Whether every entity that needs power has it.
fn powered(world: &World) -> bool {
    let power = PowerMap::of(world);
    let anchor_of = unit_anchors(world);
    tiles(world)
        .filter(|t| !anchor_of.contains_key(t))
        .filter(|&(x, y)| world.entity_at(x, y).is_some_and(Item::needs_power))
        .all(|(x, y)| power.powers(world, x, y))
}

/// Whether footprint `a` is smaller than `b` in one measure and no larger in
/// the other.
fn smaller(a: (usize, usize), b: (usize, usize)) -> bool {
    a != b && a.0 <= b.0 && a.1 <= b.1
}

fn clear(world: &mut World, (x, y): Tile) {
    for c in BUILT {
        world.set(x, y, c, 0);
    }
}

fn step(world: &World, (x, y): Tile, d: Direction) -> Option<Tile> {
    let (dx, dy) = d.delta();
    let (nx, ny) = (x as i64 + dx, y as i64 + dy);
    world
        .in_bounds(nx, ny)
        .then_some((nx as usize, ny as usize))
}

fn belt(world: &mut World, (x, y): Tile, d: Direction) {
    place_belts(world, &[(x as i64, y as i64, d, Misc::None)]);
}

fn is_plain_belt(world: &World, (x, y): Tile) -> bool {
    world.entity_at(x, y) == Some(Item::TransportBelt) && world.misc_at(x, y) == Misc::None
}

/// `world` rebuilt on as few tiles in as small a box as the search finds,
/// every sink still receiving at least what it did, and every entity that
/// needs power powered. Markers never move.
pub fn compact(world: &World) -> World {
    let floor = score(world) * (1.0 - 1e-9);
    let settle = |mut w: World| -> Option<World> {
        place_poles(&mut w)?;
        if score(&w) < floor {
            return None;
        }
        // Pruning a pole can strand an inserter only the next sweep drops.
        loop {
            let before = footprint(&w);
            prune(&mut w);
            if footprint(&w) == before {
                break;
            }
        }
        (powered(&w) && score(&w) >= floor).then_some(w)
    };
    let mut best = settle(world.clone()).unwrap_or_else(|| world.clone());
    'search: loop {
        let key = footprint(&best);
        let poles: Vec<Tile> = tiles(&best)
            .filter(|&(x, y)| best.entity_at(x, y).and_then(Item::pole).is_some())
            .collect();
        let unpoled = poles.iter().map(|&p| {
            let mut w = best.clone();
            clear(&mut w, p);
            w
        });
        let mut bare = best.clone();
        poles.iter().for_each(|&p| clear(&mut bare, p));
        let free: Vec<Tile> = tiles(&best)
            .filter(|&(x, y)| best.entity_at(x, y).is_none() && buildable(&best, (x, y)))
            .collect();
        // A pole on the box's edge moved anywhere it still powers everything.
        let mut shifted_poles = vec![];
        for &p in &poles {
            for &(x, y) in &free {
                let mut w = best.clone();
                for c in BUILT {
                    w.set(x, y, c, best.get(p.0, p.1, c));
                }
                clear(&mut w, p);
                if smaller(footprint(&w), key) && powered(&w) {
                    shifted_poles.push(w);
                }
            }
        }
        let seams = (0..best.width().max(best.height()))
            .flat_map(|at| DIRS.map(|d| (at, d)))
            .filter_map(|(at, d)| seam(&best, at, d));
        let candidates: Vec<World> = seams
            .chain(shortcuts(&best))
            .chain(shifted_machines(&best))
            .chain(unpoled)
            .chain([bare])
            .chain(shifted_poles)
            .collect();
        for c in candidates {
            if let Some(c) = settle(c).filter(|c| smaller(footprint(c), key)) {
                best = c;
                continue 'search;
            }
        }
        break;
    }
    PowerMap::of(&best).write(&mut best);
    best
}

/// `world` with the line of tiles `at` cut out — a column when `toward` is
/// east or west, a row otherwise — and everything behind it moved one tile
/// `toward` to close the gap. `None` when the line holds anything but empty
/// tiles, 1x1 poles and plain belts running across it (which the cut
/// shortens), or a tile would move onto a marker or an unbuildable tile.
/// Markers stay put, and one whose neighbour moved away is joined back to it
/// by a belt.
fn seam(world: &World, at: usize, toward: Direction) -> Option<World> {
    let (dx, dy) = toward.delta();
    let along = |(x, y): Tile| if dx != 0 { x } else { y };
    let behind = |t: Tile| {
        if dx + dy > 0 {
            along(t) < at
        } else {
            along(t) > at
        }
    };
    let mut out = world.clone();
    for t in tiles(world).filter(|&t| along(t) == at) {
        let crossing = |d: Direction| d == toward || d == toward.opposite();
        let cuttable = match world.entity_at(t.0, t.1) {
            None => true,
            Some(k) if k.pole().is_some() => k.size() == (1, 1),
            Some(Item::TransportBelt) => {
                is_plain_belt(world, t) && crossing(world.direction_at(t.0, t.1))
            }
            Some(_) => false,
        };
        if !cuttable {
            return None;
        }
        clear(&mut out, t);
    }
    let moving: Vec<Tile> = tiles(world)
        .filter(|&t| behind(t) && world.entity_at(t.0, t.1).is_some() && !is_marker(world, t))
        .collect();
    if moving.iter().any(|&t| !buildable(world, t)) {
        return None;
    }
    moving.iter().for_each(|&t| clear(&mut out, t));
    for &t in &moving {
        let to = step(world, t, toward)?;
        if out.entity_at(to.0, to.1).is_some() || !buildable(world, to) {
            return None;
        }
        for c in BUILT {
            out.set(to.0, to.1, c, world.get(t.0, t.1, c));
        }
    }
    for m in tiles(world).filter(|&m| behind(m) && is_marker(world, m)) {
        let facing = world.direction_at(m.0, m.1);
        let source = world.entity_at(m.0, m.1) == Some(Item::Source);
        // The tile a source feeds, or a sink takes from.
        let port = if source { facing } else { facing.opposite() };
        let Some(p) = step(world, m, port).filter(|p| world.entity_at(p.0, p.1).is_some()) else {
            continue;
        };
        if out.entity_at(p.0, p.1).is_some() || !buildable(world, p) {
            return None;
        }
        if source {
            belt(&mut out, p, toward);
            continue;
        }
        if facing != toward.opposite() {
            let moved = step(world, p, toward)?;
            if !is_plain_belt(&out, moved) {
                return None;
            }
            belt(&mut out, moved, toward.opposite());
        }
        belt(&mut out, p, facing);
    }
    Some(out)
}

/// `world` with each machine moved, together with the inserters that serve
/// it, one tile in each direction it has room to go.
fn shifted_machines(world: &World) -> Vec<World> {
    let anchor_of = unit_anchors(world);
    let mut out = Vec::new();
    for (x, y) in tiles(world).filter(|t| !anchor_of.contains_key(t)) {
        let Some(kind) = world
            .entity_at(x, y)
            .filter(|k| k.size().0 > 1 && *k != Item::Splitter)
        else {
            continue;
        };
        let (w, h) = kind.size();
        let Some(body) = entity_tiles(x, y, world.direction_at(x, y), w, h) else {
            continue;
        };
        let mut unit: Vec<Tile> = body.iter().filter_map(|p| p.to_usize()).collect();
        let serves = |t: Tile| {
            let d = world.direction_at(t.0, t.1);
            let ends = [step(world, t, d), step(world, t, d.opposite())];
            matches!(
                world.entity_at(t.0, t.1),
                Some(Item::Inserter | Item::LongHandedInserter)
            ) && ends.iter().flatten().any(|e| unit.contains(e))
        };
        let inserters: Vec<Tile> = unit
            .iter()
            .flat_map(|&t| DIRS.map(|d| step(world, t, d)))
            .flatten()
            .filter(|&t| serves(t))
            .collect();
        unit.extend(inserters);
        unit.sort_unstable();
        unit.dedup();
        for d in DIRS {
            let mut w = world.clone();
            unit.iter().for_each(|&t| clear(&mut w, t));
            let fits = unit.iter().all(|&t| {
                step(world, t, d).is_some_and(|to| {
                    let free = w.entity_at(to.0, to.1).is_none() && buildable(world, to);
                    for c in BUILT {
                        w.set(to.0, to.1, c, world.get(t.0, t.1, c));
                    }
                    free
                })
            });
            if fits {
                out.push(w);
            }
        }
    }
    out
}

/// `world` with each run of plain belts that some shorter route joins
/// re-laid along that route. A run starts at any plain belt and follows the
/// belts it feeds for as long as each is fed by nothing else.
fn shortcuts(world: &World) -> Vec<World> {
    let size = world.width();
    if world.height() != size {
        return vec![];
    }
    let feeds = |from: Tile, to: Tile| {
        let (x, y) = from;
        let outputs = match world.entity_at(x, y) {
            Some(Item::TransportBelt | Item::Splitter) => true,
            Some(Item::UndergroundBelt) => world.misc_at(x, y) == Misc::UndergroundUp,
            _ => false,
        };
        outputs && step(world, from, world.direction_at(x, y)) == Some(to)
    };
    let mut out = Vec::new();
    for a in tiles(world).filter(|&t| is_plain_belt(world, t)) {
        let mut run = vec![a];
        while run.len() < MAX_RUN {
            let last = run[run.len() - 1];
            let d = world.direction_at(last.0, last.1);
            let Some(next) = step(world, last, d) else {
                break;
            };
            let fed_once = DIRS
                .iter()
                .filter_map(|&e| step(world, next, e))
                .filter(|&n| feeds(n, next))
                .count()
                == 1;
            if !is_plain_belt(world, next)
                || world.direction_at(next.0, next.1) == d.opposite()
                || !fed_once
                || run.contains(&next)
            {
                break;
            }
            run.push(next);
        }
        let blocked: HashSet<(i64, i64)> = tiles(world)
            .filter(|&t| world.entity_at(t.0, t.1).is_some() || !buildable(world, t))
            .map(|(x, y)| (x as i64, y as i64))
            .collect();
        for j in (2..run.len()).rev() {
            let b = run[j];
            let mut free = blocked.clone();
            for &(x, y) in &run[..=j] {
                free.remove(&(x as i64, y as i64));
            }
            let Some(route) = find_belt_path(
                (a.0 as i64, a.1 as i64),
                (b.0 as i64, b.1 as i64),
                world.direction_at(b.0, b.1),
                size as i64,
                &free,
                Underground::On(None),
            )
            .filter(|r| r.len() <= j) else {
                continue;
            };
            let mut w = world.clone();
            run[..=j].iter().for_each(|&t| clear(&mut w, t));
            place_belts(&mut w, &route);
            out.push(w);
            break;
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::factory_gen::{build_factory, LessonKind};

    #[test]
    fn compact_never_loses_throughput_power_or_ground() {
        let mut shrunk = 0;
        for (i, kind) in [
            LessonKind::OppositeSides1In,
            LessonKind::Mirrored1In,
            LessonKind::RouteBelts,
            LessonKind::DirectInsert2In,
        ]
        .into_iter()
        .enumerate()
        {
            for seed in 0..3u64 {
                let Some(f) = build_factory(18, kind, 100 * i as u64 + seed, true) else {
                    continue;
                };
                let lean = compact(&f.world);
                assert!(
                    score(&lean) >= score(&f.world) * (1.0 - 1e-9),
                    "{kind:?} {seed}"
                );
                assert!(powered(&lean), "{kind:?} {seed}");
                assert!(footprint(&lean) <= footprint(&f.world), "{kind:?} {seed}");
                shrunk += usize::from(footprint(&lean) < footprint(&f.world));
            }
        }
        assert!(shrunk > 0);
    }
}
