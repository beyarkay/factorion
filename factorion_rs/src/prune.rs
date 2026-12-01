//! Strip a factory down to the entities its throughput needs.

use crate::entities::entity_tiles;
use crate::graph::{build_graph, unit_anchors};
use crate::throughput::{calc_throughput, factory_score};
use crate::types::{Channel, Item};
use crate::world::World;

/// Remove, in one sweep, every entity `world` scores no lower without.
/// Markers and entities on unbuildable tiles stay; a world that delivers
/// nothing loses everything. An entity that only one removed later in the
/// sweep needed survives it (a fraction of a percent of tiles).
pub fn prune(world: &mut World) {
    const CLEARED: [Channel; 4] = [
        Channel::Entities,
        Channel::Direction,
        Channel::Items,
        Channel::Misc,
    ];
    let score = |w: &World| factory_score(&calc_throughput(&build_graph(w)).0);
    let floor = score(world) * (1.0 - 1e-9);
    let secondary = unit_anchors(world);
    for x in 0..world.width() {
        for y in 0..world.height() {
            let Some(kind) = world.entity_at(x, y).filter(|k| k.is_placeable()) else {
                continue;
            };
            if matches!(kind, Item::Source | Item::Sink)
                || world.get(x, y, Channel::Footprint) == 0
                || secondary.contains_key(&(x, y))
            {
                continue;
            }
            let (w, h) = kind.size();
            let tiles: Vec<(usize, usize)> = entity_tiles(x, y, world.direction_at(x, y), w, h)
                .map(|ts| ts.into_iter().filter_map(|p| p.to_usize()).collect())
                .unwrap_or_else(|| vec![(x, y)]);
            let tiles: Vec<_> = tiles
                .into_iter()
                .filter(|&(tx, ty)| {
                    world.in_bounds(tx as i64, ty as i64) && world.entity_at(tx, ty) == Some(kind)
                })
                .collect();
            let saved: Vec<_> = tiles
                .iter()
                .map(|&(tx, ty)| CLEARED.map(|c| world.get(tx, ty, c)))
                .collect();
            for &(tx, ty) in &tiles {
                for c in CLEARED {
                    world.set(tx, ty, c, 0);
                }
            }
            if score(world) < floor {
                for (&(tx, ty), values) in tiles.iter().zip(&saved) {
                    for (c, &v) in CLEARED.iter().zip(values) {
                        world.set(tx, ty, *c, v);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factory_gen::{build_factory, LessonKind};
    use crate::types::{Direction, Misc};

    fn built(world: &World) -> usize {
        (0..world.width())
            .flat_map(|x| (0..world.height()).map(move |y| (x, y)))
            .filter(|&(x, y)| world.entity_at(x, y).is_some())
            .count()
    }

    #[test]
    fn prune_drops_only_what_throughput_does_not_need() {
        let score = |w: &World| factory_score(&calc_throughput(&build_graph(w)).0);
        let mut checked = 0;
        for seed in 0..40u64 {
            let Some(f) = build_factory(18, LessonKind::OppositeSides1In, seed, true) else {
                continue;
            };
            let mut lean = f.world.clone();
            prune(&mut lean);
            let Some((x, y)) = (0..18usize)
                .flat_map(|x| (0..18usize).map(move |y| (x, y)))
                .find(|&(x, y)| {
                    lean.entity_at(x, y).is_none() && f.world.entity_at(x, y).is_none()
                })
            else {
                continue;
            };
            let mut padded = lean.clone();
            padded.place(x, y, Item::TransportBelt, Direction::East, None);
            padded.set(x, y, Channel::Misc, Misc::None as i64);
            prune(&mut padded);
            assert!((score(&lean) - score(&f.world)).abs() < 1e-9, "seed {seed}");
            assert!(built(&lean) <= built(&f.world));
            assert!(
                padded.entity_at(x, y).is_none(),
                "seed {seed}: the stray belt stays"
            );
            checked += 1;
        }
        assert!(checked > 10);
    }
}
