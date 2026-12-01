//! Lay the belts of a factory whose machines, inserters, poles and markers
//! already stand: each belt runs from its source (or the inserters dropping
//! its item) past every inserter taking from it, on to its sink.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};

use crate::factory_gen::{
    find_belt_path, in_grid, place_belts, tunnels_crossed, Cell, UgPlacement, Underground, DIRS,
    UNDERGROUND_MAX_OFFSET,
};
use crate::graph::{build_graph, unit_anchors};
use crate::rng::Rng;
use crate::throughput::{calc_throughput, factory_score};
use crate::types::{all_recipes, Channel, Direction, Item, Misc};
use crate::world::World;

/// Item assignments tried, and route orders tried for each until one routes;
/// the best-scoring routing wins.
const ASSIGNMENTS: usize = 8;
const ORDERS: usize = 8;

/// How far from its first stop a shared belt's head may lie.
const HEAD_REACH: i64 = 4;

/// What a belt carries: one item, or two sourced items side-loaded one per
/// lane (the lower item value first).
type Load = (Item, Option<Item>);

fn carries(load: Load) -> impl Iterator<Item = Item> {
    std::iter::once(load.0).chain(load.1)
}

/// A tile inserters work, which a belt must cover.
struct Port {
    /// What its belt may carry: what every inserter taking from it can use.
    items: Vec<Item>,
    /// Machines whose inserters take from it.
    feeds: Vec<Cell>,
    /// Whether an inserter drops onto it.
    gives: bool,
    /// Whether its belt runs along x (its inserters face north or south).
    along_x: bool,
}

/// Where a belt starts: a source is given by the tile it drops onto and its
/// facing.
#[derive(Clone, Copy)]
enum Start {
    /// On its first stop, which inserters drop onto.
    Stop,
    Source(Cell, Direction),
    /// On a head two sources side-load, one per lane.
    Shared((Cell, Direction), (Cell, Direction)),
}

/// One belt: from its start through its stops, on to the tile behind a sink
/// or dead-ending on its last stop.
struct Chain {
    start: Start,
    givers: Vec<Cell>,
    takers: Vec<Cell>,
    end: Option<(Cell, Direction)>,
}

/// `world` with belts laid between its machines, inserters and markers, or
/// `None` when no attempt routes every belt. Each input inserter's tile gets
/// a belt carrying one or two of the ingredients its machine gets no other
/// way, chosen so that every machine gets each one, each source feeds one
/// belt, and a line of inserters changes belt as seldom as it can. Each belt
/// passes the inserters dropping its item before those taking it. No
/// splitters: a source feeds one belt, and a sink beyond the belts of its
/// item goes unfed.
pub fn route_belts(world: &World, seed: u64) -> Option<World> {
    let s = world.width() as i64;
    if world.height() as i64 != s {
        return None;
    }
    let at = |c: Cell| {
        in_grid(c, s)
            .then(|| world.entity_at(c.0 as usize, c.1 as usize))
            .flatten()
    };
    let free = |c: Cell| {
        in_grid(c, s)
            && at(c).is_none()
            && world.get(c.0 as usize, c.1 as usize, Channel::Footprint) == 1
    };
    let anchor_of = unit_anchors(world);
    let machine = |c: Cell| {
        if at(c) != Some(Item::AssemblingMachine1) {
            return None;
        }
        let tile = (c.0 as usize, c.1 as usize);
        let (x, y) = anchor_of.get(&tile).copied().unwrap_or(tile);
        Some(((x as i64, y as i64), world.item_at(x, y)?))
    };
    let cells: Vec<Cell> = (0..s).flat_map(|x| (0..s).map(move |y| (x, y))).collect();
    // (tile, facing, item, is_source) per marker.
    let markers: Vec<(Cell, Direction, Item, bool)> = cells
        .iter()
        .filter_map(|&c| {
            let source = match at(c)? {
                Item::Source => true,
                Item::Sink => false,
                _ => return None,
            };
            let (x, y) = (c.0 as usize, c.1 as usize);
            Some((c, world.direction_at(x, y), world.item_at(x, y)?, source))
        })
        .collect();
    let machines: BTreeMap<Cell, Item> = cells.iter().filter_map(|&c| machine(c)).collect();
    let mut sourced: HashMap<Item, usize> = HashMap::new();
    for m in markers.iter().filter(|m| m.3) {
        *sourced.entry(m.2).or_default() += 1;
    }

    let mut direct: HashMap<Cell, HashSet<Item>> = HashMap::new();
    let mut inputs: Vec<(Cell, Cell, bool)> = Vec::new();
    let mut ports: BTreeMap<Cell, Port> = BTreeMap::new();
    for &c in &cells {
        let reach = match at(c) {
            Some(Item::Inserter) => 1,
            Some(Item::LongHandedInserter) => 2,
            _ => continue,
        };
        let (dx, dy) = world.direction_at(c.0 as usize, c.1 as usize).delta();
        let from = (c.0 - dx * reach, c.1 - dy * reach);
        let to = (c.0 + dx * reach, c.1 + dy * reach);
        let along_x = dy != 0;
        match (machine(from), machine(to)) {
            (Some((_, made)), Some((m, _))) => {
                direct.entry(m).or_default().insert(made);
            }
            (None, Some((m, _))) => {
                if let Some(&(.., item, _)) = markers.iter().find(|k| k.3 && k.0 == from) {
                    direct.entry(m).or_default().insert(item);
                } else if free(from) {
                    inputs.push((from, m, along_x));
                }
            }
            (Some((_, made)), None) if free(to) => {
                let port = ports.entry(to).or_insert(Port {
                    items: vec![made],
                    feeds: Vec::new(),
                    gives: true,
                    along_x,
                });
                port.items.retain(|&i| i == made);
            }
            _ => {}
        }
    }
    // What each machine takes from belts: the ingredients it gets no other way.
    let recipes: HashMap<Item, _> = all_recipes().into_iter().collect();
    let needs: BTreeMap<Cell, Vec<Item>> = machines
        .iter()
        .map(|(&m, made)| {
            let wants = recipes.get(made).map_or(Vec::new(), |r| {
                r.consumes
                    .iter()
                    .map(|c| c.0)
                    .filter(|i| sourced.contains_key(i) || machines.values().any(|v| v == i))
                    .filter(|i| !direct.get(&m).is_some_and(|d| d.contains(i)))
                    .collect()
            });
            (m, wants)
        })
        .collect();
    for &(cell, m, along_x) in &inputs {
        let wants = &needs[&m];
        let port = ports.entry(cell).or_insert(Port {
            items: wants.clone(),
            feeds: Vec::new(),
            gives: false,
            along_x,
        });
        port.items.retain(|i| wants.contains(i));
        port.feeds.push(m);
    }

    // Tiles only their own belt may use: every port, and both tiles in line
    // with each marker (the one it works, and the one that would feed it or
    // be fed by it).
    let reserved: HashSet<Cell> = ports
        .keys()
        .copied()
        .chain(markers.iter().flat_map(|&(c, d, ..)| {
            let (dx, dy) = d.delta();
            [(c.0 + dx, c.1 + dy), (c.0 - dx, c.1 - dy)]
        }))
        .collect();
    let occupied: HashSet<Cell> = cells.iter().copied().filter(|&c| !free(c)).collect();
    let dist = Distances {
        s,
        blocked: occupied.union(&reserved).copied().collect(),
        maps: Default::default(),
    };

    let mut rng = Rng::seeded(seed);
    let mut best: Option<(f64, World)> = None;
    for _ in 0..ASSIGNMENTS {
        let assigned = assign(&ports, &needs, &sourced, &mut rng);
        let mut chains = chains(&ports, &assigned, &markers, &free, &dist);
        chains.sort_by_key(|c| Reverse(c.givers.len() + c.takers.len()));
        for _ in 0..ORDERS {
            let mut layout = Layout {
                s,
                at: &at,
                reserved: &reserved,
                taken: occupied.union(&reserved).copied().collect(),
                laid: HashSet::new(),
                paths: Vec::new(),
            };
            // A belt that fails goes first next time, half the time running
            // the other way along its takers (or givers, lacking takers).
            if let Some(k) = chains.iter().position(|c| layout.chain(c).is_none()) {
                if rng.choice_index(2) == 0 {
                    let c = &mut chains[k];
                    if c.takers.is_empty() {
                        &mut c.givers
                    } else {
                        &mut c.takers
                    }
                    .reverse();
                }
                chains[..=k].rotate_right(1);
                continue;
            }
            let routes: Vec<&[UgPlacement]> = layout.paths.iter().map(Vec::as_slice).collect();
            if tunnels_crossed(&routes, &[]) {
                rng.shuffle(&mut chains);
                continue;
            }
            let mut routed = world.clone();
            for path in &layout.paths {
                place_belts(&mut routed, path);
            }
            let score = factory_score(&calc_throughput(&build_graph(&routed)).0);
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, routed));
            }
            break;
        }
    }
    best.map(|b| b.1)
}

/// A load per port: every machine takes each item it needs from a port of
/// its own (as far as its ports allow), each source feeds one belt, and a
/// line of ports changes load as seldom as that permits, sharing a belt
/// between two items only where that saves changes — simulated annealing
/// from a random start.
fn assign(
    ports: &BTreeMap<Cell, Port>,
    needs: &BTreeMap<Cell, Vec<Item>>,
    sourced: &HashMap<Item, usize>,
    rng: &mut Rng,
) -> BTreeMap<Cell, Load> {
    let vars: Vec<(&Cell, &Port)> = ports.iter().filter(|p| !p.1.items.is_empty()).collect();
    let n = vars.len();
    let mut raws: Vec<Item> = sourced.keys().copied().collect();
    raws.sort_by_key(|&i| i as i64);
    let domains: Vec<Vec<Load>> = vars
        .iter()
        .map(|(_, p)| {
            let mut loads: Vec<Load> = p.items.iter().map(|&i| (i, None)).collect();
            // A shared belt may carry past a port an item its machines don't use.
            for &a in p
                .items
                .iter()
                .filter(|a| !p.gives && sourced.contains_key(a))
            {
                for &b in raws.iter().filter(|&&b| b != a) {
                    let (a, b) = if (a as i64) < (b as i64) {
                        (a, b)
                    } else {
                        (b, a)
                    };
                    if !loads.contains(&(a, Some(b))) {
                        loads.push((a, Some(b)));
                    }
                }
            }
            loads
        })
        .collect();
    // Neighbouring ports along each line, by index into `vars`.
    let mut lines: BTreeMap<(bool, i64, i64), usize> = BTreeMap::new();
    for (k, (&(x, y), p)) in vars.iter().enumerate() {
        let key = if p.along_x {
            (true, y, x)
        } else {
            (false, x, y)
        };
        lines.insert(key, k);
    }
    let order: Vec<(&(bool, i64, i64), &usize)> = lines.iter().collect();
    let pairs: Vec<(usize, usize)> = order
        .windows(2)
        .filter(|w| w[0].0 .0 == w[1].0 .0 && w[0].0 .1 == w[1].0 .1)
        .map(|w| (*w[0].1, *w[1].1))
        .collect();
    let mut next: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b) in &pairs {
        next[a].push(b);
        next[b].push(a);
    }
    // (ports, items it must get) per machine.
    let wants: Vec<(Vec<usize>, &Vec<Item>, usize)> = needs
        .iter()
        .map(|(m, items)| {
            let mine: Vec<usize> = (0..n).filter(|&k| vars[k].1.feeds.contains(m)).collect();
            let reachable: HashSet<Item> = mine
                .iter()
                .flat_map(|&k| domains[k].iter().flat_map(|&l| carries(l)))
                .filter(|i| items.contains(i))
                .collect();
            (mine, items, reachable.len())
        })
        .collect();
    let given: HashSet<Item> = vars
        .iter()
        .filter(|v| v.1.gives)
        .flat_map(|v| v.1.items.clone())
        .collect();
    let cost = |x: &[Load]| {
        let changes = pairs.iter().filter(|&&(a, b)| x[a] != x[b]).count() as f64;
        let short: usize = wants
            .iter()
            .map(|(mine, items, k)| {
                let got: HashSet<Item> = mine
                    .iter()
                    .flat_map(|&v| carries(x[v]))
                    .filter(|i| items.contains(i))
                    .collect();
                k.saturating_sub(got.len())
            })
            .sum();
        let mut loads: Vec<Load> = x.to_vec();
        loads.sort_by_key(|&(a, b)| (a as i64, b.map(|b| b as i64)));
        loads.dedup();
        // A belt of one item that inserters drop onto needs no source.
        let overused: usize = sourced
            .iter()
            .map(|(&i, &k)| {
                let belts = loads
                    .iter()
                    .filter(|&&l| l.1.is_some() || !given.contains(&l.0))
                    .filter(|&&l| carries(l).any(|c| c == i))
                    .count();
                belts.saturating_sub(k)
            })
            .sum();
        let shared = x.iter().filter(|l| l.1.is_some()).count() as f64;
        (changes + 0.25 * shared, (short + overused) as f64)
    };
    // The hard constraints weigh in gradually, so the search can cross them.
    let pick = |rng: &mut Rng, v: usize| domains[v][rng.choice_index(domains[v].len())];
    let mut x: Vec<Load> = (0..n).map(|v| pick(rng, v)).collect();
    let mut now = cost(&x);
    let mut best = (now.0 + 100.0 * now.1, x.clone());
    let steps = if n == 0 { 0 } else { 2000 + 500 * n };
    for step in 0..steps {
        let done = step as f64 / steps as f64;
        let heat = 2.0 * (1.0 - done) + 0.01;
        let weight = 0.5 + 100.0 * done * done;
        let v = rng.choice_index(n);
        let load = pick(rng, v);
        let mut y = x.clone();
        // A move changes `v` alone, the run of like ports around it, or every
        // port on its line that can take the load.
        let mode = rng.choice_index(3);
        let mut run = vec![v];
        let mut k = 0;
        while k < run.len() && mode > 0 {
            for &u in &next[run[k]] {
                if !run.contains(&u) && (mode == 2 || x[u] == x[v]) {
                    run.push(u);
                }
            }
            k += 1;
        }
        run.retain(|&u| domains[u].contains(&load));
        for &u in &run {
            y[u] = load;
        }
        let then = cost(&y);
        let rise = then.0 - now.0 + weight * (then.1 - now.1);
        let roll = rng.randrange(1 << 30) as f64 / (1u64 << 30) as f64;
        if rise <= 0.0 || roll < (-rise / heat).exp() {
            x = y;
            now = then;
            if now.0 + 100.0 * now.1 < best.0 {
                best = (now.0 + 100.0 * now.1, x.clone());
            }
        }
    }
    vars.iter().map(|v| *v.0).zip(best.1).collect()
}

/// The belts for `assigned`: a shared belt takes the sources of its two items
/// nearest its first stop; each other source of a load's item starts a belt
/// of its own (one starting at the inserters dropping it when none does),
/// each port joining the belt whose source is nearest and each sink the
/// nearest belt not yet ending in one. Stops are ordered into short tours,
/// givers first.
fn chains(
    ports: &BTreeMap<Cell, Port>,
    assigned: &BTreeMap<Cell, Load>,
    markers: &[(Cell, Direction, Item, bool)],
    free: &dyn Fn(Cell) -> bool,
    dist: &Distances,
) -> Vec<Chain> {
    // Each source and sink by the tile it works, `None` once a belt claims it.
    let mut worked: Vec<Option<(Cell, Direction, Item, bool)>> = markers
        .iter()
        .map(|&((x, y), d, item, source)| {
            let (dx, dy) = d.delta();
            let k = if source { 1 } else { -1 };
            let c = (x + k * dx, y + k * dy);
            free(c).then_some((c, d, item, source))
        })
        .collect();
    let mut loads: Vec<Load> = assigned.values().copied().collect();
    loads.extend(markers.iter().filter(|m| !m.3).map(|m| (m.2, None)));
    loads.sort_by_key(|&(a, b)| (b.is_none(), a as i64, b.map(|b| b as i64)));
    loads.dedup();
    let mut out = Vec::new();
    for load in loads {
        let stops: Vec<Cell> = ports
            .keys()
            .copied()
            .filter(|c| assigned.get(c) == Some(&load))
            .collect();
        if let (a, Some(b)) = load {
            let takers = tour(dist, None, stops, None);
            let mut claim = |item: Item| {
                let k = (0..worked.len())
                    .filter(|&k| worked[k].is_some_and(|w| w.3 && w.2 == item))
                    .min_by_key(|&k| worked[k].map_or(0, |w| dist.get(w.0, takers[0])))?;
                worked[k].take().map(|w| (w.0, w.1))
            };
            if let (Some(fa), Some(fb)) = (claim(a), claim(b)) {
                out.push(Chain {
                    start: Start::Shared(fa, fb),
                    givers: Vec::new(),
                    takers,
                    end: None,
                });
            }
            continue;
        }
        let item = load.0;
        let mut belts: Vec<Chain> = (0..worked.len())
            .filter_map(|k| {
                worked[k]
                    .filter(|w| w.3 && w.2 == item)
                    .and_then(|_| worked[k].take())
            })
            .map(|w| Chain {
                start: Start::Source(w.0, w.1),
                givers: Vec::new(),
                takers: Vec::new(),
                end: None,
            })
            .collect();
        if belts.is_empty() {
            belts.push(Chain {
                start: Start::Stop,
                givers: Vec::new(),
                takers: Vec::new(),
                end: None,
            });
        }
        let source = |belt: &Chain| match belt.start {
            Start::Source(c, _) => Some(c),
            _ => None,
        };
        let nearest = |belts: &[Chain], c: Cell, open: &dyn Fn(&Chain) -> bool| {
            (0..belts.len())
                .filter(|&k| open(&belts[k]))
                .min_by_key(|&k| source(&belts[k]).map_or(0, |f| dist.get(f, c)))
        };
        for c in stops {
            let Some(k) = nearest(&belts, c, &|_| true) else {
                continue;
            };
            if ports[&c].gives {
                belts[k].givers.push(c);
            } else {
                belts[k].takers.push(c);
            }
        }
        for slot in worked.iter_mut() {
            let Some(w) = slot.filter(|w| !w.3 && w.2 == item) else {
                continue;
            };
            if let Some(b) = nearest(&belts, w.0, &|ch| ch.end.is_none()) {
                belts[b].end = Some((w.0, w.1));
                *slot = None;
            }
        }
        for mut belt in belts {
            let start = source(&belt);
            let supplied = start.is_some() || !belt.givers.is_empty();
            let taken = belt.givers.iter().any(|c| !ports[c].feeds.is_empty());
            if !supplied || (belt.takers.is_empty() && belt.end.is_none() && !taken) {
                continue;
            }
            let end = belt.end.map(|e| e.0);
            belt.takers = tour(dist, None, std::mem::take(&mut belt.takers), end);
            let after = belt.takers.first().copied().or(end);
            belt.givers = tour(dist, start, std::mem::take(&mut belt.givers), after);
            let before = belt.givers.last().copied().or(start);
            belt.takers = tour(dist, before, std::mem::take(&mut belt.takers), end);
            out.push(belt);
        }
    }
    out
}

/// `stops` ordered into a short path from `pre` to `post` (either end free
/// when `None`): nearest neighbour from each possible first stop, then 2-opt.
fn tour(dist: &Distances, pre: Option<Cell>, stops: Vec<Cell>, post: Option<Cell>) -> Vec<Cell> {
    let n = stops.len();
    if n < 2 {
        return stops;
    }
    let leg = |a: Cell, b: Cell| dist.get(a, b);
    let length = |p: &[Cell]| {
        pre.map_or(0, |a| leg(a, p[0]))
            + p.windows(2).map(|w| leg(w[0], w[1])).sum::<i64>()
            + post.map_or(0, |b| leg(p[n - 1], b))
    };
    let firsts: Vec<usize> = match pre {
        Some(a) => (0..n)
            .min_by_key(|&k| leg(a, stops[k]))
            .into_iter()
            .collect(),
        None => (0..n).collect(),
    };
    let mut best: Option<(i64, Vec<Cell>)> = None;
    for first in firsts {
        let mut rest = stops.clone();
        let mut path = vec![rest.swap_remove(first)];
        while let Some(k) = (0..rest.len()).min_by_key(|&k| leg(path[path.len() - 1], rest[k])) {
            path.push(rest.swap_remove(k));
        }
        let mut len = length(&path);
        let mut improved = true;
        while improved {
            improved = false;
            for i in 0..n {
                for j in i + 1..n {
                    path[i..=j].reverse();
                    let l = length(&path);
                    if l < len {
                        len = l;
                        improved = true;
                    } else {
                        path[i..=j].reverse();
                    }
                }
            }
        }
        if best.as_ref().is_none_or(|b| len < b.0) {
            best = Some((len, path));
        }
    }
    best.map_or(stops, |b| b.1)
}

/// Route costs between tiles over the free ones, in [`find_belt_path`]'s
/// units (16 a belt, `20 * (span + 1)` a tunnel), ignoring the arrival
/// direction; a blocked tile is reached but not passed through.
struct Distances {
    s: i64,
    blocked: HashSet<Cell>,
    maps: RefCell<HashMap<Cell, HashMap<Cell, i64>>>,
}

impl Distances {
    fn get(&self, a: Cell, b: Cell) -> i64 {
        let mut maps = self.maps.borrow_mut();
        let map = maps.entry(a).or_insert_with(|| self.from(a));
        map.get(&b).copied().unwrap_or(1 << 20)
    }

    fn from(&self, a: Cell) -> HashMap<Cell, i64> {
        let open = |c: Cell| in_grid(c, self.s) && !self.blocked.contains(&c);
        let mut dist: HashMap<Cell, i64> = HashMap::from([(a, 0)]);
        let mut heap = BinaryHeap::from([Reverse((0, a))]);
        while let Some(Reverse((d, c))) = heap.pop() {
            if dist[&c] < d || (c != a && !open(c)) {
                continue;
            }
            for dir in DIRS {
                let (dx, dy) = dir.delta();
                let step = |k: i64| (c.0 + k * dx, c.1 + k * dy);
                let tunnels = (2..=UNDERGROUND_MAX_OFFSET)
                    .filter(|&k| open(step(k)) && open(step(k + 1)))
                    .map(|k| (step(k + 1), 20 * (k + 1)));
                for (n, cost) in std::iter::once((step(1), 16)).chain(tunnels) {
                    if in_grid(n, self.s) && dist.get(&n).is_none_or(|&old| d + cost < old) {
                        dist.insert(n, d + cost);
                        heap.push(Reverse((d + cost, n)));
                    }
                }
            }
        }
        dist
    }
}

/// The routes laid so far. A route never enters another's tiles, a reserved
/// tile other than its own ends, or the tile a dead-ended belt faces.
struct Layout<'a> {
    s: i64,
    at: &'a dyn Fn(Cell) -> Option<Item>,
    reserved: &'a HashSet<Cell>,
    taken: HashSet<Cell>,
    laid: HashSet<Cell>,
    paths: Vec<Vec<UgPlacement>>,
}

impl Layout<'_> {
    /// Whether a belt may face `c` without feeding anything.
    fn faceable(&self, c: Cell) -> bool {
        !in_grid(c, self.s)
            || match (self.at)(c) {
                Some(e) => !matches!(e, Item::Source | Item::Sink),
                None => !self.reserved.contains(&c) && !self.laid.contains(&c),
            }
    }

    /// Keep `c` free of belts, if it is an empty tile.
    fn keep_clear(&mut self, c: Cell) {
        if in_grid(c, self.s) && (self.at)(c).is_none() {
            self.taken.insert(c);
        }
    }

    /// Lay the shortest route from `from` (opening with a tunnel toward
    /// `opening`, if given) to `to`, arriving facing any of `dirs` — away from
    /// the route itself, if it `ends` there. Returns its last placement.
    fn route(
        &mut self,
        from: Cell,
        opening: Option<Direction>,
        to: Cell,
        dirs: &[Direction],
        ends: bool,
    ) -> Option<UgPlacement> {
        let mut blocked = self.taken.clone();
        blocked.remove(&from);
        blocked.remove(&to);
        let faces_away = |path: &Vec<UgPlacement>| {
            let (dx, dy) = path.last().map_or((0, 0), |p| p.2.delta());
            !ends
                || path
                    .iter()
                    .all(|&(x, y, ..)| (x, y) != (to.0 + dx, to.1 + dy))
        };
        let path = dirs
            .iter()
            .filter_map(|&d| {
                find_belt_path(from, to, d, self.s, &blocked, Underground::On(opening))
            })
            .filter(faces_away)
            .min_by_key(Vec::len)?;
        for &(x, y, ..) in &path {
            self.taken.insert((x, y));
            self.laid.insert((x, y));
        }
        let last = path.last().copied();
        self.paths.push(path);
        last
    }

    /// Lay `chain`, or `None` when some route of it fails.
    fn chain(&mut self, chain: &Chain) -> Option<()> {
        let stops: Vec<Cell> = chain.givers.iter().chain(&chain.takers).copied().collect();
        let mut goals: Vec<(Cell, Option<Direction>)> = stops.iter().map(|&c| (c, None)).collect();
        goals.extend(chain.end.map(|(c, d)| (c, Some(d))));
        match chain.start {
            // A lone stop gets a belt tile of its own.
            Start::Stop => self.run(
                goals.first()?.0,
                None,
                &goals[usize::from(goals.len() > 1)..],
            ),
            Start::Source(c, d) => self.run(c, Some(d), &goals),
            Start::Shared(a, b) => self.shared(a, b, &goals),
        }
    }

    /// Lay a belt from `from` (opening with a tunnel toward `opening`, if
    /// given) through `goals`, each reached facing its direction, if given.
    fn run(
        &mut self,
        mut from: Cell,
        mut opening: Option<Direction>,
        goals: &[(Cell, Option<Direction>)],
    ) -> Option<()> {
        for (k, &(to, facing)) in goals.iter().enumerate() {
            let dead_end = k + 1 == goals.len() && facing.is_none();
            let dirs: Vec<Direction> = match goals.get(k + 1) {
                _ if facing.is_some() => facing.into_iter().collect(),
                None => DIRS
                    .into_iter()
                    .filter(|d| {
                        let (dx, dy) = d.delta();
                        self.faceable((to.0 + dx, to.1 + dy))
                    })
                    .collect(),
                Some(&(next, _)) => vec![toward(to, next)],
            };
            let (ex, ey, ed, em) = self.route(from, opening, to, &dirs, dead_end)?;
            let (dx, dy) = ed.delta();
            let ahead = (ex + dx, ey + dy);
            if dead_end {
                self.keep_clear(ahead);
            }
            // A tunnel surfacing onto a stop carries on from the tile ahead.
            from = to;
            if em == Misc::UndergroundUp {
                if self.taken.contains(&ahead) && goals.get(k + 1).map(|g| g.0) != Some(ahead) {
                    return None;
                }
                from = ahead;
            }
            opening = None;
        }
        Some(())
    }

    /// Lay a belt shared by the items of `a` and `b`: from a head tile near
    /// its first goal through `goals`, the routes from `a` and `b` each
    /// side-loading one flank of that head. Heads nearest the goal go first.
    fn shared(
        &mut self,
        a: (Cell, Direction),
        b: (Cell, Direction),
        goals: &[(Cell, Option<Direction>)],
    ) -> Option<()> {
        let first = goals.first()?.0;
        let mut heads: Vec<(Cell, Direction)> = (-HEAD_REACH..=HEAD_REACH)
            .flat_map(|dx| (-HEAD_REACH..=HEAD_REACH).map(move |dy| (first.0 + dx, first.1 + dy)))
            .filter(|&h| h != first && (h.0 - first.0).abs() + (h.1 - first.1).abs() <= HEAD_REACH)
            .flat_map(|h| DIRS.map(|d| (h, d)))
            .collect();
        let near = |c: Cell| (c.0 - first.0).abs() + (c.1 - first.1).abs();
        heads.sort_by_key(|&(h, d)| (near((h.0 + d.delta().0, h.1 + d.delta().1)), near(h)));
        for (head, d) in heads {
            let side = |e: Direction| {
                let (ex, ey) = e.delta();
                (head.0 + ex, head.1 + ey)
            };
            let (left, right, back, ahead) = (
                side(d.left_side()),
                side(d.right_side()),
                side(d.opposite()),
                side(d),
            );
            let open = |c: Cell| in_grid(c, self.s) && !self.taken.contains(&c);
            if ![head, left, right].into_iter().all(open)
                || !(open(ahead) || ahead == first)
                || !self.faceable(back)
            {
                continue;
            }
            // Each source on each flank, its route laid before or after the belt.
            for (fl, fr, belt_first) in [(a, b, true), (b, a, true), (a, b, false), (b, a, false)] {
                let (taken, laid, n) = (self.taken.clone(), self.laid.clone(), self.paths.len());
                self.taken.extend([head, left, right, ahead]);
                self.laid.insert(head);
                self.paths.push(vec![(head.0, head.1, d, Misc::None)]);
                self.keep_clear(back);
                let belt = |me: &mut Self| me.run(ahead, None, goals);
                let laid_out = (!belt_first || belt(self).is_some())
                    .then(|| self.route(fl.0, Some(fl.1), left, &[d.right_side()], false))
                    .flatten()
                    .and_then(|_| self.route(fr.0, Some(fr.1), right, &[d.left_side()], false))
                    .and_then(|_| if belt_first { Some(()) } else { belt(self) });
                if laid_out.is_some() {
                    return Some(());
                }
                (self.taken, self.laid) = (taken, laid);
                self.paths.truncate(n);
            }
        }
        None
    }
}

/// The direction of the longer leg from `a` toward `b`.
fn toward(a: Cell, b: Cell) -> Direction {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    match (dx.abs() >= dy.abs(), dx >= 0, dy >= 0) {
        (true, true, _) => Direction::East,
        (true, false, _) => Direction::West,
        (false, _, true) => Direction::South,
        (false, _, false) => Direction::North,
    }
}
