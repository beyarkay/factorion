"""RL fine-tuning of an SFT denoiser (`denoise.py`) by online rejection-sampling
fine-tuning (RAFT; Dong et al., "RAFT: Reward rAnked FineTuning", 2023).

Every iteration builds `groups` fresh factories, blanks each to its markers,
and generates `group_size` builds of each the way the eval does, only hotter
(`temperature`). Each build earns the reward (raw throughput × cost efficiency
÷ reference), and the model takes a step of SFT's denoising loss toward each
factory's best build. SFT's loss on the iteration's lesson references rides
along (`sft_coef`): without it entity cost climbs and greedy refinement
decays. A policy gradient on the same builds learned far slower: one score
spread over a thousand sampled tiles is mostly noise (#484).

Usage:
    python rl.py --start-from <sft run id or .pt> --total-timesteps 3000000
"""

import copy
import os
import random
import time
from typing import Iterator, Optional

import factorion_rs
import numpy as np
import torch
import torch.optim as optim
import tqdm
import tyro

from denoise import CH_PART, free_mask, generate, legalize, load_denoiser, repower, score_world, world_to_state
from factorion import LESSON_IS_TRIAL, TRAINING_KINDS, Channel, Factory, LessonKind, blank_entities, str2ent
from sft import (
    assert_device_ok,
    boxed_factory,
    build_eval_factories,
    build_lesson,
    build_tight_factories,
    corrupt_states,
    cuda_env_info,
    denoise_step,
    generation_metrics,
    opened,
    packed_factory,
    resolve_checkpoint,
    squeezed,
    upload_replacing,
    wrapped,
)
from training_config import RlArgs, SftArgs, wsd_multiplier

# Far above the eval seeds (9M-11M); build_factory seeds numpy, which caps
# seeds at 2**32 - 1, so a run gets 10M seeds and run seeds up to 229.
_TRAIN_SEED_BASE = 2_000_000_000
_CH_FOOTPRINT = Channel.FOOTPRINT.value
_CH_ENT = Channel.ENTITIES.value
_ASM_ID = str2ent("assembling_machine_1").value
_BELT_IDS = [str2ent(n).value for n in ("transport_belt", "underground_belt", "splitter")]
# Builds per batched forward: bounds memory only.
_CHUNK = 256


def _signature(args: RlArgs) -> str:
    return (
        f"raft-s{args.size}-lr{args.lr:g}-g{args.groups}x{args.group_size}"
        f"-t{args.temperature:g}-sft{args.sft_coef:g}-arch{args.archive_coef:g}-tile{args.tile_cost_scale:g}"
        f"-from{os.path.basename(str(args.start_from)).removesuffix('.pt')}-seed{args.seed}"
    )


def _factories(args: RlArgs) -> Iterator[tuple[Optional[LessonKind], Factory, Factory, str]]:
    """Fresh training (kind, factory, task, pool) forever, kinds drawn
    uniformly. The task is what gets built and `pool` names its rollout/
    block: a trial (`"trial_"`); several lessons packed on one grid and built
    from their markers on the whole of it (`sft.packed_factory` then
    `sft.opened`, `pack_frac` of the lessons, `"pack_"`, no kind); one made
    tight (`sft.wrapped`, `wrap_frac`, `"wrap_"`) with up to three of its own
    tiles walled; or else the lesson itself (`""`), squeezed
    (`sft.squeezed`, `squeeze_frac`, `"squeezed_"`) or given the whole grid
    (`sft.opened`, `open_frac`, `"open_"`)."""
    rng = random.Random(args.seed)
    seed = _TRAIN_SEED_BASE + args.seed * 10_000_000
    while True:
        kind: Optional[LessonKind] = rng.choice(TRAINING_KINDS)
        seed += 1
        tight, room = rng.random(), rng.random()
        if LESSON_IS_TRIAL[kind]:
            factory, pool = build_lesson(kind, seed, args.size, args.box_frac), "trial_"
        elif tight < args.pack_frac:
            kind, factory, pool = None, packed_factory(seed, args.size), "pack_"
        elif tight < args.pack_frac + args.wrap_frac:
            boxed = boxed_factory(kind, seed, args.size)
            factory, pool = boxed and wrapped(boxed, seed), "wrap_"
        else:
            factory, pool = build_lesson(kind, seed, args.size, args.box_frac), ""
        if factory is None:
            continue
        task = factory
        if pool == "pack_":
            task = opened(factory)
        elif pool == "wrap_":
            task = squeezed(factory, 0, rng.randint(0, 3), seed) or factory
        elif pool == "" and room < args.squeeze_frac:
            if less := squeezed(factory, rng.randint(0, 3), rng.randint(0, 6), seed):
                task, pool = less, "squeezed_"
        elif pool == "" and room < args.squeeze_frac + args.open_frac:
            task, pool = opened(factory), "open_"
        yield kind, factory, task, pool


def rollout(model, batch, args: RlArgs, gen: SftArgs, generator) -> dict:
    """`group_size` builds of each (kind, factory, task) in `batch`, their
    scores, and the training targets: each task's best build (none when all
    its builds scored alike) and the lesson references."""
    device = next(model.parameters()).device
    G = args.group_size
    cond = torch.as_tensor(np.stack([world_to_state(blank_entities(t)[0].numpy()) for _, _, t, _ in batch]))
    cond = cond.to(device).repeat_interleave(G, 0)
    model.eval()
    outs = [generate(model, c, gen.gen_steps, gen.gen_refine, args.temperature, generator) for c in cond.split(_CHUNK)]
    typ, rec, part = (torch.cat([o[0][j] for o in outs]).cpu().numpy() for j in range(3))
    conf = torch.cat([o[1] for o in outs]).float().cpu().numpy()
    cond_np = cond[:, :CH_PART].cpu().numpy().astype(np.int64)
    worlds = [
        legalize(cond_np[i], typ[i], rec[i], part[i], conf[i]) for i in range(len(cond))
    ]
    if args.repair_power:
        worlds = [repower(w) for w in worlds]

    def score(i: int, world: np.ndarray) -> dict:
        s = score_world(world, batch[i // G][2].max_throughput, args.entity_cost_scale)
        s["score"] /= 1 + args.tile_cost_scale * s["tiles"]
        return s

    scores = [score(i, w) for i, w in enumerate(worlds)]
    t0 = time.time()
    routed = _route(worlds, scores, score, args) if args.route_belts else {}
    routed["route_seconds"] = time.time() - t0
    reward = np.array([s["score"] for s in scores]).reshape(-1, G)
    picks = [f * G + int(r.argmax()) for f, r in enumerate(reward) if r.max() > r.min()]
    best = [world_to_state(worlds[i]) for i in picks]
    keep = [b for b, i in zip(best, picks) if scores[i]["thput"] >= args.archive_min_thput]
    refs = [world_to_state(f.world_CWH) for _, f, _, pool in batch if pool != "trial_"]
    targets = {k: torch.as_tensor(np.stack(xs)).to(device) if xs else None for k, xs in (("best", best), ("refs", refs))}
    # How unlike each other a factory's builds are: the share of its free
    # tiles on which a build and the next one differ.
    free = free_mask(cond).cpu().numpy().reshape(-1, G, *typ.shape[1:])
    grouped = typ.reshape(free.shape)
    differ = (grouped != np.roll(grouped, 1, axis=1)) & free
    diversity = float(differ.sum() / max(free.sum(), 1))
    return {"scores": scores, "diversity": diversity, "keep": keep, "routed": routed, **targets}


def _route(worlds: list[np.ndarray], scores: list[dict], score, args: RlArgs) -> dict:
    """Re-lay the belts of up to `route_k` builds of each group whose best
    throughput is below `route_below`, those with the most assemblers first,
    and keep each routed build that scores higher than its original."""
    G = args.group_size
    picks: list[int] = []
    for f in range(len(worlds) // G):
        group = range(f * G, (f + 1) * G)
        if max(scores[i]["thput"] for i in group) < args.route_below:
            picks += sorted(group, key=lambda i: -int((worlds[i][_CH_ENT] == _ASM_ID).sum()))[: args.route_k]
    if not picks:
        return {}
    stripped = np.stack([worlds[i] for i in picks]).astype(np.int64)
    belt = np.isin(stripped[:, _CH_ENT], _BELT_IDS)
    for ch in (Channel.ENTITIES, Channel.DIRECTION, Channel.ITEMS, Channel.MISC):
        stripped[:, ch.value][belt] = 0
    seeds = [random.getrandbits(32) for _ in picks]
    routed = factorion_rs.py_route_belts_batch(np.ascontiguousarray(stripped.transpose(0, 2, 3, 1)), seeds)
    improved = 0
    for i, r in zip(picks, routed):
        if r is None:
            continue
        world = repower(np.ascontiguousarray(r.transpose(2, 0, 1)))
        s = score(i, world)
        if s["score"] > scores[i]["score"]:
            worlds[i], scores[i] = world, s
            improved += 1
    return {"routed_share": improved / len(picks)}


def update(model, optimizer, roll: dict, args: RlArgs, gen: SftArgs, replay=None) -> dict:
    """One optimizer step of SFT's denoising loss toward the best builds, plus
    `sft_coef` times it toward the lesson references and `archive_coef` times
    it toward `replay`, a batch of archived best builds."""
    stats: dict[str, float] = {}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for key, coef, targets in (
        ("losses/raft", 1.0, roll["best"]),
        ("losses/sft", args.sft_coef, roll["refs"]),
        ("losses/archive", args.archive_coef, replay),
    ):
        if targets is None:
            continue
        for t in targets.long().split(_CHUNK):
            w = len(t) / len(targets)
            loss, _ = denoise_step(model, t, corrupt_states(t, gen, model.noise_prior), gen, coef * w)
            stats[key] = stats.get(key, 0.0) + w * float(loss.detach())
    stats["optim/grad_norm"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
    optimizer.step()
    return stats


def rollout_metrics(batch, roll: dict, G: int) -> dict:
    """rollout/ stats, each of `_factories`' pools apart."""
    out: dict = {}
    pools: dict[str, dict[str, list[float]]] = {}
    for f, (kind, _, _, lesson) in enumerate(batch):
        group = roll["scores"][f * G : (f + 1) * G]
        thput = [s["thput"] for s in group]
        for pool in (lesson, *([f"{kind.name}/"] if kind else [])):
            p = pools.setdefault(pool, {})
            p.setdefault("thput", []).extend(thput)
            p.setdefault(f"thput@{G}", []).append(max(thput))
            p.setdefault("reward", []).extend(s["score"] for s in group)
            p.setdefault("entity_cost", []).extend(s["entity_cost"] for s in group)
            p.setdefault("tiles", []).extend(s["tiles"] for s in group)
    for pool, p in pools.items():
        out |= {f"rollout/{pool}{k}": float(np.mean(v)) for k, v in p.items()}
    out["rollout/diversity"] = roll["diversity"]
    out |= {f"rollout/{k}": v for k, v in roll["routed"].items()}
    return out


def train_rl(args: RlArgs):
    if args.start_from is None:
        raise SystemExit("--start-from is required: the SFT denoiser to fine-tune")
    t_start = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    assert_device_ok(device)
    model = load_denoiser(resolve_checkpoint(args.start_from, args.wandb_project_name, args.wandb_entity)[0], device)
    model.amp = args.amp and device.type == "cuda"
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=args.adam_epsilon)
    # Generation schedule and eval set as SFT's: eval/ at iteration 0 is the
    # base's own val/.
    gen = SftArgs(seed=args.seed, size=args.size, eval_best_of=args.eval_best_of, box_frac=args.box_frac)
    eval_factories = build_eval_factories(gen)
    # A quarter of the held-out lessons with less room than their references
    # used: two rows off the bounding box, or three of their tiles walled.
    tight_evals = {
        name: [(s, k, t) for s, k, f in eval_factories[::4] if not LESSON_IS_TRIAL[k] and (t := squeezed(f, rows, walls, s))]
        for name, rows, walls in (("squeeze2", 2, 0), ("wall3", 0, 3))
    }
    tight_evals["open"] = [(s, k, opened(f)) for s, k, f in eval_factories[::4] if not LESSON_IS_TRIAL[k]]
    tight_evals |= build_tight_factories(gen)
    tight_evals["pack_open"] = [(s, k, opened(f)) for s, k, f in tight_evals["pack"]]
    G = args.group_size
    steps_per_iter = args.groups * G * gen.gen_steps
    num_iterations = max(1, args.total_timesteps // steps_per_iter)
    run_name = _signature(args)
    print(f"RAFT on {device}: {num_iterations} iterations of {args.groups} factories x {G} builds")

    run = None
    if args.track:
        import wandb

        run = wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            config={**vars(args), **cuda_env_info(), "algo": "raft"},
            name=run_name,
            group=args.wandb_group,
            tags=["raft", *(args.tags or [])],
            id=args.wandb_run_id,
            resume="allow" if args.wandb_run_id else None,
        )
        wandb.define_metric("*", step_metric="global_step")

    key = f"eval/thput@{args.eval_best_of}"
    ckpt_out = f"artifacts/{run_name}.pt"
    best, uploaded, pending = -1.0, None, False
    stream = _factories(args)
    archive: list[np.ndarray] = []
    generator = torch.Generator(device=device).manual_seed(args.seed)
    global_step = 0
    for it in tqdm.trange(0, num_iterations + 1):
        metrics: dict = {"global_step": global_step}
        if it:
            lr = args.lr * wsd_multiplier(it - 1, num_iterations, args.warmup_iters, args.cooldown_frac, args.min_lr_ratio)
            optimizer.param_groups[0]["lr"] = lr
            t0 = time.time()
            batch = [next(stream) for _ in range(args.groups)]
            roll = rollout(model, batch, args, gen, generator)
            t1 = time.time()
            replay = None
            if archive:
                replay = torch.as_tensor(np.stack(random.sample(archive, min(args.groups, len(archive))))).to(device)
            metrics |= update(model, optimizer, roll, args, gen, replay)
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - args.ema_decay)
            archive = (archive + roll["keep"])[-args.archive_size :] if args.archive_size else []
            metrics["rollout/archive_size"] = len(archive)
            t2 = time.time()
            global_step += steps_per_iter
            metrics |= rollout_metrics(batch, roll, G)
            metrics |= {
                "global_step": global_step,
                "optim/lr": lr,
                "perf/rollout_seconds": t1 - t0,
                "perf/update_seconds": t2 - t1,
                "perf/sps": steps_per_iter / (t2 - t0),
            }
        if it % args.eval_every == 0 or it == num_iterations:
            t0 = time.time()
            # SFT's generation eval (`val/` there), keyed `eval/`.
            metrics |= {"eval/" + k.removeprefix("val/"): v for k, v in generation_metrics(ema, eval_factories, gen, device).items()}
            for name, factories in tight_evals.items():
                scores = generation_metrics(ema, factories, gen, device)
                metrics |= {f"eval/{name}/{k}": scores[f"val/{k}"] for k in (f"thput@{args.eval_best_of}", f"active@{args.eval_best_of}")}
            metrics["perf/eval_seconds"] = time.time() - t0
            tqdm.tqdm.write(
                f"iter {it} step {global_step} | {key} {metrics[key]:.3f} "
                f"trial {metrics.get(f'eval/trial_thput@{args.eval_best_of}', 0.0):.3f}"
            )
            if metrics[key] > best:
                best = metrics[key]
                os.makedirs("artifacts", exist_ok=True)
                torch.save({"arch": ema.arch, "model": ema.state_dict()}, ckpt_out)
                pending = True
            if run is not None and pending and time.time() - t_start >= 60 * args.min_upload_minutes:
                uploaded = upload_replacing(
                    run, run_name, [ckpt_out], {"best_eval_throughput": best}, ["latest", f"thp{best:.3f}"], uploaded
                )
                pending = False
        if run is not None:
            run.log(metrics)
    if run is not None:
        run.summary[f"best_{key}"] = best
        run.finish()
    return ema


if __name__ == "__main__":
    train_rl(tyro.cli(RlArgs))
