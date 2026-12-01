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
from typing import Iterator

import numpy as np
import torch
import torch.optim as optim
import tqdm
import tyro

import factorion_rs

from denoise import CH_PART, free_mask, generate, legalize, load_denoiser, repower, score_world, world_to_state
from factorion import LESSON_IS_TRIAL, TRAINING_KINDS, Channel, Factory, LessonKind, blank_entities
from sft import (
    assert_device_ok,
    build_eval_factories,
    build_lesson,
    corrupt_states,
    cuda_env_info,
    denoise_step,
    generation_metrics,
    opened,
    resolve_checkpoint,
    squeezed,
    upload_replacing,
)
from stitch import Join, decompose
from training_config import RlArgs, SftArgs, wsd_multiplier

# Far above the eval seeds (9M-11M); build_factory seeds numpy, which caps
# seeds at 2**32 - 1, so a run gets 10M seeds and run seeds up to 229.
_TRAIN_SEED_BASE = 2_000_000_000
_CH_FOOTPRINT = Channel.FOOTPRINT.value
# Builds per batched forward: bounds memory only.
_CHUNK = 256


def _signature(args: RlArgs) -> str:
    return (
        f"raft-s{args.size}-lr{args.lr:g}-g{args.groups}x{args.group_size}"
        f"-t{args.temperature:g}-sft{args.sft_coef:g}-arch{args.archive_coef:g}-tile{args.tile_cost_scale:g}"
        f"-from{os.path.basename(str(args.start_from)).removesuffix('.pt')}-seed{args.seed}"
    )


def _factories(args: RlArgs) -> Iterator[tuple[LessonKind, Factory, Factory]]:
    """Fresh training (kind, factory, task) forever, kinds drawn uniformly. The
    task is what gets built: the factory itself, the lesson squeezed
    (`sft.squeezed`, `squeeze_frac` of the time) or given the whole grid
    (`sft.opened`, `open_frac`)."""
    rng = random.Random(args.seed)
    seed = _TRAIN_SEED_BASE + args.seed * 10_000_000
    while True:
        kind = rng.choice(TRAINING_KINDS)
        seed += 1
        factory = build_lesson(kind, seed, args.size, args.box_frac)
        if factory is None:
            continue
        task, room = None, rng.random()
        if LESSON_IS_TRIAL[kind]:
            pass
        elif room < args.squeeze_frac:
            task = squeezed(factory, rng.randint(0, 3), rng.randint(0, 6), seed)
        elif room < args.squeeze_frac + args.open_frac:
            task = opened(factory)
        yield kind, factory, task or factory


def _stitchable(args: RlArgs) -> Iterator[tuple[Factory, np.ndarray, np.ndarray, Join]]:
    """Fresh depth-2 trials `stitch.decompose` can cut, with their two stages."""
    rng = random.Random(args.seed)
    seed = _TRAIN_SEED_BASE + args.seed * 10_000_000 + 5_000_000
    while True:
        seed += 1
        factory = build_lesson(LessonKind.TRIAL_RECIPE_TREE_DEPTH_2, seed, args.size, args.box_frac)
        if factory is not None and (cut := decompose(factory.world_CWH.numpy(), rng)):
            yield factory, *cut


def rollout(model, batch, args: RlArgs, gen: SftArgs, generator, cuts=()) -> dict:
    """`group_size` builds of each (kind, factory, task) in `batch`, their
    scores, and the training targets: each task's best build (none when all
    its builds scored alike) and the lesson references. Each trial in `cuts`
    (`_stitchable`) has its two stages built the same way; where both stages
    deliver, their best builds joined are one more target."""
    device = next(model.parameters()).device
    G = args.group_size
    tasks = [blank_entities(t)[0].numpy() for _, _, t in batch] + [stage for _, one, two, _ in cuts for stage in (one, two)]
    cond = torch.as_tensor(np.stack([world_to_state(t) for t in tasks]))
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
    scores = [
        score_world(w, batch[i // G][2].max_throughput, args.entity_cost_scale)
        for i, w in enumerate(worlds[: len(batch) * G])
    ]
    for s in scores:
        s["score"] /= 1 + args.tile_cost_scale * s["tiles"]
    reward = np.array([s["score"] for s in scores]).reshape(-1, G)
    picks = [f * G + int(r.argmax()) for f, r in enumerate(reward) if r.max() > r.min()]
    best = [world_to_state(worlds[i]) for i in picks]
    keep = [b for b, i in zip(best, picks) if scores[i]["thput"] >= args.archive_min_thput]
    stitched = 0
    for k, (factory, _, _, join) in enumerate(cuts):
        stages = []
        for lo in ((len(batch) + 2 * k) * G, (len(batch) + 2 * k + 1) * G):
            rates = [factorion_rs.simulate_throughput(np.ascontiguousarray(w.transpose(1, 2, 0)))[0] for w in worlds[lo : lo + G]]
            stages.append((max(rates), worlds[lo + int(np.argmax(rates))]))
        if min(rate for rate, _ in stages) > 0:
            whole = repower(join(stages[0][1], stages[1][1]))
            if score_world(whole, factory.max_throughput, args.entity_cost_scale)["thput"] > 0:
                # A stitched factory is rare and no single build repeats it: it is always worth replaying.
                best.append(world_to_state(whole))
                keep.append(best[-1])
                stitched += 1
    refs = [world_to_state(f.world_CWH) for kind, f, _ in batch if not LESSON_IS_TRIAL[kind]]
    targets = {k: torch.as_tensor(np.stack(xs)).to(device) if xs else None for k, xs in (("best", best), ("refs", refs))}
    # How unlike each other a factory's builds are: the share of its free
    # tiles on which a build and the next one differ.
    free = free_mask(cond).cpu().numpy().reshape(-1, G, *typ.shape[1:])
    grouped = typ.reshape(free.shape)
    differ = (grouped != np.roll(grouped, 1, axis=1)) & free
    diversity = float(differ.sum() / max(free.sum(), 1))
    return {"scores": scores, "diversity": diversity, "keep": keep, "stitched": stitched / max(len(cuts), 1), **targets}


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
    """rollout/ stats, lessons, squeezed lessons and trials pooled apart."""
    out: dict = {}
    pools: dict[str, dict[str, list[float]]] = {}
    for f, (kind, factory, task) in enumerate(batch):
        group = roll["scores"][f * G : (f + 1) * G]
        thput = [s["thput"] for s in group]
        free = (task.world_CWH[_CH_FOOTPRINT] != 0).sum() - (factory.world_CWH[_CH_FOOTPRINT] != 0).sum()
        lesson = "" if task is factory else "squeezed_" if free < 0 else "open_"
        for pool in ("trial_" if LESSON_IS_TRIAL[kind] else lesson, f"{kind.name}/"):
            p = pools.setdefault(pool, {})
            p.setdefault("thput", []).extend(thput)
            p.setdefault(f"thput@{G}", []).append(max(thput))
            p.setdefault("reward", []).extend(s["score"] for s in group)
            p.setdefault("entity_cost", []).extend(s["entity_cost"] for s in group)
            p.setdefault("tiles", []).extend(s["tiles"] for s in group)
    for pool, p in pools.items():
        out |= {f"rollout/{pool}{k}": float(np.mean(v)) for k, v in p.items()}
    out["rollout/diversity"] = roll["diversity"]
    out["rollout/stitched"] = roll["stitched"]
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
    stitchable = _stitchable(args)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    global_step = 0
    for it in tqdm.trange(0, num_iterations + 1):
        metrics: dict = {"global_step": global_step}
        if it:
            lr = args.lr * wsd_multiplier(it - 1, num_iterations, args.warmup_iters, args.cooldown_frac, args.min_lr_ratio)
            optimizer.param_groups[0]["lr"] = lr
            t0 = time.time()
            batch = [next(stream) for _ in range(args.groups)]
            cuts = [next(stitchable) for _ in range(args.stitch_groups)]
            roll = rollout(model, batch, args, gen, generator, cuts)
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
                metrics[f"eval/{name}/thput@{args.eval_best_of}"] = generation_metrics(ema, factories, gen, device)[key.replace("eval/", "val/")]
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
