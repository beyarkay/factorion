"""Tests for RL fine-tuning of the denoiser (rl.py)."""

import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import rl  # noqa: E402
from denoise import DenoiserUNet, built_tiles, load_denoiser, world_to_state  # noqa: E402
from helpers import TINY, Channel, rs_throughput, str2ent  # noqa: E402
from rl import _factories, rollout, update  # noqa: E402
from training_config import RlArgs, SftArgs  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")


def test_trains_toward_each_factorys_best_build(monkeypatch):
    """A factory's best build is a target, the smaller of two that score alike."""
    scores, tiles, worlds = iter([0.1, 0.5, 0.2, 0.3, 0.3, 0.3]), iter([0, 0, 0, 5, 2, 9]), []

    def fake_score(world, *_):
        worlds.append(world)
        return {"score": next(scores), "thput": 0.0, "entity_cost": 0.0, "tiles": next(tiles)}

    monkeypatch.setattr(rl, "score_world", fake_score)
    model = DenoiserUNet(**TINY)
    args = RlArgs(groups=2, group_size=3, prune_targets=False)
    stream = _factories(args)
    roll = rollout(model, [next(stream), next(stream)], args, SftArgs(gen_steps=2, gen_refine=1), None)
    assert roll["best"].shape[0] == 2 and 0 < roll["diversity"] <= 1
    for target, world in zip(roll["best"], (worlds[1], worlds[4])):
        assert torch.equal(target.cpu(), torch.as_tensor(world_to_state(world)))
    assert len(roll["keep"]) == 0  # the fake builds deliver nothing
    stats = update(model, torch.optim.Adam(model.parameters(), lr=1e-3), roll, args, SftArgs(), replay=roll["best"])
    assert stats["losses/raft"] > 0 and stats["losses/archive"] > 0


def test_squeezed_lessons_keep_markers_and_lose_room():
    stream = _factories(RlArgs(squeeze_frac=1.0, open_frac=0.0))
    tight = 0
    for kind, factory, task in (next(stream) for _ in range(12)):
        ent, built = task.world_CWH[Channel.ENTITIES.value], factory.world_CWH[Channel.ENTITIES.value]
        if task is factory:
            continue
        tight += 1
        markers = (built == str2ent("source").value) | (built == str2ent("sink").value)
        assert torch.equal(ent != 0, markers) and task.max_throughput == factory.max_throughput
        free = lambda f: (f.world_CWH[Channel.FOOTPRINT.value] != 0).sum()  # noqa: E731
        assert free(task) < free(factory)
    assert tight


def test_opened_lessons_have_the_whole_grid():
    stream = _factories(RlArgs(squeeze_frac=0.0, open_frac=1.0))
    opened = [task for kind, factory, task in (next(stream) for _ in range(12)) if task is not factory]
    assert opened and all(bool((t.world_CWH[Channel.FOOTPRINT.value] != 0).all()) for t in opened)


def test_targets_keep_only_what_their_throughput_needs(monkeypatch):
    """A pruned reference still delivers all it did; a build that delivers
    nothing prunes to an empty target."""
    scores = iter([0.1, 0.5, 0.2, 0.4, 0.3, 0.2])
    monkeypatch.setattr(rl, "score_world", lambda *_: {"score": next(scores), "thput": 0.0, "entity_cost": 0.0, "tiles": 0})
    args = RlArgs(groups=2, group_size=3, open_frac=0.0, squeeze_frac=0.0)
    stream = (b for b in _factories(args) if not rl.LESSON_IS_TRIAL[b[0]])
    batch = [next(stream), next(stream)]
    roll = rollout(DenoiserUNet(**TINY), batch, args, SftArgs(gen_steps=2, gen_refine=1), None)
    assert all(built_tiles(t[:6].cpu().numpy()) == 0 for t in roll["best"]) and 0 <= roll["pruned"] <= 1
    for target, (_, factory, _) in zip(roll["refs"], batch):
        lean = target[:6].cpu().long()
        assert (lean[0] != 0).sum() <= (factory.world_CWH[0] != 0).sum()
        assert abs(rs_throughput(lean.permute(1, 2, 0))[0] - factory.max_throughput) < 1e-6


def test_rl_trains_a_denoiser_checkpoint(tmp_path):
    """`rl.py --start-from <denoiser>` runs end to end and saves a checkpoint
    the denoiser loader reads back."""
    model = DenoiserUNet(**TINY)
    start = tmp_path / "dn.pt"
    torch.save({"arch": model.arch, "model": model.state_dict()}, start)
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO, "rl.py"), "--start-from", str(start), "--groups", "2",
         "--group-size", "2", "--total-timesteps", "64", "--eval-best-of", "1", "--size", "15"],
        cwd=tmp_path,
        env={**os.environ, "CI": "1", "WANDB_MODE": "disabled"},
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert ": 2 iterations of 2 factories x 2 builds" in proc.stdout
    (saved,) = (tmp_path / "artifacts").glob("raft-*.pt")
    assert load_denoiser(saved).arch == model.arch
