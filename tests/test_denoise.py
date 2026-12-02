"""Tests for the whole-factory denoiser (denoise.py)."""

import os
import sys

import numpy as np
import pytest
import torch

import factorion_rs

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from helpers import TINY, Channel, LessonKind, blank_entities, build_factory, str2ent  # noqa: E402
from factorion import FULL_FACTORY_KINDS, LESSON_IS_TRIAL, Factory, apply_placement_action, items  # noqa: E402
from denoise import (  # noqa: E402
    _BELT_ENT_IDS,
    STATE_CHANNELS,
    DenoiserUNet,
    TYPES,
    built_tiles,
    corrupt,
    free_mask,
    generate,
    legalize,
    noise_tokens,
    part_map,
    run_denoise_eval,
    score_world,
    state_to_tokens,
    tokens_to_state,
    world_to_state,
)
from training_config import SharedArgs  # noqa: E402

_ASM = str2ent("assembling_machine_1").value


def _factory(size, kind, seed) -> Factory:
    factory = build_factory(size=size, kind=kind, seed=seed)
    assert factory is not None
    return factory


def _tokens(world_CWH):
    state = torch.from_numpy(world_to_state(world_CWH))[None]
    return state, [t[0].numpy() for t in state_to_tokens(state)]


@pytest.mark.parametrize("kind", [k for k in FULL_FACTORY_KINDS if not LESSON_IS_TRIAL[k]], ids=lambda k: k.name)
def test_every_training_factory_is_a_reachable_target(kind):
    """Every solved factory is expressible in tokens, and decoding its tokens
    onto its blank markers rebuilds it exactly — and it flows."""
    for seed in range(2):
        factory = _factory(size=SharedArgs.size, kind=kind, seed=seed)
        state, (typ, rec, part) = _tokens(factory.world_CWH)
        free = free_mask(state)
        assert torch.equal(tokens_to_state(state, free, *(torch.from_numpy(t)[None] for t in (typ, rec, part))), state.long())
        cond = blank_entities(factory)[0].numpy().astype(np.int64)
        world = legalize(cond, typ, rec, part, np.ones(typ.shape))
        assert np.array_equal(world, state[0, :-1].numpy()), seed
        assert score_world(world, factory.max_throughput, 0.0)["thput_raw"] > 0


@pytest.mark.parametrize("kind", [k for k in FULL_FACTORY_KINDS if not LESSON_IS_TRIAL[k]], ids=lambda k: k.name)
def test_engine_ignores_belt_items(kind):
    """Belt-ish tiles may hold any item, the model's routing label, without
    changing what the factory delivers."""
    world = _factory(size=SharedArgs.size, kind=kind, seed=0).world_CWH.permute(1, 2, 0).numpy().astype(np.int64)
    belt = np.isin(world[..., Channel.ENTITIES.value], _BELT_ENT_IDS)
    assert belt.any()
    labelled = world.copy()
    labelled[..., Channel.ITEMS.value][belt] = np.random.default_rng(0).integers(1, len(items), belt.sum())
    for fn in (factorion_rs.simulate_throughput, factorion_rs.py_sink_deliveries):
        assert fn(labelled) == fn(world)


def test_belts_without_flow_keep_their_label():
    """A belt nothing flows over keeps the label it was given; a flowing one
    takes the item that flows over it."""
    world = _factory(size=SharedArgs.size, kind=LessonKind.MOVE_ONE_ITEM, seed=0).world_CWH.numpy().astype(np.int64)
    ent, it = world[Channel.ENTITIES.value], world[Channel.ITEMS.value]
    flowing = np.isin(ent, _BELT_ENT_IDS)
    x, y = np.argwhere(ent == 0)[0]
    ent[x, y], it[x, y], world[Channel.DIRECTION.value, x, y] = str2ent("transport_belt").value, 7, 1
    it[flowing] = 7
    state = world_to_state(world)
    assert state[Channel.ITEMS.value, x, y] == 7
    assert (state[Channel.ITEMS.value][flowing] != 7).all()


def test_a_confident_prediction_decodes_to_the_factory():
    """Logits that put all their mass on a solved factory's tokens decode,
    through `pick` and `legalize`, to exactly that factory — assemblers and
    splitters included."""
    model = DenoiserUNet(**TINY)
    for kind in (LessonKind.SPLITTER_1IN, LessonKind.MIRRORED_2IN):
        factory = _factory(15, kind, 0)
        state, toks = _tokens(factory.world_CWH)
        targets = [torch.from_numpy(t)[None] for t in toks]
        logits = torch.cat(
            [100 * torch.nn.functional.one_hot(t, n).permute(0, 3, 1, 2).float() for t, n in zip(targets, model.head_sizes)],
            dim=1,
        )
        picked = [t[0].numpy() for t in model.pick(logits)]
        cond = blank_entities(factory)[0].numpy().astype(np.int64)
        world = legalize(cond, picked[0], picked[1], picked[2], np.ones(picked[0].shape))
        assert np.array_equal(world, state[0, :-1].numpy()), kind


class TestLegalize:
    def _asm_factory(self):
        return _factory(size=15, kind=LessonKind.SAME_SIDE_1IN, seed=0)

    def test_assembler_fragment_is_dropped(self):
        """A lone assembler tile must not reach the simulator, which would
        score it as a whole machine."""
        factory = self._asm_factory()
        _, (typ, rec, part) = _tokens(factory.world_CWH)
        x, y = map(int, np.argwhere(factory.world_CWH.numpy()[0] == _ASM)[0])
        frag = np.zeros_like(typ)
        frag[x, y] = typ[x, y]
        cond = blank_entities(factory)[0].numpy().astype(np.int64)
        world = legalize(cond, frag, rec, part, np.ones(typ.shape))
        assert not (world[0] == _ASM).any()

    def test_majority_of_a_footprint_places_the_whole_machine(self):
        factory = self._asm_factory()
        solved = factory.world_CWH.numpy()
        state, (typ, rec, part) = _tokens(solved)
        x, y = map(int, np.argwhere(solved[0] == _ASM)[0])  # an anchor (min corner)
        holes = typ.copy()
        holes[x, y] = holes[x + 1, y + 1] = holes[x + 2, y] = 0
        cond = blank_entities(factory)[0].numpy().astype(np.int64)
        world = legalize(cond, holes, rec, part, np.ones(typ.shape))
        assert np.array_equal(world, state[0, :-1].numpy())


class TestCorrupt:
    def test_levels_zero_and_one(self):
        state = torch.stack([torch.from_numpy(world_to_state(_factory(size=9, kind=LessonKind.MOVE_ONE_ITEM, seed=s).world_CWH)) for s in range(4)])
        free = free_mask(state)
        clean = state_to_tokens(state)
        prior = torch.full((len(TYPES),), 1.0 / len(TYPES))
        kept = corrupt(clean, free, torch.zeros(4), prior)
        assert all(torch.equal(a, b) for a, b in zip(kept, clean))
        noisy = corrupt(clean, free, torch.ones(4), prior)
        noisy_state = tokens_to_state(state, free, *noisy)
        # Fixed tiles keep their tokens; only their power follows the noise's poles.
        tokens = [c for c in range(STATE_CHANNELS) if c != Channel.POWER.value]
        fixed = ~free.unsqueeze(1).expand(-1, len(tokens), -1, -1)
        assert torch.equal(noisy_state[:, tokens][fixed], state.long()[:, tokens][fixed])
        assert (noisy[0][free] != clean[0][free]).any()


@pytest.mark.parametrize("size", [7, 15, 22])
def test_model_is_fully_convolutional(size):
    state = torch.zeros(2, STATE_CHANNELS, size, size, dtype=torch.long)
    state[:, 4] = 1
    logits = DenoiserUNet(**TINY)(state)
    assert logits.shape[2:] == (size, size)


@pytest.mark.parametrize("seed", range(4))
def test_legalized_noise_is_buildable_by_placement_actions(seed):
    """Whatever token grid it gets, `legalize` returns a world that placement
    actions rebuild exactly from the blank one: the denoiser is never
    credited for a factory that couldn't be placed."""
    factory = _factory(15, LessonKind.SPLITTER_1IN, seed)
    cond = blank_entities(factory)[0].numpy().astype(np.int64)
    prior = torch.full((len(TYPES),), 1.0 / len(TYPES))
    typ, rec, part = (t[0].numpy() for t in noise_tokens(prior, (1, 15, 15), torch.Generator().manual_seed(seed)))
    world = legalize(cond, typ, rec, part, np.ones(typ.shape))

    built = torch.from_numpy(cond.copy())
    ent = Channel.ENTITIES.value
    for x, y in zip(*np.nonzero((world[ent] != 0) & (cond[ent] == 0) & (part_map(world) == 0))):
        e, d, item, misc = (int(v) for v in world[:4, x, y])
        assert apply_placement_action(built, {"xy": (x, y), "entity": e, "direction": d, "item": item, "misc": misc}) is None
    assert np.array_equal(built.numpy(), world)


def test_generate_never_edits_the_markers():
    factory = _factory(size=11, kind=LessonKind.MOVE_ONE_ITEM, seed=1)
    cond = torch.from_numpy(world_to_state(blank_entities(factory)[0])).long()[None].repeat(3, 1, 1, 1)
    toks, conf, converged, n_refine = generate(DenoiserUNet(**TINY).eval(), cond, steps=2, refine=2)
    state = tokens_to_state(cond, free_mask(cond), *toks)
    fixed = ~free_mask(cond)
    assert torch.equal(state[:, 0][fixed], cond[:, 0][fixed])
    assert conf.shape == (3, 11, 11) and converged.shape == n_refine.shape == (3,)


def test_trace_records_every_step_ending_at_the_result():
    factory = _factory(size=11, kind=LessonKind.MOVE_ONE_ITEM, seed=1)
    cond = torch.from_numpy(world_to_state(blank_entities(factory)[0])).long()[None].repeat(2, 1, 1, 1)
    trace: list = []
    toks, _, _, n_refine = generate(DenoiserUNet(**TINY).eval(), cond, steps=3, refine=4, trace=trace)
    assert len(trace) == 3 + int(n_refine.max())
    assert all(torch.equal(a, b) for a, b in zip(trace[-1][0], toks))


def test_start_tokens_are_what_the_first_pass_sees():
    factory = _factory(size=11, kind=LessonKind.MOVE_ONE_ITEM, seed=1)
    cond = torch.from_numpy(world_to_state(blank_entities(factory)[0])).long()[None]
    solved = torch.from_numpy(world_to_state(factory.world_CWH)).long()[None]
    mask = free_mask(cond) & (solved[:, 0] != 0)
    assert mask.any()
    net = DenoiserUNet(**TINY).eval()
    seen = []
    net.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    generate(net, cond, steps=2, refine=0, start=(state_to_tokens(solved), mask))
    assert torch.equal(seen[0][:, 0][mask], solved[:, 0][mask])


def test_built_tiles_counts_only_what_was_built():
    factory = _factory(size=15, kind=LessonKind.MOVE_ONE_ITEM, seed=0)
    assert built_tiles(blank_entities(factory)[0].numpy()) == 0 < built_tiles(factory.world_CWH)


def test_eval_pools_trials_apart_and_records_each_factory():
    kinds = [LessonKind.MOVE_ONE_ITEM, LessonKind.TRIAL_RECIPE_TREE_DEPTH_1]
    factories = [(s, k, _factory(size=15, kind=k, seed=s)) for k in kinds for s in range(2)]
    records: list[dict] = []
    out = run_denoise_eval(
        DenoiserUNet(**TINY), factories, torch.device("cpu"), best_of=3, steps=1, refine=1,
        temperature=1.0, cost_scale=0.001, seed=0, records=records,
    )
    assert set(out) >= {"thput@1", "thput@3", "trial_thput@3", "per_kind@3", "converged_frac"}
    assert out["n_trials"] == 2
    assert len(out["unpowered"]) == 2 and all("unpowered" in r for r in records)
    assert len(out["tiles"]) == 2 and out["tile_eff"] >= 0 and 0 <= out["beat_frac"] <= 1
    assert all(0 <= a <= 1 for a in out["active"]) and 0 <= out["useful"] <= 1
    assert set(out["per_kind@3"]) == {k.name for k in kinds}
    assert out["thput@3"] >= out["thput@1"]
    assert [(r["seed"], r["kind"]) for r in records] == [(s, k.name) for s, k, _ in factories]


def test_belt_labels_can_be_left_out_of_the_loss():
    """With `train_belt_labels` off, a wrong belt label costs nothing, while
    an assembler's recipe still does."""
    model = DenoiserUNet(**TINY)
    state, toks = _tokens(_factory(15, LessonKind.MIRRORED_2IN, 0).world_CWH)
    clean = [torch.from_numpy(t)[None] for t in toks]
    logits = model(state.long())
    belt = torch.from_numpy(np.isin(state[0, Channel.ENTITIES.value].numpy(), _BELT_ENT_IDS))[None]
    wrong_belts = (clean[0], torch.where(belt, (clean[1] + 1) % model.head_sizes[1], clean[1]), clean[2])
    model.train_belt_labels = False
    assert torch.isclose(model.losses(logits, wrong_belts, free_mask(state))["recipe"], model.losses(logits, clean, free_mask(state))["recipe"])
    model.train_belt_labels = True
    assert not torch.isclose(model.losses(logits, wrong_belts, free_mask(state))["recipe"], model.losses(logits, clean, free_mask(state))["recipe"])
