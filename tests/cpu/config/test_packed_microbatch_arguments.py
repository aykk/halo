#!/usr/bin/env python
"""``packed_microbatch_tokens`` is one field of one bundle that both on-policy GRPO configs mix in, validated there and
kept as declared, and the online script hands it to the trainer. ``HALO_PACKED_MICROBATCH_TOKENS`` never fills it: the
trainer takes the variable's budget at construction where the run can pack, so neither script's attention pick reads it."""

import ast
import dataclasses
import re

import pytest

from halo.configs.grpo import PackedMicrobatchArguments
from halo.configs.grpo_environmental import AsyncRolloutConfig
from halo.configs.grpo_online import OnlineGRPOScriptArguments
from tests.common.repo import REPO_ROOT

_KNOB = "packed_microbatch_tokens"
_ENV = "HALO_PACKED_MICROBATCH_TOKENS"
_CONFIGS = (OnlineGRPOScriptArguments, AsyncRolloutConfig)


@pytest.mark.parametrize("config", _CONFIGS)
def test_both_configs_take_the_knob_from_the_bundle_alone(config):
    assert issubclass(config, PackedMicrobatchArguments)
    (field,) = [f for f in dataclasses.fields(config) if f.name == _KNOB]
    (bundled,) = [f for f in dataclasses.fields(PackedMicrobatchArguments) if f.name == _KNOB]
    assert field.default is None and field.metadata is bundled.metadata


@pytest.mark.parametrize("config", _CONFIGS)
def test_the_budget_is_unset_or_an_integer_of_at_least_two(config):
    assert getattr(config(), _KNOB) is None
    assert getattr(config(**{_KNOB: 2}), _KNOB) == 2
    for bad in (1, 0, -8, 4096.0, True):
        with pytest.raises(ValueError, match=_KNOB):
            config(**{_KNOB: bad})


@pytest.mark.parametrize("config", _CONFIGS)
@pytest.mark.parametrize("raw", ["4096", "1", "0", "", "many"])
def test_the_env_budget_leaves_the_config_as_declared(config, monkeypatch, raw):
    monkeypatch.setenv(_ENV, raw)
    assert getattr(config(), _KNOB) is None
    assert getattr(config(**{_KNOB: 512}), _KNOB) == 512


def test_both_scripts_pick_their_attention_from_the_declared_field_alone():
    """With the variable kept out of the config, a run it offers a budget loads on the base's backend."""
    scripts = REPO_ROOT / "scripts" / "training" / "grpo"
    environmental = (scripts / "environmental.py").read_text(encoding="utf-8")
    online = (scripts / "online.py").read_text(encoding="utf-8")
    assert "packed_microbatches=async_config.packed_microbatch_tokens is not None" in environmental
    assert "packed_microbatches=args.packed_microbatch_tokens is not None" in online


def test_only_the_trainer_and_the_rank_check_read_the_env_budget():
    """A reader before the trainer's construction (a script, a config) would act on a budget the run then leaves."""
    read = re.compile(rf"default_packed_microbatch_tokens\(|environ[^\n]*{_ENV}|getenv\([^\n]*{_ENV}")
    readers = {
        path.relative_to(REPO_ROOT).as_posix()
        for root in ("halo", "scripts")
        for path in (REPO_ROOT / root).rglob("*.py")
        if read.search(path.read_text(encoding="utf-8"))
    }
    assert readers == {
        "halo/env.py",
        "halo/distributed/rank_uniform_env.py",
        "halo/trainers/grpo/rounds/packed_rounds.py",
    }


def test_the_online_script_hands_the_knob_to_the_trainer():
    tree = ast.parse((REPO_ROOT / "scripts" / "training" / "grpo" / "online.py").read_text())
    forwarded = {
        keyword.arg: ast.unparse(keyword.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "trainer_cls"
        for keyword in node.keywords
    }
    assert forwarded[_KNOB] == f"args.{_KNOB}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
