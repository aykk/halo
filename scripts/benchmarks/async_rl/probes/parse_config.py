#!/usr/bin/env python
"""parse a benchmark config as the environmental grpo script does and print what packing resolved to: a cpu check
that a config holds no key the tree refuses, before a gpu job loads the model.

    python scripts/benchmarks/async_rl/probes/parse_config.py <config.yaml>
"""

from trl import GRPOConfig

from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.entrypoints.script import parse_script_args

if __name__ == "__main__":
    _, env_config, async_config, grpo_config, model_config, _ = parse_script_args(
        EnvironmentalGRPOScriptArguments,
        EnvironmentConfig,
        AsyncRolloutConfig,
        GRPOConfig,
        ModelArguments,
        ParallelismArguments,
    )
    print(
        f"PARSED model={model_config.model_name_or_path} packed_microbatch_tokens="
        f"{async_config.packed_microbatch_tokens} rollout_max_tokens={async_config.rollout_max_tokens} "
        f"max_turns={env_config.max_turns} gradient_accumulation_steps={grpo_config.gradient_accumulation_steps} "
        f"max_steps={grpo_config.max_steps}"
    )
