"""Exercise AppGen registration and construction without initializing a GPU."""

from inspect import getsource
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def main():
    import flash_attn
    import train_swift
    import vllm
    from agent_system.environments.env_manager import make_envs
    from agent_system.reward_manager import EpisodeRewardManager
    from verl_integration.mobilegui import build_appgen_envs
    from verl_integration.strict_ued_contract import (
        check_dense_reward_coordinate_parity, check_teacher_score_then_replay,
    )
    from verl_integration.ued_bridge import UEDBridge

    assert f"{build_appgen_envs.__name__}(" in getsource(make_envs)
    assert EpisodeRewardManager and train_swift.materialize_proposals
    with TemporaryDirectory() as directory:
        config = SimpleNamespace(env=SimpleNamespace(
            env_name="appgen/MobileGUI", preload_envs="", env_pool="",
            output_dir=Path(directory), async_pool_workers=0, async_pool_depth=0,
            offline_pool_only=True, upfront_score=False,
        ))
        bridge = UEDBridge.from_config(config)
        assert bridge.teacher is not None and bridge.args.offline_pool_only
    check_teacher_score_then_replay()
    check_dense_reward_coordinate_parity()
    print(f"AppGen bridge enabled, vLLM {vllm.__version__}, FlashAttention {flash_attn.__version__}")


if __name__ == "__main__":
    main()
