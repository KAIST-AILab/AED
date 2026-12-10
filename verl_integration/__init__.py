# Copyright 2025 appgen / UED-GRPO integration.
#
# Marks verl_integration as a regular package so `from verl_integration.mobilegui
# import build_appgen_envs, appgen_projection` and `from verl_integration.ued_bridge
# import UEDBridge` (spliced into the verl-agent tree by patch_verl_agent.py)
# resolve deterministically once /opt/verl-agent is on PYTHONPATH — rather than
# relying on implicit-namespace-package resolution, which could break if a second
# `verl_integration` directory ever appeared earlier on sys.path.
#
# Intentionally side-effect-free: importing this package must NOT pull in torch,
# verl, or the generation stack, so the unit tests (tests/test_mobilegui.py) and
# the Phase-1 (UED-disabled) image can import the subpackages without those deps.
