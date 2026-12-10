# Copyright 2025 appgen / UED-GRPO integration.
#
# Mirror of verl-agent's per-env package __init__ surface:
#   /private/tmp/verl-agent-src/agent_system/environments/env_package/search/__init__.py:16-17
# which re-exports the projection function and the env-factory so that
# env_manager.make_envs can build the worker and base.py can call the
# projection. We expose the same two names for the mobilegui (AppGen) env.

from .projection import appgen_projection
from .envs import build_appgen_envs
