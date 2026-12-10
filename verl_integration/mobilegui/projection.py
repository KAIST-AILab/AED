# Copyright 2025 appgen / UED-GRPO integration.
#
# AppGen (mobilegui) action projection for verl-agent.
#
# Signature + contract mirror:
#   /private/tmp/verl-agent-src/agent_system/environments/env_package/search/projection.py:34
#     def search_projection(actions: List[str]) -> Tuple[List[str], List[int]]
#     -> returns (results, valids); valids[i] in {0, 1}.
#   base.py consumes it at
#   /private/tmp/verl-agent-src/agent_system/environments/base.py:64
#     actions, valids = self.projection_f(text_actions)
#     ... next_obs, rewards, dones, infos = self.envs.step(actions)
#     ... infos[i]["is_action_valid"] = valids[i]
#
# DESIGN — passthrough, not re-parse:
#   Our AppGenEnv.step PARSES the raw text itself
#   (src/environment.py:543
#     action = parse_action(response); coord scaling at :544-552), and the
#   mobilegui worker calls env.step(text, coord_space=...). So this projection
#   must NOT extract/normalize/rewrite the action — doing so would double-
#   implement parsing and diverge from the SFT/eval path. We therefore return
#   the ORIGINAL action text unchanged in results[i] (the same passthrough role
#   search_projection plays for the search env, only there it also trims to the
#   first XML block; our env's parser already truncates internally — see
#   src/swift_plugin_mobile._truncate_action:326 and parse_action's first-match
#   regexes — so we keep the text verbatim).
#
# VALIDITY — derived from the model's actual grammar:
#   The trained Qwen2.5-VL mobile_use model emits the <tool_call> grammar
#     <tool_call>{"name": "mobile_use",
#                 "arguments": {"action": "click", "coordinate": [x, y]}}</tool_call>
#   parsed by src/environment.py:_parse_mobile_use:169 (tried first inside
#   parse_action) and equivalently by src/swift_plugin_mobile._parse_action:298.
#   parse_action (src/environment.py:218) returns a dict whose "type" is
#   "invalid" (src/environment.py:272) when NOTHING parses; any other "type"
#   ("tap"/"long_press"/"type"/"swipe"/"press_back"/"press_home"/"press_enter"/
#   "open_app"/"complete") is a well-formed action. valids[i]=1 iff the action
#   parses to a non-"invalid" type, else 0. This is exactly the validity signal
#   base.py records as info["is_action_valid"], parallel to search_projection's
#   own well-formed-tag check.

from typing import List, Tuple

# parse_action is the authoritative AppGen action parser (handles both the
# mobile_use <tool_call> grammar via _parse_mobile_use and the legacy
# Explain:/Action: grammar). We import it rather than re-implement the regexes
# so validity stays byte-identical to what env.step will actually accept.
from src.environment import parse_action


def appgen_projection(actions: List[str]) -> Tuple[List[str], List[int]]:
    """Project a list of LLM *actions* into (`results`, `valids`).

    Mirrors search_projection's signature/return contract
    (verl-agent .../env_package/search/projection.py:34) but for the AppGen
    mobilegui env:

      * ``results[i]`` is the ORIGINAL ``actions[i]`` text, passed through
        unchanged. AppGenEnv.step parses the text itself
        (src/environment.py:543), so we must not rewrite it here.
      * ``valids[i]`` is ``1`` when the text parses into a well-formed action
        (parse_action(...)["type"] != "invalid") and ``0`` otherwise. base.py
        records this as ``info["is_action_valid"]`` (base.py:64-ff).

    The validity flag is independent of the passthrough: an unparseable action
    is still forwarded verbatim to env.step (which will treat it as a no-op /
    {"type": "invalid"}), exactly as search_projection forwards an empty-but-
    flagged result. Parsing is never allowed to crash projection — any
    exception is treated as invalid.
    """
    results: List[str] = []
    valids: List[int] = [1] * len(actions)

    for i, action in enumerate(actions):
        # Guard against non-str inputs (e.g. None from a degenerate rollout).
        text = action if isinstance(action, str) else ""
        # Passthrough: env.step parses the raw text internally.
        results.append(text)

        try:
            parsed = parse_action(text)
            action_type = parsed.get("type") if isinstance(parsed, dict) else None
        except Exception:
            # A parser exception means the text is not a well-formed action;
            # never let projection raise (base.py:64 has no try/except).
            action_type = None

        if not action_type or action_type == "invalid":
            valids[i] = 0

    return results, valids
