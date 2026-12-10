"""Android World adapter for Qwen3-VL agent.

Maps Qwen3-VL action format to Android World JSONAction format.
"""

import ast
import hashlib
import re
import json
import os
import requests
import base64
import io
from pathlib import Path
from typing import Optional, List, Tuple, Any
from datetime import datetime
from zipfile import ZipFile
from PIL import Image
import numpy as np

from qwen3vl.model import Qwen3VLModel
from android_world.agents import base_agent
from android_world.env import adb_utils
from android_world.env import json_action
from mobilerl_adapter import MobileRLProtocolError
from mobilerl_adapter import MobileRLRuntime

SYSTEM_PROMPT = """
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "mobile_use", "description": "Use a touchscreen to interact with a mobile device, and take screenshots.\\n* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.\\n* The screen's resolution is 999x999.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\\n* `click`: Click the point on the screen with coordinate (x, y).\\n* `long_press`: Press the point on the screen with coordinate (x, y) for specified seconds.\\n* `swipe`: Swipe from the starting point with coordinate (x, y) to the end point with coordinates2 (x2, y2).\\n* `scroll`: Scroll the screen in a specified direction (up/down/left/right). Only requires direction parameter.\\n* `type`: Input the specified text into the activated input box.\\n* `answer`: Output the answer.\\n* `open_app`: Launch an installed application by name. Requires the application name in `text`.\\n* `system_button`: Press the system button.\\n* `wait`: Wait specified seconds for the change to happen.\\n* `terminate`: Terminate the current task and report its completion status.", "enum": ["click", "long_press", "swipe", "scroll", "type", "answer", "open_app", "system_button", "wait", "terminate"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=click`, `action=long_press`, and `action=swipe`.", "type": "array"}, "coordinate2": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=swipe`.", "type": "array"}, "direction": {"description": "The direction to scroll. Required only by `action=scroll`.", "enum": ["up", "down", "left", "right"], "type": "string"}, "text": {"description": "Required by `action=type`, `action=answer`, and `action=open_app` (application name).", "type": "string"}, "time": {"description": "The seconds to wait. Required only by `action=long_press` and `action=wait`.", "type": "number"}, "button": {"description": "Back means returning to the previous interface, Home means returning to the desktop, Menu means opening the application background menu, and Enter means pressing the enter. Required only by `action=system_button`", "enum": ["Back", "Home", "Menu", "Enter"], "type": "string"}, "status": {"description": "The status of the task. Required only by `action=terminate`.", "type": "string", "enum": ["success", "failure"]}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

# Response format

Response format for every step:
1) Thought: one concise sentence explaining the next move (no multi-step reasoning).
2) Action: a short imperative describing what to do in the UI.
3) A single <tool_call>...</tool_call> block containing only the JSON: {"name": <function-name>, "arguments": <args-json-object>}.

Rules:
- Output exactly in the order: Thought, Action, <tool_call>.
- Be brief: one sentence for Thought, one for Action.
- Do not output anything else outside those three parts.
- If finishing, use action=terminate in the tool call.
"""

GELAB_CONTINUE_MODELS = frozenset({
    "namhokaist/Qwen2.5-VL-7B-MTRL-ContinueTrain-v1",
})
GELAB_NAVIGATION_MODELS = frozenset({
    "namhokaist/MTRL_True_Final",
})
GELAB_MTRL_MODELS = GELAB_CONTINUE_MODELS | GELAB_NAVIGATION_MODELS
MAI_UI_MODELS = frozenset({
    "Tongyi-MAI/MAI-UI-8B",
})
MOBILE_RL_MODELS = frozenset({
    "xuyifan/MobileRL-9B",
})
APPGEN_RECOVERY_MODELS = frozenset({
    "luca0621/appgen-qwen3-sft-recovery-frozen-lr5e7-1ep-v2",
})
APPGEN_NGC_AMEX_MODELS = frozenset({
    "namhokaist/appgen-qwen3-vl-8b-sft-ngc-amex-avariant-E-ngc-lr2p5e7-1ep",
    "luca0621/appgen-qwen3-uedgrpo-ngc-amex-pbrs-v32r12-step100",
})
APPGEN_RECOVERY_PROMPT_PROFILE = "appgen_recovery_v2"
APPGEN_NGC_AMEX_PROMPT_PROFILE = "appgen_ngc_amex_exact_mobile_use_v1"
APPGEN_RECOVERY_SYSTEM_PROMPT_SHA256 = (
    "67ff8adb0e78a617f3d0edcf196d4e4cc3239967a8c30619fc5afc14484ee8c0"
)
APPGEN_NGC_AMEX_SYSTEM_PROMPT_SHA256 = (
    "59ac91119c8b6f2aa92395b6a8507f5a6a82e407799b5104a7d3b82368f8caba"
)
APPGEN_NGC_AMEX_MAX_PIXELS = 2629536
# Was 64. The amex contract expects a bare <tool_call>, so 64 tokens is enough
# *when the model complies* -- but when it opens with any prose the generation
# is cut before the closing </tool_call>, the parser sees no action, and the
# harness substitutes wait(). Measured over the 2026-07-26 run that was 90.8% of
# 2002 steps, and the model emitted terminate zero times in 50 episodes, so its
# score measured this ceiling rather than the model. Raised to match the other
# models; a compliant short answer costs no more than it did at 64.
APPGEN_NGC_AMEX_MAX_NEW_TOKENS = 4096
QWEN_UNIFIED_MODELS = frozenset({
    "luca0621/appgen-qwen25-sft-UNIFIED-frozen-appname-openapp-lr5e7-1ep",
    "luca0621/appgen-qwen3-sft-UNIFIED-frozen-appname-openapp-lr5e7-1ep",
})
QWEN_BASE_AND_SIMPLE_MODELS = frozenset({
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "luca0621/appgen-qwen25-thinktag-appname-simple-lr5e-7-ep1",
    "luca0621/appgen-qwen3-thinktag-appname-simple-lr5e-7-ep1",
})
FULL_RES_FAST_PROCESSOR_MODELS = frozenset({
    "Qwen/Qwen3-VL-8B-Instruct",
    "luca0621/appgen-qwen3-thinktag-appname-simple-lr5e-7-ep1",
    "luca0621/appgen-qwen3-sft-UNIFIED-frozen-appname-openapp-lr5e7-1ep",
    "Tongyi-MAI/MAI-UI-8B",
}) | APPGEN_RECOVERY_MODELS
FIX_MISTRAL_REGEX_MODELS = frozenset({
    "luca0621/appgen-qwen3-thinktag-appname-simple-lr5e-7-ep1",
})
DETERMINISTIC_BENCHMARK_MODELS = (
    GELAB_MTRL_MODELS
    | MAI_UI_MODELS
    | MOBILE_RL_MODELS
    | QWEN_BASE_AND_SIMPLE_MODELS
    | QWEN_UNIFIED_MODELS
    | APPGEN_RECOVERY_MODELS
    | APPGEN_NGC_AMEX_MODELS
)
GELAB_MTRL_MAX_PIXELS = 200704
GELAB_MTRL_MAX_NEW_TOKENS = 256
FULL_RES_MIN_PIXELS = 65536
FULL_RES_MAX_PIXELS = 16777216
MOBILE_RL_REVISION = "3415b64eb7ba1289475d7a93e96a26276f644ba9"
MOBILE_RL_MAX_NEW_TOKENS = 4096
MOBILE_RL_COORDINATE_MAX = 999
MOBILE_RL_BENCHMARK_PREFIX = "[AndroidWorld Benchmark]"
MOBILE_RL_PACKAGE_TO_APP = {
    "app.comaps.fdroid": "CoMaps",
    "com.android.camera2": "Camera",
    "com.android.chrome": "Chrome",
    "com.android.settings": "Settings",
    "com.easyfitness": "Fast N Fitness",
    "com.google.android.contacts": "Contacts",
    "com.google.android.deskclock": "Clock",
    "com.google.android.dialer": "Dialer",
    "com.google.android.documentsui": "Files",
    "com.maksimowiczm.foodyou": "Food You",
    "com.mendhak.gpslogger": "GPSLogger",
    "com.superproductivity.superproductivity": "Super Productivity",
    "dev.octoshrimpy.quik.fdroid": "QUIK SMS",
    "eu.domob.shopt2": "Shopt",
    "io.github.muntashirakon.AppManager": "App Manager",
    "net.gsantner.markor": "Markor",
    "org.schabi.newpipe": "NewPipe",
    "org.totschnig.myexpenses": "My Expenses",
    "org.videolan.vlc": "VLC",
}


def _load_appgen_recovery_system_prompt() -> str:
    """Load and verify the exact system prompt published with the checkpoint."""
    snapshot_value = os.environ.get("AW_PINNED_MODEL_SNAPSHOT")
    if not snapshot_value:
        raise RuntimeError(
            "AW_PINNED_MODEL_SNAPSHOT is required for the AppGen recovery model"
        )
    snapshot = Path(snapshot_value)
    args_path = snapshot / "args.json"
    if snapshot.is_symlink() or not snapshot.is_dir() or not args_path.is_file():
        raise RuntimeError(
            "The pinned AppGen recovery snapshot is missing a regular args.json"
        )
    with args_path.open(encoding="utf-8") as handle:
        prompt = json.load(handle).get("system")
    if not isinstance(prompt, str) or not prompt:
        raise RuntimeError(
            "The AppGen recovery checkpoint args.json has no system prompt"
        )
    observed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if observed != APPGEN_RECOVERY_SYSTEM_PROMPT_SHA256:
        raise RuntimeError(
            "AppGen recovery system prompt mismatch: "
            f"expected {APPGEN_RECOVERY_SYSTEM_PROMPT_SHA256}, observed {observed}"
        )
    return prompt


def _load_appgen_ngc_amex_system_prompt() -> str:
    """Load the exact user-supplied prompt without normalization."""
    prompt_path = Path(__file__).resolve().parents[3] / "exact_system_prompt.txt"
    if prompt_path.is_symlink() or not prompt_path.is_file():
        raise RuntimeError(
            f"The frozen AppGen NGC/AMEX prompt is missing: {prompt_path}"
        )
    prompt_bytes = prompt_path.read_bytes()
    observed = hashlib.sha256(prompt_bytes).hexdigest()
    if observed != APPGEN_NGC_AMEX_SYSTEM_PROMPT_SHA256:
        raise RuntimeError(
            "AppGen NGC/AMEX system prompt mismatch: "
            f"expected {APPGEN_NGC_AMEX_SYSTEM_PROMPT_SHA256}, observed {observed}"
        )
    prompt = prompt_bytes.decode("utf-8", errors="strict")
    if prompt.encode("utf-8") != prompt_bytes:
        raise RuntimeError("AppGen NGC/AMEX prompt UTF-8 round-trip failed")
    return prompt


GELAB_CONTINUE_SYSTEM_PROMPT = (
    "You are a Multifaceted Mobile Interface Assistant. Your responsibilities include:\n"
    "\n"
    "- 1. Navigating a mobile phone interface to reach a target page based on user "
    "instructions, task history, and the current screen state.\n"
    "- 2. Understanding icons by identifying their name or function based on their "
    "location on the screen.\n"
    "- 3. Grounding icons by locating the coordinates of an icon based on its name "
    "or description.\n"
    "\n"
    "You will receive input that typically includes:\n"
    "\n"
    "- User Request: Specifies the goal (navigation, understanding, or grounding). "
    "This might be a complex instruction for navigation or a direct question/command "
    "for icon tasks.\n"
    "- Task History (Optional, primarily for Navigation): Records previous steps.\n"
    "- Current Screen State: Represents the current screen, an image (indicated by "
    "<image>).\n"
    "\n"
    "Based on the user request and the current screen state (and history if applicable), "
    "you must first determine the type of task requested and then provide the appropriate "
    "output.\n"
    "\n"
    "Task Types and Output Formats\n"
    "\n"
    "General GUI Task\n"
    "\n"
    "- Goal: Reach a target page step-by-step.\n"
    "- Typical Input: Multi-turn instruction, history, and state. screen description and "
    "screenshot.\n"
    "- Possible Actions:\n"
    "  - click: Tap a specific element. Provide coordinates (x, y) relative to a (0,0) "
    "top-left and (1000,1000) bottom-right system.\n"
    "  - type: Type text into an input field. Provide the string content to be typed. "
    "Example: TYPE(\"Texas BBQ\")\n"
    "  - scroll: Scroll the screen. Provide the scroll distance. Example: SCROLL(5)\n"
    "  - wait: Pause the execution. Provide the duration to wait in seconds. Example: "
    "WAIT(3)\n"
    "  - complete: Task finished, current screen is the target.\n"
    "- Output Format:\n"
    "Explain: [Your brief explanation, e.g., 'click xxx icon on yyy page.', 'this is the "
    "target page.']\tAction: [click(start_box=<|box_start|>(x,y)<|box_end|>) or "
    "TYPE(\"Text to type\") or SCROLL(5) or WAIT(3) or complete]\n"
    "\n"
    "--- General Instructions ---\n"
    "\n"
    "- Carefully analyze the user request to determine the task (Navigation, Grounding, "
    "Understanding).\n"
    "- Analyze the current screen state (description or image) thoroughly.\n"
    "- For actions involving coordinates (click), use the (0,0) to (1000,1000) system.\n"
    "- Strictly adhere to the specified output format for the determined task type. "
    "Use a tab character (\\t) as a separator where indicated."
)

GELAB_NAVIGATION_SYSTEM_PROMPT = (
    "You are a Multifaceted Mobile Interface Assistant. Your responsibilities include:\n"
    "\n"
    "- 1. Navigating a mobile phone interface to reach a target page based on user "
    "instructions, task history, and the current screen state.\n"
    "- 2. Understanding icons by identifying their name or function based on their "
    "location on the screen.\n"
    "- 3. Grounding icons by locating the coordinates of an icon based on its name "
    "or description.\n"
    "\n"
    "You will receive input that typically includes:\n"
    "\n"
    "- User Request: Specifies the goal (navigation, understanding, or grounding). "
    "This might be a complex instruction for navigation or a direct question/command "
    "for icon tasks.\n"
    "- Task History (Optional, primarily for Navigation): Records previous steps.\n"
    "- Current Screen State: Represents the current screen, an image (indicated by "
    "<image>).\n"
    "\n"
    "Based on the user request and the current screen state (and history if applicable), "
    "you must first determine the type of task requested and then provide the appropriate "
    "output.\n"
    "\n"
    "--- Task Types and Output Formats ---\n"
    "\n"
    "1. Task: Navigation\n"
    "\n"
    "- Goal: Reach a target page step-by-step.\n"
    "- Typical Input: Multi-turn instruction, history, and state. screen description and "
    "screenshot.\n"
    "- Possible Actions:\n"
    "  - click: Tap a specific element. Provide coordinates (x, y) relative to a (0,0) "
    "top-left and (1000,1000) bottom-right system.\n"
    "  - complete: Task finished, current screen is the target.\n"
    "- Output Format:\n"
    "Explain: [Your brief explanation, e.g., 'click xxx icon on yyy page.', 'this is the "
    "target page.']\tAction: [click(start_box=<|box_start|>(x,y)<|box_end|>) or complete]\n"
    "\n"
    "2. Task: Icon Grounding (Locating an Icon)\n"
    "\n"
    "- Goal: Identify the coordinates of a requested icon.\n"
    "- Typical Input: User request like \"Click on [icon name/description] in the image.\", "
    "screen image (<image>).\n"
    "- Action: Implicitly click (meaning \"identify location\").\n"
    "- Output Format:\n"
    "Action: click(start_box=<|box_start|>(x,y)<|box_end|>)\n"
    "\n"
    "3. Task: Icon Understanding (Identifying an Icon)\n"
    "\n"
    "- Goal: Provide the name or function of an icon at given coordinates.\n"
    "- Typical Input: User request like \"What is the icon at point (x, y) in the image?\", "
    "screen image (<image>).\n"
    "- Action: Provide textual information.\n"
    "- Output Format:\n"
    "[Icon Name or Description]\n"
    "\n"
    "--- General Instructions ---\n"
    "\n"
    "- Carefully analyze the user request to determine the task (Navigation, Grounding, "
    "Understanding).\n"
    "- Analyze the current screen state (description or image) thoroughly.\n"
    "- For actions involving coordinates (click), use the (0,0) to (1000,1000) system.\n"
    "- Strictly adhere to the specified output format for the determined task type. "
    "Use a tab character (\\t) as a separator where indicated."
)

MAI_UI_SYSTEM_PROMPT = r'''You are a GUI agent. You are given a task and your action history, with screenshots. You need to perform the next action to complete the task.

## Output Format
For each function call, return the thinking process in <thinking> </thinking> tags, and a json object with function name and arguments within <tool_call></tool_call> XML tags:
```
<thinking>
...
</thinking>
<tool_call>
{"name": "mobile_use", "arguments": <args-json-object>}
</tool_call>
```

## Action Space

{"action": "click", "coordinate": [x, y]}
{"action": "long_press", "coordinate": [x, y]}
{"action": "type", "text": ""}
{"action": "swipe", "direction": "up or down or left or right", "coordinate": [x, y]} # "coordinate" is optional. Use the "coordinate" if you want to swipe a specific UI element.
{"action": "open", "text": "app_name"}
{"action": "drag", "start_coordinate": [x1, y1], "end_coordinate": [x2, y2]}
{"action": "system_button", "button": "button_name"} # Options: back, home, menu, enter
{"action": "wait"}
{"action": "terminate", "status": "success or fail"}
{"action": "answer", "text": "xxx"} # Use escape characters \', \", and \n in text part to ensure we can parse the text in normal python string format.


## Note
- Write a small plan and finally summarize your next action (with its target element) in one sentence in <thinking></thinking> part.
- Available Apps: `["Camera","Chrome","Clock","Contacts","Dialer","Files","Settings","Shopt","CoMaps","QUIK SMS","NewPipe","Super Productivity","My Expenses","Food You","GPSLogger","Fast N Fitness","App Manager"]`.
You should use the `open` action to open the app as possible as you can, because it is the fast way to open the app.
- You must follow the Action Space strictly, and return the correct json object within <thinking> </thinking> and <tool_call></tool_call> XML tags.'''.strip()

MOBILE_RL_SYSTEM_PROMPT = '''# Setup
You are a professional Android operation agent assistant that can fulfill the user's high-level instructions. Given a screenshot of the Android interface at each step, you first analyze the situation, then plan the best course of action using Python-style pseudo-code.

# More details about the code
Your response format must be structured as follows:

Think first: Use <think>...</think> to analyze the current screen, identify key elements, and determine the most efficient action.
Provide the action: Use <answer>...</answer> to return a single line of pseudo-code representing the operation.

Your output should STRICTLY follow the format:
<think>
[Your throught]
</think>
<answer>
[Your operation code]
</answer>

- **Tap**
  Perform a tap action on a specified screen area. The element is a list of 4 integers, representing the coordinates of the top-left and bottom-right corners of the rectangle. You must choose one element from the current state.
  **Example**:
  <answer>
  do(action="Tap", element=[100, 200, 150, 250])
  </answer>
- **Type**
  Enter text into the currently focused input field.
  **Example**:
  <answer>
  do(action="Type", text="Hello World")
  </answer>
- **Swipe**
  Perform a swipe action in a specified direction (`"up"`, `"down"`, `"left"`, `"right"`).
  The swipe distance can be `"long"`, `"medium"` (default), or `"short"`.
  You can add the element to the action to specify the swipe area. The element is a list of 4 integers, representing the coordinates of the top-left and bottom-right corners of the rectangle. You must choose one element from the current state.
  **Examples**:
  <answer>
  do(action="Swipe", direction="up", dist="long", element=[100, 200, 150, 250])
  </answer>
- **Long Press**
  Perform a long press action on a specified screen area.
  You can add the element to the action to specify the long press area. The element is a list of 4 integers, representing the coordinates of the top-left and bottom-right corners of the rectangle. You must choose one element from the current state.
  **Example**:
  <answer>
  do(action="Long Press", element=[200, 300, 250, 350])
  </answer>
- **Launch**
  Launch an app. Try to use launch action when you need to launch an app. Check the instruction to choose the right app before you use this action.
  **Example**:
  <answer>
  do(action="Launch", app="Settings")
  </answer>
- **Back**
  Press the Back button to navigate to the previous screen.
  **Example**:
  <answer>
  do(action="Back")
  </answer>
- **Finish**
  Terminate the program and optionally print a message.
  **Example**:
  <answer>
  finish(message="Task completed.")
  </answer>


REMEMBER:
- Think before you act: Always analyze the current UI and the best course of action before executing any step, and output in <think> part.
- Only ONE LINE of action in <answer> part per response: Each step must contain exactly one line of executable code.
- Generate execution code strictly according to format requirements.
- A screenshot of the current page and the UI location information will be provided at the same time. If your action involves location information, try to choose the known UI location information.
'''.strip()


class MobileRLActionParser:
    """Strict parser for MobileRL's single-expression ``do``/``finish`` DSL."""

    _APP_ALIASES = {
        "app manager": "app manager",
        "audio recorder": "audio recorder",
        "browser": "chrome",
        "calendar": "google calendar",
        "camera": "camera",
        "chrome": "chrome",
        "clock": "clock",
        "co maps": "comaps",
        "comaps": "comaps",
        "contacts": "contacts",
        "dialer": "dialer",
        "fast and fitness": "fast n fitness",
        "fast n fitness": "fast n fitness",
        "files": "files",
        "food you": "food you",
        "foodyou": "food you",
        "google calendar": "google calendar",
        "google chrome": "chrome",
        "google messages": "messages",
        "gps logger": "gpslogger",
        "gpslogger": "gpslogger",
        "markor": "markor",
        "messages": "messages",
        "my expenses": "my expenses",
        "new pipe": "newpipe",
        "newpipe": "newpipe",
        "phone": "dialer",
        "quik": "quik sms",
        "quik sms": "quik sms",
        "retro music": "retro music",
        "settings": "settings",
        "shopt": "shopt",
        "simple calendar": "simple calendar pro",
        "simple calendar pro": "simple calendar pro",
        "simple gallery": "simple gallery pro",
        "simple gallery pro": "simple gallery pro",
        "super productivity": "super productivity",
        "vlc": "vlc",
    }

    @classmethod
    def parse(
        cls,
        output: str,
        screen_width: int,
        screen_height: int,
        clear_text: bool = False,
    ) -> Tuple[Optional[str], Optional[json_action.JSONAction]]:
        """Parse exactly one native MobileRL expression without executing it."""
        thought = "No thought provided"
        try:
            thought, code = cls._extract_code(output)
            expression = ast.parse(code, mode="eval").body
            if not isinstance(expression, ast.Call):
                raise ValueError("answer must be one function call")
            if not isinstance(expression.func, ast.Name):
                raise ValueError("only direct do(...) or finish(...) calls are allowed")
            if expression.args:
                raise ValueError("positional arguments are not part of MobileRL's DSL")

            kwargs = cls._literal_kwargs(expression)
            if expression.func.id == "finish":
                cls._require_only(kwargs, {"message"})
                message = kwargs.get("message")
                if message is not None and not isinstance(message, str):
                    raise ValueError("finish message must be a string or None")
                return thought, json_action.JSONAction(
                    action_type=json_action.STATUS,
                    goal_status="complete",
                )
            if expression.func.id != "do":
                raise ValueError("only do(...) or finish(...) calls are allowed")

            action = kwargs.pop("action", None)
            if not isinstance(action, str):
                raise ValueError("do(...) requires a string action keyword")
            normalized_action = re.sub(r"[\s_]+", " ", action.strip()).casefold()

            if normalized_action == "tap":
                cls._require_only(kwargs, {"element"})
                x, y = cls._element_center(
                    kwargs.get("element"), screen_width, screen_height
                )
                return thought, json_action.JSONAction(
                    action_type=json_action.CLICK, x=x, y=y
                )

            if normalized_action == "long press":
                cls._require_only(kwargs, {"element"})
                x, y = cls._element_center(
                    kwargs.get("element"), screen_width, screen_height
                )
                return thought, json_action.JSONAction(
                    action_type=json_action.LONG_PRESS, x=x, y=y
                )

            if normalized_action == "type":
                cls._require_only(kwargs, {"text"})
                text = kwargs.get("text")
                if not isinstance(text, str) or not text:
                    raise ValueError("Type requires non-empty string text")
                return thought, json_action.JSONAction(
                    action_type=json_action.INPUT_TEXT,
                    text=text,
                    clear_text=clear_text,
                )

            if normalized_action == "swipe":
                cls._require_only(kwargs, {"direction", "dist", "element"})
                direction = kwargs.get("direction")
                if not isinstance(direction, str):
                    raise ValueError("Swipe requires a direction")
                direction = direction.casefold()
                if direction not in ("up", "down", "left", "right"):
                    raise ValueError(f"invalid Swipe direction: {direction!r}")
                dist = kwargs.get("dist", "medium")
                if not isinstance(dist, str) or dist.casefold() not in (
                    "short",
                    "medium",
                    "long",
                ):
                    raise ValueError(f"invalid Swipe distance: {dist!r}")
                touch_xy, lift_xy = cls._swipe_points(
                    direction,
                    dist.casefold(),
                    kwargs.get("element"),
                    screen_width,
                    screen_height,
                )
                return thought, json_action.JSONAction(
                    action_type=json_action.SWIPE,
                    direction=direction,
                    touch_xy=touch_xy,
                    lift_xy=lift_xy,
                )

            if normalized_action == "launch":
                cls._require_only(kwargs, {"app"})
                app_name = cls._map_app_name(kwargs.get("app"))
                return thought, json_action.JSONAction(
                    action_type=json_action.OPEN_APP,
                    app_name=app_name,
                )

            if normalized_action in ("back", "press back"):
                cls._require_only(kwargs, set())
                return thought, json_action.JSONAction(
                    action_type=json_action.NAVIGATE_BACK
                )
            if normalized_action in ("home", "press home"):
                cls._require_only(kwargs, set())
                return thought, json_action.JSONAction(
                    action_type=json_action.NAVIGATE_HOME
                )
            if normalized_action in ("enter", "press enter"):
                cls._require_only(kwargs, set())
                return thought, json_action.JSONAction(
                    action_type=json_action.KEYBOARD_ENTER
                )
            if normalized_action == "wait":
                cls._require_only(kwargs, set())
                return thought, json_action.JSONAction(action_type=json_action.WAIT)

            raise ValueError(f"unsupported MobileRL action: {action!r}")
        except (SyntaxError, TypeError, ValueError) as exc:
            print(f"[ERROR] Invalid MobileRL action: {exc}; output={output!r}")
            return thought, None

    @staticmethod
    def _extract_code(output: str) -> Tuple[str, str]:
        if not isinstance(output, str) or not output.strip():
            raise ValueError("empty model output")

        wrapped = re.fullmatch(
            r"\s*<think>\s*(.*?)\s*</think>\s*"
            r"<answer>\s*(.*?)\s*</answer>\s*",
            output,
            re.DOTALL | re.IGNORECASE,
        )
        if wrapped:
            return wrapped.group(1).strip() or "No thought provided", wrapped.group(2).strip()

        if re.search(r"</?(?:think|answer)>", output, re.IGNORECASE):
            raise ValueError("malformed <think>/<answer> structure")
        return "No thought provided", output.strip()

    @staticmethod
    def _literal_kwargs(expression: ast.Call) -> dict:
        kwargs = {}
        for keyword in expression.keywords:
            if keyword.arg is None:
                raise ValueError("**kwargs expansion is not allowed")
            if keyword.arg in kwargs:
                raise ValueError(f"duplicate keyword: {keyword.arg}")
            try:
                kwargs[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"keyword {keyword.arg!r} must contain only literal data"
                ) from exc
        return kwargs

    @staticmethod
    def _require_only(kwargs: dict, allowed: set) -> None:
        unexpected = set(kwargs) - allowed
        if unexpected:
            raise ValueError(f"unexpected keyword(s): {sorted(unexpected)}")

    @staticmethod
    def _validated_element(element: Any) -> List[int]:
        if not isinstance(element, list) or len(element) not in (2, 4):
            raise ValueError("element must be a list containing 2 or 4 coordinates")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in element):
            raise ValueError("element coordinates must be integers")
        if any(value < 0 or value > MOBILE_RL_COORDINATE_MAX for value in element):
            raise ValueError(
                f"element coordinates must be in [0, {MOBILE_RL_COORDINATE_MAX}]"
            )
        if len(element) == 4 and (element[2] < element[0] or element[3] < element[1]):
            raise ValueError("element bbox must be ordered [x1, y1, x2, y2]")
        return element

    @staticmethod
    def _project(value: float, actual_size: int) -> int:
        projected = int(value / MOBILE_RL_COORDINATE_MAX * actual_size)
        return max(0, min(projected, actual_size - 1))

    @classmethod
    def _element_center(
        cls,
        element: Any,
        screen_width: int,
        screen_height: int,
    ) -> Tuple[int, int]:
        element = cls._validated_element(element)
        if len(element) == 2:
            center_x, center_y = element
        else:
            center_x = (element[0] + element[2]) / 2
            center_y = (element[1] + element[3]) / 2
        return (
            cls._project(center_x, screen_width),
            cls._project(center_y, screen_height),
        )

    @classmethod
    def _swipe_points(
        cls,
        direction: str,
        dist: str,
        element: Any,
        screen_width: int,
        screen_height: int,
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        if element is None:
            start_x, start_y = screen_width // 2, screen_height // 2
        else:
            start_x, start_y = cls._element_center(
                element, screen_width, screen_height
            )

        unit_distance = max(1, int(screen_width / 10))
        distance = {
            "short": unit_distance,
            "medium": unit_distance * 2,
            "long": unit_distance * 10,
        }[dist]
        offsets = {
            "up": (0, -2 * distance),
            "down": (0, 2 * distance),
            "left": (int(-2.5 * distance), 0),
            "right": (int(2.5 * distance), 0),
        }
        offset_x, offset_y = offsets[direction]
        lift_x = max(0, min(start_x + offset_x, screen_width - 1))
        lift_y = max(0, min(start_y + offset_y, screen_height - 1))
        return (start_x, start_y), (lift_x, lift_y)

    @classmethod
    def _map_app_name(cls, app: Any) -> str:
        if not isinstance(app, str) or not app.strip():
            raise ValueError("Launch requires a non-empty app string")
        normalized = re.sub(r"[\s_-]+", " ", app.strip()).casefold()
        mapped = cls._APP_ALIASES.get(normalized)
        if mapped is not None:
            return mapped
        if re.fullmatch(r"[A-Za-z][\w]*(?:\.[A-Za-z][\w]*)+", app.strip()):
            return app.strip()
        raise ValueError(f"unknown MobileRL Launch app: {app!r}")

class AndroidWorldActionParser:
    """Parses Qwen3-VL output and converts to Android World actions."""

    @staticmethod
    def parse(
        output: str,
        screen_width: int,
        screen_height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
        gelab_scroll_semantics: bool = False,
    ) -> Tuple[Optional[str], Optional[json_action.JSONAction]]:
        """Parse Qwen3-VL output into thought and action.

        Args:
            output: Raw model output text.
            screen_width: Actual device screen width in pixels.
            screen_height: Actual device screen height in pixels.
            model_img_width: Width of the resized image the model sees (its
                coordinate space).  When *None*, falls back to a heuristic.
            model_img_height: Height of the resized image the model sees.
            gelab_scroll_semantics: Whether numeric SCROLL(N) uses GE-Lab's
                direction-in-explanation action format.
        """
        # Extract thought
        thought_match = re.search(
            r'<thinking>\s*(.*?)\s*</thinking>',
            output,
            re.DOTALL | re.IGNORECASE,
        )
        if thought_match is None:
            thought_match = re.search(
                r'(?:Thought|Explain):\s*(.*?)(?=\s+Action:|$)',
                output,
                re.DOTALL | re.IGNORECASE,
            )
        thought = thought_match.group(1).strip() if thought_match else "No thought provided"
        if thought_match is None:
            action_marker = re.search(r'\s+Action:', output, re.IGNORECASE)
            if action_marker:
                unlabeled_explanation = output[:action_marker.start()].strip()
                if unlabeled_explanation:
                    thought = unlabeled_explanation

        # Ambiguous `press(x, y)` → infer button from thought keywords.
        action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', output, re.IGNORECASE)
        if action_match and re.match(r'^\s*press\s*\(\s*\d+\s*,\s*\d+\s*\)\s*$', action_match.group(1).strip()):
            t_low = thought.lower()
            button = None
            if 'back' in t_low:
                button = 'Back'
            elif 'home' in t_low:
                button = 'Home'
            elif 'enter' in t_low:
                button = 'Enter'
            if button:
                payload = {"action": "system_button", "button": button}
                return thought, AndroidWorldActionParser._parse_action_payload(
                    payload, screen_width, screen_height,
                    model_img_width, model_img_height,
                )

        numeric_scroll_match = None
        if gelab_scroll_semantics:
            numeric_scroll_match = re.search(
                r'Action:\s*scroll\s*\(\s*\d+(?:\.\d+)?\s*\)',
                output,
                re.IGNORECASE,
            )
        if numeric_scroll_match:
            finger_directions = re.findall(
                r'\bscroll\s+(up|down|left|right)\b',
                thought,
                re.IGNORECASE,
            )
            if not finger_directions:
                finger_directions = re.findall(
                    r'\bscroll\s+(up|down|left|right)\b',
                    output[:numeric_scroll_match.start()],
                    re.IGNORECASE,
                )
            if finger_directions:
                finger_direction = finger_directions[-1].lower()
                # GE-Lab labels finger motion, while AndroidWorld labels the
                # resulting content movement.
                aw_direction = {
                    "up": "down",
                    "down": "up",
                    "left": "right",
                    "right": "left",
                }[finger_direction]
                return thought, json_action.JSONAction(
                    action_type=json_action.SCROLL,
                    direction=aw_direction,
                )

        action_payload = AndroidWorldActionParser._extract_action_arguments(output)
        if action_payload is None:
            print(f"[ERROR] Failed to extract action from output: {output}")
            return thought, None

        try:
            json_act = AndroidWorldActionParser._parse_action_payload(
                action_payload, screen_width, screen_height,
                model_img_width, model_img_height,
            )
        except ValueError as exc:
            print(f"[ERROR] Coordinate contract violation: {exc}")
            return thought, None
        return thought, json_act

    @staticmethod
    def _parse_action_payload(
        payload: dict,
        width: int,
        height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
    ) -> Optional[json_action.JSONAction]:
        """Parse either mobile_use arguments or a direct JSONAction payload."""
        if "action_type" in payload:
            return AndroidWorldActionParser._parse_json_action(
                payload, width, height, model_img_width, model_img_height,
            )
        return AndroidWorldActionParser._parse_mobile_use(
            payload, width, height, model_img_width, model_img_height,
        )

    @staticmethod
    def _extract_action_arguments(output: str) -> Optional[dict]:
        """Extract action arguments from a model response."""
        candidates: List[str] = []

        tool_call_match = re.search(r'<tool_call>\s*(.+?)\s*</tool_call>', output, re.DOTALL)
        if tool_call_match:
            candidates.append(tool_call_match.group(1).strip())
        else:
            # Model sometimes omits the opening <tool_call> tag and emits
            # "</tool_call>{...}</tool_call>" or "...</tool_call>{...}</tool_call>".
            # Capture anything between any pair / lone </tool_call>.
            orphan_between = re.findall(
                r'</tool_call>\s*(.+?)\s*</tool_call>', output, re.DOTALL,
            )
            candidates.extend(block.strip() for block in orphan_between if block.strip())
            if not orphan_between:
                # Fallback: content before a lone </tool_call> (after any Action: line).
                lone = re.search(r'(?:Action:[^\n]*\n)?(.*?)</tool_call>', output, re.DOTALL)
                if lone and lone.group(1).strip():
                    candidates.append(lone.group(1).strip())

        fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", output, re.DOTALL | re.IGNORECASE)
        candidates.extend(block.strip() for block in fenced_blocks if block.strip())

        json_candidates = re.findall(r'(\{(?:[^{}]|(?:\{[^{}]*\}))*\})', output, re.DOTALL)
        candidates.extend(block.strip() for block in json_candidates if block.strip())

        action_line_match = re.search(r'Action:\s*(.+)', output, re.IGNORECASE)
        if action_line_match:
            action_text = action_line_match.group(1).strip()
            candidates.append(action_text)
            # Handle multi-line swipe like "swipe(x1,y1)\n(x2,y2)".
            if re.match(r'^swipe\s*\(\s*\d+\s*,\s*\d+\s*\)\s*$', action_text, re.IGNORECASE):
                tail = output[action_line_match.end():]
                next_coord = re.search(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)', tail)
                if next_coord:
                    x1y1 = re.search(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)', action_text)
                    if x1y1:
                        combined = (
                            f"swipe({x1y1.group(1)},{x1y1.group(2)}) "
                            f"to ({next_coord.group(1)},{next_coord.group(2)})"
                        )
                        candidates.insert(0, combined)

        candidates.extend(
            line.strip() for line in output.splitlines() if line.strip()
        )

        seen = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)

            arguments = AndroidWorldActionParser._parse_json_candidate(candidate)
            if arguments is not None:
                return arguments

            arguments = AndroidWorldActionParser._parse_function_style_action(candidate)
            if arguments is not None:
                return arguments

        # Last resort: scan the entire output for an action verb + coordinate
        # when Action line and coordinate are split across lines, e.g.
        #   Action: click.
        #   matchCondition: "click", coordinate: [744, 1930]
        verb_match = re.search(
            r'Action:\s*(click|tap|long_press|type|swipe|scroll)\b',
            output, re.IGNORECASE,
        )
        coord_match = re.search(
            r'coordinate["\']?\s*[:=]\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]',
            output,
        )
        if verb_match and coord_match:
            verb = verb_match.group(1).lower()
            if verb == "tap":
                verb = "click"
            x, y = int(coord_match.group(1)), int(coord_match.group(2))
            synth: dict = {"action": verb, "coordinate": [x, y]}
            coord2_match = re.search(
                r'coordinate2["\']?\s*[:=]\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]',
                output,
            )
            if coord2_match:
                synth["coordinate2"] = [
                    int(coord2_match.group(1)), int(coord2_match.group(2)),
                ]
            return synth

        return None

    @staticmethod
    def _parse_legacy_json_action_repr(candidate: str) -> Optional[dict]:
        """Parse the exact dataclass repr emitted by this runner's history.

        The old history path exposed ``str(JSONAction)`` to the model.  This
        accepts that narrow compatibility format without evaluating model text.
        """
        marker = "JSONAction("
        start = candidate.rfind(marker)
        if start < 0:
            return None
        if start > 0 and (
            candidate[start - 1] == "."
            or candidate[start - 1].isalnum()
            or candidate[start - 1] == "_"
        ):
            return None
        expression = candidate[start:].strip()
        expression = re.sub(
            r"\s*</tool_call>\s*$", "", expression, flags=re.IGNORECASE
        ).strip()
        if expression.endswith(";"):
            expression = expression[:-1].rstrip()

        try:
            parsed = ast.parse(expression, mode="eval")
        except (SyntaxError, ValueError):
            return None
        call = parsed.body
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id != "JSONAction"
            or call.args
        ):
            return None

        values: dict[str, Any] = {}
        for keyword in call.keywords:
            if keyword.arg is None or keyword.arg in values:
                return None
            try:
                value = ast.literal_eval(keyword.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return None
            values[keyword.arg] = value

        action_type = values.get("action_type")
        if not isinstance(action_type, str):
            return None

        exact_fields = {
            "click": ({"action_type", "x", "y"}, {"action_type", "index"}),
            "long_press": ({"action_type", "x", "y"},),
            "swipe": ({"action_type", "touch_xy", "lift_xy"},),
            "input_text": ({"action_type", "text"},),
            "scroll": ({"action_type", "direction"},),
            "open_app": ({"action_type", "app_name"},),
            "answer": ({"action_type", "text"},),
            "status": ({"action_type", "goal_status"},),
            "navigate_back": ({"action_type"},),
            "navigate_home": ({"action_type"},),
            "keyboard_enter": ({"action_type"},),
            "wait": ({"action_type"},),
        }
        schemas = exact_fields.get(action_type)
        if schemas is None or set(values) not in schemas:
            return None

        def is_int(value: Any) -> bool:
            return isinstance(value, int) and not isinstance(value, bool)

        if "index" in values and (not is_int(values["index"]) or values["index"] < 0):
            return None
        for field in ("x", "y"):
            if field in values and (not is_int(values[field]) or values[field] < 0):
                return None
        for field in ("touch_xy", "lift_xy"):
            if field in values:
                point = values[field]
                if (
                    not isinstance(point, tuple)
                    or len(point) != 2
                    or any(not is_int(value) or value < 0 for value in point)
                ):
                    return None
        for field in ("text", "app_name", "goal_status", "direction"):
            if field in values and not isinstance(values[field], str):
                return None
        if "direction" in values and values["direction"] not in {
            "up", "down", "left", "right"
        }:
            return None

        values["_legacy_json_action_repr"] = True
        return values

    @staticmethod
    def _repair_json(text: str) -> Optional[str]:
        """Try to fix common malformed JSON from model output."""
        # Fix: x1="499" y1="1297" -> "x1": "499", "y1": "1297"
        # Handles key=value and key="value" without commas
        repaired = re.sub(
            r'(\w+)\s*=\s*"([^"]*)"',
            r'"\1": "\2"',
            text,
        )
        # Fix: key=value (unquoted numeric values)
        repaired = re.sub(
            r'(\w+)\s*=\s*(\d+(?:\.\d+)?)',
            r'"\1": \2',
            repaired,
        )
        # Fix unquoted keys: {foo: ...} / , bar: ... -> {"foo": ...} / , "bar": ...
        repaired = re.sub(
            r'([{,]\s*)([A-Za-z_][\w\-]*)\s*:',
            r'\1"\2":',
            repaired,
        )
        # Fix unquoted string values (barewords): "key": click -> "key": "click"
        # Only touches values that are plain identifiers, not numbers/true/false/null/brackets.
        repaired = re.sub(
            r'(:\s*)([A-Za-z_][\w\-]*)(\s*[,}\]])',
            lambda m: (
                m.group(0)
                if m.group(2) in ('true', 'false', 'null')
                else f'{m.group(1)}"{m.group(2)}"{m.group(3)}'
            ),
            repaired,
        )
        # Fix missing commas between key-value pairs: "key": val "key2": val2
        repaired = re.sub(
            r'((?:"[^"]*"|\d+|\]|\}))\s+(")',
            r'\1, \2',
            repaired,
        )
        if repaired != text:
            return repaired
        return None

    @staticmethod
    def _parse_json_candidate(candidate: str) -> Optional[dict]:
        """Parse a JSON candidate into mobile_use arguments."""
        candidate = candidate.strip()
        if not candidate:
            return None

        def _try_load(text: str) -> Optional[Any]:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                repaired = AndroidWorldActionParser._repair_json(text)
                if repaired is None:
                    return None
                try:
                    return json.loads(repaired)
                except json.JSONDecodeError:
                    return None

        parsed = _try_load(candidate)
        # If bare `key: val, key: val` without braces, try wrapping.
        if parsed is None and not candidate.startswith('{') and ':' in candidate:
            parsed = _try_load('{' + candidate.rstrip(',') + '}')
        if parsed is None:
            return None

        if not isinstance(parsed, dict):
            return None

        def _coerce_arguments(arguments: Any) -> Optional[dict]:
            if isinstance(arguments, dict):
                return arguments
            if isinstance(arguments, str):
                try:
                    parsed_arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    return None
                if isinstance(parsed_arguments, dict):
                    return parsed_arguments
            return None

        def _walk(node: Any) -> Optional[dict]:
            if not isinstance(node, dict):
                return None
            if node.get("name") == "mobile_use":
                args = _coerce_arguments(node.get("arguments"))
                if args is not None:
                    return args
            function = node.get("function")
            if isinstance(function, dict) and function.get("name") == "mobile_use":
                args = _coerce_arguments(function.get("arguments"))
                if args is not None:
                    return args
            if "action" in node or "action_type" in node:
                return node
            for value in node.values():
                found = _walk(value)
                if found is not None:
                    return found
            return None

        return _walk(parsed)

    @staticmethod
    def _parse_function_style_action(candidate: str) -> Optional[dict]:
        """Parse fallback action formats like click(123, 456) or mobile_use({...})."""
        candidate = candidate.strip()
        if not candidate:
            return None

        legacy_action = AndroidWorldActionParser._parse_legacy_json_action_repr(
            candidate
        )
        if legacy_action is not None:
            return legacy_action

        mobile_use_match = re.search(r'mobile_use\s*\(\s*(\{.*\})\s*\)', candidate, re.DOTALL)
        if mobile_use_match:
            return AndroidWorldActionParser._parse_json_candidate(mobile_use_match.group(1))

        # Bare-word terminators (match even with trailing garbage like
        # "terminate wait()" or "complete.") BEFORE the chain-splitter mangles them.
        term_match = re.match(
            r'^\s*(terminate|complete|finished|task_complete|impossible|task_impossible)\b',
            candidate, re.IGNORECASE,
        )
        if term_match:
            word = term_match.group(1).lower()
            status = "infeasible" if "impossible" in word else "success"
            return {"action": "terminate", "status": status}

        # Strip trailing chained actions (e.g. "tap(168,209) wait();")
        # so patterns can match the first action cleanly. Skip `to` so that
        # `swipe(x1,y1) to (x2,y2)` isn't split mid-action.
        first_action = re.split(r'\)\s+(?!to\b)(?=\w+\s*\()', candidate)
        if first_action:
            candidate = first_action[0].rstrip(';').strip()
            if not candidate.endswith(')'):
                candidate += ')'

        _BOX = r"(?:<\|box_start\|>)?\s*[\[\(]\s*(\d+)\s*,\s*(\d+)\s*[\]\)]\s*(?:<\|box_end\|>)?"
        action_patterns = [
            # AMEX-style: tap(start_box='<|box_start|>(x,y)<|box_end|>')
            (rf"^(?:click|tap)\s*\(\s*start_box\s*=\s*['\"]?{_BOX}['\"]?\s*\)\s*$",
             lambda m: {"action": "click", "coordinate": [int(m.group(1)), int(m.group(2))]}),
            # AMEX-style: swipe(start_box='<|box_start|>(x1,y1)<|box_end|>', end_box='<|box_start|>(x2,y2)<|box_end|>')
            (rf"^swipe\s*\(\s*start_box\s*=\s*['\"]?{_BOX}['\"]?\s*,\s*end_box\s*=\s*['\"]?{_BOX}['\"]?\s*\)\s*$",
             lambda m: {"action": "swipe", "coordinate": [int(m.group(1)), int(m.group(2))], "coordinate2": [int(m.group(3)), int(m.group(4))]}),
            # Loose: swipe(x1, y1) to(x2, y2)  or  swipe(x1,y1) to (x2,y2)
            (r'^swipe\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(?:to|->|=>)?\s*\(?\s*(\d+)\s*,\s*(\d+)\s*\)?\s*$',
             lambda m: {"action": "swipe", "coordinate": [int(m.group(1)), int(m.group(2))], "coordinate2": [int(m.group(3)), int(m.group(4))]}),
            # Loose: swipe(x1, y1, x2, y2)
            (r'^swipe\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$',
             lambda m: {"action": "swipe", "coordinate": [int(m.group(1)), int(m.group(2))], "coordinate2": [int(m.group(3)), int(m.group(4))]}),
            # AMEX-style: type(start_box='<|box_start|>(x,y)<|box_end|>', text='...')
            (rf"^type\s*\(\s*start_box\s*=\s*['\"]?{_BOX}['\"]?\s*,\s*text\s*=\s*['\"](.*?)['\"]\s*\)\s*$",
             lambda m: {"action": "type", "coordinate": [int(m.group(1)), int(m.group(2))], "text": m.group(3)}),
            # AMEX-style bare words: complete / impossible
            (r'^complete\s*$', lambda m: {"action": "terminate", "status": "success"}),
            (r'^impossible\s*$', lambda m: {"action": "terminate", "status": "infeasible"}),
            (r'^task_complete\s*$', lambda m: {"action": "terminate", "status": "success"}),
            (r'^task_impossible\s*$', lambda m: {"action": "terminate", "status": "infeasible"}),
            (r'^terminate\s*$', lambda m: {"action": "terminate", "status": "success"}),
            (r'^terminate\s*\(\s*\)\s*$', lambda m: {"action": "terminate", "status": "success"}),
            (r'^terminate\s*\(\s*status\s*=\s*["\']?(\w+)["\']?\s*\)\s*$',
             lambda m: {"action": "terminate", "status": m.group(1)}),
            (r'^(?:click|tap)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*$', lambda m: {"action": "click", "coordinate": [int(m.group(1)), int(m.group(2))]}),
            (r'^double_tap\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*$', lambda m: {"action_type": "double_tap", "x": int(m.group(1)), "y": int(m.group(2))}),
            (r'^long_press\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*$', lambda m: {"action": "long_press", "coordinate": [int(m.group(1)), int(m.group(2))]}),
            (r'^type\s*\(\s*["\']?(.*?)["\']?\s*\)\s*$', lambda m: {"action": "type", "text": m.group(1)}),
            # Bare form without parens: `type <text>` (model often forgets the parentheses/quotes).
            (r'^type\s+(.+?)\)?\s*$', lambda m: {"action": "type", "text": m.group(1).strip().strip('"\'')}),
            (r'^input_text\s*\(\s*["\']?(.*?)["\']?\s*\)\s*$', lambda m: {"action_type": "input_text", "text": m.group(1)}),
            (r'^scroll\s*\(\s*["\']?(up|down|left|right)["\']?\s*\)\s*$', lambda m: {"action": "scroll", "direction": m.group(1)}),
            (r'^swipe\s*\(\s*["\']?(up|down|left|right)["\']?\s*\)\s*$', lambda m: {"action_type": "swipe", "direction": m.group(1)}),
            (r'^wait\s*\(\s*(\d+(?:\.\d+)?)?\s*\)\s*$', lambda m: {"action": "wait", "time": float(m.group(1)) if m.group(1) else 1.0}),
            (r'^complete\s*\(\s*\)\s*$', lambda m: {"action": "terminate", "status": "success"}),
            (r'^finished\s*\(\s*\)\s*$', lambda m: {"action": "terminate", "status": "success"}),
            (r'^press_back\s*\(\s*\)\s*$', lambda m: {"action": "system_button", "button": "Back"}),
            (r'^press_home\s*\(\s*\)\s*$', lambda m: {"action": "system_button", "button": "Home"}),
            (r'^press_enter\s*\(\s*\)\s*$', lambda m: {"action": "system_button", "button": "Enter"}),
            (r'^press\s*\(\s*["\']?back["\']?\s*\)\s*$', lambda m: {"action": "system_button", "button": "Back"}),
            (r'^press\s*\(\s*["\']?home["\']?\s*\)\s*$', lambda m: {"action": "system_button", "button": "Home"}),
            (r'^press\s*\(\s*["\']?enter["\']?\s*\)\s*$', lambda m: {"action": "system_button", "button": "Enter"}),
            (r'^navigate_back\s*\(\s*\)\s*$', lambda m: {"action_type": "navigate_back"}),
            (r'^navigate_home\s*\(\s*\)\s*$', lambda m: {"action_type": "navigate_home"}),
            (r'^keyboard_enter\s*\(\s*\)\s*$', lambda m: {"action_type": "keyboard_enter"}),
            (r'^open_app\s*\(\s*["\']?(.*?)["\']?\s*\)\s*$', lambda m: {"action_type": "open_app", "app_name": m.group(1)}),
            (r'^answer\s*\(\s*["\']?(.*?)["\']?\s*\)\s*$', lambda m: {"action_type": "answer", "text": m.group(1)}),
        ]

        for pattern, builder in action_patterns:
            match = re.match(pattern, candidate, re.IGNORECASE | re.DOTALL)
            if match:
                return builder(match)

        # Fallback: if candidate starts with click/tap and contains coordinate pairs,
        # extract the first pair even from malformed output
        # e.g. "tap(start��: (413,1564) , end点: (413,1564) )"
        # e.g. "tap(start��: [414,1564) end点: [414,1564) wait();"
        if re.match(r'^(?:click|tap)\b', candidate, re.IGNORECASE):
            coord_match = re.search(r'[\[\(]\s*(\d+)\s*,\s*(\d+)\s*[\]\)]', candidate)
            if coord_match:
                return {"action": "click", "coordinate": [int(coord_match.group(1)), int(coord_match.group(2))]}

        # Fallback: swipe with two coordinate pairs
        # e.g. "swipe(startPoint='(475,1268)', endPoint='(475,668)')"
        if re.match(r'^swipe\b', candidate, re.IGNORECASE):
            coords = re.findall(r'[\[\(]\s*(\d+)\s*,\s*(\d+)\s*[\]\)]', candidate)
            if len(coords) >= 2:
                return {"action": "swipe", "coordinate": [int(coords[0][0]), int(coords[0][1])], "coordinate2": [int(coords[1][0]), int(coords[1][1])]}
            elif len(coords) == 1:
                # Single coord swipe — treat as click fallback
                return {"action": "click", "coordinate": [int(coords[0][0]), int(coords[0][1])]}

        return None
    
    @staticmethod
    def _extract_coordinate(args: dict) -> Optional[List[int]]:
        """Extract [x, y] coordinate from various key formats in args.

        Handles: coordinate, [x,y], [x1,y1], [startX,startY], etc.
        """
        coord = args.get("coordinate")
        if coord and len(coord) == 4:
            return [
                int((float(coord[0]) + float(coord[2])) / 2),
                int((float(coord[1]) + float(coord[3])) / 2),
            ]
        if coord and len(coord) >= 2:
            return [int(float(coord[0])), int(float(coord[1]))]

        for xk, yk in [("x", "y"), ("x1", "y1"), ("startX", "startY")]:
            xv, yv = args.get(xk), args.get(yk)
            if xv is not None and yv is not None:
                return [int(float(xv)), int(float(yv))]

        return None

    @staticmethod
    def _scale_coord(
        coord: List[int],
        width: int,
        height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Scale model coordinate to actual screen dimensions.

        Args:
            coord: [x, y] coordinate the model produced.
            width: Actual device screen width in pixels.
            height: Actual device screen height in pixels.
            model_img_width: Width of the coordinate space the model uses.
            model_img_height: Height of the coordinate space the model uses.
        """
        if not coord or len(coord) < 2:
            return 0, 0

        denom_x = model_img_width if model_img_width else 1000
        denom_y = model_img_height if model_img_height else 1000

        def project_axis(value: int, denom: int, actual_size: int) -> int:
            if value < 0 or value > denom + 1:
                raise ValueError(
                    f'coordinate {value} is outside declared axis [0, {denom}]'
                )
            return int(value / denom * actual_size)

        x = project_axis(int(coord[0]), denom_x, width)
        y = project_axis(int(coord[1]), denom_y, height)
        return max(0, min(x, width - 1)), max(0, min(y, height - 1))

    @staticmethod
    def _normalize_goal_status(status: Any) -> str:
        """Normalize different completion labels used by model outputs."""
        normalized = str(status or "").strip().lower()
        if normalized in ("", "success", "complete", "completed", "task_complete", "done"):
            return "complete"
        if normalized in ("fail", "failure", "failed", "infeasible", "impossible"):
            return "infeasible"
        return normalized

    @staticmethod
    def _build_xy_action(
        action_type: str,
        args: dict,
        width: int,
        height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
    ) -> Optional[json_action.JSONAction]:
        """Create a coordinate-based JSONAction from index/x/y/coordinate fields."""
        if args.get("index") is not None:
            return json_action.JSONAction(action_type=action_type, index=args.get("index"))

        if args.get("x") is not None and args.get("y") is not None:
            return json_action.JSONAction(
                action_type=action_type,
                x=int(float(args.get("x"))),
                y=int(float(args.get("y"))),
            )

        if args.get("coordinate") is not None:
            x, y = AndroidWorldActionParser._scale_coord(
                args.get("coordinate"), width, height,
                model_img_width, model_img_height,
            )
            return json_action.JSONAction(action_type=action_type, x=x, y=y)

        return None

    @staticmethod
    def _parse_json_action(
        args: dict,
        width: int,
        height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
    ) -> Optional[json_action.JSONAction]:
        """Convert a direct JSONAction-like dict into Android World JSONAction."""
        action_type = str(args.get("action_type", "")).strip().lower()
        if not action_type:
            return None

        if action_type in (
            json_action.CLICK,
            json_action.DOUBLE_TAP,
            json_action.LONG_PRESS,
        ):
            if args.get("_legacy_json_action_repr"):
                x, y = args.get("x"), args.get("y")
                if x is not None and y is not None and not (
                    0 <= x < width and 0 <= y < height
                ):
                    return None
            return AndroidWorldActionParser._build_xy_action(
                action_type, args, width, height,
                model_img_width, model_img_height,
            )

        if action_type == json_action.INPUT_TEXT:
            action_kwargs = {
                "action_type": json_action.INPUT_TEXT,
                "text": str(args.get("text", "")),
            }
            if args.get("index") is not None:
                action_kwargs["index"] = args.get("index")
            elif args.get("x") is not None and args.get("y") is not None:
                action_kwargs["x"] = int(float(args.get("x")))
                action_kwargs["y"] = int(float(args.get("y")))
            return json_action.JSONAction(**action_kwargs)

        if action_type == json_action.SWIPE and (
            args.get("touch_xy") is not None or args.get("lift_xy") is not None
        ):
            touch_xy = args.get("touch_xy")
            lift_xy = args.get("lift_xy")
            if (
                not isinstance(touch_xy, (tuple, list))
                or not isinstance(lift_xy, (tuple, list))
                or len(touch_xy) != 2
                or len(lift_xy) != 2
            ):
                return None
            points = tuple(int(value) for value in (*touch_xy, *lift_xy))
            if not (
                0 <= points[0] < width
                and 0 <= points[1] < height
                and 0 <= points[2] < width
                and 0 <= points[3] < height
            ):
                return None
            return json_action.JSONAction(
                action_type=json_action.SWIPE,
                touch_xy=(points[0], points[1]),
                lift_xy=(points[2], points[3]),
            )

        if action_type in (json_action.SCROLL, json_action.SWIPE):
            direction = str(args.get("direction", "")).strip().lower()
            if direction in ("up", "down", "left", "right"):
                return json_action.JSONAction(action_type=action_type, direction=direction)
            print(f"[WARNING] Invalid {action_type} direction: {direction}")
            return None

        if action_type == json_action.OPEN_APP:
            app_name = args.get("app_name")
            if app_name is None:
                app_name = args.get("text")
            if app_name:
                return json_action.JSONAction(
                    action_type=json_action.OPEN_APP, app_name=str(app_name)
                )
            return None

        if action_type == json_action.ANSWER:
            return json_action.JSONAction(
                action_type=json_action.ANSWER,
                text=str(args.get("text", "")),
            )

        if action_type == json_action.STATUS:
            return json_action.JSONAction(
                action_type=json_action.STATUS,
                goal_status=AndroidWorldActionParser._normalize_goal_status(
                    args.get("goal_status")
                ),
            )

        if action_type == json_action.KEYBOARD_ENTER:
            return json_action.JSONAction(action_type=json_action.KEYBOARD_ENTER)

        if action_type == json_action.NAVIGATE_BACK:
            return json_action.JSONAction(action_type=json_action.NAVIGATE_BACK)

        if action_type == json_action.NAVIGATE_HOME:
            return json_action.JSONAction(action_type=json_action.NAVIGATE_HOME)

        if action_type == json_action.WAIT:
            return json_action.JSONAction(action_type=json_action.WAIT)

        if action_type == json_action.UNKNOWN:
            return json_action.JSONAction(action_type=json_action.UNKNOWN)

        print(f"[WARNING] Unsupported direct JSONAction payload: {args}")
        return None

    @staticmethod
    def _format_history_action(
        action: json_action.JSONAction,
        width: int,
        height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
    ) -> str:
        """Format executed actions for model history in the trained tool schema."""
        model_width = model_img_width or 1000
        model_height = model_img_height or 1000

        def model_point(point: tuple[int, int]) -> list[int]:
            x = round(point[0] / width * model_width)
            y = round(point[1] / height * model_height)
            return [
                max(0, min(x, model_width)),
                max(0, min(y, model_height)),
            ]

        action_type = action.action_type
        arguments: dict[str, Any]
        if action_type in (json_action.CLICK, json_action.LONG_PRESS):
            if action.x is None or action.y is None:
                arguments = {"action": "wait"}
            else:
                arguments = {
                    "action": action_type,
                    "coordinate": model_point((action.x, action.y)),
                }
        elif action_type == json_action.SWIPE:
            if action.touch_xy is None or action.lift_xy is None:
                arguments = {"action": "wait"}
            else:
                arguments = {
                    "action": "swipe",
                    "coordinate": model_point(action.touch_xy),
                    "coordinate2": model_point(action.lift_xy),
                }
        elif action_type == json_action.INPUT_TEXT:
            arguments = {"action": "type", "text": action.text or ""}
        elif action_type == json_action.NAVIGATE_BACK:
            arguments = {"action": "system_button", "button": "Back"}
        elif action_type == json_action.NAVIGATE_HOME:
            arguments = {"action": "system_button", "button": "Home"}
        elif action_type == json_action.KEYBOARD_ENTER:
            arguments = {"action": "system_button", "button": "Enter"}
        elif action_type == json_action.OPEN_APP:
            arguments = {"action": "open_app", "text": action.app_name or ""}
        elif action_type == json_action.STATUS:
            status = (
                "failure"
                if action.goal_status in {"failure", "failed", "infeasible"}
                else "success"
            )
            arguments = {"action": "terminate", "status": status}
        elif action_type == json_action.ANSWER:
            arguments = {"action": "answer", "text": action.text or ""}
        elif action_type == json_action.SCROLL:
            arguments = {
                "action": "scroll",
                "direction": action.direction or "down",
            }
        else:
            arguments = {"action": "wait"}

        payload = {"name": "mobile_use", "arguments": arguments}
        return (
            "<tool_call>\n"
            + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            + "\n</tool_call>"
        )

    @staticmethod
    def _parse_mobile_use(
        args: dict,
        width: int,
        height: int,
        model_img_width: Optional[int] = None,
        model_img_height: Optional[int] = None,
    ) -> Optional[json_action.JSONAction]:
        """Convert mobile_use arguments to Android World JSONAction."""
        action_type = str(args.get("action", "")).strip().lower()

        if action_type and "click" in action_type:
            coord = AndroidWorldActionParser._extract_coordinate(args)
            x, y = AndroidWorldActionParser._scale_coord(
                coord, width, height,
                model_img_width, model_img_height,
            )
            return json_action.JSONAction(action_type="click", x=x, y=y)

        elif action_type == "long_press":
            coord = AndroidWorldActionParser._extract_coordinate(args)
            x, y = AndroidWorldActionParser._scale_coord(
                coord, width, height,
                model_img_width, model_img_height,
            )
            return json_action.JSONAction(action_type="long_press", x=x, y=y)

        elif action_type == "drag":
            start_coord = AndroidWorldActionParser._extract_coordinate({
                "coordinate": args.get("start_coordinate")
            })
            end_coord = AndroidWorldActionParser._extract_coordinate({
                "coordinate": args.get("end_coordinate")
            })
            if start_coord is None or end_coord is None:
                print("[WARNING] drag requested without start/end coordinates")
                return None
            start_xy = AndroidWorldActionParser._scale_coord(
                start_coord, width, height, model_img_width, model_img_height
            )
            end_xy = AndroidWorldActionParser._scale_coord(
                end_coord, width, height, model_img_width, model_img_height
            )
            return json_action.JSONAction(
                action_type=json_action.DRAG_AND_DROP,
                touch_xy=start_xy,
                lift_xy=end_xy,
            )

        elif action_type == "swipe":
            coord = AndroidWorldActionParser._extract_coordinate(args)
            coord2 = args.get("coordinate2")
            swipe_direction = str(args.get("direction", "")).lower()
            if coord2 is None and swipe_direction:
                swipe_to_scroll = {
                    "up": "down",
                    "down": "up",
                    "left": "right",
                    "right": "left",
                }
                if swipe_direction in swipe_to_scroll:
                    return json_action.JSONAction(
                        action_type="scroll",
                        direction=swipe_to_scroll[swipe_direction],
                    )
                print(f"[WARNING] Invalid swipe direction: {swipe_direction}")
                return None

            x1, y1 = AndroidWorldActionParser._scale_coord(
                coord, width, height,
                model_img_width, model_img_height,
            )
            if not coord2:
                for xk, yk in [("x2", "y2"), ("endX", "endY")]:
                    xv, yv = args.get(xk), args.get(yk)
                    if xv is not None and yv is not None:
                        coord2 = [int(float(xv)), int(float(yv))]
                        break
            x2, y2 = AndroidWorldActionParser._scale_coord(
                coord2, width, height,
                model_img_width, model_img_height,
            )
            
            # Calculate direction based on finger movement
            # Finger moving UP (y2 < y1) means content scrolls DOWN (showing content below)
            # Finger moving DOWN (y2 > y1) means content scrolls UP (showing content above)
            dx = x2 - x1
            dy = y2 - y1
            
            if abs(dy) > abs(dx):
                # Vertical movement
                if dy < 0:
                    direction = "down"  # Finger moves up -> scroll down
                else:
                    direction = "up"    # Finger moves down -> scroll up
            else:
                # Horizontal movement
                if dx < 0:
                    direction = "right" # Finger moves left -> scroll right
                else:
                    direction = "left"  # Finger moves right -> scroll left
                
            return json_action.JSONAction(action_type="scroll", direction=direction)

        elif action_type == "scroll":
            # Handle scroll action with direction only (model sometimes outputs this instead of swipe)
            direction = args.get("direction", "").lower()
            if direction in ["up", "down", "left", "right"]:
                return json_action.JSONAction(action_type="scroll", direction=direction)
            else:
                print(f"[WARNING] Invalid scroll direction: {direction}")
                return None

        elif action_type == "type":
            return json_action.JSONAction(action_type="input_text", text=args.get("text", ""))

        elif action_type in ("open", "open_app"):
            app_name = args.get("app_name") or args.get("text")
            if not app_name:
                print("[WARNING] open requested without an application name")
                return None
            return json_action.JSONAction(
                action_type=json_action.OPEN_APP,
                app_name=str(app_name),
            )
        
        elif action_type == "answer":
            answer_text = args.get("text", "")
            print(f"[INFO] Agent provided answer: {answer_text}")
            return json_action.JSONAction(action_type=json_action.ANSWER, text=answer_text)
            
        elif action_type == "system_button":
            btn = args.get("button", "").lower()
            if btn == "back":
                return json_action.JSONAction(action_type="navigate_back")
            elif btn == "home":
                return json_action.JSONAction(action_type="navigate_home")
            elif btn == "enter":
                return json_action.JSONAction(action_type="keyboard_enter")
            elif btn == "menu":
                # 'Menu' (Recent Apps) is not a standard JSONAction, fallback to wait
                print("[WARNING] 'Menu' button requested but not supported, executing wait.")
                return json_action.JSONAction(action_type="wait")
            
        elif action_type == "wait":
            return json_action.JSONAction(action_type="wait")
            
        elif action_type == "terminate":
            status = args.get("status", "success")
            return json_action.JSONAction(
                action_type=json_action.STATUS,
                goal_status=AndroidWorldActionParser._normalize_goal_status(status),
            )
            
        return None


class AndroidWorldQwen3VLAgent(base_agent.EnvironmentInteractingAgent):
    """Qwen3-VL agent for Android World benchmark."""
    
    def __init__(
        self,
        env,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        model_subfolder: Optional[str] = None,
        model_revision: Optional[str] = None,
        device: str = "cuda:0",
        torch_dtype: str = "auto",
        cache_dir: Optional[str] = None,
        max_new_tokens: int = 512,
        max_history_images: int = 10,
        save_failed_tasks: bool = False,
        failed_tasks_dir: str = None,
        mode: str = "local",
        endpoint_url: str = "http://127.0.0.1:8000",
    ):
        super().__init__(
            env,
            transition_pause=(
                5.0 if model_name in MOBILE_RL_MODELS else 1.0
            ),
        )
        self.mode = mode
        self.endpoint_url = endpoint_url
        self.max_new_tokens = max_new_tokens
        self.model_name = model_name
        self.model_subfolder = model_subfolder
        self.model_revision = (
            model_revision
            or (MOBILE_RL_REVISION if model_name in MOBILE_RL_MODELS else None)
        )
        if model_name in MOBILE_RL_MODELS:
            self.prompt_profile = "mobilerl_bbox"
        elif model_name in GELAB_CONTINUE_MODELS:
            self.prompt_profile = "gelab_mtrl_continue"
        elif model_name in GELAB_NAVIGATION_MODELS:
            self.prompt_profile = "gelab_mtrl_navigation"
        elif model_name in MAI_UI_MODELS:
            self.prompt_profile = "mai_ui"
        elif model_name in APPGEN_RECOVERY_MODELS:
            self.prompt_profile = APPGEN_RECOVERY_PROMPT_PROFILE
        elif model_name in APPGEN_NGC_AMEX_MODELS:
            self.prompt_profile = APPGEN_NGC_AMEX_PROMPT_PROFILE
        else:
            self.prompt_profile = "mobile_use"
        self.is_gelab_mtrl = model_name in GELAB_MTRL_MODELS
        self.is_mai_ui = model_name in MAI_UI_MODELS
        self.is_mobile_rl = model_name in MOBILE_RL_MODELS
        self.is_appgen_ngc_amex = model_name in APPGEN_NGC_AMEX_MODELS
        self.mobilerl_runtime = (
            MobileRLRuntime(
                adb_utils=adb_utils,
                controller=env.controller,
            )
            if self.is_mobile_rl
            else None
        )
        self.uses_full_res_fast_config = (
            model_name in FULL_RES_FAST_PROCESSOR_MODELS
        )
        if self.is_gelab_mtrl:
            self.max_new_tokens = GELAB_MTRL_MAX_NEW_TOKENS
        elif self.is_mai_ui:
            self.max_new_tokens = 2048
        elif self.is_mobile_rl:
            self.max_new_tokens = MOBILE_RL_MAX_NEW_TOKENS
        elif self.is_appgen_ngc_amex:
            self.max_new_tokens = APPGEN_NGC_AMEX_MAX_NEW_TOKENS

        # Model-specific coordinate space (width, height).
        # Each model was trained with a particular image resolution, so the
        # coordinates it outputs correspond to that resolution.
        _MODEL_COORD_SPACE = {
            "Qwen/Qwen2.5-VL-7B-Instruct": (999, 999),
            "Qwen/Qwen3-VL-8B-Instruct": (999, 999),
            "luca0621/appgen-qwen25-thinktag-appname-simple-lr5e-7-ep1": (1080, 2400),
            "luca0621/appgen-qwen3-thinktag-lr5e-7-ep1": (999, 999),
            "luca0621/appgen-qwen3-thinktag-appname-simple-lr5e-7-ep1": (999, 999),
            "luca0621/appgen-qwen25-sft-UNIFIED-frozen-appname-openapp-lr5e7-1ep": (1080, 2400),
            "luca0621/appgen-qwen3-sft-UNIFIED-frozen-appname-openapp-lr5e7-1ep": (1080, 2400),
            "luca0621/appgen-qwen3-sft-recovery-frozen-lr5e7-1ep-v2": (999, 999),
            "namhokaist/appgen-qwen3-vl-8b-sft-ngc-amex-avariant-E-ngc-lr2p5e7-1ep": (999, 999),
            "namhokaist/MTRL_True_Final": (1000, 1000),
            "namhokaist/Qwen2.5-VL-7B-MTRL-ContinueTrain-v1": (1000, 1000),
            "Tongyi-MAI/MAI-UI-8B": (999, 999),
            "xuyifan/MobileRL-9B": (999, 999),
            "namhokaist/appgen-qwen3-thinktag-lr5e-7-ep1-continue-sft-amex": (999, 999),
            "luca0621/amex-st-rl-1024-1000steps": (1080, 2400),
            "namhokaist/Qwen2.5-VL-7B-ContinueTrain-v2": (1080, 2400),
            "luca0621/amex-sft-full-resolution": (1080, 2400),
            "luca0621/amex-sft-nav-only-1e-6_wo_type_coord": (1080, 2400),
            "/ext_hdd2/tsyou/models/amex-ckpt": (1080, 2400),
            "/ext_hdd2/tsyou/models/amex-sft-full-resolution/checkpoint-1237": (1080, 2400),
            "/ext_hdd2/tsyou/models/amex-ckpt-nav/checkpoint-300": (1080, 2400),
        }
        model_space_key = model_name
        if model_subfolder:
            model_space_key = f"{model_space_key}/{model_subfolder}"
        if model_revision:
            model_space_key = f"{model_space_key}@{model_revision}"
        default_model_img_size = (
            (999, 999)
            if "qwen3" in model_space_key.lower()
            else (1080, 2400)
        )
        self.model_img_size = _MODEL_COORD_SPACE.get(
            model_space_key,
            _MODEL_COORD_SPACE.get(model_name, default_model_img_size),
        )
        if self.prompt_profile == "mobilerl_bbox":
            self.system_prompt = self.mobilerl_runtime.system_prompt
        elif self.prompt_profile == "gelab_mtrl_continue":
            self.system_prompt = GELAB_CONTINUE_SYSTEM_PROMPT
        elif self.prompt_profile == "gelab_mtrl_navigation":
            self.system_prompt = GELAB_NAVIGATION_SYSTEM_PROMPT
        elif self.prompt_profile == "mai_ui":
            self.system_prompt = MAI_UI_SYSTEM_PROMPT
        elif self.prompt_profile == APPGEN_RECOVERY_PROMPT_PROFILE:
            self.system_prompt = _load_appgen_recovery_system_prompt()
        elif self.prompt_profile == APPGEN_NGC_AMEX_PROMPT_PROFILE:
            self.system_prompt = _load_appgen_ngc_amex_system_prompt()
        else:
            self.system_prompt = SYSTEM_PROMPT.replace(
                "999x999",
                f"{self.model_img_size[0]}x{self.model_img_size[1]}",
            )
        print(f"Using model coordinate space: {self.model_img_size[0]}x{self.model_img_size[1]}")
        print(f"Using prompt profile: {self.prompt_profile}")

        if mode == "local":
            self.model = Qwen3VLModel(
                model_name=model_name,
                model_subfolder=model_subfolder,
                model_revision=self.model_revision,
                device=device,
                torch_dtype=(
                    "bfloat16"
                    if self.is_mobile_rl and torch_dtype == "auto"
                    else torch_dtype
                ),
                cache_dir=cache_dir,
                max_new_tokens=self.max_new_tokens,
                processor_min_pixels=(
                    FULL_RES_MIN_PIXELS
                    if self.uses_full_res_fast_config and not self.is_appgen_ngc_amex
                    else None
                ),
                processor_max_pixels=(
                    GELAB_MTRL_MAX_PIXELS
                    if self.is_gelab_mtrl
                    else (
                        APPGEN_NGC_AMEX_MAX_PIXELS
                        if self.is_appgen_ngc_amex
                        else (
                            FULL_RES_MAX_PIXELS
                            if self.uses_full_res_fast_config
                            else None
                        )
                    )
                ),
                processor_use_fast=(
                    None
                    if self.is_mobile_rl
                    else (
                        True
                        if (
                            model_name in FULL_RES_FAST_PROCESSOR_MODELS
                            or self.is_appgen_ngc_amex
                        )
                        else (
                            False
                            if model_name in DETERMINISTIC_BENCHMARK_MODELS
                            else None
                        )
                    )
                ),
                processor_fix_mistral_regex=(
                    True if model_name in FIX_MISTRAL_REGEX_MODELS else None
                ),
                do_sample=(
                    False
                    if model_name in DETERMINISTIC_BENCHMARK_MODELS
                    else None
                ),
                prompt_profile=self.prompt_profile,
            )
            if self.is_appgen_ngc_amex:
                print(
                    "Using AppGen NGC/AMEX processor max_pixels: "
                    f"{APPGEN_NGC_AMEX_MAX_PIXELS}"
                )
            elif self.is_gelab_mtrl:
                print(
                    "Using GE-Lab processor max_pixels: "
                    f"{GELAB_MTRL_MAX_PIXELS}"
                )
            elif self.uses_full_res_fast_config:
                print(
                    "Using checkpoint full-resolution pixel range: "
                    f"{FULL_RES_MIN_PIXELS}..{FULL_RES_MAX_PIXELS}"
                )
            elif self.is_mobile_rl:
                print(
                    "Using MobileRL native GLM processor with outer image cap: "
                    "500000 pixels"
                )
        else:
            print(f"Using endpoint mode: {endpoint_url}")
            self.model = None

        self.history: List[dict] = []
        self.max_history_images = max_history_images
        self.save_failed_tasks = save_failed_tasks
        self.failed_tasks_dir = failed_tasks_dir

    def reset(self, go_home: bool = False) -> None:
        requested_go_home = go_home
        if self.is_gelab_mtrl and go_home:
            print("Preserving the task-initialized app for the GE-Lab model")
            go_home = False
        super().reset(go_home)
        self.env.hide_automation_ui()
        if self.is_gelab_mtrl and hasattr(self.env, "controller"):
            current_activity, _ = adb_utils.get_current_activity(self.env.controller)
            print(
                "[GE-Lab reset] "
                f"requested_go_home={requested_go_home} "
                f"effective_go_home={go_home} "
                f"foreground_activity={current_activity}"
            )
        self.history = []

    def _call_endpoint(self, messages: List[dict]) -> str:
        """Call remote model server."""
        if self.is_mobile_rl:
            raise RuntimeError(
                "MobileRL cannot use the generic Qwen endpoint. Run it in local "
                "mode so the native GLM chat template and special-token decode "
                "path are used."
            )
        api_messages = []
        for msg in messages:
            content_parts = []
            for part in msg["content"]:
                if part["type"] == "text":
                    content_parts.append({"type": "text", "text": part["text"]})
                elif part["type"] == "image":
                    img = part["image"]
                    if isinstance(img, np.ndarray):
                        img = Image.fromarray(img)
                    
                    buffer = io.BytesIO()
                    img.save(buffer, format="PNG")
                    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
                    content_parts.append({
                        "type": "image", 
                        "image_base64": img_base64
                    })
            
            api_messages.append({
                "role": msg["role"],
                "content": content_parts
            })
            
        payload = {
            "messages": api_messages,
            "max_new_tokens": self.max_new_tokens
        }
        
        response = requests.post(
            f"{self.endpoint_url}/generate",
            json=payload,
            timeout=600 if self.is_mai_ui else 120,
        )
        response.raise_for_status()
        return response.json()["output"]

    @staticmethod
    def _mobilerl_clean_ui_text(value: Any) -> str:
        return " ".join(str(value or "").replace(";", ",").split())

    @staticmethod
    def _mobilerl_scaled_bounds(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        screen_width: int,
        screen_height: int,
    ) -> Tuple[int, int, int, int]:
        def scale(value: float, size: int) -> int:
            if size <= 0:
                return 0
            value = max(0.0, min(float(value), float(size)))
            return int(value * MOBILE_RL_COORDINATE_MAX / size)

        return (
            scale(x1, screen_width),
            scale(y1, screen_height),
            scale(x2, screen_width),
            scale(y2, screen_height),
        )

    @classmethod
    def _mobilerl_ui_line(
        cls,
        *,
        depth: int,
        class_name: Any,
        text: Any,
        content_description: Any,
        hint_text: Any,
        bbox: Any,
        screen_width: int,
        screen_height: int,
        is_clickable: bool = False,
        is_scrollable: bool = False,
        is_long_clickable: bool = False,
        is_checkable: bool = False,
        is_checked: bool = False,
        is_focusable: bool = False,
        is_editable: bool = False,
        is_password: bool = False,
        is_selected: bool = False,
        is_visible: bool = True,
    ) -> Optional[str]:
        if not is_visible or bbox is None:
            return None

        x1 = getattr(bbox, "left", getattr(bbox, "x_min", None))
        y1 = getattr(bbox, "top", getattr(bbox, "y_min", None))
        x2 = getattr(bbox, "right", getattr(bbox, "x_max", None))
        y2 = getattr(bbox, "bottom", getattr(bbox, "y_max", None))
        if None in (x1, y1, x2, y2) or x2 <= x1 or y2 <= y1:
            return None

        short_class = cls._mobilerl_clean_ui_text(class_name).split(".")[-1]
        if short_class in ("View", "FrameLayout", "LinearLayout", "RelativeLayout"):
            short_class = ""

        actions = []
        if is_clickable:
            actions.append("click")
        if is_scrollable:
            actions.append("scroll")
        if is_long_clickable:
            actions.append("long-click")
        if is_checkable:
            actions.append("check")
        if not actions and is_focusable:
            actions.append("focusable")
        if is_editable and "focusable" not in actions:
            actions.append("focusable")

        statuses = []
        if is_checkable:
            statuses.append("checked" if is_checked else "unchecked")
        if is_password:
            statuses.append("password")
        if is_selected:
            statuses.append("selected")

        labels = []
        for candidate in (text, content_description, hint_text):
            cleaned = cls._mobilerl_clean_ui_text(candidate)
            if cleaned and cleaned not in labels:
                labels.append(cleaned)

        if not short_class and not actions and not statuses and not labels:
            return None

        bounds = cls._mobilerl_scaled_bounds(
            x1, y1, x2, y2, screen_width, screen_height
        )
        description = f"{short_class};{' '.join(actions)};"
        if statuses:
            description += " ".join(statuses) + ";"
        description += " ".join(labels)
        description += f";[{bounds[0]},{bounds[1]},{bounds[2]},{bounds[3]}]"
        return " " * (4 * max(1, int(depth) + 1)) + description

    @classmethod
    def _build_mobilerl_v4_xml(
        cls,
        state: Any,
        screen_width: int,
        screen_height: int,
    ) -> str:
        """Build MobileRL v4-style UI text from the captured accessibility state."""
        lines = [
            "The screenshot's size is 999x999. The value in bounds is relative "
            "to the screenshot's size.",
            "The tree structure description of the current screenshot is shown:",
        ]

        forest = getattr(state, "forest", None)
        windows = getattr(forest, "windows", None)
        if windows:
            for window in windows:
                nodes = getattr(getattr(window, "tree", None), "nodes", ())
                for node in nodes:
                    line = cls._mobilerl_ui_line(
                        depth=getattr(node, "depth", 0),
                        class_name=getattr(node, "class_name", ""),
                        text=getattr(node, "text", ""),
                        content_description=getattr(
                            node, "content_description", ""
                        ),
                        hint_text=getattr(node, "hint_text", ""),
                        bbox=getattr(node, "bounds_in_screen", None),
                        screen_width=screen_width,
                        screen_height=screen_height,
                        is_clickable=bool(getattr(node, "is_clickable", False)),
                        is_scrollable=bool(getattr(node, "is_scrollable", False)),
                        is_long_clickable=bool(
                            getattr(node, "is_long_clickable", False)
                        ),
                        is_checkable=bool(getattr(node, "is_checkable", False)),
                        is_checked=bool(getattr(node, "is_checked", False)),
                        is_focusable=bool(getattr(node, "is_focusable", False)),
                        is_editable=bool(getattr(node, "is_editable", False)),
                        is_password=bool(getattr(node, "is_password", False)),
                        is_selected=bool(getattr(node, "is_selected", False)),
                        is_visible=bool(
                            getattr(node, "is_visible_to_user", True)
                        ),
                    )
                    if line:
                        lines.append(line)
            if len(lines) > 2:
                return "\n".join(lines)

        for element in getattr(state, "ui_elements", ()) or ():
            metadata = getattr(element, "metadata", None)
            if not isinstance(metadata, dict):
                metadata = {}
            line = cls._mobilerl_ui_line(
                depth=metadata.get("depth", 0),
                class_name=getattr(element, "class_name", ""),
                text=getattr(element, "text", ""),
                content_description=getattr(
                    element, "content_description", ""
                ),
                hint_text=getattr(element, "hint_text", ""),
                bbox=getattr(element, "bbox_pixels", None),
                screen_width=screen_width,
                screen_height=screen_height,
                is_clickable=bool(getattr(element, "is_clickable", False)),
                is_scrollable=bool(getattr(element, "is_scrollable", False)),
                is_long_clickable=bool(
                    getattr(element, "is_long_clickable", False)
                ),
                is_checkable=bool(getattr(element, "is_checkable", False)),
                is_checked=bool(getattr(element, "is_checked", False)),
                is_focusable=bool(getattr(element, "is_focusable", False)),
                is_editable=bool(getattr(element, "is_editable", False)),
                is_password=bool(metadata.get("is_password", False)),
                is_selected=bool(getattr(element, "is_selected", False)),
                is_visible=getattr(element, "is_visible", True) is not False,
            )
            if line:
                lines.append(line)

        if len(lines) == 2:
            lines.append("    No visible accessibility elements.")
        return "\n".join(lines)

    def _mobilerl_current_app(self, state: Any) -> str:
        packages = []
        try:
            activity = str(self.env.foreground_activity_name or "")
        except (AttributeError, RuntimeError):
            activity = ""
        if activity:
            packages.append(activity.split("/", 1)[0])

        forest = getattr(state, "forest", None)
        if not packages:
            for window in getattr(forest, "windows", ()) or ():
                for node in getattr(getattr(window, "tree", None), "nodes", ()):
                    package = str(getattr(node, "package_name", "") or "")
                    if package:
                        packages.append(package)
                        break
                if packages:
                    break
        if not packages:
            for element in getattr(state, "ui_elements", ()) or ():
                package = str(getattr(element, "package_name", "") or "")
                if package:
                    packages.append(package)
                    break
        package = packages[0] if packages else ""
        return MOBILE_RL_PACKAGE_TO_APP.get(package, package or "Unknown")

    @staticmethod
    def _mobilerl_should_clear_text(state: Any) -> bool:
        forest = getattr(state, "forest", None)
        for window in getattr(forest, "windows", ()) or ():
            for node in getattr(getattr(window, "tree", None), "nodes", ()):
                if (
                    "EditText" in str(getattr(node, "class_name", "") or "")
                    and bool(str(getattr(node, "text", "") or ""))
                ):
                    return True
        return any(
            bool(getattr(element, "is_editable", False))
            and bool(str(getattr(element, "text", "") or ""))
            for element in (getattr(state, "ui_elements", ()) or ())
        )

    @staticmethod
    def _mobilerl_turn_text(
        prompt: str,
        current_app: str,
        is_initial_turn: bool = False,
    ) -> str:
        if is_initial_turn and not prompt.startswith(MOBILE_RL_BENCHMARK_PREFIX):
            prompt = MOBILE_RL_BENCHMARK_PREFIX + prompt
        return (
            f"{prompt}\n\n"
            + json.dumps({"current_app": current_app}, ensure_ascii=False)
        )

    def _build_mobilerl_messages(
        self,
        goal: str,
        current_image: Image.Image,
        current_ui_text: str,
        current_app: str,
    ) -> List[dict]:
        messages: List[dict] = [
            {"role": "system", "content": self.system_prompt}
        ]

        for step in self.history[:-1]:
            user_text = str(step.get("mobilerl_user_text", ""))
            messages.append({"role": "user", "content": user_text})
            messages.append(
                {"role": "assistant", "content": str(step.get("output", ""))}
            )

        if self.history:
            previous = self.history[-1]
            previous_screenshot = previous.get("screenshot")
            if previous_screenshot is not None:
                previous_image = Image.fromarray(previous_screenshot)
                messages.append({
                    "role": "user",
                    "content": [
                        {"type": "image", "image": previous_image},
                        {
                            "type": "text",
                            "text": str(previous.get("mobilerl_user_text", "")),
                        },
                    ],
                })
            else:
                messages.append({
                    "role": "user",
                    "content": str(previous.get("mobilerl_user_text", "")),
                })
            messages.append({
                "role": "assistant",
                "content": str(previous.get("output", "")),
            })

        is_initial_turn = not self.history
        prompt = goal if is_initial_turn else "** Screen Info **"
        current_text = self._mobilerl_turn_text(
            prompt,
            current_app,
            is_initial_turn=is_initial_turn,
        )
        if current_ui_text:
            current_text += "\n" + current_ui_text
        messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": current_image},
                {"type": "text", "text": current_text},
            ],
        })
        return messages

    def _build_messages(
        self,
        goal: str,
        current_image: Image,
        current_ui_text: Optional[str] = None,
        current_app: Optional[str] = None,
    ) -> List[dict]:
        if self.prompt_profile == "mobilerl_bbox":
            return self._build_mobilerl_messages(
                goal,
                current_image,
                current_ui_text or self._build_mobilerl_v4_xml(None, *current_image.size),
                current_app or "Unknown",
            )

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.system_prompt}]
            }
        ]

        if self.prompt_profile == "gelab_mtrl_continue":
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": current_image},
                    {"type": "text", "text": goal},
                ],
            })
            return messages

        if self.prompt_profile == "gelab_mtrl_navigation":
            history_steps = []
            for index, step in enumerate(self.history, start=1):
                explanation = str(step.get("thought", "")).strip().rstrip(".")
                if explanation and explanation != "No thought provided":
                    history_steps.append(f"step{index}: {explanation}")
            history = "; ".join(history_steps) if history_steps else "Null"
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": current_image},
                    {
                        "type": "text",
                        "text": f"Instruction: {goal} History: {history}",
                    },
                ],
            })
            return messages

        if self.prompt_profile == "mai_ui":
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": goal}],
            })
            start_image_index = max(0, len(self.history) - 2)
            for index, step in enumerate(self.history):
                if index >= start_image_index and step.get("screenshot") is not None:
                    history_image = Image.fromarray(step["screenshot"])
                    messages.append({
                        "role": "user",
                        "content": [{"type": "image", "image": history_image}],
                    })
                raw_output = str(step.get("output", "")).strip()
                if raw_output:
                    messages.append({
                        "role": "assistant",
                        "content": [{"type": "text", "text": raw_output}],
                    })
            messages.append({
                "role": "user",
                "content": [{"type": "image", "image": current_image}],
            })
            return messages
        
        # Build text-only history following notebook format exactly
        stage2_history = ''
        if self.history:
            for idx, step in enumerate(self.history):
                thought = step.get('thought', '')
                action_summary = step.get('action_summary', '')
                step_desc = f"{thought} {action_summary}".strip().replace('\n', '').replace('"', '')
                if step_desc:
                    stage2_history += f'Step {idx + 1}: {step_desc}; '
        
        if not stage2_history:
            user_query = f"The user query: {goal}.\nTask progress (You have done the following operation on the current device): No previous actions."
        else:
            user_query = f"The user query: {goal}.\nTask progress (You have done the following operation on the current device): {stage2_history}"
        
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_query},
                {"type": "image", "image": current_image}
            ]
        })
        
        return messages

    def _detect_action_loop(self, current_action_str: str, loop_threshold: int = 3) -> bool:
        """Detect if the agent is stuck in an action loop."""
        if len(self.history) < loop_threshold:
            return False
        
        recent_actions = [h.get("action_summary", "") for h in self.history[-loop_threshold:]]
        return all(action == current_action_str for action in recent_actions)

    def _detect_mobilerl_auto_stop(self) -> bool:
        """Mirror MobileRL's stop check over its latest five parsed actions."""
        if len(self.history) <= 5:
            return False

        current_action = self.history[-1].get("action_summary")
        if current_action is None:
            return False
        return all(
            self.history[-index].get("action_summary") == current_action
            for index in range(1, 6)
        )

    def _execute_mobilerl_action(self, action: json_action.JSONAction) -> None:
        """Execute precise MobileRL pointer actions and fail on ADB errors."""
        if (
            action.action_type == json_action.CLICK
            and action.x is not None
            and action.y is not None
        ):
            command = [
                "shell", "input", "tap", str(action.x), str(action.y)
            ]
            response = adb_utils.issue_generic_request(
                command, self.env.controller
            )
            adb_utils.check_ok(
                response, "MobileRL click ADB command failed."
            )
            return
        if (
            action.action_type == json_action.LONG_PRESS
            and action.x is not None
            and action.y is not None
        ):
            command = adb_utils.generate_swipe_command(
                action.x,
                action.y,
                action.x,
                action.y,
                duration_ms=1000,
            )
            response = adb_utils.issue_generic_request(
                command, self.env.controller
            )
            adb_utils.check_ok(
                response, "MobileRL long-press ADB command failed."
            )
            return
        if (
            action.action_type == json_action.SWIPE
            and action.touch_xy is not None
            and action.lift_xy is not None
        ):
            command = adb_utils.generate_swipe_command(
                action.touch_xy[0],
                action.touch_xy[1],
                action.lift_xy[0],
                action.lift_xy[1],
                duration_ms=400,
            )
            response = adb_utils.issue_generic_request(
                command, self.env.controller
            )
            adb_utils.check_ok(
                response, "MobileRL swipe ADB command failed."
            )
            return
        self.env.execute_action(action)

    def step(self, goal: str) -> base_agent.AgentInteractionResult:
        step_data = {
            "screenshot": None,
            "output": None,
            "thought": None,
            "action": None,
            "action_summary": None
        }
        
        state = self.get_post_transition_state()
        screenshot_np = state.pixels
        step_data["screenshot"] = screenshot_np.copy()
        
        h, w = screenshot_np.shape[:2]
        screenshot = Image.fromarray(screenshot_np)

        mobilerl_ui_text = None
        mobilerl_current_app = None
        if self.is_mobile_rl:
            observation = self.mobilerl_runtime.capture_latest(
                width=w,
                height=h,
            )
            mobilerl_ui_text = observation.ui_text
            mobilerl_current_app = observation.current_app
            step_data["mobilerl_raw_xml_sha256"] = (
                observation.raw_xml_sha256
            )
            step_data["mobilerl_package_name"] = observation.package_name
            step_data["mobilerl_provenance"] = (
                self.mobilerl_runtime.provenance
            )
            is_initial_turn = not self.history
            prompt = goal if is_initial_turn else "** Screen Info **"
            step_data["mobilerl_user_text"] = self._mobilerl_turn_text(
                prompt,
                mobilerl_current_app,
                is_initial_turn=is_initial_turn,
            )

        messages = self._build_messages(
            goal,
            screenshot,
            current_ui_text=mobilerl_ui_text,
            current_app=mobilerl_current_app,
        )
        
        try:
            if self.mode == "local":
                output = self.model.generate_from_messages(messages)
            else:
                output = self._call_endpoint(messages)
                
            step_data["output"] = output
            print(f"\n[Qwen3-VL Output]\n{output}\n")
            
            if self.is_mobile_rl:
                try:
                    thought, native_action = self.mobilerl_runtime.parse(
                        output,
                        width=w,
                        height=h,
                        ui_text=mobilerl_ui_text,
                    )
                except MobileRLProtocolError as exc:
                    print(f"[ERROR] Invalid MobileRL action: {exc}")
                    step_data["thought"] = "No thought provided"
                    step_data["action"] = "invalid"
                    step_data["action_summary"] = "invalid"
                    step_data["mobilerl_parsed_action"] = None
                    step_data["mobilerl_protocol_error"] = str(exc)
                    self.history.append(step_data)
                    return base_agent.AgentInteractionResult(
                        done=True,
                        data=step_data,
                    )

                parsed_action = native_action.upstream_dict()
                action_summary = native_action.summary()
                step_data["thought"] = thought
                step_data["action"] = action_summary
                step_data["action_summary"] = action_summary
                step_data["mobilerl_parsed_action"] = parsed_action
                print(f"[MobileRL Action] {action_summary}")

                self.mobilerl_runtime.execute(
                    native_action,
                    width=w,
                    height=h,
                )
                self.mobilerl_runtime.post_action_pause()
                self.history.append(step_data)
                is_done = native_action.is_terminal
                if self.mobilerl_runtime.should_auto_stop(self.history):
                    print(
                        "[WARNING] MobileRL auto-stop detected: latest five "
                        "parsed actions are identical after six or more turns."
                    )
                    is_done = True
                return base_agent.AgentInteractionResult(
                    done=is_done,
                    data=step_data,
                )

            model_w, model_h = (
                self.model_img_size if self.model_img_size else (None, None)
            )
            thought, json_act = AndroidWorldActionParser.parse(
                output, w, h,
                model_img_width=model_w,
                model_img_height=model_h,
                gelab_scroll_semantics=(
                    self.prompt_profile == "gelab_mtrl_continue"
                ),
            )
            step_data["thought"] = thought
            
            if json_act:
                action_str = str(json_act)
                history_action = AndroidWorldActionParser._format_history_action(
                    json_act,
                    w,
                    h,
                    model_img_width=model_w,
                    model_img_height=model_h,
                )
                print(f"[Action] {json_act}")
                
                if (
                    not self.is_gelab_mtrl
                    and not self.is_mai_ui
                    and not self.is_mobile_rl
                    and self._detect_action_loop(history_action, loop_threshold=3)
                ):
                    print("[WARNING] Action loop detected! Same action repeated 3+ times. Trying alternative: navigate back.")
                    json_act = json_action.JSONAction(action_type="navigate_back")
                    action_str = str(json_act)
                    history_action = AndroidWorldActionParser._format_history_action(
                        json_act,
                        w,
                        h,
                        model_img_width=model_w,
                        model_img_height=model_h,
                    )
                    print(f"[Action Override] {json_act}")
                
                # Store summary for history
                step_data["action"] = action_str
                step_data["action_summary"] = history_action
                if self.is_mobile_rl:
                    self._execute_mobilerl_action(json_act)
                else:
                    self.env.execute_action(json_act)
            else:
                print("[ERROR] No valid action parsed")
                json_act = json_action.JSONAction(action_type="wait")
                step_data["action"] = "wait()"
                step_data["action_summary"] = (
                    AndroidWorldActionParser._format_history_action(
                        json_act,
                        w,
                        h,
                        model_img_width=model_w,
                        model_img_height=model_h,
                    )
                )
            
            self.history.append(step_data)
            is_done = json_act.action_type in (
                json_action.STATUS,
                json_action.ANSWER,
            )
            if self.is_mobile_rl and self._detect_mobilerl_auto_stop():
                print(
                    "[WARNING] MobileRL auto-stop detected: latest five "
                    "actions are identical after six or more turns."
                )
                is_done = True
            
            return base_agent.AgentInteractionResult(done=is_done, data=step_data)
            
        except Exception as e:
            print(f"Error during step: {e}")
            import traceback
            traceback.print_exc()
            # Re-raise so the task runner can mark the episode as failed instead
            # of silently continuing after a model/runtime error.
            raise

    def save_task_debug_images(self, task_name: str, is_successful: bool, task_goal: str = "", failure_reason: str = None) -> None:
        # Implementation similar to UITARS
        if not self.save_failed_tasks:
            return
        
        if self.failed_tasks_dir is None:
             self.failed_tasks_dir = "/ext_hdd/nhkoh/android_world_runs/debug_qwen3vl"
             
        os.makedirs(self.failed_tasks_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        status = "success" if is_successful else "failed"
        zip_path = os.path.join(self.failed_tasks_dir, f"{status}_{task_name}_{timestamp}.zip")
        
        with ZipFile(zip_path, 'w') as zipf:
            trace_data = {
                "task": task_name,
                "goal": task_goal,
                "success": is_successful,
                "steps": []
            }
            for i, step in enumerate(self.history):
                img_name = f"step_{i}.png"
                if step["screenshot"] is not None:
                    img = Image.fromarray(step["screenshot"])
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    zipf.writestr(img_name, buf.getvalue())
                
                trace_data["steps"].append({
                    "step": i,
                    "image": img_name,
                    "thought": step.get("thought"),
                    "output": step.get("output")
                })
            
            zipf.writestr("trace.json", json.dumps(trace_data, indent=2))
