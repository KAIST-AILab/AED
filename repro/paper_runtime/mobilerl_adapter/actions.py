"""Safe parsing and checked execution for MobileRL's native action DSL."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import re
import time
from typing import Any, Callable, Iterable


COORDINATE_MAX = 999
_DIRECTIONS = frozenset({"up", "down", "left", "right"})
_DISTANCES = frozenset({"short", "medium", "long"})


class MobileRLProtocolError(RuntimeError):
    """Raised when model output cannot be handled by the native protocol."""


Number = int | float


@dataclasses.dataclass(frozen=True)
class MobileRLAction:
    """A native action whose identity matches MobileRL's parsed-action record."""

    kind: str
    predicted_element: tuple[Number, ...] | None = None
    physical_element: tuple[Number, ...] | None = None
    text: str | None = None
    clear_text: bool = False
    direction: str | None = None
    distance: str | int | None = None
    package: str | None = None
    message: str | None = None
    precise_start: tuple[Number, Number] | None = None
    precise_end: tuple[Number, Number] | None = None

    @property
    def is_terminal(self) -> bool:
        return self.kind == "finish"

    def upstream_dict(self) -> dict[str, Any]:
        if self.kind == "tap":
            return {
                "operation": "do",
                "action": "Tap",
                "kwargs": {
                    "element": list(self.predicted_element or ()),
                    "relative_element": list(self.physical_element or ()),
                },
            }
        if self.kind == "long_press":
            return {
                "operation": "do",
                "action": "Long Press",
                "kwargs": {
                    "element": list(self.predicted_element or ()),
                    "relative_element": list(self.physical_element or ()),
                },
            }
        if self.kind == "swipe":
            return {
                "operation": "do",
                "action": "Swipe",
                "kwargs": {
                    "element": (
                        None
                        if self.predicted_element is None
                        else list(self.predicted_element)
                    ),
                    "relative_element": (
                        None
                        if self.physical_element is None
                        else list(self.physical_element)
                    ),
                    "direction": self.direction,
                    "dist": self.distance,
                },
            }
        if self.kind == "swipe_precise":
            return {
                "operation": "do",
                "action": "SwipePrecise",
                "kwargs": {
                    "start": list(self.precise_start or ()),
                    "end": list(self.precise_end or ()),
                },
            }
        if self.kind == "type":
            return {
                "operation": "do",
                "action": "Type",
                "kwargs": {"text": self.text},
            }
        if self.kind == "enter":
            return {"operation": "do", "action": "Press Enter"}
        if self.kind == "back":
            return {"operation": "do", "action": "Press Back"}
        if self.kind == "home":
            return {"operation": "do", "action": "Press Home"}
        if self.kind == "wait":
            return {"operation": "do", "action": "Wait"}
        if self.kind == "launch":
            return {
                "operation": "do",
                "action": "Launch",
                "kwargs": {"package": self.package},
            }
        if self.kind == "finish":
            return {
                "operation": "finish",
                "action": "finish",
                "kwargs": {"message": self.message},
            }
        raise MobileRLProtocolError(f"unsupported native action kind: {self.kind}")

    def summary(self) -> str:
        return json.dumps(
            self.upstream_dict(), ensure_ascii=False, sort_keys=True
        )


def _extract_think_answer(output: str) -> tuple[str, str]:
    if not isinstance(output, str) or not output.strip():
        raise MobileRLProtocolError("model output is empty")

    # This is the same tolerant order as upstream extract_think_ans: ans,
    # answer, missing closing answer tag, then arbitrary text after </think>.
    for tag in ("ans", "answer"):
        complete = re.match(
            rf"^\s*<think>(.*?)</think>\s*<{tag}>(.*?)</{tag}>\s*$",
            output,
            re.DOTALL | re.IGNORECASE,
        )
        if complete:
            return complete.group(1).strip(), complete.group(2).strip()
        unclosed = re.match(
            rf"^\s*<think>(.*?)</think>\s*<{tag}>(.*?)$",
            output,
            re.DOTALL | re.IGNORECASE,
        )
        if unclosed:
            return unclosed.group(1).strip(), unclosed.group(2).strip()

    think_only = re.match(
        r"^\s*<think>(.*?)</think>(.*?)$",
        output,
        re.DOTALL | re.IGNORECASE,
    )
    if think_only:
        return think_only.group(1).strip(), think_only.group(2).strip()
    return "No thought provided", output.strip()


def _code_snippet(value: str) -> str:
    fenced = re.search(r"```.*?([\s\S]+?)```", value)
    if fenced is None:
        return value.strip()
    return fenced.group(1).strip().split("\n")[-1]


def _literal_kwargs(expression: ast.Call) -> dict[str, Any]:
    if expression.args:
        raise MobileRLProtocolError("positional arguments are not supported")
    result: dict[str, Any] = {}
    for keyword in expression.keywords:
        if keyword.arg is None or keyword.arg in result:
            raise MobileRLProtocolError("invalid or duplicate action keyword")
        try:
            result[keyword.arg] = ast.literal_eval(keyword.value)
        except (TypeError, ValueError) as exc:
            raise MobileRLProtocolError(
                f"action keyword {keyword.arg!r} is not literal data"
            ) from exc
    return result


def _require_only(values: dict[str, Any], allowed: set[str]) -> None:
    unexpected = set(values) - allowed
    if unexpected:
        raise MobileRLProtocolError(
            f"unexpected action keyword(s): {sorted(unexpected)}"
        )


def _number_pair(value: Any, name: str) -> tuple[Number, Number]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise MobileRLProtocolError(f"{name} must contain two coordinates")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float))
        for item in value
    ):
        raise MobileRLProtocolError(f"{name} coordinates must be numeric")
    if any(not math.isfinite(float(item)) for item in value):
        raise MobileRLProtocolError(f"{name} coordinates must be finite")
    return value[0], value[1]


def _element(value: Any) -> tuple[Number, Number, Number, Number]:
    if not isinstance(value, (list, tuple)) or len(value) not in (2, 4):
        raise MobileRLProtocolError("element must contain two or four coordinates")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float))
        for item in value
    ):
        raise MobileRLProtocolError("element coordinates must be numeric")
    if any(not math.isfinite(float(item)) for item in value):
        raise MobileRLProtocolError("element coordinates must be finite")
    if len(value) == 2:
        return value[0], value[1], value[0], value[1]
    return value[0], value[1], value[2], value[3]


def _physical_element(
    predicted: tuple[Number, Number, Number, Number],
    width: int,
    height: int,
) -> tuple[Number, Number, Number, Number]:
    # This reproduces TextOnlyExecutor_v4.modify_relative_bbox exactly: one
    # coordinate over 999 means the complete box is already in physical pixels.
    if any(bound > COORDINATE_MAX for bound in predicted):
        return predicted
    return (
        predicted[0] * width / COORDINATE_MAX,
        predicted[1] * height / COORDINATE_MAX,
        predicted[2] * width / COORDINATE_MAX,
        predicted[3] * height / COORDINATE_MAX,
    )


class MobileRLActionParser:
    """Parse the upstream DSL with AST literals instead of upstream ``exec``."""

    def __init__(self, package_resolver: Callable[[str], str]) -> None:
        self._package_resolver = package_resolver

    def parse(
        self,
        output: str,
        *,
        width: int,
        height: int,
        clear_text: bool,
    ) -> tuple[str, MobileRLAction]:
        thought, answer = _extract_think_answer(output)
        code = _code_snippet(answer)
        try:
            expression = ast.parse(code, mode="eval").body
        except SyntaxError as exc:
            raise MobileRLProtocolError(f"invalid action syntax: {exc}") from exc
        if not isinstance(expression, ast.Call) or not isinstance(
            expression.func, ast.Name
        ):
            raise MobileRLProtocolError("answer must be one direct function call")
        values = _literal_kwargs(expression)

        if expression.func.id == "finish":
            _require_only(values, {"message"})
            message = values.get("message")
            if message is not None and not isinstance(message, str):
                raise MobileRLProtocolError("finish message must be text or None")
            return thought, MobileRLAction(kind="finish", message=message)
        if expression.func.id != "do":
            raise MobileRLProtocolError("only do(...) or finish(...) is supported")

        action_name = values.pop("action", None)
        if not isinstance(action_name, str):
            raise MobileRLProtocolError("do(...) requires a text action")

        if action_name == "Tap":
            _require_only(values, {"element"})
            predicted = _element(values.get("element"))
            physical = _physical_element(predicted, width, height)
            return thought, MobileRLAction(
                kind="tap",
                predicted_element=predicted,
                physical_element=physical,
            )
        if action_name == "Long Press":
            _require_only(values, {"element"})
            predicted = _element(values.get("element"))
            physical = _physical_element(predicted, width, height)
            return thought, MobileRLAction(
                kind="long_press",
                predicted_element=predicted,
                physical_element=physical,
            )
        if action_name == "Type":
            _require_only(values, {"text"})
            text = values.get("text")
            if not isinstance(text, str):
                raise MobileRLProtocolError("Type requires text")
            return thought, MobileRLAction(
                kind="type", text=text, clear_text=clear_text
            )
        if action_name == "Swipe":
            if "start" in values or "end" in values:
                _require_only(values, {"start", "end"})
                return thought, MobileRLAction(
                    kind="swipe_precise",
                    precise_start=_number_pair(values.get("start"), "start"),
                    precise_end=_number_pair(values.get("end"), "end"),
                )
            _require_only(values, {"direction", "dist", "element"})
            direction = values.get("direction")
            if direction not in _DIRECTIONS:
                raise MobileRLProtocolError("Swipe direction is invalid")
            distance = values.get("dist", "medium")
            if not (
                (isinstance(distance, str) and distance in _DISTANCES)
                or (
                    isinstance(distance, int)
                    and not isinstance(distance, bool)
                    and distance >= 0
                )
            ):
                raise MobileRLProtocolError("Swipe distance is invalid")
            predicted = None
            physical = None
            if values.get("element") is not None:
                predicted = _element(values["element"])
                physical = _physical_element(predicted, width, height)
            return thought, MobileRLAction(
                kind="swipe",
                predicted_element=predicted,
                physical_element=physical,
                direction=direction,
                distance=distance,
            )
        if action_name == "Launch":
            _require_only(values, {"app"})
            app = values.get("app")
            if not isinstance(app, str):
                raise MobileRLProtocolError("Launch requires an app name")
            return thought, MobileRLAction(
                kind="launch", package=self._package_resolver(app)
            )
        if action_name in ("Back", "Press Back"):
            _require_only(values, set())
            return thought, MobileRLAction(kind="back")
        if action_name == "Home":
            _require_only(values, set())
            return thought, MobileRLAction(kind="home")
        if action_name == "Enter":
            _require_only(values, set())
            return thought, MobileRLAction(kind="enter")
        if action_name == "Wait":
            _require_only(values, set())
            return thought, MobileRLAction(kind="wait")
        raise MobileRLProtocolError(f"unsupported MobileRL action: {action_name!r}")


def _center(
    element: tuple[Number, Number, Number, Number]
) -> tuple[Number, Number]:
    return (
        (element[0] + element[2]) / 2,
        (element[1] + element[3]) / 2,
    )


class MobileRLExecutor:
    """Execute only MobileRL-native actions with checked AndroidWorld RPCs."""

    def __init__(
        self,
        adb_utils: Any,
        controller: Any,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._adb = adb_utils
        self._controller = controller
        self._sleep = sleep

    def _request(self, args: Iterable[Any], message: str) -> Any:
        command = [str(value) for value in args]
        response = self._adb.issue_generic_request(command, self._controller)
        self._adb.check_ok(response, message)
        return response

    def _type_text_checked(self, text: str) -> None:
        if not text.isascii():
            raise MobileRLProtocolError(
                "AppGen's checked AndroidWorld text RPC is ASCII-only; "
                "ADB_INPUT_B64 requires a separately audited IME preflight"
            )
        for word in self._adb._split_words_and_newlines(text):
            if word == "\n":
                response = self._adb.press_enter_button(self._controller)
                self._adb.check_ok(
                    response, "MobileRL embedded newline RPC failed."
                )
                continue
            formatted = self._adb._adb_text_format(word)
            request = self._adb.adb_pb2.AdbRequest(
                input_text=self._adb.adb_pb2.AdbRequest.InputText(text=formatted),
                timeout_sec=10,
            )
            response = self._controller.execute_adb_call(request)
            self._adb.check_ok(response, "MobileRL text RPC failed.")

    def execute(
        self, action: MobileRLAction, *, width: int, height: int
    ) -> None:
        if action.kind == "finish":
            return
        if action.kind in ("tap", "long_press"):
            if action.physical_element is None:
                raise MobileRLProtocolError(f"{action.kind} has no physical element")
            x, y = _center(action.physical_element)
            if action.kind == "tap":
                self._request(
                    ["shell", "input", "tap", x, y],
                    "MobileRL tap ADB command failed.",
                )
            else:
                self._request(
                    ["shell", "input", "swipe", x, y, x, y, 1000],
                    "MobileRL long-press ADB command failed.",
                )
            return
        if action.kind == "swipe":
            if action.physical_element is None:
                x, y = width // 2, height // 2
            else:
                x, y = _center(action.physical_element)
            if isinstance(action.distance, int):
                unit = action.distance
            else:
                unit = int(width / 10)
                if action.distance == "long":
                    unit *= 10
                elif action.distance == "medium":
                    unit *= 2
            offsets = {
                "up": (0, -2 * unit),
                "down": (0, 2 * unit),
                "left": (-2.5 * unit, 0),
                "right": (2.5 * unit, 0),
            }
            dx, dy = offsets[action.direction]
            self._request(
                ["shell", "input", "swipe", x, y, x + dx, y + dy, 400],
                "MobileRL swipe ADB command failed.",
            )
            self._sleep(1.0)
            return
        if action.kind == "swipe_precise":
            if action.precise_start is None or action.precise_end is None:
                raise MobileRLProtocolError("precise Swipe endpoints are missing")
            self._request(
                [
                    "shell",
                    "input",
                    "swipe",
                    *action.precise_start,
                    *action.precise_end,
                    400,
                ],
                "MobileRL precise swipe ADB command failed.",
            )
            return
        if action.kind == "type":
            if action.text is None:
                raise MobileRLProtocolError("Type text is missing")
            if not action.text.isascii():
                raise MobileRLProtocolError(
                    "AppGen's checked AndroidWorld text RPC is ASCII-only; "
                    "ADB_INPUT_B64 requires a separately audited IME preflight"
                )
            if action.clear_text:
                for _ in range(100):
                    self._request(
                        ["shell", "input", "keyevent", 67],
                        "MobileRL clear-text ADB command failed.",
                    )
            self._type_text_checked(action.text)
            return
        if action.kind in ("back", "home", "enter"):
            key = {
                "back": "KEYCODE_BACK",
                "home": "KEYCODE_HOME",
                "enter": "KEYCODE_ENTER",
            }[action.kind]
            self._request(
                ["shell", "input", "keyevent", key],
                f"MobileRL {action.kind} ADB command failed.",
            )
            return
        if action.kind == "wait":
            self._sleep(5.0)
            return
        if action.kind == "launch":
            if not action.package:
                raise MobileRLProtocolError("Launch package is missing")
            self._request(
                [
                    "shell",
                    "monkey",
                    "-p",
                    action.package,
                    "-c",
                    "android.intent.category.LAUNCHER",
                    1,
                ],
                "MobileRL launch ADB command failed.",
            )
            return
        raise MobileRLProtocolError(f"unsupported action kind: {action.kind}")

    def post_action_pause(self) -> None:
        self._sleep(5.0)


def should_clear_text(ui_text: str) -> bool:
    """Reproduce upstream's v4 EditText-label clear decision."""
    for line in ui_text.splitlines():
        if "EditText" not in line:
            continue
        fields = line.split(";")
        if len(fields) >= 2 and fields[-2] != "":
            return True
    return False


def should_auto_stop(history: list[dict[str, Any]]) -> bool:
    """Compare the complete latest-five upstream action records after turn six."""
    if len(history) <= 5:
        return False
    current = history[-1].get("mobilerl_parsed_action")
    if current is None:
        return False
    return all(
        history[-index].get("mobilerl_parsed_action") == current
        for index in range(1, 6)
    )
