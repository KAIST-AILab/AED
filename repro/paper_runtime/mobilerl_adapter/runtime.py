"""Small integration surface for the AndroidWorld Qwen adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from mobilerl_adapter.actions import MobileRLAction
from mobilerl_adapter.actions import MobileRLActionParser
from mobilerl_adapter.actions import MobileRLExecutor
from mobilerl_adapter.actions import MobileRLProtocolError
from mobilerl_adapter.actions import should_auto_stop
from mobilerl_adapter.actions import should_clear_text
from mobilerl_adapter.upstream import DEPENDENCY_MANIFEST_SHA256
from mobilerl_adapter.upstream import SYSTEM_PROMPT_SHA256
from mobilerl_adapter.upstream import UPSTREAM_COMMIT
from mobilerl_adapter.upstream import MobileRLSourceError
from mobilerl_adapter.upstream import PinnedMobileRLContract
from mobilerl_adapter.upstream import V4Observation


class MobileRLRuntime:
    """Bind pinned model semantics to one AndroidWorld controller."""

    pre_capture_pause_seconds = 5.0
    post_action_pause_seconds = 5.0

    def __init__(
        self,
        *,
        adb_utils: Any,
        controller: Any,
        upstream_root: Path | None = None,
        dependency_root: Path | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.contract = PinnedMobileRLContract(
            upstream_root=upstream_root,
            dependency_root=dependency_root,
        )
        self.controller = controller
        self.parser = MobileRLActionParser(
            self.contract.resolve_launch_package
        )
        executor_kwargs: dict[str, Any] = {}
        if sleep is not None:
            executor_kwargs["sleep"] = sleep
        self.executor = MobileRLExecutor(
            adb_utils, controller, **executor_kwargs
        )

    @property
    def system_prompt(self) -> str:
        return self.contract.system_prompt

    @property
    def provenance(self) -> dict[str, str]:
        return {
            "upstream_commit": UPSTREAM_COMMIT,
            "system_prompt_sha256": SYSTEM_PROMPT_SHA256,
            "dependency_manifest_sha256": DEPENDENCY_MANIFEST_SHA256,
            "xml_source": "controller.latest_uiautomator_xml",
            "xml_version": "v4",
            "ocr": "disabled_fail_closed",
            "type_transport": "checked_androidworld_input_text_rpc_no_final_enter",
        }

    def capture_latest(self, *, width: int, height: int) -> V4Observation:
        try:
            raw_xml = self.controller.latest_uiautomator_xml
        except (AttributeError, RuntimeError) as exc:
            raise MobileRLSourceError(
                "MobileRL requires the raw XML retained by the immediately "
                "preceding UIAutomator state capture"
            ) from exc
        return self.contract.transform_xml(raw_xml, width=width, height=height)

    def parse(
        self,
        output: str,
        *,
        width: int,
        height: int,
        ui_text: str,
    ) -> tuple[str, MobileRLAction]:
        return self.parser.parse(
            output,
            width=width,
            height=height,
            clear_text=should_clear_text(ui_text),
        )

    def execute(
        self, action: MobileRLAction, *, width: int, height: int
    ) -> None:
        self.executor.execute(action, width=width, height=height)

    def post_action_pause(self) -> None:
        self.executor.post_action_pause()

    @staticmethod
    def should_auto_stop(history: list[dict[str, Any]]) -> bool:
        return should_auto_stop(history)


__all__ = [
    "MobileRLAction",
    "MobileRLProtocolError",
    "MobileRLRuntime",
    "MobileRLSourceError",
]

