"""Pinned access to MobileRL's model-facing AndroidWorld contract."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from typing import Any


UPSTREAM_COMMIT = "82f3b7e9028098f0683b97dbe228bad300a55fb1"
UPSTREAM_FILE_SHA256 = {
    "android_lab/templates/android_screenshot_template.py": (
        "36131375bb8cf57892040ef3d6c46d9896cfb6830a221700f99807f04c47a762"
    ),
    "android_lab/templates/packages.py": (
        "7ebc1377575ad2180e44676f61b5651e719d732cb527dcd74c78489b1fb39afc"
    ),
    "android_lab/utils_mobile/specialCheck.py": (
        "a37a2d54ab9d6ba821450f477b21310ad45241f71407b2a2398cadc2e3e931bd"
    ),
    "android_lab/utils_mobile/xml_tool.py": (
        "657b8bcf1e0292ab42752aad92911f750de84b2ee76c0530d15e154c41821072"
    ),
    "inference/configs/android_world.yaml": (
        "f6e1a9e7b8d4c3768a048b7704a55864e1034908a9a7a596c1c723d967941fdc"
    ),
}
SYSTEM_PROMPT_SHA256 = (
    "ab5ee8c2ed010e8e616a6eec3e72040c05abd1692af25142474e81d43210817c"
)
DEPENDENCY_VERSIONS = {"lxml": "4.9.3", "xmltodict": "0.13.0"}
_DEPENDENCY_LOCK_TEXT = "".join(
    f"{name}=={version}\n" for name, version in sorted(DEPENDENCY_VERSIONS.items())
)
DEPENDENCY_MANIFEST_SHA256 = hashlib.sha256(
    _DEPENDENCY_LOCK_TEXT.encode("utf-8")
).hexdigest()

_APPGEN_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM_ROOT = _APPGEN_ROOT / "references" / "upstream" / "MobileRL"
_PROMPT_ASSIGNMENT = "AW_SYSTEM_PROMPT_THINKING"

APPGEN_PACKAGE_LABELS = {
    "app.comaps.fdroid": "CoMaps",
    "com.easyfitness": "Fast N Fitness",
    "com.maksimowiczm.foodyou": "Food You",
    "com.mendhak.gpslogger": "GPSLogger",
    "com.superproductivity.superproductivity": "Super Productivity",
    "dev.octoshrimpy.quik.fdroid": "QUIK SMS",
    "eu.domob.shopt2": "Shopt",
    "io.github.muntashirakon.AppManager": "App Manager",
    "org.schabi.newpipe": "NewPipe",
    "org.totschnig.myexpenses": "My Expenses",
}
APPGEN_APP_PACKAGES = {
    value.casefold(): key for key, value in APPGEN_PACKAGE_LABELS.items()
}


class MobileRLSourceError(RuntimeError):
    """Raised when pinned MobileRL source or dependencies cannot be trusted."""


@dataclasses.dataclass(frozen=True)
class SourceSnapshot:
    root: Path
    system_prompt: str
    package_labels: dict[str, str]
    apps: dict[str, str]
    activity_patterns: dict[str, str]


@dataclasses.dataclass(frozen=True)
class V4Observation:
    raw_xml: str
    raw_xml_sha256: str
    ui_text: str
    package_name: str
    current_app: str


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _literal_assignment(path: Path, assignment: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(
            isinstance(target, ast.Name) and target.id == assignment
            for target in targets
        ):
            continue
        value = node.value
        if (
            isinstance(value, ast.Call)
            and len(value.args) == 1
            and not value.keywords
        ):
            value = value.args[0]
        try:
            return ast.literal_eval(value)
        except (TypeError, ValueError) as exc:
            raise MobileRLSourceError(
                f"{assignment} in {path} is not a literal"
            ) from exc
    raise MobileRLSourceError(f"{assignment} is missing from {path}")


def _git_head(root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise MobileRLSourceError(
            f"cannot verify MobileRL git checkout at {root}: {exc}"
        ) from exc
    return result.stdout.strip()


def verify_upstream_checkout(root: Path) -> None:
    root = root.resolve()
    actual_head = _git_head(root)
    if actual_head != UPSTREAM_COMMIT:
        raise MobileRLSourceError(
            f"MobileRL checkout must be {UPSTREAM_COMMIT}, got {actual_head}"
        )
    for relative, expected in UPSTREAM_FILE_SHA256.items():
        path = root / relative
        if not path.is_file():
            raise MobileRLSourceError(f"required MobileRL source is missing: {path}")
        actual = _sha256_file(path)
        if actual != expected:
            raise MobileRLSourceError(
                f"MobileRL source hash mismatch for {relative}: "
                f"expected {expected}, got {actual}"
            )


def dependency_manifest_sha256() -> str:
    """Digest of the portable, version-pinned MobileRL XML dependencies."""
    return DEPENDENCY_MANIFEST_SHA256


def verify_dependency_versions() -> dict[str, str]:
    observed: dict[str, str] = {}
    for distribution, expected in DEPENDENCY_VERSIONS.items():
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise MobileRLSourceError(
                f"required MobileRL dependency is missing: {distribution}=={expected}"
            ) from exc
        if actual != expected:
            raise MobileRLSourceError(
                f"MobileRL dependency version mismatch for {distribution}: "
                f"expected {expected}, got {actual}"
            )
        observed[distribution] = actual
    return observed

def load_source_snapshot(root: Path | None = None) -> SourceSnapshot:
    root = Path(
        root
        or os.environ.get("MOBILERL_UPSTREAM_ROOT", DEFAULT_UPSTREAM_ROOT)
    ).resolve()
    verify_upstream_checkout(root)

    prompt_path = root / "android_lab/templates/android_screenshot_template.py"
    prompt = _literal_assignment(prompt_path, _PROMPT_ASSIGNMENT)
    if not isinstance(prompt, str):
        raise MobileRLSourceError("MobileRL thinking prompt is not text")
    prompt_hash = _sha256_bytes(prompt.encode("utf-8"))
    if prompt_hash != SYSTEM_PROMPT_SHA256:
        raise MobileRLSourceError(
            f"MobileRL prompt hash mismatch: {prompt_hash}"
        )

    packages_path = root / "android_lab/templates/packages.py"
    package_labels = dict(_literal_assignment(packages_path, "package_dict_en"))
    apps = dict(_literal_assignment(packages_path, "apps_dict"))
    activity_patterns = dict(
        _literal_assignment(packages_path, "_PATTERN_TO_ACTIVITY")
    )
    # The pinned module performs this mutation immediately after the literal.
    for pattern, activity in activity_patterns.items():
        package_labels[str(activity).split("/", 1)[0]] = pattern.split("|", 1)[0]

    return SourceSnapshot(
        root=root,
        system_prompt=prompt,
        package_labels=package_labels,
        apps=apps,
        activity_patterns=activity_patterns,
    )


def _levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def _closest(value: str, choices: dict[str, str]) -> str:
    if value in choices:
        return choices[value]
    compact = value.replace(" ", "").lower()
    if compact in choices:
        return choices[compact]
    closest_key = min(
        choices,
        key=lambda key: _levenshtein(compact, key.replace(" ", "").lower()),
    )
    return choices[closest_key]


def _load_xml_tree_class(upstream_root: Path):
    verify_dependency_versions()

    upstream_text = str(upstream_root)
    inserted: list[str] = []
    for value in (upstream_text,):
        if value not in sys.path:
            sys.path.insert(0, value)
            inserted.append(value)

    ocr_name = "android_lab.utils_mobile.ocr_tools"
    previous_ocr = sys.modules.get(ocr_name)
    ocr_shim = types.ModuleType(ocr_name)

    class DisabledXMLOCRMatcher:
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise MobileRLSourceError(
                "MobileRL OCR is disabled by the pinned AndroidWorld config"
            )

    ocr_shim.XML_OCR_Matcher = DisabledXMLOCRMatcher
    ocr_shim.__mobilerl_ocr_disabled__ = True
    sys.modules[ocr_name] = ocr_shim

    try:
        importlib.import_module("lxml")
        importlib.import_module("xmltodict")

        source = upstream_root / "android_lab/utils_mobile/xml_tool.py"
        name = "_mobilerl_pinned_xml_tool_" + UPSTREAM_FILE_SHA256[
            "android_lab/utils_mobile/xml_tool.py"
        ][:12]
        spec = importlib.util.spec_from_file_location(name, source)
        if spec is None or spec.loader is None:
            raise MobileRLSourceError(f"cannot load pinned XML parser: {source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.UIXMLTree
    except (ImportError, AttributeError, OSError) as exc:
        if isinstance(exc, MobileRLSourceError):
            raise
        raise MobileRLSourceError(
            f"cannot import pinned MobileRL v4 XML parser: {exc}"
        ) from exc
    finally:
        if previous_ocr is None:
            sys.modules.pop(ocr_name, None)
        else:
            sys.modules[ocr_name] = previous_ocr
        for value in inserted:
            try:
                sys.path.remove(value)
            except ValueError:
                pass


class PinnedMobileRLContract:
    """Exact prompt, package mapping, and v4 XML transformation."""

    def __init__(
        self,
        upstream_root: Path | None = None,
        dependency_root: Path | None = None,
    ) -> None:
        if dependency_root is not None:
            raise MobileRLSourceError(
                "vendored dependency roots are unsupported; install the exact "
                "versions from benchmark/requirements.txt"
            )
        self.source = load_source_snapshot(upstream_root)
        xml_tree_class = _load_xml_tree_class(self.source.root)
        self._xml_parser = xml_tree_class(xml_version="v4")

    @property
    def system_prompt(self) -> str:
        return self.source.system_prompt

    def resolve_launch_package(self, app_name: str) -> str:
        if not isinstance(app_name, str) or not app_name:
            raise MobileRLSourceError("Launch requires a nonempty app name")
        appgen = APPGEN_APP_PACKAGES.get(app_name.casefold())
        if appgen is not None:
            return appgen
        if app_name in self.source.apps:
            return self.source.apps[app_name].split("/", 1)[0]

        for candidate in (app_name, app_name.replace("_", " ")):
            for pattern, activity in self.source.activity_patterns.items():
                if re.match(pattern.lower(), candidate.lower()):
                    return activity.split("/", 1)[0]
        return _closest(app_name, self.source.apps).split("/", 1)[0]

    def label_for_package(self, package_name: str) -> str:
        appgen = APPGEN_PACKAGE_LABELS.get(package_name)
        if appgen is not None:
            return appgen
        if package_name in self.source.package_labels:
            return self.source.package_labels[package_name]
        return _closest(package_name, self.source.package_labels)

    def transform_xml(
        self, raw_xml: str, *, width: int, height: int
    ) -> V4Observation:
        if not isinstance(raw_xml, str) or "<hierarchy" not in raw_xml:
            raise MobileRLSourceError("raw UIAutomator XML is missing or incomplete")
        try:
            ui_text, _output_root, _processed_root, _id2bounds, _scaling = (
                self._xml_parser.process(
                    raw_xml,
                    level=1,
                    str_type="plain_text",
                    call_api=False,
                    use_xml_id=False,
                    use_ocr=False,
                    check_special=True,
                    width=width,
                    height=height,
                )
            )
            package_name = self._xml_parser.get_current_app()
        except Exception as exc:
            raise MobileRLSourceError(
                f"pinned MobileRL v4 XML transformation failed: {exc}"
            ) from exc
        if not isinstance(ui_text, str) or not ui_text.strip():
            raise MobileRLSourceError("pinned MobileRL v4 XML output is empty")
        if not isinstance(package_name, str) or not package_name:
            raise MobileRLSourceError("MobileRL v4 XML contains no current package")
        return V4Observation(
            raw_xml=raw_xml,
            raw_xml_sha256=_sha256_bytes(raw_xml.encode("utf-8")),
            ui_text=ui_text.strip(),
            package_name=package_name,
            current_app=self.label_for_package(package_name),
        )
