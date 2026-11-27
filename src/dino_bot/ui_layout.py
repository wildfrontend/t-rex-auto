"""Language-independent foreground pages and dropdowns.

Page signatures contain several *text-free* pieces of UI furniture. All must
agree on their translation and brightness; a matching icon behind a dimmed
modal is not proof that its page is actionable. Coordinates are only emitted
after that proof. Unknown dialogs deliberately produce no affirmative action.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .detection import HatchAutoplaceDialogDetector, OpenCvDetector
from .models import BoundingBox, Detection, Frame, Image

ASSETS = Path(__file__).with_name("ui_assets")
REFERENCE_SIZE = (900, 1600)
HUNT_DESTINATION_CLOSE = "hunt_destination_close"
HUNT_DESTINATION_ENTER = "hunt_destination_enter"


@lru_cache(maxsize=1)
def _profiles() -> tuple[dict[str, Any], ...]:
    profiles = json.loads((ASSETS / "layouts.json").read_text(encoding="utf-8"))
    for profile in profiles:
        anchors = [*profile["anchors"]]
        for control in profile.get("controls", []):
            anchors.extend(control.get("anchors", []))
        for anchor in anchors:
            anchor["image"] = cv2.imread(str(ASSETS / anchor["file"]))
            if anchor["image"] is None:
                raise ValueError(f"Missing UI layout anchor: {anchor['file']}")
    return tuple(profiles)


def _match(
    image: Image,
    anchor: dict[str, Any],
    dx: int = 0,
    dy: int = 0,
) -> tuple[float, int, int] | None:
    x, y = anchor["point"]
    template = anchor["image"]
    height, width = template.shape[:2]
    rx, ry = anchor.get("search", [5, 5])
    x0, y0 = max(0, x + dx - rx), max(0, y + dy - ry)
    x1 = min(image.shape[1], x + dx + rx + width)
    y1 = min(image.shape[0], y + dy + ry + height)
    roi = image[y0:y1, x0:x1]
    if roi.shape[0] < height or roi.shape[1] < width:
        return None
    scores = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(scores)
    if not np.isfinite(score) or score < anchor.get("threshold", 0.88):
        return None
    matched = roi[my : my + height, mx : mx + width]
    # Correlation alone also accepts the same icon under a black modal veil.
    error = float(np.abs(matched.astype(np.float32) - template).mean())
    if error > anchor.get("max_error", 18):
        return None
    return float(score), x0 + mx - x, y0 + my - y


def _page(image: Image) -> tuple[dict[str, Any], int, int, float] | None:
    for profile in _profiles():
        primary = _match(image, profile["anchors"][0])
        if primary is None:
            continue
        score, dx, dy = primary
        for anchor in profile["anchors"][1:]:
            match = _match(image, anchor, dx, dy)
            if match is None or (
                not anchor.get("independent")
                and (abs(match[1] - dx) > 5 or abs(match[2] - dy) > 5)
            ):
                break
            score = min(score, match[0])
        else:
            return profile, dx, dy, score
    return None


def _result_claim_point(image: Image, dx: int, dy: int) -> tuple[int, int] | None:
    """Locate Claim All within a proven result panel's three-button row."""
    left, top = 145 + dx, 1100 + dy
    roi = image[top : 1320 + dy, left : 755 + dx]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    buttons: list[tuple[int, int, int, int]] = []
    for ranges in (
        (((75, 45, 150), (115, 255, 255)),),  # Select
        (  # Expel can be disabled while Claim All remains actionable.
            ((0, 90, 150), (12, 255, 255)),
            ((170, 90, 150), (179, 255, 255)),
            ((0, 0, 100), (179, 35, 210)),
        ),
        (((12, 90, 170), (40, 255, 255)),),  # Claim All
    ):
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = [cv2.boundingRect(contour) for contour in contours]
        candidates = [
            box for box in candidates
            if 90 <= box[2] <= 300 and 55 <= box[3] <= 150
            and cv2.countNonZero(mask[box[1] : box[1] + box[3], box[0] : box[0] + box[2]])
            >= box[2] * box[3] * 0.4
        ]
        if not candidates:
            return None
        buttons.append(max(candidates, key=lambda box: box[2] * box[3]))
    # All three controls must form one ordered, non-overlapping row. Neither
    # Select nor Expel is ever emitted as an action by this detector.
    if max(y + h / 2 for _, y, _, h in buttons) - min(
        y + h / 2 for _, y, _, h in buttons
    ) > 12:
        return None
    if any(
        not 0 <= right[0] - (left[0] + left[2]) <= 60
        for left, right in zip(buttons, buttons[1:], strict=False)
    ):
        return None
    x, y, w, h = buttons[-1]
    return round(left + x + w / 2 - dx), round(top + y + h / 2 - dy)


def locate_population_capacity(image: Image) -> tuple[float, float, float, float] | None:
    """Return a reference-width crop anchored to the population card's icons."""
    if image.size == 0:
        return None
    scale = 900 / image.shape[1]
    working = cv2.resize(image, (900, round(image.shape[0] * scale)))
    if working.ndim == 2:
        working = cv2.cvtColor(working, cv2.COLOR_GRAY2BGR)
    # Only inspect this card here; unrelated page classification is unnecessary.
    for profile in _profiles():
        if profile["name"] != "population":
            continue
        primary = _match(working, profile["anchors"][0])
        if primary is None:
            continue
        _, dx, dy = primary
        if all(_match(working, anchor, dx, dy) is not None for anchor in profile["anchors"][1:]):
            x0, y0, x1, y1 = profile["capacity"]
            return x0 + dx, y0 + dy, x1 + dx, y1 + dy
    return None


def _ink(image: Image) -> np.ndarray | None:
    """Normalize label ink, independent of its paper colour and font size."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = (grey < min(200, float(np.median(grey)) - 35)).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 4:
            mask[components == index] = 0
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    if w < 5 or h < 5:
        return None
    mask = mask[y : y + h, x : x + w]
    # Long translations can wrap at different words in the menu and header.
    # Unwrap the lines before comparing, retaining their glyph order.
    occupied = np.any(mask, axis=1).astype(np.uint8)
    occupied = cv2.morphologyEx(occupied[:, None], cv2.MORPH_CLOSE, np.ones((4, 1), np.uint8))[:, 0]
    edges = np.diff(np.pad(occupied.astype(np.int8), (1, 1)))
    lines = []
    for top, bottom in zip(np.where(edges == 1)[0], np.where(edges == -1)[0], strict=True):
        line = mask[top:bottom]
        columns = np.flatnonzero(np.any(line, axis=0))
        if not len(columns) or bottom - top < 4:
            continue
        # Wrapping replaces a word space with a line break. Remove blank
        # columns inside each line as well, so both renderings have the same
        # glyph sequence instead of shifting every glyph after that break.
        line = line[:, columns]
        lines.append(line)
    if not lines:
        return None
    # Use one font scale for every line. A line containing a descender ("p")
    # is taller than "Combination"; stretching each line independently would
    # enlarge only half of the label when the header wraps onto two lines.
    line_height = max(line.shape[0] for line in lines)
    padded = [np.pad(line, ((0, line_height - line.shape[0]), (0, 0))) for line in lines]
    normalized = cv2.resize(np.concatenate(padded, axis=1).astype(np.float32), (128, 40))
    return cv2.GaussianBlur(normalized, (0, 0), 3)


def _autoplace_confirmation(image: Image) -> list[Detection]:
    """Locate translated buttons only after the known auto-place prompt is proven."""
    notice = HatchAutoplaceDialogDetector().detect(Frame(image))
    if not notice:
        return []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    buttons = []
    for kind, x0, x1, lower, upper in (
        ("hatch_confirm_yes", 250, 455, (75, 45, 150), (105, 255, 255)),
        ("hatch_confirm_no", 445, 650, (0, 80, 170), (10, 255, 255)),
    ):
        mask = cv2.inRange(hsv[800:1010, x0:x1], lower, upper)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(contour) for contour in contours]
        boxes = [box for box in boxes if box[2] >= 90 and box[3] >= 35]
        if not boxes:
            return []
        x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
        buttons.append(
            Detection.from_bbox(
                kind,
                BoundingBox(x0 + x, 800 + y, w, h),
                notice[0].confidence,
                detector="ui_layout",
                page="autoplace-confirm",
            )
        )
    return notice + buttons


class GameUiDetector:
    """Provide existing target types from a verified foreground layout.

    Dropdown order is a property of the game's widget, not of its translated
    text. We require the complete calibrated menu geometry before assigning
    options by index, then learn their glyphs to verify the collapsed header.
    Nothing is inferred from a tap or a previously requested selection.
    """

    def __init__(self, *, custom_tag_roles: set[str] | None = None) -> None:
        self._labels: dict[str, dict[str, np.ndarray]] = {}
        self._custom_tag_roles = custom_tag_roles or set()
        self._foreground: dict[str, Any] | None = None
        self._verified_controls: set[str] = set()

    def on_app_restart(self) -> None:
        self._labels.clear()
        self._foreground = None

    def filter_detections(self, detections: list[Detection]) -> list[Detection]:
        """Discard UI belonging to pages visible *behind* the foreground modal."""
        if self._foreground is None or self._foreground.get("passthrough"):
            return detections
        profile = self._foreground
        allowed = set(profile.get("markers", {}))
        if profile.get("name") == "incubator":
            # Ready-egg labels can help estimate the claimed batch size.
            allowed.add("hatch_label")
        allowed.update({"hatch_incubator_full_toast", "hatch_autoplace_unavailable"})
        allowed.update(self._verified_controls)
        for dropdown in profile.get("dropdowns", []):
            allowed.update(option for option in dropdown["options"] if option)
            allowed.update(dropdown["headers"].values())
        return [
            item
            for item in detections
            if item.type in allowed
            or not (
                item.type.startswith(("hatch_", "hunt_", "mail_", "map_", "forest_"))
                or item.type in {"dinosaur", "mailbox_button", "own_hunt_path"}
            )
        ]

    def detect(self, frame: Frame) -> list[Detection]:
        return self.detect_types(frame, None)

    def detect_types(
        self,
        frame: Frame,
        target_types: set[str] | frozenset[str] | None,
    ) -> list[Detection]:
        image = frame.image
        self._foreground = None
        self._verified_controls.clear()
        if image.size == 0:
            return []
        if (frame.width, frame.height) != REFERENCE_SIZE:
            image = cv2.resize(image, REFERENCE_SIZE)
        page = _page(image)
        if page is None:
            dialog = _autoplace_confirmation(image)
            if not dialog:
                return []
            self._foreground = {"markers": {item.type: [item.x, item.y] for item in dialog}}
            return [
                OpenCvDetector._scale_detection(item, frame.width / 900, frame.height / 1600)
                for item in dialog
                if target_types is None or item.type in target_types
            ]
        profile, dx, dy, confidence = page
        self._foreground = profile
        results: list[Detection] = []

        def emit(kind: str, point: list[int] | tuple[int, int]) -> None:
            if target_types is not None and kind not in target_types:
                return
            x = round((point[0] + dx) * frame.width / 900)
            y = round((point[1] + dy) * frame.height / 1600)
            results.append(
                Detection(
                    kind,
                    x,
                    y,
                    confidence,
                    BoundingBox(
                        x - round(20 * frame.width / 900),
                        y - round(15 * frame.height / 1600),
                        round(40 * frame.width / 900),
                        round(30 * frame.height / 1600),
                    ),
                    {"detector": "ui_layout", "page": profile["name"]},
                )
            )

        for kind, point in profile.get("markers", {}).items():
            emit(kind, point)
        if profile["name"] == "result":
            claim = _result_claim_point(image, dx, dy)
            if claim is not None:
                self._verified_controls.add("hatch_claim_all_button")
                emit("hatch_claim_all_button", claim)
        for control in profile.get("controls", []):
            # A ready ticket bar moves up when permanent egg speed is maxed.
            # Its ticket art distinguishes it from the orange purchase bar
            # that occupies the upper row on accounts still buying upgrades.
            if any(
                _match(image, anchor, dx, dy) is None
                for anchor in control.get("anchors", [])
            ):
                continue
            x0, y0, x1, y1 = control["sample"]
            roi = image[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            if roi.size == 0:
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            lo, hi = control["hsv"]
            ratio = float(np.mean(cv2.inRange(hsv, np.array(lo), np.array(hi)) > 0))
            if ratio >= control.get("min_ratio", 0.5):
                self._verified_controls.add(control["type"])
                emit(control["type"], control["point"])
        for dropdown in profile.get("dropdowns", []):
            self._dropdown(image, dropdown, dx, dy, emit)
        return results

    def _dropdown(self, image: Image, spec: dict[str, Any], dx: int, dy: int, emit: Any) -> None:
        x0, y0, x1, y1 = spec["header"]
        x0, x1, y0, y1 = x0 + dx, x1 + dx, y0 + dy, y1 + dy
        step = spec["step"]
        options = spec["options"]
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rows: list[tuple[int, int, int, int]] = []
        for index in range(len(options)):
            top = y1 + index * step
            roi = grey[top : top + step, x0:x1]
            contours, _ = cv2.findContours(
                (roi > 200).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            boxes = [cv2.boundingRect(contour) for contour in contours]
            boxes = [
                box
                for box in boxes
                if (x1 - x0) * 0.75 <= box[2] <= x1 - x0
                and step * 0.60 <= box[3] <= step * 0.98
                and box[0] > 0
                and box[0] + box[2] < x1 - x0 - 1
            ]
            if not boxes:
                break
            x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
            rows.append((x0 + x, top + y, w, h))
        key = spec["key"]
        if len(rows) == len(options):
            learned: dict[str, np.ndarray] = {}
            for (x, y, w, h), option in zip(rows, options, strict=True):
                if option is None or self._custom_option(option):
                    continue
                emit(option, (round(x + w / 2) - dx, round(y + h / 2) - dy))
                label = _ink(image[y + 3 : y + h - 3, x + 12 : x + w - 12])
                if label is not None:
                    learned[option] = label
            self._labels[key] = learned
            return
        # A partially drawn menu must never be mistaken for a collapsed header.
        if rows:
            return
        header = _ink(image[y0 + 6 : y1 - 9, x0 + 16 : x1 - 40])
        if header is None:
            return
        scores = sorted(
            (
                (float(cv2.matchTemplate(header, ink, cv2.TM_CCOEFF_NORMED)[0, 0]), option)
                for option, ink in self._labels.get(key, {}).items()
            ),
            reverse=True,
        )
        if not scores or scores[0][0] < 0.80:
            return
        if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.15:
            return
        kind = spec["headers"].get(scores[0][1])
        if kind:
            emit(kind, (round((x0 + x1) / 2) - dx, round((y0 + y1) / 2) - dy))

    def _custom_option(self, option: str) -> bool:
        return any(option == f"hatch_tag_{role}" for role in self._custom_tag_roles)
