"""Hatch-only scheduling that sleeps between collection, hatch and boost visits."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .digits import DigitReader
from .full_hatch import (
    COLLECT_EGGS_BUTTON,
    STARTUP_DETECTION_TYPES,
    STARTUP_GROWTH_RESULT,
    FullHatchPlanner,
    is_home_screen,
)
from .models import Detection, Frame, Target


class TimerHatchPlanner(FullHatchPlanner):
    """Reuse verified hatch actions, waking only for the earliest due task."""

    def __init__(
        self,
        reader: DigitReader,
        *,
        collect_max_interval_seconds: float = 900.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(reader, **kwargs)
        self.collect_max_interval_seconds = max(0.0, collect_max_interval_seconds)
        self._next_collection_at = self.clock() + self.collect_max_interval_seconds
        self._next_boost_visit_at = 0.0
        self._timer_waiting = False
        self._initial_collection_pending = True

    def _scheduled_delays(self) -> dict[str, int]:
        delays = {"孵蛋": super().next_ready_delay_ms()}
        if self.capacity_retry_pending:
            return delays
        if self._collect_enabled and self.collect_max_interval_seconds > 0:
            delays["收蛋"] = max(
                0, math.ceil((self._next_collection_at - self.clock()) * 1000)
            )
        boost_delay = self.boost_ready_delay_ms()
        if boost_delay is not None:
            delays["加速"] = max(
                boost_delay,
                math.ceil((self._next_boost_visit_at - self.clock()) * 1000),
            )
        return delays

    def next_ready_delay_ms(self) -> int:
        if self._timer_waiting:
            return min(self._scheduled_delays().values())
        return super().next_ready_delay_ms()

    def choose(self, frame: Frame, detections: Sequence[Detection]) -> Target | None:
        self._timer_waiting = False
        # Startup overlays can leave the home HUD visible underneath them.
        # Let the existing recovery rules handle those before any timed task.
        safe_home = (
            not any(
                item.type in STARTUP_DETECTION_TYPES - {STARTUP_GROWTH_RESULT}
                for item in detections
            )
            and is_home_screen(frame, detections)
        )
        if safe_home and self._empty_rescan_wait and not self.is_complete():
            remaining = super().next_ready_delay_ms()
            if remaining == 0 and not self.capacity_retry_pending:
                self.begin_home_collection()
            elif self.is_hunt_cooldown_active():
                delays = self._scheduled_delays()
                if delays.get("收蛋") == 0:
                    self.begin_interim_collection()
                elif delays.get("加速") == 0 and self.begin_boost_visit():
                    # An unavailable button must not cause repeated visits.
                    self._next_boost_visit_at = self.clock() + 1800.0
                else:
                    self._timer_waiting = True
        target = super().choose(frame, detections)
        if target is not None or not self.is_hunt_cooldown_active():
            self._timer_waiting = False
        elif safe_home:
            self._timer_waiting = True
        return target

    def _choose_current(self, frame: Frame, detections: Sequence[Detection]) -> Target | None:
        # The first capacity preflight recurses directly into this method.
        # Collect first only after that preflight has proved it safe.
        if (
            self._initial_collection_pending and self._stage == "hatch"
            and self._capacity_checked and not self.capacity_retry_pending
            and self._home_is_actionable(frame, detections)
            and self.begin_home_collection()
        ):
            self._initial_collection_pending = False
        return super()._choose_current(frame, detections)

    def on_action_success(self, target_type: str) -> None:
        if self._stage == "collect_button" and target_type == COLLECT_EGGS_BUTTON:
            self._next_collection_at = self.clock() + self.collect_max_interval_seconds
            self._initial_collection_pending = False
        super().on_action_success(target_type)

    def reset_workflow(self) -> None:
        self._timer_waiting = False
        self._initial_collection_pending = True
        super().reset_workflow()

    def workflow_status(self) -> dict[str, Any]:
        if self._timer_waiting:
            task, delay = min(self._scheduled_delays().items(), key=lambda item: item[1])
            return {
                "stage": "cooldown_wait",
                "label": f"低耗能計時等待，下次{task}",
                "cooldown_remaining_seconds": math.ceil(delay / 1000),
                "planner_stage": self.last_stage(),
            }
        return {"planner_stage": self.last_stage()}
