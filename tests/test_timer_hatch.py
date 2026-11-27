from __future__ import annotations

import logging
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from dino_bot import application as application_module
from dino_bot import hatch, nest_filter
from dino_bot.actions import RecordingActionDriver
from dino_bot.config import AppConfig, HatchConfig, WorkflowConfig
from dino_bot.cooldown_boost import BOOST_OPEN
from dino_bot.digits import DigitReader
from dino_bot.engine import BotContext, BotEngine, BotState
from dino_bot.full_hatch import (
    COLLECT_EGGS_BUTTON,
    NEST_MASK_CLOSE,
    OPEN_NEST,
    PANEL_OPEN,
    STARTUP_GROWTH_RESULT,
    STARTUP_NEST_SHORTCUT,
)
from dino_bot.hatch_inventory import HatchBoostInventoryStore
from dino_bot.models import BoundingBox, Detection, Frame
from dino_bot.modes import RuntimeMode
from dino_bot.parent_open import NEST_TITLE
from dino_bot.timer_hatch import TimerHatchPlanner

GLYPHS = Path(__file__).resolve().parents[1] / "assets" / "hatch" / "digits"


def test_timer_engine_omits_hunt_planner_detectors_and_watchdog(tmp_path) -> None:
    config = AppConfig(
        root=tmp_path,
        workflow=WorkflowConfig(custom_stages=("collect", "hatch")),
        hatch=HatchConfig(collect_max_interval_seconds=1200),
    )
    with ExitStack() as stack:
        for name in (
            "AdbClient", "AdbScreencapCapture", "MssEmulatorCapture", "AdbActionDriver",
        ):
            stack.enter_context(patch.object(application_module, name))
        stack.enter_context(patch.object(
            application_module, "configure_logging", return_value=logging.getLogger("test_timer"),
        ))
        hunt = stack.enter_context(patch.object(application_module, "_build_hunt_planner"))
        hunt_detector = stack.enter_context(patch.object(
            application_module, "HuntCapacityDetector",
        ))
        engine = application_module.create_engine(config, feature="custom-workflow")
    try:
        assert isinstance(engine.context.planner, TimerHatchPlanner)
        assert engine.context.planner.collect_max_interval_seconds == 1200
        assert engine.context.hunt_progress_recovery is None
        hunt.assert_not_called()
        hunt_detector.assert_not_called()
    finally:
        engine.close()


def detection(kind: str, x: int = 450, y: int = 800) -> Detection:
    return Detection(kind, x, y, 0.99, BoundingBox(x - 5, y - 5, 10, 10))


@pytest.fixture
def home() -> tuple[Frame, list[Detection]]:
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    image[1299:1311, 330:573] = (220, 180, 20)
    return Frame(image), [detection(hatch.HOME_ANCHOR, 59, 561)]


@pytest.fixture
def now() -> list[float]:
    return [1000.0]


def make_planner(now: list[float], **kwargs) -> TimerHatchPlanner:
    return TimerHatchPlanner(
        DigitReader(GLYPHS),
        egg_pile_point=(450, 1330),
        enabled_stages=("collect", "hatch"),
        clock=lambda: now[0],
        **kwargs,
    )


def start_wait(planner: TimerHatchPlanner, seconds: float = 7200) -> None:
    planner._capacity_checked = True
    planner._initial_collection_pending = False
    planner._observed_cooldown_until = planner.clock() + seconds
    planner._start_empty_rescan_wait()


def finish_collection(planner: TimerHatchPlanner, home) -> object:
    frame, _ = home
    planner.on_action_success(OPEN_NEST)
    nest = [detection(NEST_TITLE), detection(nest_filter.TAG_HDR_ALL)]
    target = planner.choose(frame, nest + [detection(COLLECT_EGGS_BUTTON)])
    assert target is not None and target.type == COLLECT_EGGS_BUTTON
    planner.on_action_success(target.type)
    target = planner.choose(frame, nest)
    assert target is not None and target.type == NEST_MASK_CLOSE
    planner.on_action_success(target.type)
    return planner.choose(*home)


def test_timer_collects_first_only_after_capacity_preflight(now, home) -> None:
    planner = make_planner(now)
    target = planner.choose(*home)
    assert target is not None and target.type == PANEL_OPEN

    # Simulate the two-frame capacity proof; collection is now permitted.
    planner._stage = "hatch"
    planner._child = planner._new_hatch()
    planner._capacity_checked = True
    target = planner.choose(*home)
    assert target is not None and target.type == OPEN_NEST


def test_timer_waits_for_collection_before_long_hatch_cooldown(now, home) -> None:
    planner = make_planner(now)
    start_wait(planner)
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 900_000
    assert planner.workflow_status()["label"] == "低耗能計時等待，下次收蛋"
    now[0] += 120
    assert planner.workflow_status()["cooldown_remaining_seconds"] == 780


def test_timed_collection_preserves_original_hatch_deadline(now, home) -> None:
    planner = make_planner(now)
    start_wait(planner)
    now[0] += 900
    target = planner.choose(*home)
    assert target is not None and target.type == OPEN_NEST
    assert finish_collection(planner, home) is None
    assert planner.hunt_cooldown_delay_ms() == 6_300_000
    assert planner.next_ready_delay_ms() == 900_000


def test_hatch_deadline_collects_then_reopens_incubator(now, home) -> None:
    planner = make_planner(now)
    start_wait(planner, seconds=600)
    now[0] += 600
    target = planner.choose(*home)
    assert target is not None and target.type == OPEN_NEST
    target = finish_collection(planner, home)
    assert target is not None and target.type == hatch.EGG_PILE
    assert not planner._timer_waiting


def test_zero_collection_interval_waits_until_hatch(now, home) -> None:
    planner = make_planner(now, collect_max_interval_seconds=0)
    start_wait(planner)
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 7_200_000


def test_disabled_collection_does_not_schedule_visits(now, home) -> None:
    planner = TimerHatchPlanner(
        DigitReader(GLYPHS), egg_pile_point=(450, 1330),
        enabled_stages=("hatch",), clock=lambda: now[0],
    )
    start_wait(planner)
    now[0] += 900
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 6_300_000


def test_timer_wakes_for_boost_and_throttles_failed_visits(tmp_path, now, home) -> None:
    inventory = HatchBoostInventoryStore(tmp_path / "stats.sqlite3", clock=lambda: now[0])
    inventory.set_enabled(True)
    inventory.align_next_use(1800)
    planner = make_planner(now, boost_inventory=inventory, collect_max_interval_seconds=0)
    start_wait(planner)
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 1_800_000
    now[0] += 1800
    target = planner.choose(*home)
    assert target is not None and target.type == BOOST_OPEN
    assert planner.boost_visit_active()

    # A failed visit must not reopen the incubator every idle cycle.
    planner._boost_visit = None
    inventory.defer("button unavailable")
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 1_800_000


@pytest.mark.parametrize("enabled,stock", [(False, 100), (True, 0)])
def test_timer_ignores_disabled_or_empty_boost_stock(tmp_path, now, home, enabled, stock):
    inventory = HatchBoostInventoryStore(tmp_path / "stats.sqlite3", clock=lambda: now[0])
    inventory.set_enabled(enabled)
    inventory.set_remaining(stock)
    planner = make_planner(now, boost_inventory=inventory, collect_max_interval_seconds=0)
    start_wait(planner)
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 7_200_000


def test_capacity_retry_suppresses_collection_and_boost(tmp_path, now, home) -> None:
    inventory = HatchBoostInventoryStore(tmp_path / "stats.sqlite3", clock=lambda: now[0])
    inventory.set_enabled(True)
    planner = make_planner(now, boost_inventory=inventory)
    planner._start_capacity_retry_wait()
    now[0] += 1
    assert planner.choose(*home) is None
    assert planner.next_ready_delay_ms() == 599_000
    assert not planner.boost_visit_active()


def test_startup_overlay_takes_priority_over_timed_collection(now, home) -> None:
    planner = make_planner(now)
    start_wait(planner)
    now[0] += 900
    frame, detections = home
    frame = Frame(np.full_like(frame.image, 40))
    target = planner.choose(frame, detections + [detection(STARTUP_GROWTH_RESULT)])
    assert target is not None and target.type == STARTUP_NEST_SHORTCUT
    assert not planner._timer_waiting


def test_false_growth_match_on_bright_home_does_not_block_collection(now, home) -> None:
    planner = make_planner(now)
    start_wait(planner)
    now[0] += 900
    frame, detections = home
    target = planner.choose(frame, detections + [detection(STARTUP_GROWTH_RESULT)])
    assert target is not None and target.type == OPEN_NEST


def test_timer_stops_safely_at_population_limit(now, home) -> None:
    planner = make_planner(now)
    planner._capacity_blocked = True
    planner.population_limit_reached = True
    assert planner.is_complete()
    assert planner.choose(*home) is None


def test_engine_sleeps_without_capturing_and_remains_stoppable(now, home) -> None:
    planner = make_planner(now)
    start_wait(planner)
    capture = Mock()
    context = BotContext(
        capture_provider=capture,
        detector=Mock(),
        planner=planner,
        action_driver=RecordingActionDriver(),
        verifier=Mock(),
        observer=RuntimeMode(),
        logger=logging.getLogger("test_timer_sleep"),
        state=BotState.PLANNING,
        frame=home[0],
        detections=home[1],
    )
    engine = BotEngine(context)

    def stop_during_wait(seconds: float) -> bool:
        assert seconds == 900
        capture.capture.assert_not_called()
        engine.stop()
        return context.stop_event.is_set()

    with patch.object(context.stop_event, "wait", side_effect=stop_during_wait):
        assert engine.step() == BotState.STOPPED
    assert context.stop_requested
    capture.capture.assert_not_called()
