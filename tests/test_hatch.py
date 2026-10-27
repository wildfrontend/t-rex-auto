from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dino_bot import hatch
from dino_bot.config import ConfigError, load_config
from dino_bot.digits import DigitReader
from dino_bot.hatch import (
    HatchPlanner,
    parse_hatch_timer_text,
    read_hatch_cooldown_seconds,
)
from dino_bot.models import BoundingBox, Detection, Frame
from dino_bot.overlays import CONFIRM_NO, CONFIRM_YES

REPO = Path(__file__).resolve().parent.parent
GLYPHS = REPO / "assets" / "hatch" / "digits"
FIXTURES = REPO / "tests" / "fixtures" / "hatch"


def make_frame(width: int = 900, height: int = 1600) -> Frame:
    return Frame(np.zeros((height, width, 3), dtype=np.uint8))


def detection(type: str, x: int = 100, y: int = 100, confidence: float = 0.95) -> Detection:
    return Detection.from_bbox(type, BoundingBox(x - 5, y - 5, 10, 10), confidence)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_planner(**overrides) -> tuple[HatchPlanner, FakeClock]:
    clock = FakeClock()
    defaults = dict(
        egg_pile_point=(450.0, 1330.0),
        reference_width=900.0,
        scroll_vector=(450.0, 1100.0, 450.0, 500.0),
        scroll_duration_ms=400,
        max_scrolls=2,
        rescan_interval_seconds=600.0,
        require_home_anchor=True,
        home_failure_limit=2,
        home_backoff_seconds=30.0,
        clock=clock,
    )
    defaults.update(overrides)
    return HatchPlanner(**defaults), clock


def test_unknown_screen_yields_no_target() -> None:
    planner, _ = make_planner()
    assert planner.choose(make_frame(), []) is None
    assert planner.last_stage == "unknown_screen"


def test_home_structure_triggers_scaled_egg_pile_tap() -> None:
    planner, _ = make_planner()
    image = np.full((800, 450, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (165, 724), (286, 729), (70, 70, 70), thickness=-1)
    target = planner.choose(Frame(image), [detection(hatch.HOME_ANCHOR)])
    assert target is not None
    assert target.type == hatch.EGG_PILE
    assert (target.x, target.y) == (226, 680)


def test_home_structure_triggers_egg_pile_tap_without_anchor() -> None:
    planner, _ = make_planner()
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    # A coloured nest skin is enough; the detector does not inspect its image.
    cv2.rectangle(image, (330, 1448), (573, 1459), (220, 180, 20), thickness=-1)

    target = planner.choose(Frame(image), [])

    assert target is not None
    assert target.type == hatch.EGG_PILE
    assert (target.x, target.y) == (452, 1360)


def test_home_structure_accepts_a_different_nest_skin() -> None:
    planner, _ = make_planner()
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (350, 1390), (550, 1470), (70, 70, 70), thickness=-1)

    target = planner.choose(Frame(image), [])

    assert target is not None and target.type == hatch.EGG_PILE


def test_shifted_blue_stone_pile_uses_its_measured_position() -> None:
    planner, _ = make_planner()
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    # This saturated blue sits outside the old cyan locator. Its bottom edge
    # matches the shifted S13 evidence while the fixed (450,1330) point is
    # empty snow.
    cv2.rectangle(image, (330, 1005), (570, 1139), (180, 60, 20), thickness=-1)

    target = planner.choose(Frame(image), [detection(hatch.HOME_ANCHOR)])

    assert target is not None and target.type == hatch.EGG_PILE
    assert (target.x, target.y) == (450, 1040)


def test_shifted_pile_tolerates_a_touching_roaming_dinosaur() -> None:
    planner, _ = make_planner()
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (330, 1005), (570, 1139), (180, 60, 20), thickness=-1)
    # The live 00:29 failure joined the pile to nearby artwork and widened its
    # component to 352px. It must remain measurable without accepting a blob
    # that fills the complete 400px search strip.
    cv2.rectangle(image, (218, 1010), (345, 1090), (70, 70, 70), thickness=-1)
    cv2.rectangle(image, (560, 1010), (602, 1090), (70, 70, 70), thickness=-1)

    target = planner.choose(Frame(image), [detection(hatch.HOME_ANCHOR)])

    assert target is not None and target.type == hatch.EGG_PILE
    assert 420 <= target.x <= 460
    assert target.y == 1040


def test_home_structure_ignores_small_or_off_center_shape() -> None:
    planner, _ = make_planner()
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (700, 1200), (760, 1240), (220, 180, 20), thickness=-1)

    assert planner.choose(Frame(image), []) is None
    assert planner.last_stage == "unknown_screen"


def test_incubator_prefers_leftmost_label_in_top_row() -> None:
    planner, _ = make_planner()
    detections = [
        detection(hatch.INCUBATOR_TITLE, y=40),
        detection(hatch.HATCH_LABEL, x=270, y=404),
        detection(hatch.HATCH_LABEL, x=448, y=400),
        detection(hatch.HATCH_LABEL, x=627, y=396),
        detection(hatch.HATCH_LABEL, x=270, y=668),
    ]
    target = planner.choose(make_frame(), detections)
    assert target is not None
    assert target.type == hatch.HATCH_LABEL
    assert (target.x, target.y) == (270, 404)


def test_incubator_moves_to_next_row_after_top_row_is_gone() -> None:
    planner, _ = make_planner()
    detections = [
        detection(hatch.INCUBATOR_TITLE, y=40),
        detection(hatch.HATCH_LABEL, x=627, y=672),
        detection(hatch.HATCH_LABEL, x=270, y=680),
        detection(hatch.HATCH_LABEL, x=448, y=676),
    ]
    target = planner.choose(make_frame(), detections)
    assert target is not None
    assert (target.x, target.y) == (270, 680)


def test_incubator_without_labels_closes_immediately_by_default() -> None:
    planner, _ = make_planner(max_scrolls=0)
    grid = [detection(hatch.INCUBATOR_TITLE, y=40), detection(hatch.CLOSE_BUTTON, x=800, y=1380)]
    target = planner.choose(make_frame(), grid)
    assert target is not None and target.type == hatch.CLOSE_BUTTON


def test_incubator_scrolling_remains_available_when_explicitly_configured() -> None:
    planner, _ = make_planner(max_scrolls=1)
    grid = [detection(hatch.INCUBATOR_TITLE, y=40), detection(hatch.CLOSE_BUTTON, x=800, y=1380)]
    first = planner.choose(make_frame(), grid)
    assert first is not None and first.type == hatch.SCROLL
    assert first.detection.metadata["swipe"] == {"x2": 450, "y2": 500, "duration_ms": 400}
    planner.on_action_success(hatch.SCROLL)
    second = planner.choose(make_frame(), grid)
    assert second is not None and second.type == hatch.CLOSE_BUTTON


def test_close_starts_rescan_wait_and_resumes() -> None:
    planner, clock = make_planner()
    planner.on_action_success(hatch.CLOSE_BUTTON)
    assert planner.choose(make_frame(), [detection(hatch.HOME_ANCHOR)]) is None
    assert planner.last_stage == "waiting"
    assert planner.next_ready_delay_ms() > 0
    clock.now += 601
    target = planner.choose(make_frame(), [detection(hatch.HOME_ANCHOR)])
    assert target is not None and target.type == hatch.EGG_PILE


def test_hatch_timer_parser_accepts_compact_digits_and_rejects_bad_time() -> None:
    assert parse_hatch_timer_text("000537") == 337
    assert parse_hatch_timer_text("00?20?05") == 1205
    assert parse_hatch_timer_text("016099") is None


def test_hatch_cooldown_reader_uses_longest_visible_timer_for_batch() -> None:
    class Reader:
        def __init__(self) -> None:
            self.values = iter(
                [
                    "000537",
                    "000647",
                    "001958",
                    "002005",
                    "005431",
                    "010205",
                    "000000",
                    "??????",
                    "",
                ]
            )

        def read(self, _crop: np.ndarray) -> str:
            return next(self.values)

    assert read_hatch_cooldown_seconds(make_frame().image, Reader()) == 3725


def test_hatch_cooldown_reader_supports_permanent_boost_layout() -> None:
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    timers = cv2.imread(str(FIXTURES / "incubator-v2-timers.png"))
    boost_panel = cv2.imread(str(FIXTURES / "incubator-v2-boost-panel.png"))
    assert timers is not None and boost_panel is not None
    image[1095:1135, 200:710] = timers
    image[1250:1470, 240:660] = boost_panel

    assert read_hatch_cooldown_seconds(image, DigitReader(GLYPHS)) == 18 * 60 + 54


def test_claim_button_takes_priority_and_counts() -> None:
    planner, _ = make_planner()
    detections = [
        detection(hatch.CLAIM_BUTTON, x=330, y=1180),
        detection(hatch.HATCH_BUTTON, x=450, y=1180),
        detection(hatch.INCUBATOR_TITLE, y=40),
        detection(hatch.HATCH_LABEL, x=300, y=500),
    ]
    target = planner.choose(make_frame(), detections)
    assert target is not None and target.type == hatch.CLAIM_BUTTON
    planner.on_action_success(hatch.CLAIM_BUTTON)
    assert planner.hatched == 1


def test_hatch_cycle_completes_only_after_claim() -> None:
    assert hatch.DEFAULT_CYCLE_COMPLETE_TARGETS == (
        hatch.CLAIM_BUTTON,
        hatch.CLAIM_ALL_BUTTON,
    )


def test_expel_button_is_never_a_target() -> None:
    planner, _ = make_planner()
    assert planner.choose(make_frame(), [detection(hatch.EXPEL_BUTTON)]) is None


def test_repeated_egg_pile_failures_back_off() -> None:
    planner, clock = make_planner()
    home = [detection(hatch.HOME_ANCHOR)]
    assert planner.choose(make_frame(), home) is not None
    planner.on_action_failure(hatch.EGG_PILE)
    planner.on_action_failure(hatch.EGG_PILE)
    assert planner.choose(make_frame(), home) is None
    clock.now += 31
    assert planner.choose(make_frame(), home) is not None


def test_hatch_label_click_offset_targets_egg_body() -> None:
    # 2026-08-01 實機 T5:點「孵化」標籤文字本身不會開詳細頁,必須點標籤
    # 上方的蛋本體(標籤 bbox 左上 + (29,-99) ≈ 蛋中心)。
    manifest = json.loads(
        (Path(__file__).parent.parent / "assets/hatch/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    label = next(t for t in manifest["templates"] if t["type"] == "hatch_label")
    assert label["click_offset"] == [29, -99]


def test_hatch_config_defaults_load(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    config = load_config(config_path)
    assert config.hatch.rescan_interval_seconds == 600
    assert config.hatch.screening_growth_interval == 20
    assert config.hatch.egg_pile == (450.0, 1330.0)
    assert config.hatch.max_scrolls == 0
    assert config.hatch.manifest == tmp_path / "assets/hatch/manifest.json"
    assert config.hatch.stat_upgrade_guards["hp"].min_delta is None
    assert config.hatch.stat_upgrade_guards["hp"].max_delta is None
    assert config.hatch.stat_upgrade_guards["hp"].multiple_of == 10
    assert config.hatch.stat_upgrade_guards["attack"].min_delta is None
    assert config.hatch.stat_upgrade_guards["attack"].max_delta is None
    assert config.hatch.stat_upgrade_guards["speed"].min_value == 1
    assert config.hatch.stat_upgrade_guards["speed"].max_value == 150
    assert config.hatch.stat_consistent_reads == 2
    assert config.hatch.stat_read_retries == 3
    assert config.hatch.allow_extreme_specialization_parent is False
    assert config.hatch.auto_place_specializations is False


def test_hatch_config_overrides(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"hatch": {"egg_pile": [400, 1200], "rescan_interval_seconds": 300,'
        ' "screening_growth_interval": 15,'
        ' "max_scrolls": 6, "allow_extreme_specialization_parent": true,'
        ' "auto_place_specializations": true}}',
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.hatch.egg_pile == (400.0, 1200.0)
    assert config.hatch.rescan_interval_seconds == 300
    assert config.hatch.screening_growth_interval == 15
    assert config.hatch.max_scrolls == 6
    assert config.hatch.allow_extreme_specialization_parent is True
    assert config.hatch.auto_place_specializations is True


def test_hatch_config_allows_future_stat_ranges(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"hatch": {"stat_upgrade_guards": {"hp": {"max_delta": 40},'
        '"attack": {"max_delta": 4}, "speed": {"max_value": 180}}}}',
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.hatch.stat_upgrade_guards["hp"].max_delta == 40
    assert config.hatch.stat_upgrade_guards["attack"].max_delta == 4
    assert config.hatch.stat_upgrade_guards["speed"].max_value == 180


def test_hatch_config_rejects_invalid_stat_calibration_settings(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"hatch": {"stat_consistent_reads": 3, "stat_read_retries": 2}}',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="stat_read_retries"):
        load_config(config_path)


def test_hatch_config_rejects_zero_stat_multiple(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"hatch": {"stat_upgrade_guards": {"hp": {"multiple_of": 0}}}}',
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="multiple_of"):
        load_config(config_path)


# -- incubator v3: 全部孵化 / 孵化結果 (live 900x1600 captures, 2026-10-07) --


def _fixture(name: str) -> np.ndarray:
    image = cv2.imread(str(FIXTURES / name))
    assert image is not None
    return image


def _manifest_detections(image: np.ndarray) -> list[Detection]:
    from dino_bot.detection import OpenCvDetector

    detector = OpenCvDetector(
        REPO / "assets" / "hatch" / "manifest.json",
        default_threshold=0.85,
        nms_iou=0.3,
    )
    return detector.detect(Frame(image))


def test_gold_ticket_confirm_dialog_is_recognized() -> None:
    # S13 2026-10-27: the dialog's yes button turned blue with a ticket count,
    # so neither older variant matched and every boost tap went unverified.
    found = {
        item.type: item
        for item in _manifest_detections(
            _fixture("incubator-gold-ticket-confirm-v3.jpg")
        )
    }

    assert CONFIRM_YES in found
    assert CONFIRM_NO in found
    assert found[CONFIRM_YES].x < found[CONFIRM_NO].x
    # The incubator without the dialog must not show a confirm button.
    assert not {
        item.type for item in _manifest_detections(_fixture("incubator-v3-ready.jpg"))
    } & {CONFIRM_YES, CONFIRM_NO}


def test_v3_incubator_reads_timers_without_permanent_boost_bar() -> None:
    reader = DigitReader(GLYPHS)
    ready = _fixture("incubator-v3-ready.jpg")
    empty = _fixture("incubator-v3-empty.jpg")

    assert hatch.uses_header_layout(ready)
    assert not hatch.uses_permanent_boost_layout(ready)
    assert read_hatch_cooldown_seconds(ready, reader) == 4 * 3600 + 31 * 60 + 16
    assert read_hatch_cooldown_seconds(empty, reader) == 4 * 3600 + 30 * 60


def test_earliest_timer_is_the_first_egg_not_the_slowest() -> None:
    # The incubator lists eggs soonest-first. Waiting for the slowest visible
    # one kept these ready eggs idle in their slots for hours longer.
    reader = DigitReader(GLYPHS)
    ready = _fixture("incubator-v3-ready.jpg")
    full = _fixture("incubator-v3-permanent-bar-boost-ready.jpg")

    assert read_hatch_cooldown_seconds(ready, reader, earliest=True) == 34 * 60 + 46
    assert read_hatch_cooldown_seconds(full, reader) == 42 * 60 + 39
    assert read_hatch_cooldown_seconds(full, reader, earliest=True) == 22 * 60 + 5


def test_v3_hatch_all_button_is_lit_only_with_ready_eggs() -> None:
    assert hatch.hatch_all_ready(_fixture("incubator-v3-ready.jpg"))
    assert not hatch.hatch_all_ready(_fixture("incubator-v3-empty.jpg"))
    # The cutscene dims the whole incubator; never re-tap through it.
    assert not hatch.hatch_all_ready(_fixture("hatch-all-cutscene.jpg"))


def test_v3_header_egg_count_and_result_count_are_read() -> None:
    reader = DigitReader(GLYPHS)
    assert hatch.read_incubator_egg_count(
        _fixture("incubator-v3-ready.jpg"), reader
    ) == 9
    assert hatch.read_incubator_egg_count(
        _fixture("incubator-v3-empty.jpg"), reader
    ) == 5
    assert hatch.read_hatch_result_count(
        _fixture("hatch-all-result.jpg"), reader
    ) == 4


@pytest.mark.parametrize(("panel_read", "credited"), [(4, 4), (316, 9)])
def test_result_count_cannot_exceed_the_eggs_that_went_in(
    monkeypatch: pytest.MonkeyPatch, panel_read: int, credited: int
) -> None:
    """S9 2026-10-12 credited 316 dinosaurs for a 309 -> 319 batch.

    The incubator header said how many eggs went in; a 孵化結果 read above it is
    a misread and falls back to that egg count.
    """

    planner, _ = make_planner(reader=DigitReader(GLYPHS))
    incubator = _fixture("incubator-v3-ready.jpg")  # header 9/24
    target = planner.choose(Frame(incubator), _manifest_detections(incubator))
    assert target is not None and target.type == hatch.HATCH_ALL_BUTTON

    monkeypatch.setattr(hatch, "read_hatch_result_count", lambda *a, **kw: panel_read)
    result = _fixture("hatch-all-result.jpg")
    target = planner.choose(
        Frame(result), [Detection(hatch.CLAIM_ALL_BUTTON, 645, 1246, 0.99)]
    )
    assert target is not None and target.type == hatch.CLAIM_ALL_BUTTON
    planner.on_action_success(hatch.CLAIM_ALL_BUTTON)

    assert planner.hatched == credited


def test_v3_ready_incubator_taps_hatch_all_instead_of_single_egg() -> None:
    planner, _ = make_planner(reader=DigitReader(GLYPHS))
    image = _fixture("incubator-v3-ready.jpg")

    target = planner.choose(Frame(image), _manifest_detections(image))

    assert target is not None and target.type == hatch.HATCH_ALL_BUTTON
    assert (target.x, target.y) == (645, 255)


def test_v3_batch_larger_than_headroom_falls_back_to_single_egg() -> None:
    planner, _ = make_planner(reader=DigitReader(GLYPHS))
    planner.hatch_all_headroom = 8  # nine eggs in the incubator
    image = _fixture("incubator-v3-ready.jpg")

    target = planner.choose(Frame(image), _manifest_detections(image))

    assert target is not None and target.type == hatch.HATCH_LABEL
    planner.hatch_all_headroom = 9
    target = planner.choose(Frame(image), _manifest_detections(image))
    assert target is not None and target.type == hatch.HATCH_ALL_BUTTON


def test_v3_empty_incubator_closes() -> None:
    planner, _ = make_planner(reader=DigitReader(GLYPHS))
    image = _fixture("incubator-v3-empty.jpg")

    target = planner.choose(Frame(image), _manifest_detections(image))

    assert target is not None and target.type == hatch.CLOSE_BUTTON


def test_v3_result_panel_claims_all_and_credits_the_batch() -> None:
    planner, _ = make_planner(reader=DigitReader(GLYPHS))
    image = _fixture("hatch-all-result.jpg")
    detections = _manifest_detections(image)
    # The dimmed incubator X behind the panel still matches; it must lose.
    assert any(item.type == hatch.CLOSE_BUTTON for item in detections)

    target = planner.choose(Frame(image), detections)

    assert target is not None and target.type == hatch.CLAIM_ALL_BUTTON
    assert abs(target.x - 645) <= 5 and abs(target.y - 1246) <= 5
    planner.on_action_success(hatch.CLAIM_ALL_BUTTON)
    assert planner.hatched == 4


def test_v3_result_panel_without_claim_match_waits() -> None:
    planner, _ = make_planner()
    detections = [
        detection(hatch.RESULT_TITLE, 450, 231),
        detection(hatch.CLOSE_BUTTON, 798, 1421),
    ]
    assert planner.choose(make_frame(), detections) is None


def test_home_pile_tap_avoids_the_pile_action_button() -> None:
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    image[1100:1500] = _fixture("home-pile-hatch-all-button-y1100.jpg")
    home = Frame(image)

    button = hatch.pile_action_button(home)
    assert button is not None
    x0, top, x1, _ = button
    assert abs((x0 + x1) / 2 - 450) <= 3 and abs(top - 1360) <= 3

    point = hatch.home_pile_tap_point(home, egg_pile_point=(450.0, 1330.0))
    assert point is not None
    assert point[1] <= top - 60
    # A tap that already lands on the eggs is left alone.
    assert hatch.clear_of_pile_button(home, (450, 1230)) == (450, 1230)


def _home_with_hud(name: str) -> np.ndarray:
    image = np.full((1600, 900, 3), 255, dtype=np.uint8)
    image[1100:1500] = _fixture(name)
    return image


def test_home_hud_hatch_all_is_tapped_instead_of_the_pile() -> None:
    # S16 2026-10-07: the fixed HUD button opens the incubator straight into
    # the 孵化結果 panel (22 eggs), with no map centring or pile lookup.
    image = _home_with_hud("s16-home-hatch-all-22-y1100.jpg")
    detections = _manifest_detections(image) + [detection(hatch.HOME_ANCHOR)]
    planner, _ = make_planner(reader=DigitReader(GLYPHS))

    assert hatch.read_home_hatch_all_count(image, DigitReader(GLYPHS)) == 22
    target = planner.choose(Frame(image), detections)

    assert target is not None and target.type == hatch.HOME_HATCH_ALL_BUTTON
    assert abs(target.x - 450) <= 10 and 1400 <= target.y <= 1435


def test_home_hud_batch_over_headroom_opens_the_incubator_instead() -> None:
    image = _home_with_hud("s16-home-hatch-all-22-y1100.jpg")
    detections = _manifest_detections(image) + [detection(hatch.HOME_ANCHOR)]
    planner, _ = make_planner(reader=DigitReader(GLYPHS))
    planner.hatch_all_headroom = 21

    target = planner.choose(Frame(image), detections)

    assert target is not None and target.type == hatch.EGG_PILE
