from pathlib import Path

import cv2
import numpy as np
import pytest

from dino_bot.cull import locate_panel_capacity, probe_dino_count
from dino_bot.detection import CompositeDetector, OpenCvDetector
from dino_bot.digits import DigitReader
from dino_bot.models import Detection, Frame
from dino_bot.ui_layout import GameUiDetector

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/ui"


def frame(name: str) -> Frame:
    image = cv2.imread(str(FIXTURES / f"ja-{name}.jpg"))
    assert image is not None
    return Frame(image)


def types(detector, image: Frame) -> set[str]:
    return {item.type for item in detector.detect(image)}


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        ("incubator", {"hatch_incubator_title", "hatch_close_button"}),
        ("population", {"hatch_my_dino_title"}),
        ("nest", {"hatch_nest_title", "hatch_nest_gear", "hatch_collect_eggs_button"}),
        ("select", {"hatch_select_title"}),
        ("settings", {"hatch_autoplace_title"}),
        ("hunt", {"hunt_button"}),
        ("hunt-confirm", {"hunt_max_group_button", "hunt_confirm_button"}),
        ("mail", {"mail_collect_all_button", "mail_close_button"}),
        ("mail-reward", {"mail_reward_collect_button"}),
        ("mail-empty", {"mail_close_button"}),
        ("cave", {"hatch_cave_select_button", "hatch_cave_close_button"}),
        (
            "cave-select",
            {"hatch_select_title", "hatch_select_weakest_button", "hatch_select_choose_button"},
        ),
        (
            "parent-confirm",
            {"hatch_select_confirm_prompt", "hatch_confirm_yes", "hatch_confirm_no"},
        ),
    ],
)
def test_japanese_foreground_pages(page: str, expected: set[str]) -> None:
    assert expected <= types(GameUiDetector(), frame(page))


@pytest.mark.parametrize("page", ["incubator", "select", "settings", "nest"])
def test_page_recognition_does_not_use_its_title(page: str) -> None:
    image = frame(page).image.copy()
    x0, y0, x1, y1 = {
        "incubator": (100, 130, 775, 208),
        "select": (300, 273, 600, 324),
        "settings": (370, 470, 530, 515),
        "nest": (350, 240, 540, 283),
    }[page]
    image[y0:y1, x0:x1] = 240
    assert types(GameUiDetector(), Frame(image)) == types(GameUiDetector(), frame(page))


@pytest.mark.parametrize("page", ["nest", "settings", "select", "hunt-confirm", "incubator"])
def test_dimmed_background_page_is_not_actionable(page: str) -> None:
    assert GameUiDetector().detect(Frame((frame(page).image * 0.3).astype(np.uint8))) == []


@pytest.mark.parametrize("page", ["current", "map"])
def test_map_art_does_not_imply_a_dialog(page: str) -> None:
    assert types(GameUiDetector(), frame(page)) <= {"map_exit_nest_button", "mailbox_button"}


def test_dropdown_learns_translated_all_and_verifies_header() -> None:
    detector = GameUiDetector()
    assert "hatch_tag_hdr_all" not in types(detector, frame("nest"))
    options = types(detector, frame("nest-tags"))
    assert {f"hatch_tag_{role}" for role in ("all", "mass", "top", "hp", "attack")} <= options
    assert "hatch_tag_hdr_all" not in options
    assert "hatch_tag_hdr_all" in types(detector, frame("nest"))
    # The same localized label is used by the foreground parent selector.
    assert "hatch_tag_hdr_all" in types(detector, frame("select"))
    detector.on_app_restart()
    assert "hatch_tag_hdr_all" not in types(detector, frame("nest"))


def test_wrapped_japanese_sort_header_is_verified_from_menu() -> None:
    detector = GameUiDetector()
    found = types(detector, frame("settings-sort"))
    assert {
        "hatch_place_sort_best",
        "hatch_place_sort_level",
        "hatch_place_sort_attack",
        "hatch_place_sort_hp",
    } <= found
    assert "hatch_place_hdr_best" not in found
    assert "hatch_place_hdr_best" in types(detector, frame("settings"))


def test_english_wrapped_header_keeps_a_common_font_scale() -> None:
    detector = GameUiDetector()
    menu = Frame(cv2.imread(str(FIXTURES / "en-settings-sort.jpg")))
    header = Frame(cv2.imread(str(FIXTURES / "en-settings.jpg")))
    assert "hatch_place_hdr_best" not in types(detector, header)
    assert "hatch_place_sort_best" in types(detector, menu)
    found = detector.detect_types(header, {"hatch_place_hdr_best"})
    assert [(item.type, item.x, item.y) for item in found] == [("hatch_place_hdr_best", 450, 577)]


def test_english_cave_result_claim_uses_art_and_control_state() -> None:
    image = cv2.imread(str(FIXTURES / "en-cave-result.jpg"))
    detector = GameUiDetector()
    found = detector.detect_types(Frame(image), {"hatch_claim_button"})
    assert [(item.x, item.y) for item in found] == [(450, 1170)]
    # Erase LOSE and CLAIM; the cave, population and bone icons still prove
    # which screen this is. A disabled claim must remain inactionable.
    image[380:445, 350:550] = 240
    image[1140:1205, 390:520] = (220, 220, 130)
    assert "hatch_claim_button" in types(detector, Frame(image))
    image[1110:1240, 330:570] = 150
    assert "hatch_claim_button" not in types(detector, Frame(image))


def test_english_ticket_dialog_proves_both_buttons_without_reading_no() -> None:
    image = cv2.imread(str(FIXTURES / "en-ticket-confirm.jpg"))
    detector = GameUiDetector()
    image[831:866, 493:577] = (110, 120, 255)
    found = detector.detect_types(Frame(image), {"hatch_confirm_yes", "hatch_confirm_no"})
    assert {item.type for item in found} == {"hatch_confirm_yes", "hatch_confirm_no"}
    # The ticket art is essential evidence; button colours alone do not prove
    # that this confirmation spends a cooldown ticket.
    image[825:878, 303:353] = (210, 175, 95)
    assert detector.detect_types(Frame(image), {"hatch_confirm_yes", "hatch_confirm_no"}) == []


def test_custom_tag_names_keep_the_explicit_ocr_mapping() -> None:
    detector = GameUiDetector(custom_tag_roles={"attack"})
    found = types(detector, frame("nest-tags"))
    assert "hatch_tag_attack" not in found
    assert "hatch_tag_hp" in found


def test_incomplete_menu_does_not_assign_options_or_learn_selection() -> None:
    image = frame("nest-tags").image.copy()
    image[365:410, 128:296] = 50
    detector = GameUiDetector()
    assert not any(kind.startswith("hatch_tag_") for kind in types(detector, Frame(image)))
    assert "hatch_tag_hdr_all" not in types(detector, frame("nest"))


def test_scoped_verification_and_resolution_mapping() -> None:
    detector = CompositeDetector(GameUiDetector(), reference_size=(900, 1600))
    source = frame("hunt-confirm").image
    scaled = Frame(cv2.resize(source, (1080, 1920)))
    found = detector.detect_types(scaled, {"hunt_confirm_button"})
    assert len(found) == 1
    assert found[0].type == "hunt_confirm_button"
    assert (found[0].x, found[0].y) == (540, 1692)


@pytest.mark.parametrize("width", [450, 900])
def test_hunt_destination_continues_into_the_collect_map(width: int) -> None:
    from dino_bot.application import _hunt_destination_transitions
    from dino_bot.planning import HuntPlanner
    from dino_bot.verification import TargetChangedVerifier

    image = cv2.imread(str(FIXTURES / "zh-hunt-destination.jpg"))
    source = Frame(cv2.resize(image, (width, round(width * 1600 / 900))))
    detector = CompositeDetector(
        OpenCvDetector(ROOT / "assets/manifest.json"),
        GameUiDetector(),
        reference_size=(900, 1600),
    )
    planner = HuntPlanner(("forest_recenter_button", "dinosaur"))
    verifier = TargetChangedVerifier(
        success_transitions=_hunt_destination_transitions(
            {"forest_recenter_button": ("map_exit_nest_button",)}
        ),
        success_requires_target_absence=("forest_recenter_button",),
    )
    forest = planner.choose(source, [Detection("forest_recenter_button", 840, 1295, 1)])
    assert forest is not None and forest.type == "forest_recenter_button"

    forest_successors = detector.detect_types(
        source, verifier.relevant_detection_types(forest.type)
    )
    assert verifier.verify(source, source, forest, [], forest_successors).success

    found = detector.detect_types(source, planner.full_detection_types())
    assert {item.type for item in found} == {"hunt_destination_close", "hunt_destination_enter"}
    enter = planner.choose(source, found)
    assert enter is not None and enter.type == "hunt_destination_enter"
    assert (enter.x, enter.y) == (round(634 * width / 900), round(686 * width / 900))
    assert not verifier.verify(source, source, enter, found, found).success

    hunt_map = Frame(cv2.imread(str(FIXTURES / "en-hunt-map.jpg")))
    entered = detector.detect_types(hunt_map, verifier.relevant_detection_types(enter.type))
    assert verifier.verify(source, hunt_map, enter, found, entered).success
    assert next(item for item in entered if item.type == "map_exit_nest_button").y == 1295


@pytest.mark.parametrize("width", [450, 900])
@pytest.mark.parametrize("campaign_progress", [(True, True), (False, True)])
def test_hunting_keeps_working_when_campaign_entry_disappears(
    width: int, campaign_progress: tuple[bool, bool],
) -> None:
    from dino_bot.application import _hunt_destination_transitions
    from dino_bot.planning import HuntPlanner
    from dino_bot.verification import TargetChangedVerifier

    height = round(width * 1600 / 900)
    home = Frame(np.full((height, width, 3), 240, dtype=np.uint8))
    hunt_map = Frame(cv2.resize(
        cv2.imread(str(FIXTURES / "en-hunt-map.jpg")), (width, height)
    ))
    menu = Frame(cv2.resize(
        cv2.imread(str(FIXTURES / "zh-hunt-destination.jpg")), (width, height)
    ))
    detector = GameUiDetector()
    planner = HuntPlanner(
        ("forest_recenter_button", "map_exit_nest_button", "hunt_confirm_button", "dinosaur"),
        recenter_every=1,
        map_settle_frames=1,
        safe_margin=0,
        anchor_exclusion_radius=0,
    )
    verifier = TargetChangedVerifier(
        success_transitions=_hunt_destination_transitions(
            {"forest_recenter_button": ("map_exit_nest_button",)}
        ),
        success_requires_target_absence=("forest_recenter_button",),
    )

    def control(kind: str, x: int, y: int) -> Detection:
        return Detection(kind, round(x * width / 900), round(y * width / 900), 1)

    forest = control("forest_recenter_button", 841, 1295)
    anchor = control("map_center_egg", 450, 800)
    exit_button = control("map_exit_nest_button", 841, 1295)
    dinosaur = control("dinosaur", 500, 820)
    entered_menus = 0
    for cleared in campaign_progress:
        target = planner.choose(home, [forest])
        assert target is not None and target.type == "forest_recenter_button"
        next_screen = hunt_map if cleared else menu
        found = detector.detect_types(next_screen, verifier.relevant_detection_types(target.type))
        assert verifier.verify(home, next_screen, target, [forest], found).success
        planner.on_action_success(target.type)

        if cleared:
            assert {item.type for item in found} == {"map_exit_nest_button"}
        else:
            found = detector.detect_types(menu, planner.full_detection_types())
            target = planner.choose(menu, found)
            assert target is not None and target.type == "hunt_destination_enter"
            successors = detector.detect_types(
                hunt_map, verifier.relevant_detection_types(target.type)
            )
            assert verifier.verify(menu, hunt_map, target, found, successors).success
            planner.on_action_success(target.type)
            entered_menus += 1

        for _ in range(4):
            target = planner.choose(hunt_map, [anchor, exit_button, dinosaur])
            if target is not None:
                break
        assert target is not None and target.type == "dinosaur"
        planner.on_action_success(target.type)
        target = planner.choose(hunt_map, [control("hunt_confirm_button", 451, 1412)])
        assert target is not None and target.type == "hunt_confirm_button"
        planner.on_action_success(target.type)

        for _ in range(4):
            target = planner.choose(hunt_map, [anchor, exit_button])
            if target is not None:
                break
        assert target is not None and target.type == "map_exit_nest_button"
        planner.on_action_success(target.type)

    assert entered_menus == campaign_progress.count(False)


def test_hunt_destination_requires_an_enabled_hunting_button() -> None:
    from dino_bot.planning import HuntPlanner

    image = cv2.imread(str(FIXTURES / "zh-hunt-destination.jpg"))
    image[670:704, 575:604] = 140
    source = Frame(image)
    found = GameUiDetector().detect(source)

    assert {item.type for item in found} == {"hunt_destination_close"}
    assert HuntPlanner(("dinosaur",)).choose(source, found) is None
    assert GameUiDetector().detect(Frame((image * 0.4).astype(np.uint8))) == []


def test_home_recovery_uses_the_destination_menu_for_its_forest_round_trip() -> None:
    from dino_bot.full_hatch import (
        RECOVERY_DETECTION_TYPES,
        RECOVERY_FOREST,
        HatchHomeRecoveryPlanner,
    )

    source = Frame(cv2.imread(str(FIXTURES / "zh-hunt-destination.jpg")))
    found = GameUiDetector().detect_types(source, RECOVERY_DETECTION_TYPES)
    recovery = HatchHomeRecoveryPlanner()
    target = recovery.choose(source, found)
    assert target is not None and target.type == "hunt_destination_close"

    recovery.on_action_success(RECOVERY_FOREST)
    target = recovery.choose(source, found)
    assert target is not None and target.type == "hunt_destination_enter"


def test_foreground_selection_hides_legacy_background_templates() -> None:
    class BackgroundDetector:
        def detect(self, frame):
            return [
                Detection("hatch_nest_title", 450, 260, 1),
                Detection("hatch_label", 270, 436, 1),
                Detection("map_exit_nest_button", 840, 1300, 1),
            ]

    detector = CompositeDetector(BackgroundDetector(), GameUiDetector())
    assert types(detector, frame("select")) == {"hatch_select_title"}
    assert "map_exit_nest_button" in types(detector, frame("current"))


def test_population_readout_survives_translated_title_and_card_shift() -> None:
    image = frame("population").image.copy()
    image[325:375, 325:572] = 255
    shifted = np.zeros_like(image)
    shifted[35:] = image[:-35]
    region = locate_panel_capacity(shifted, np.zeros((3, 3), np.uint8))
    assert region == (370, 425, 530, 470)
    read = probe_dino_count(
        shifted, DigitReader(ROOT / "assets/hatch/digits"), capacity_region=region
    )
    assert read.fraction == (237, 350)


def test_capacity_preflight_closes_an_incubator_before_opening_population() -> None:
    from dino_bot.full_hatch import PanelCapacityPlanner

    planner = PanelCapacityPlanner(DigitReader(ROOT / "assets/hatch/digits"), threshold=330)
    source = frame("incubator")
    detector = GameUiDetector()
    detections = detector.detect_types(source, planner.planning_detection_types())
    target = planner.choose(source, detections)
    assert target.type == "hatch_close_button"
    assert (target.x, target.y) == (800, 1420)


def test_capacity_preflight_clears_available_filter_before_trusting_count() -> None:
    from dino_bot.full_hatch import PanelCapacityPlanner

    planner = PanelCapacityPlanner(DigitReader(ROOT / "assets/hatch/digits"), threshold=330)
    source = frame("population")
    detector = GameUiDetector()
    detections = detector.detect_types(source, planner.planning_detection_types())
    target = planner.choose(source, detections)
    assert target.type == "hatch_my_dino_clear_available"
    assert planner.last_capacity is None
    # After the actual checkbox ink disappears, this state target disappears
    # too; emitting a click alone never marks the filter as cleared.
    source.image[399:417, 184:204] = 255
    detections = detector.detect_types(source, planner.planning_detection_types())
    assert "hatch_my_dino_clear_available" not in {item.type for item in detections}
    assert planner.choose(source, detections).type == "hatch_my_dino_close"


def test_english_dinosaur_detail_is_dismissed_without_legacy_prompt_misread() -> None:
    from dino_bot.full_hatch import HatchHomeRecoveryPlanner

    source = Frame(cv2.imread(str(FIXTURES / "en-dinosaur-detail.jpg")))
    detector = GameUiDetector()
    detections = detector.detect(source)
    assert {item.type for item in detections} == {"hatch_dinosaur_detail"}
    planner = HatchHomeRecoveryPlanner()
    target = planner.choose(source, detections)
    assert target.type == "hatch_recovery_dinosaur_detail_dismiss"
    assert (target.x, target.y) == (50, 800)


def test_english_hunt_map_home_icon_does_not_need_the_old_count_badge() -> None:
    from dino_bot.full_hatch import RECOVERY_DETECTION_TYPES, HatchHomeRecoveryPlanner

    source = Frame(cv2.imread(str(FIXTURES / "en-hunt-map.jpg")))
    detector = GameUiDetector()
    detections = detector.detect_types(source, RECOVERY_DETECTION_TYPES)
    assert "map_exit_nest_button" in {item.type for item in detections}
    target = HatchHomeRecoveryPlanner().choose(source, detections)
    assert target.type == "hatch_recovery_map_exit"
    # Map HUD evidence must not discard dynamically detected dinosaurs.
    dinosaur = Detection("dinosaur", 450, 700, 1)
    assert dinosaur in detector.filter_detections([*detections, dinosaur])


def test_empty_incubator_water_is_not_a_home_hud_button() -> None:
    from dino_bot.full_hatch import _egg_pile_safe_tap
    from dino_bot.hatch import pile_action_button

    # Preserve the thin cyan base strip: JPEG quantization changes its HSV.
    source = Frame(cv2.imread(str(FIXTURES / "en-home-empty-incubator.png")))
    assert pile_action_button(source) is None
    point = _egg_pile_safe_tap(source)
    assert point is not None
    assert 380 <= point[0] <= 520 and 1199 <= point[1] <= 1259


@pytest.mark.parametrize(
    "page", ["incubator-v3-empty", "incubator-v3-ready", "incubator-v3-permanent-bar-boost-ready"]
)
def test_chinese_incubators_share_the_same_layout(page: str) -> None:
    image = cv2.imread(str(ROOT / f"tests/fixtures/hatch/{page}.jpg"))
    assert "hatch_incubator_title" in types(GameUiDetector(), Frame(image))


@pytest.mark.parametrize("width", [450, 900])
@pytest.mark.parametrize(
    ("headroom", "expected"), [(8, "hatch_label"), (9, "hatch_all_button")]
)
def test_population_headroom_controls_hatching_through_the_ui_pipeline(
    width: int, headroom: int, expected: str,
) -> None:
    from dino_bot.full_hatch import FullHatchPlanner

    image = cv2.imread(str(ROOT / "tests/fixtures/hatch/incubator-v3-ready.jpg"))
    source = Frame(cv2.resize(image, (width, round(width * 1600 / 900))))
    detector = CompositeDetector(
        OpenCvDetector(ROOT / "assets/hatch/manifest.json"),
        GameUiDetector(),
        reference_size=(900, 1600),
    )
    planner = FullHatchPlanner(
        DigitReader(ROOT / "assets/hatch/digits"),
        egg_pile_point=(450, 1330), enabled_stages=("hatch",),
    )
    planner._capacity_checked = True
    planner._cave_population = planner.cull_threshold - headroom
    found = detector.detect_types(source, planner.planning_detection_types())

    target = planner.choose(source, found)

    assert target is not None and target.type == expected


def _ready_ticket_panel(maxed: bool) -> np.ndarray:
    ready = cv2.imread(
        str(ROOT / "tests/fixtures/hatch/incubator-v3-permanent-bar-boost-ready.jpg")
    )
    if not maxed:
        return ready
    image = cv2.imread(str(ROOT / "tests/fixtures/hatch/incubator-v3-empty.jpg"))
    # Reproduce S9's maxed layout with the real ready ticket bar. The maxed
    # fixture was captured while its boost was running, 55px above S16's row.
    image[1258:1360, 245:660] = ready[1313:1415, 245:660]
    return image


@pytest.mark.parametrize("maxed", [False, True])
@pytest.mark.parametrize("erase_label", [False, True])
@pytest.mark.parametrize("width", [450, 900])
def test_ticket_boost_survives_the_pipeline_in_both_layouts(maxed, erase_label, width) -> None:
    from dino_bot.full_hatch import HATCH_BOOST_READY, _hatch_boost_button

    image = _ready_ticket_panel(maxed)
    y = 1302 if maxed else 1357
    if erase_label:
        image[y - 18 : y + 18, 395:565] = image[y, 380]
    source = Frame(cv2.resize(image, (width, round(width * 1600 / 900))))
    detector = CompositeDetector(
        OpenCvDetector(ROOT / "assets/hatch/manifest.json"),
        GameUiDetector(),
        reference_size=(900, 1600),
    )
    found = detector.detect_types(source, {HATCH_BOOST_READY})
    point = _hatch_boost_button(source, found)
    assert point is not None
    assert abs(point[0] - 480 * width / 900) <= 1
    assert abs(point[1] - y * width / 900) <= 1


@pytest.mark.parametrize("page", ["incubator-v3-empty", "incubator-v3-ready"])
def test_running_ticket_cannot_leak_back_from_a_legacy_match(page) -> None:
    from dino_bot.full_hatch import HATCH_BOOST_READY

    class LegacyDetector:
        def detect(self, frame):
            return [Detection(HATCH_BOOST_READY, 480, 1302, 1)]

    source = Frame(cv2.imread(str(ROOT / f"tests/fixtures/hatch/{page}.jpg")))
    detector = CompositeDetector(LegacyDetector(), GameUiDetector())
    assert HATCH_BOOST_READY not in types(detector, source)


def test_orange_permanent_upgrade_is_never_a_ticket_boost() -> None:
    from dino_bot.full_hatch import HATCH_BOOST_READY

    image = _ready_ticket_panel(False)
    # Keep the real orange purchase bar occupying the upper candidate row;
    # remove the actual ticket bar underneath it.
    image[1310:1415, 245:660] = 245
    assert HATCH_BOOST_READY not in types(GameUiDetector(), Frame(image))


def test_manual_boost_countdown_aligns_schedule_without_spending_stock(tmp_path) -> None:
    from dino_bot.full_hatch import FullHatchPlanner
    from dino_bot.hatch_inventory import HatchBoostInventoryStore

    source = Frame(cv2.imread(str(ROOT / "tests/fixtures/hatch/incubator-v3-empty.jpg")))
    inventory = HatchBoostInventoryStore(tmp_path / "stats.sqlite3", clock=lambda: 10_000)
    inventory.set_enabled(True)
    planner = FullHatchPlanner(
        DigitReader(ROOT / "assets/hatch/digits"),
        egg_pile_point=(450, 1330), boost_inventory=inventory,
    )
    assert not planner._sync_boost_from_screen(source, GameUiDetector().detect(source))
    assert inventory.ready_delay_seconds() == 406  # captured gray bar reads 00:06:46
    assert inventory.snapshot().remaining == 100
    assert inventory.snapshot().used_total == 0


@pytest.mark.parametrize("width", [450, 900])
@pytest.mark.parametrize("translated_layout", [False, True])
def test_result_claim_uses_panel_art_and_button_row(width, translated_layout) -> None:
    image = cv2.imread(str(ROOT / "tests/fixtures/hatch/hatch-all-result.jpg"))
    if translated_layout:
        # Exercise localization reflow without inventing Japanese text: erase
        # captions, move the count icon independently, and widen Claim All.
        icon = image[307:357, 347:393].copy()
        image[285:368, 180:710] = 255
        image[317:367, 285:331] = icon
        image[1200:1300, 160:738] = 255
        for a, b, color in (
            ((170, 1210), (315, 1290), (200, 170, 90)),
            ((345, 1210), (490, 1290), (100, 110, 235)),
            ((520, 1210), (730, 1290), (70, 190, 255)),
        ):
            cv2.rectangle(image, a, b, color, -1)
    source = Frame(cv2.resize(image, (width, round(width * 1600 / 900))))
    detector = CompositeDetector(GameUiDetector(), reference_size=(900, 1600))
    found = detector.detect_types(source, {"hatch_result_title", "hatch_claim_all_button"})
    assert {item.type for item in found} == {"hatch_result_title", "hatch_claim_all_button"}
    claim = next(item for item in found if item.type == "hatch_claim_all_button")
    expected_x = 625 if translated_layout else 647
    assert abs(claim.x - expected_x * width / 900) <= 1
    assert abs(claim.y - 1250 * width / 900) <= 1


@pytest.mark.parametrize("width", [450, 900])
def test_real_japanese_result_claims_nine_with_expel_disabled(width) -> None:
    from dino_bot.hatch import CLAIM_ALL_BUTTON, HatchPlanner

    image = cv2.imread(str(FIXTURES / "ja-hatch-result-disabled-expel.png"))
    source = Frame(cv2.resize(image, (width, round(width * 1600 / 900))))
    detector = CompositeDetector(
        OpenCvDetector(ROOT / "assets/hatch/manifest.json"),
        GameUiDetector(), reference_size=(900, 1600),
    )
    found = detector.detect_types(source, {"hatch_result_title", CLAIM_ALL_BUTTON})
    planner = HatchPlanner(
        egg_pile_point=(450, 1330), reader=DigitReader(ROOT / "assets/hatch/digits")
    )
    target = planner.choose(source, found)
    assert target is not None and target.type == CLAIM_ALL_BUTTON
    assert abs(target.x - 647 * width / 900) <= 1
    assert abs(target.y - 1250 * width / 900) <= 1
    planner.on_action_success(CLAIM_ALL_BUTTON)
    assert planner.hatched == 9


@pytest.mark.parametrize("invalid", ["disabled", "missing_select", "dimmed", "wrong_page"])
def test_result_claim_requires_an_unobscured_proven_panel_and_complete_row(invalid) -> None:
    image = cv2.imread(str(ROOT / "tests/fixtures/hatch/hatch-all-result.jpg"))
    if invalid == "disabled":
        image[1200:1300, 555:738] = 150
    elif invalid == "missing_select":
        image[1200:1300, 160:342] = 255
    elif invalid == "dimmed":
        image = (image * 0.3).astype(np.uint8)
    else:
        image[175:235, 120:180] = 255
    assert "hatch_claim_all_button" not in types(GameUiDetector(), Frame(image))


@pytest.mark.parametrize("dimmed", [False, True])
def test_japanese_disabled_expel_does_not_bypass_claim_state(dimmed) -> None:
    image = cv2.imread(str(FIXTURES / "ja-hatch-result-disabled-expel.png"))
    if dimmed:
        image = (image * 0.3).astype(np.uint8)
    else:
        image[1200:1300, 555:738] = 150
    assert "hatch_claim_all_button" not in types(GameUiDetector(), Frame(image))


def test_existing_template_pipeline_and_ui_detector_work_together() -> None:
    detector = CompositeDetector(
        OpenCvDetector(ROOT / "assets/hatch/manifest.json"),
        GameUiDetector(),
        reference_size=(900, 1600),
    )
    found = detector.detect_types(frame("incubator"), {"hatch_incubator_title"})
    assert [item.type for item in found] == ["hatch_incubator_title"]


@pytest.mark.parametrize(
    "page",
    [
        "shop-cooldown-x2",
        "shop-permanent-egg-speed",
        "hatch-all-cutscene",
        "incubator-gold-ticket-confirm-v3",
    ],
)
def test_other_panels_never_become_an_actionable_incubator(page: str) -> None:
    image = cv2.imread(str(ROOT / f"tests/fixtures/hatch/{page}.jpg"))
    assert "hatch_incubator_title" not in types(GameUiDetector(), Frame(image))


def test_disabled_cave_battle_is_not_a_target() -> None:
    assert "hatch_cave_continuous_button" not in types(GameUiDetector(), frame("cave"))


def test_disabled_controls_cannot_leak_back_from_text_templates() -> None:
    class LegacyDetector:
        def detect(self, frame):
            return [Detection("hatch_cave_continuous_button", 560, 1302, 1)]

    detector = CompositeDetector(LegacyDetector(), GameUiDetector())
    assert "hatch_cave_continuous_button" not in types(detector, frame("cave"))


def test_unknown_yes_no_dialog_does_not_grant_confirmation() -> None:
    image = np.full((1600, 900, 3), 30, np.uint8)
    cv2.rectangle(image, (240, 645), (660, 940), (255, 255, 255), -1)
    cv2.rectangle(image, (290, 810), (440, 880), (220, 220, 130), -1)
    cv2.rectangle(image, (460, 810), (610, 880), (110, 120, 255), -1)
    assert GameUiDetector().detect(Frame(image)) == []


def test_known_autoplace_prompt_locates_buttons_without_translated_labels() -> None:
    image = np.full((1600, 900, 3), 20, np.uint8)
    cv2.rectangle(image, (240, 600), (660, 985), (245, 245, 245), -1)
    cv2.rectangle(image, (330, 675), (430, 695), (70, 115, 235), -1)
    cv2.rectangle(image, (290, 853), (446, 934), (220, 220, 130), -1)
    cv2.rectangle(image, (460, 853), (612, 934), (110, 120, 255), -1)
    detector = CompositeDetector(GameUiDetector(), reference_size=(900, 1600))
    found = detector.detect_types(Frame(image), {"hatch_confirm_yes", "hatch_confirm_no"})
    assert {item.type for item in found} == {"hatch_confirm_yes", "hatch_confirm_no"}
    assert next(item.x for item in found if item.type == "hatch_confirm_yes") < 450
    image[853:935, 460:613] = 245
    assert detector.detect_types(Frame(image), {"hatch_confirm_yes"}) == []


def test_mail_collection_verifies_reward_then_empty_mailbox() -> None:
    from dino_bot.targeting import detection_target
    from dino_bot.verification import TargetChangedVerifier

    detector = GameUiDetector()
    before, reward, after = frame("mail"), frame("mail-reward"), frame("mail-empty")
    first, second, third = (detector.detect(image) for image in (before, reward, after))
    verifier = TargetChangedVerifier(
        success_transitions={
            "mail_collect_all_button": ("mail_reward_collect_button",),
            "mail_reward_collect_button": ("mail_close_button",),
        }
    )
    collect = next(item for item in first if item.type == "mail_collect_all_button")
    claim = next(item for item in second if item.type == "mail_reward_collect_button")
    assert verifier.verify(before, reward, detection_target(collect), first, second).success
    assert verifier.verify(reward, after, detection_target(claim), second, third).success
    assert "mail_collect_all_button" not in {item.type for item in third}
