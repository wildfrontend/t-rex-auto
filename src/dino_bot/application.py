"""Composition root for the bot features (hunt and hatch)."""

from __future__ import annotations

import logging

from . import attack_replacement as attack_replacement_feature
from . import full_hatch as full_hatch_feature
from . import hatch as hatch_feature
from . import nest_filter as nest_filter_feature
from . import parent_open as parent_open_feature
from . import select_sort as select_sort_feature
from .actions import AdbActionDriver, AdbClient
from .attack_replacement import AttackReplacementTestPlanner
from .capture import AdbScreencapCapture, MssEmulatorCapture
from .config import AppConfig
from .detection import (
    CompositeDetector,
    HuntCapacityDetector,
    HuntTeamAvailabilityDetector,
    OpenCvDetector,
    StartupAutoBattleDialogDetector,
    StartupGrowthResultDetector,
    StartupLayoutGuard,
    StartupOfferDismissDetector,
    TargetTooStrongDetector,
)
from .digits import DigitReader
from .engine import BotContext, BotEngine
from .events import EventLog, JsonlEventLog, NullEventLog
from .full_hatch import FullHatchPlanner, set_home_base_template
from .hatch import HatchPlanner
from .hatch_hunt import HatchHuntPlanner
from .hatch_inventory import HatchBoostInventoryStore
from .logging import configure_logging
from .models import ActionKind
from .modes import create_mode
from .nest_filter import NestTagFilterTestPlanner
from .nests import HP_RULE
from .parent_open import ParentOpenTestPlanner
from .planning import HuntPlanner
from .recovery import AdbAppRestarter, BlackScreenRecovery, HuntProgressWatchdog
from .select_sort import SelectSortTestPlanner
from .stalls import (
    CapacitySnapshotWriter,
    DinosaurFailureSnapshotWriter,
    EggPileSnapshotWriter,
    HomeRecoverySnapshotWriter,
    ParentStatsSnapshotWriter,
    StallSnapshotWriter,
)
from .tag_labels import TagLabelOcrDetector, custom_tag_names, ocr_available
from .timer_hatch import TimerHatchPlanner
from .ui_layout import GameUiDetector, HUNT_DESTINATION_CLOSE, HUNT_DESTINATION_ENTER
from .verification import TargetChangedVerifier


def create_engine(
    config: AppConfig,
    *,
    verbose: bool = False,
    feature: str = "hunt",
) -> BotEngine:
    if feature.startswith("hatch-stage-"):
        return _create_hatch_engine(
            config,
            verbose=verbose,
            full=True,
            standalone_stage=feature.removeprefix("hatch-stage-"),
        )
    if feature == "hatch":
        return _create_hatch_engine(config, verbose=verbose)
    if feature == "hatch-full":
        return _create_hatch_engine(config, verbose=verbose, full=True)
    if feature == "hatch-hunt":
        return _create_hatch_engine(
            config,
            verbose=verbose,
            full=True,
            hunt_during_cooldown=True,
        )
    if feature == "custom-workflow":
        return _create_hatch_engine(
            config,
            verbose=verbose,
            full=True,
            # Hunting is now an opt-in stage like any other. Unchecking it
            # yields a hatch-only cycle, so the hunt planner, its detectors and
            # its progress watchdog must all stay out of the engine.
            hunt_during_cooldown="hunt" in config.workflow.custom_stages,
            enabled_stages=tuple(
                stage for stage in config.workflow.custom_stages if stage != "hunt"
            ),
        )
    if feature == "hatch-filter-test":
        return _create_hatch_engine(config, verbose=verbose, filter_test=True)
    if feature == "hatch-sort-test":
        return _create_hatch_engine(config, verbose=verbose, sort_test=True)
    if feature == "hatch-parent-test":
        return _create_hatch_engine(config, verbose=verbose, parent_test=True)
    if feature == "hatch-attack-test":
        return _create_hatch_engine(config, verbose=verbose, attack_test=True)
    if feature == "hatch-hp-test":
        return _create_hatch_engine(config, verbose=verbose, hp_test=True)
    if feature != "hunt":
        raise ValueError(f"unknown feature: {feature}")
    return _create_hunt_engine(config, verbose=verbose)


def _create_hunt_engine(config: AppConfig, *, verbose: bool = False) -> BotEngine:
    logger = configure_logging(
        config.logs_dir,
        verbose=verbose,
        max_bytes=config.log_max_bytes,
        backup_count=config.log_backup_count,
    )
    logger.info(
        "Timing | poll=%dms | click=%dms | dinosaur=%dms | hunt=%dms"
        " | confirm=%dms | idle=%dms",
        config.transition_poll_interval,
        config.click_delay,
        config.post_action_delays.get("dinosaur", config.click_delay),
        config.post_action_delays.get("hunt_button", config.click_delay),
        config.post_action_delays.get("hunt_confirm_button", config.click_delay),
        config.idle_delay,
    )
    adb = AdbClient(config.adb)
    device = adb.ensure_ready()
    logger.info("ADB | device=%s | %s", device.serial, device.description)

    if config.capture.backend == "adb":
        capture = AdbScreencapCapture(adb)
    else:
        capture = MssEmulatorCapture(
            config.capture.window_titles,
            process_names=config.capture.process_names,
            viewport=config.capture.viewport,
            auto_viewport=config.capture.auto_viewport,
            chrome_insets=config.capture.chrome_insets,
        )

    open_cv_detector = OpenCvDetector(
        config.detector.manifest,
        default_threshold=config.detector.default_threshold,
        nms_iou=config.detector.nms_iou,
    )
    if open_cv_detector.asset_count == 0:
        logger.warning("Detector has no assets; bot will observe but cannot choose targets")
    detector = CompositeDetector(
        open_cv_detector,
        GameUiDetector(),
        HuntTeamAvailabilityDetector(),
        HuntCapacityDetector(),
        TargetTooStrongDetector(),
        StartupLayoutGuard(StartupGrowthResultDetector(), logger=logger),
        StartupLayoutGuard(StartupAutoBattleDialogDetector(), logger=logger),
        # Unguarded for the same reason as the hatch engine above: a timed
        # offer can dim the map long after startup has finished.
        StartupOfferDismissDetector(),
        reference_size=open_cv_detector.reference_size,
    )
    planner = _build_hunt_planner(config)
    # Probe the shell while the engine is being assembled.  `adb devices` can
    # still report `device` after an emulator has closed its shell transport;
    # discovering that here gives the bounded reconnect path a chance before
    # the first planned tap and keeps a dead transport out of the run loop.
    action = AdbActionDriver(adb, device_size=adb.display_size())
    verifier = TargetChangedVerifier(
        max_distance=config.verify.max_distance,
        pixel_change_threshold=config.verify.pixel_change_threshold,
        failure_types=config.verify.failure_types,
        failure_transitions=config.verify.failure_transitions,
        success_transitions=_hunt_destination_transitions(config.verify.success_transitions),
        black_mean_threshold=config.recovery.black_mean_threshold,
        success_requires_target_absence=(
            config.verify.success_requires_target_absence
        ),
    )
    observer = create_mode(
        config.mode,
        debug_dir=config.debug_dir,
        training_dir=config.training_dir,
        save_debug_image=config.save_debug_image or config.mode == "debug",
        training_fps=config.training.fps,
        training_max_images=config.training.max_images,
    )
    runtime_recovery = None
    hunt_progress_recovery = None
    if config.recovery.enabled:
        runtime_recovery = BlackScreenRecovery(
            AdbAppRestarter(
                adb,
                config.recovery.package,
                config.recovery.activity,
            ),
            logger,
            timeout_seconds=config.recovery.black_screen_timeout_seconds,
            mean_threshold=config.recovery.black_mean_threshold,
            cooldown_seconds=config.recovery.restart_cooldown_seconds,
            launch_wait_seconds=config.recovery.launch_wait_seconds,
            max_restarts_without_progress=config.recovery.max_restarts_without_progress,
        )
        hunt_progress_recovery = HuntProgressWatchdog(
            runtime_recovery,
            logger,
            timeout_seconds=config.recovery.no_hunt_progress_timeout_seconds,
            suspend_budget_seconds=(
                config.recovery.hunt_progress_suspend_budget_seconds
            ),
        )
    event_log: EventLog = (
        JsonlEventLog(
            config.logs_dir,
            max_bytes=config.event_log.max_bytes,
            backup_count=config.event_log.backup_count,
        )
        if config.event_log.enabled
        else NullEventLog()
    )
    stall_snapshots = (
        StallSnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled
        else None
    )
    dinosaur_failure_snapshots = (
        DinosaurFailureSnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled
        else None
    )
    context = BotContext(
        capture_provider=capture,
        detector=detector,
        planner=planner,
        action_driver=action,
        verifier=verifier,
        observer=observer,
        logger=logger,
        click_delay_ms=config.click_delay,
        post_action_delays_ms={
            HUNT_DESTINATION_ENTER: config.post_action_delays.get("forest_recenter_button", 4000),
            **config.post_action_delays,
        },
        target_action_kinds={
            target_type: ActionKind(action)
            for target_type, action in config.target_actions.items()
        },
        idle_delay_ms=config.idle_delay,
        transition_poll_interval_ms=config.transition_poll_interval,
        verification_minimum_checks=config.verify.minimum_checks,
        verify_retries=config.verify_retry,
        max_actions=config.max_actions,
        max_cycles=config.workflow.max_cycles,
        cycle_complete_targets=config.workflow.complete_on,
        runtime_recovery=runtime_recovery,
        hunt_progress_recovery=hunt_progress_recovery,
        stall_snapshots=stall_snapshots,
        dinosaur_failure_snapshots=dinosaur_failure_snapshots,
        event_log=event_log,
        action_failure_stage_threshold=(
            config.recovery.action_failure_stage_threshold
        ),
        action_failure_restart_threshold=(
            config.recovery.action_failure_restart_threshold
        ),
        max_restarts_without_progress=(
            config.recovery.max_restarts_without_progress
        ),
    )
    return BotEngine(context)


def _hunt_destination_transitions(
    transitions: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    forest = "forest_recenter_button"
    hunt_map = ("map_exit_nest_button", "map_center_egg")
    return {
        HUNT_DESTINATION_ENTER: hunt_map,
        HUNT_DESTINATION_CLOSE: (forest, hatch_feature.HOME_ANCHOR),
        **transitions,
        forest: (
            *transitions.get(forest, (*hunt_map, "mailbox_button", "dinosaur")),
            HUNT_DESTINATION_CLOSE,
        ),
    }


def _build_hunt_planner(config: AppConfig) -> HuntPlanner:
    return HuntPlanner(
        config.planner.target_types,
        config.planner.strategy,
        blocking_types=config.planner.blocking_types,
        deduplicate_types=config.planner.deduplicate_types,
        dedup_radius=config.planner.dedup_radius,
        history_file=config.planner.history_file,
        history_limit=config.planner.history_limit,
        recenter_every=config.planner.recenter_every,
        own_path_radius=config.planner.own_path_radius,
        anchor_exclusion_radius=config.planner.anchor_exclusion_radius,
        dinosaur_failure_cooldown_ms=config.planner.dinosaur_failure_cooldown_ms,
        dinosaur_failure_radius=config.planner.dinosaur_failure_radius,
        mail_after_hunts=config.planner.mail_after_hunts,
        mail_failure_limit=config.planner.mail_failure_limit,
        capacity_wait_seconds=config.planner.capacity_wait_seconds,
        ring_width=config.planner.ring_width,
        own_path_angle_degrees=config.planner.own_path_angle_degrees,
        stalled_recenter_seconds=config.planner.stalled_recenter_seconds,
        recenter_min_candidates=config.planner.recenter_min_candidates,
        empty_supply_recenter_frames=config.planner.empty_supply_recenter_frames,
        blind_idle_seconds=config.planner.blind_idle_seconds,
        mail_stage_timeout_seconds=config.planner.mail_stage_timeout_seconds,
        map_settle_frames=config.planner.map_settle_frames,
        map_settle_tolerance_px=config.planner.map_settle_tolerance_px,
        map_settle_max_frames=config.planner.map_settle_max_frames,
        max_center_distance_px=config.planner.max_center_distance_px,
        bottom_exclusion_px=config.planner.bottom_exclusion_px,
        exclusion_zones=config.planner.exclusion_zones,
        retry_exhausted_cooldown_ms=config.planner.retry_exhausted_cooldown_ms,
        suppression_radius=config.planner.suppression_radius,
        action_cooldowns_ms=config.planner.action_cooldowns_ms,
        stage_scoped_scan=config.planner.stage_scoped_scan,
        full_scan_interval_seconds=config.planner.full_scan_interval_seconds,
        full_scan_after_idle_cycles=config.planner.full_scan_after_idle_cycles,
    )


def _format_default_stages() -> str:
    """Name the stages the default hatch cycle really runs, in run order.

    Derived from the constant rather than spelled out, so a banner can never
    advertise a stage the planner has stopped running.
    """

    order = (*full_hatch_feature.SCREENING_STAGES, "collect", "cave")
    return ",".join(
        stage
        for stage in ("hatch", *order)
        if stage in full_hatch_feature.DEFAULT_FULL_HATCH_STAGES
    )


def _create_hatch_engine(
    config: AppConfig,
    *,
    verbose: bool = False,
    filter_test: bool = False,
    sort_test: bool = False,
    parent_test: bool = False,
    attack_test: bool = False,
    hp_test: bool = False,
    full: bool = False,
    hunt_during_cooldown: bool = False,
    standalone_stage: str | None = None,
    enabled_stages: tuple[str, ...] | None = None,
) -> BotEngine:
    """Wire the Auto Hatch feature onto the shared capture/act/verify core.

    Everything platform-shaped (ADB, capture, modes, black-screen recovery,
    event log, stall snapshots) is identical to hunt; only the detector
    manifest, the planner, and the verification vocabulary change.

    The hunt progress watchdog follows ``hunt_during_cooldown``. A pure hatch
    session must not have it - it counts confirmed hunts, and a session that
    never hunts would look permanently stalled and restart on a timer. But the
    combined modes do hunt, and without the watchdog they have no backstop at
    all: s9 met an undetected "max population" modal that swallowed the back
    key, exhausted the hatch recovery ladder, fell through to hunting, and sat
    blind for seven hours over 1078 stall snapshots with nothing left to rescue
    it. That backstop is what the blind-stall release was written to rely on.
    """

    logger = configure_logging(
        config.logs_dir,
        verbose=verbose,
        max_bytes=config.log_max_bytes,
        backup_count=config.log_backup_count,
    )
    hatch = config.hatch
    if standalone_stage is not None:
        logger.info(
            "Feature | hatch-stage | stage=%s | bounded preflight + run + return",
            standalone_stage,
        )
    elif enabled_stages is not None:
        logger.info(
            "Feature | custom-workflow | stages=%s | %s",
            ",".join(
                (*enabled_stages, "hunt") if hunt_during_cooldown else enabled_stages
            ),
            "cooldown cycle | handoff=30s"
            if hunt_during_cooldown
            else "low-power timer cycle | no hunting",
        )
    elif hunt_during_cooldown:
        logger.info(
            "Feature | hatch-hunt | full hatch + hunt during cooldown"
            " | stages=%s | handoff=30s | cull>%d",
            _format_default_stages(),
            hatch.cull_threshold,
        )
    elif full:
        logger.info(
            "Feature | hatch-full | stages=%s | cull>%d",
            _format_default_stages(),
            hatch.cull_threshold,
        )
    elif hp_test:
        logger.info("Feature | hatch-hp-test | primary-first HP upgrade | T11")
    elif attack_test:
        logger.info(
            "Feature | hatch-attack-test | primary-first upgrade | T10/T11"
        )
    elif parent_test:
        logger.info("Feature | hatch-parent-test | read parents + open left | safe T10 subset")
    elif sort_test:
        logger.info("Feature | hatch-sort-test | all tags + attack descending | safe T7")
    elif filter_test:
        logger.info("Feature | hatch-filter-test | target=攻擊特化 | safe T7 subset")
    else:
        logger.info(
            "Feature | hatch | rescan=%.0fs | egg_pile=(%.0f,%.0f)@%.0fw | scrolls<=%d",
            hatch.rescan_interval_seconds,
            hatch.egg_pile[0],
            hatch.egg_pile[1],
            hatch.reference_width,
            hatch.max_scrolls,
        )
    # A setting that quietly stops doing anything is how the 389-declines-390
    # decision stayed invisible for a week. Say it out loud instead.
    retired = sorted(
        stat
        for stat, guard in hatch.stat_upgrade_guards.items()
        if guard.has_delta_bounds
    )
    if retired:
        logger.warning(
            "Hatch guards | min_delta/max_delta no longer affect parent"
            " replacement | stats=%s | any increase now swaps;"
            " absolute bounds (min_value/max_value/multiple_of) still apply",
            ",".join(retired),
        )
    adb = AdbClient(config.adb)
    device = adb.ensure_ready()
    logger.info("ADB | device=%s | %s", device.serial, device.description)

    if config.capture.backend == "adb":
        capture = AdbScreencapCapture(adb)
    else:
        capture = MssEmulatorCapture(
            config.capture.window_titles,
            process_names=config.capture.process_names,
            viewport=config.capture.viewport,
            auto_viewport=config.capture.auto_viewport,
            chrome_insets=config.capture.chrome_insets,
        )

    # The starter-nest base is measured straight off the frame rather than
    # through the detector, so point it at this instance's own templates the
    # way every manifest-driven asset already resolves.
    set_home_base_template(
        hatch.manifest.parent / "templates" / "hatch-home-straw-base.png"
    )
    open_cv_detector = OpenCvDetector(
        hatch.manifest,
        default_threshold=config.detector.default_threshold,
        nms_iou=config.detector.nms_iou,
    )
    if open_cv_detector.asset_count == 0:
        logger.warning(
            "Hatch detector has no assets; capture templates into %s first",
            hatch.manifest,
        )
    tag_label_detectors = _tag_label_detectors(hatch.tag_names, logger)
    if hunt_during_cooldown or standalone_stage is not None:
        hunt_cv_detector = OpenCvDetector(
            config.detector.manifest,
            default_threshold=config.detector.default_threshold,
            nms_iou=config.detector.nms_iou,
        )
        detector = CompositeDetector(
            open_cv_detector,
            GameUiDetector(custom_tag_roles=set(custom_tag_names(hatch.tag_names))),
            *tag_label_detectors,
            hunt_cv_detector,
            HuntTeamAvailabilityDetector(),
            HuntCapacityDetector(),
            TargetTooStrongDetector(),
            StartupLayoutGuard(StartupGrowthResultDetector(), logger=logger),
            StartupLayoutGuard(StartupAutoBattleDialogDetector(), logger=logger),
            # Deliberately unguarded: StartupLayoutGuard mutes its detector
            # once a hunt completes, but timed offers appear mid-session -
            # the one that stalled S9 arrived while the run was underway.
            StartupOfferDismissDetector(),
            reference_size=open_cv_detector.reference_size,
        )
    else:
        detector = CompositeDetector(
            open_cv_detector,
            GameUiDetector(custom_tag_roles=set(custom_tag_names(hatch.tag_names))),
            *tag_label_detectors,
            reference_size=open_cv_detector.reference_size,
        )
    parent_stats_snapshots = (
        ParentStatsSnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled
        else None
    )
    egg_pile_snapshots = (
        EggPileSnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled
        else None
    )
    home_recovery_snapshots = (
        HomeRecoverySnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled
        else None
    )
    capacity_snapshots = (
        CapacitySnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled and full
        else None
    )
    if full:
        hatch_inventory = HatchBoostInventoryStore(
            config.root / "data" / "stats.sqlite3"
        )
        timer_only = enabled_stages is not None and not hunt_during_cooldown
        planner_type = TimerHatchPlanner if timer_only else FullHatchPlanner
        full_planner = planner_type(
            DigitReader(hatch.manifest.parent / "digits"),
            egg_pile_point=(hatch.egg_pile[0], hatch.egg_pile[1]),
            reference_width=hatch.reference_width,
            scroll_vector=hatch.scroll_vector,
            scroll_duration_ms=hatch.scroll_duration_ms,
            max_scrolls=hatch.max_scrolls,
            rescan_interval_seconds=hatch.rescan_interval_seconds,
            stat_upgrade_guards=hatch.stat_upgrade_guards,
            allow_extreme_specialization_parent=hatch.allow_extreme_specialization_parent,
            auto_place_specializations=hatch.auto_place_specializations,
            hatch_timing=hatch.hatch_timing,
            hatch_min_interval_seconds=hatch.hatch_min_interval_seconds,
            expel_below_hp=hatch.expel_below_hp,
            expel_below_attack=hatch.expel_below_attack,
            expel_dry_run=hatch.expel_dry_run,
            minimum_consistent_stat_reads=hatch.stat_consistent_reads,
            stat_read_retries=hatch.stat_read_retries,
            boost_inventory=hatch_inventory,
            require_home_anchor=hatch.require_home_anchor,
            home_failure_limit=hatch.home_failure_limit,
            home_backoff_seconds=hatch.home_backoff_seconds,
            capacity_limit=hatch.capacity_limit,
            cull_threshold=hatch.cull_threshold,
            screening_growth_interval=hatch.screening_growth_interval,
            cave_safe_margin=80,
            cave_bottom_exclusion_px=config.planner.bottom_exclusion_px,
            recovery_timeout_seconds=hatch.recovery_timeout_seconds,
            capacity_read_retries=hatch.capacity_read_retries,
            cave_recenter_checks=hatch.cave_recenter_checks,
            capacity_snapshots=capacity_snapshots,
            parent_stats_snapshots=parent_stats_snapshots,
            egg_pile_snapshots=egg_pile_snapshots,
            home_recovery_snapshots=home_recovery_snapshots,
            stage_scoped_scan=config.planner.stage_scoped_scan,
            standalone_stage=standalone_stage,
            enabled_stages=enabled_stages,
            **(
                {"collect_max_interval_seconds": hatch.collect_max_interval_seconds}
                if timer_only else {}
            ),
            logger=logger,
        )
        planner = (
            HatchHuntPlanner(
                full_planner,
                _build_hunt_planner(config),
                handoff_seconds=30,
                collect_max_interval_seconds=hatch.collect_max_interval_seconds,
                logger=logger,
            )
            if hunt_during_cooldown
            else full_planner
        )
    elif hp_test:
        planner = AttackReplacementTestPlanner(
            DigitReader(hatch.manifest.parent / "digits"),
            reference_width=hatch.reference_width,
            rule=HP_RULE,
            stat_guards=hatch.stat_upgrade_guards,
            allow_extreme_specialization_parent=hatch.allow_extreme_specialization_parent,
            minimum_consistent_stat_reads=hatch.stat_consistent_reads,
            stat_read_retries=hatch.stat_read_retries,
            nest_filter_option=nest_filter_feature.TAG_HP,
            nest_filter_header=nest_filter_feature.TAG_HDR_HP,
            select_sort_option=select_sort_feature.SORT_HP,
            select_sort_header=select_sort_feature.SORT_HP,
            select_sort_menu_point=(650.0, 501.0),
            parent_stats_snapshots=parent_stats_snapshots,
            logger=logger,
        )
    elif attack_test:
        planner = AttackReplacementTestPlanner(
            DigitReader(hatch.manifest.parent / "digits"),
            reference_width=hatch.reference_width,
            stat_guards=hatch.stat_upgrade_guards,
            allow_extreme_specialization_parent=hatch.allow_extreme_specialization_parent,
            minimum_consistent_stat_reads=hatch.stat_consistent_reads,
            stat_read_retries=hatch.stat_read_retries,
            parent_stats_snapshots=parent_stats_snapshots,
            logger=logger,
        )
    elif parent_test:
        planner = ParentOpenTestPlanner(
            DigitReader(hatch.manifest.parent / "digits"),
            reference_width=hatch.reference_width,
            parent_stats_snapshots=parent_stats_snapshots,
            logger=logger,
        )
    elif sort_test:
        planner = SelectSortTestPlanner(
            DigitReader(hatch.manifest.parent / "digits"),
            reference_width=hatch.reference_width,
            stat_guards=hatch.stat_upgrade_guards,
            minimum_consistent_stat_reads=hatch.stat_consistent_reads,
            logger=logger,
        )
    elif filter_test:
        planner = NestTagFilterTestPlanner(reference_width=hatch.reference_width)
    else:
        planner = HatchPlanner(
            egg_pile_point=(hatch.egg_pile[0], hatch.egg_pile[1]),
            reference_width=hatch.reference_width,
            scroll_vector=hatch.scroll_vector,
            scroll_duration_ms=hatch.scroll_duration_ms,
            max_scrolls=hatch.max_scrolls,
            rescan_interval_seconds=hatch.rescan_interval_seconds,
            require_home_anchor=hatch.require_home_anchor,
            home_failure_limit=hatch.home_failure_limit,
            home_backoff_seconds=hatch.home_backoff_seconds,
            logger=logger,
        )
    action = AdbActionDriver(adb, device_size=adb.display_size())
    defaults = (
        full_hatch_feature
        if full
        else attack_replacement_feature
        if attack_test or hp_test
        else parent_open_feature
        if parent_test
        else select_sort_feature
        if sort_test
        else nest_filter_feature
        if filter_test
        else hatch_feature
    )
    success_transitions = dict(defaults.DEFAULT_SUCCESS_TRANSITIONS)
    success_transitions.update(config.verify.success_transitions)
    verifier = TargetChangedVerifier(
        max_distance=config.verify.max_distance,
        pixel_change_threshold=config.verify.pixel_change_threshold,
        failure_types=(config.verify.failure_types if hunt_during_cooldown else ()),
        failure_transitions=config.verify.failure_transitions,
        success_transitions=_hunt_destination_transitions(success_transitions),
        success_frame_predicates=(
            {
                hatch_feature.CLAIM_BUTTON: (
                    full_hatch_feature.is_unready_egg_detail
                ),
                hatch_feature.CLOSE_BUTTON: (
                    full_hatch_feature.is_centered_home_frame
                ),
            }
            if full
            else None
        ),
        black_mean_threshold=config.recovery.black_mean_threshold,
        success_requires_target_absence=(
            (
                *config.verify.success_requires_target_absence,
                *full_hatch_feature.STARTUP_DETECTION_TYPES,
            )
            if hunt_during_cooldown or standalone_stage is not None
            else ()
        ),
        success_requires_detection_disappearance=getattr(
            defaults,
            "DEFAULT_SUCCESS_DISAPPEARANCES",
            None,
        ),
    )
    observer = create_mode(
        config.mode,
        debug_dir=config.debug_dir,
        training_dir=config.training_dir,
        save_debug_image=config.save_debug_image or config.mode == "debug",
        training_fps=config.training.fps,
        training_max_images=config.training.max_images,
    )
    runtime_recovery = None
    if config.recovery.enabled:
        runtime_recovery = BlackScreenRecovery(
            AdbAppRestarter(
                adb,
                config.recovery.package,
                config.recovery.activity,
            ),
            logger,
            timeout_seconds=config.recovery.black_screen_timeout_seconds,
            mean_threshold=config.recovery.black_mean_threshold,
            cooldown_seconds=config.recovery.restart_cooldown_seconds,
            launch_wait_seconds=config.recovery.launch_wait_seconds,
            max_restarts_without_progress=config.recovery.max_restarts_without_progress,
        )
    # Only the modes that actually hunt get the watchdog; see the note in this
    # function's docstring for why a pure hatch session must not have it.
    hunt_progress_recovery = (
        HuntProgressWatchdog(
            runtime_recovery,
            logger,
            timeout_seconds=config.recovery.no_hunt_progress_timeout_seconds,
            suspend_budget_seconds=(
                config.recovery.hunt_progress_suspend_budget_seconds
            ),
        )
        if runtime_recovery is not None and hunt_during_cooldown
        else None
    )
    event_log: EventLog = (
        JsonlEventLog(
            config.logs_dir,
            max_bytes=config.event_log.max_bytes,
            backup_count=config.event_log.backup_count,
        )
        if config.event_log.enabled
        else NullEventLog()
    )
    stall_snapshots = (
        StallSnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled
        else None
    )
    dinosaur_failure_snapshots = (
        DinosaurFailureSnapshotWriter(
            config.stalls_dir,
            logger,
            limit=config.stalls.snapshot_limit,
            min_interval_seconds=config.stalls.snapshot_min_interval_seconds,
        )
        if config.stalls.snapshots_enabled and hunt_during_cooldown
        else None
    )
    post_action_delays = dict(defaults.DEFAULT_POST_ACTION_DELAYS_MS)
    post_action_delays.update(config.post_action_delays)
    post_action_delays.setdefault(
        HUNT_DESTINATION_ENTER, post_action_delays.get("forest_recenter_button", 4000)
    )
    target_actions = dict(defaults.DEFAULT_TARGET_ACTIONS)
    target_actions.update(config.target_actions)
    context = BotContext(
        capture_provider=capture,
        detector=detector,
        planner=planner,
        action_driver=action,
        verifier=verifier,
        observer=observer,
        logger=logger,
        click_delay_ms=config.click_delay,
        post_action_delays_ms=post_action_delays,
        target_action_kinds={
            target_type: ActionKind(action_name)
            for target_type, action_name in target_actions.items()
        },
        idle_delay_ms=config.idle_delay,
        transition_poll_interval_ms=config.transition_poll_interval,
        verification_minimum_checks=config.verify.minimum_checks,
        verify_retries=config.verify_retry,
        max_actions=config.max_actions,
        max_cycles=config.workflow.max_cycles,
        # Hatch cycles are completed only by a verified claim. The shared
        # config normally contains hunt's mailbox completion target, which
        # must not leak into this feature or --max-cycles can never stop it.
        cycle_complete_targets=defaults.DEFAULT_CYCLE_COMPLETE_TARGETS,
        runtime_recovery=runtime_recovery,
        hunt_progress_recovery=hunt_progress_recovery,
        stall_snapshots=stall_snapshots,
        dinosaur_failure_snapshots=dinosaur_failure_snapshots,
        event_log=event_log,
        action_failure_stage_threshold=(
            config.recovery.action_failure_stage_threshold
        ),
        action_failure_restart_threshold=(
            config.recovery.action_failure_restart_threshold
        ),
        max_restarts_without_progress=(
            config.recovery.max_restarts_without_progress
        ),
    )
    return BotEngine(context)


def close_logging() -> None:
    logging.shutdown()


def _tag_label_detectors(
    names: dict[str, str],
    logger: logging.Logger,
) -> list[TagLabelOcrDetector]:
    """OCR for the tags the player renamed; none while every name is default."""

    custom = custom_tag_names(names)
    if not custom:
        return []
    if not ocr_available():
        raise RuntimeError(
            "標籤改名需要 OCR 套件(rapidocr),目前的執行環境沒有安裝;"
            "請重新執行安裝,或在儀表板把標籤名稱改回遊戲預設"
        )
    logger.info(
        "Hatch tags | reading renamed tags with OCR | %s",
        ", ".join(f"{role}={name}" for role, name in custom.items()),
    )
    return [TagLabelOcrDetector(custom, logger=logger)]
