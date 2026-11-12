from __future__ import annotations

import inspect
import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import dino_bot.dashboard as dashboard_module
from dino_bot.dashboard import (
    DashboardController,
    DashboardServer,
    _workflow_status,
)


def write_assets(root: Path) -> None:
    root.mkdir(parents=True)
    (root / "index.html").write_text("<h1>dashboard</h1>", encoding="utf-8")
    (root / "dashboard.css").write_text("body{}", encoding="utf-8")
    (root / "dashboard.js").write_text("", encoding="utf-8")
    (root / "i18n.js").write_text("window.DinoI18n = {};", encoding="utf-8")


def test_dashboard_prefers_live_workflow_over_truncated_logs(tmp_path, monkeypatch):
    controller = object.__new__(DashboardController)
    monkeypatch.setattr(controller, "_instance_serial", lambda instance: "127.0.0.1:16384")
    instance = dashboard_module.BotInstance("main", "S9", tmp_path / "config.json", 8765)
    live = {"stage": "hatch_blocked_hunt", "label": "孵蛋已鎖住，僅繼續狩獵"}
    monkeypatch.setattr(
        dashboard_module, "_get_json",
        lambda url: {"service": "dino-mutant-bot-status", "feature": "hatch-hunt"}
        if url.endswith("/health") else {"running": True, "workflow": live},
    )
    assert controller._discover_instance(instance)["workflow"] == live
    live.update(stage="cooldown_boost", label="使用冷卻加速券")
    assert controller._discover_instance(instance)["workflow"] == live


def test_dashboard_only_exposes_custom_workflow_start(tmp_path, monkeypatch) -> None:
    server = DashboardServer(tmp_path, tmp_path / "logs", tmp_path / "stats.sqlite3", port=0)
    starts = []

    def start(mode, *, instance_id=None):
        starts.append((mode, instance_id))
        return {"accepted": True}

    monkeypatch.setattr(server.controller, "start", start)
    with server:
        for action in ("start-hunt", "start-hatch-hunt", "start-stage-hatch"):
            request = Request(
                f"{server.url}/api/control/{action}?instance=main", data=b"{}",
                headers={"X-Dino-Dashboard": "1"}, method="POST",
            )
            with pytest.raises(HTTPError) as error:
                urlopen(request, timeout=2)  # noqa: S310
            assert error.value.code == 404
        request = Request(
            f"{server.url}/api/control/start-custom-workflow?instance=main", data=b"{}",
            headers={"X-Dino-Dashboard": "1"}, method="POST",
        )
        with urlopen(request, timeout=2) as response:  # noqa: S310
            assert json.load(response)["accepted"]
    assert starts == [("custom-workflow", "main")]


def test_dashboard_waits_for_confirmed_game_stop(tmp_path, monkeypatch):
    controller = DashboardController(tmp_path, tmp_path / "app" / "logs")
    snapshots = iter(
        [
            {"running": True, "status": {"game_stops": 0, "game_stop_failures": 0}},
            {"running": True, "status": {"game_stops": 0, "game_stop_failures": 0}},
            {"running": True, "status": {"game_stops": 1, "game_stop_failures": 0}},
        ]
    )
    monkeypatch.setattr(controller, "discover", lambda _instance=None: next(snapshots))
    monkeypatch.setattr(
        controller,
        "_active_control",
        lambda action, instance_id=None: {"accepted": True, "action": action},
    )
    monkeypatch.setattr(dashboard_module.time, "sleep", lambda _seconds: None)

    result = controller.stop_game("main")

    assert result == {
        "accepted": True,
        "action": "stop-game",
        "result": "game_stopped",
    }


def test_dashboard_stops_game_before_bot(tmp_path, monkeypatch):
    controller = DashboardController(tmp_path, tmp_path / "logs")
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        controller,
        "stop_game",
        lambda instance_id=None: calls.append(("game", instance_id)),
    )
    monkeypatch.setattr(
        controller,
        "stop",
        lambda instance_id=None: calls.append(("bot", instance_id)),
    )

    result = controller.stop_game_and_bot("main")

    assert calls == [("game", "main"), ("bot", "main")]
    assert result["action"] == "stop-game-and-bot"


def test_stop_timer_is_persisted_and_expiry_stops_target_instance(tmp_path, monkeypatch):
    controller = DashboardController(tmp_path, tmp_path / "logs")
    monkeypatch.setattr(
        controller,
        "discover",
        lambda instance_id=None: {"running": True},
    )
    monkeypatch.setattr(dashboard_module.time, "time", lambda: 1_000.0)

    result = controller.set_stop_timer("main", 3 * 60 * 60)

    assert result["stop_timer"]["remaining_seconds"] == 3 * 60 * 60
    restored = DashboardController(tmp_path, tmp_path / "logs")
    assert restored.stop_timer("main")["deadline_at"] == result["stop_timer"]["deadline_at"]
    stopped: list[str] = []
    monkeypatch.setattr(
        restored,
        "stop_game_and_bot",
        lambda instance_id=None: stopped.append(str(instance_id)),
    )

    assert restored.run_due_stop_timers_once(now=11_799.0) == []
    assert restored.run_due_stop_timers_once(now=11_800.0) == ["main"]
    assert stopped == ["main"]
    assert restored.stop_timer("main") == {"active": False}
    assert restored.operation("main")["code"] == "timed_shutdown_complete"


def test_stop_timer_requires_running_bot_and_valid_duration(tmp_path, monkeypatch):
    controller = DashboardController(tmp_path, tmp_path / "logs")
    monkeypatch.setattr(
        controller,
        "discover",
        lambda instance_id=None: {"running": False},
    )

    with pytest.raises(ValueError, match="between 60"):
        controller.set_stop_timer("main", 59)
    with pytest.raises(RuntimeError, match="is not running"):
        controller.set_stop_timer("main", 60)


def test_dashboard_log_fallback_never_labels_active_hunts_as_hatching(tmp_path):
    log = tmp_path / "20260905.log"
    hunt = "20:00:00 | INFO | Planning | hunt_button at (450,800) confidence=1.0\n"
    log.write_text(hunt, encoding="utf-8")
    assert _workflow_status(tmp_path, "hatch-hunt")["stage"] == "hunt"
    log.write_text(
        "19:23:34 | ERROR | Hatch+Hunt | hatch calibration blocked; switching to hunt\n" + hunt,
        encoding="utf-8",
    )
    assert _workflow_status(tmp_path, "hatch-hunt")["stage"] == "hatch_blocked_hunt"


def test_dashboard_ignores_client_disconnect_tracebacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = object.__new__(dashboard_module._DashboardHttpServer)
    delegated: list[BaseException | None] = []
    monkeypatch.setattr(
        dashboard_module.ThreadingHTTPServer,
        "handle_error",
        lambda self, request, address: delegated.append(sys.exc_info()[1]),
    )

    try:
        raise ConnectionAbortedError(10053, "client cancelled request")
    except ConnectionAbortedError:
        server.handle_error(None, ("127.0.0.1", 12345))

    assert delegated == []


def test_dashboard_serves_assets_overview_and_health(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    server = DashboardServer(
        tmp_path,
        tmp_path / "app" / "logs",
        tmp_path / "app" / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )
    server.controller.discover = lambda: {  # type: ignore[method-assign]
        "running": False,
        "mode": None,
        "mode_label": "未啟動",
        "port": None,
        "status": {},
        "workflow": {"stage": "hatch", "label": "檢查孵蛋"},
    }

    with server:
        with urlopen(server.url, timeout=2) as response:  # noqa: S310
            html = response.read().decode()
        with urlopen(f"{server.url}/i18n.js", timeout=2) as response:  # noqa: S310
            i18n = response.read().decode()
            assert response.headers.get_content_type() == "text/javascript"
        with urlopen(f"{server.url}/api/health", timeout=2) as response:  # noqa: S310
            health = json.load(response)
        with urlopen(f"{server.url}/api/overview", timeout=2) as response:  # noqa: S310
            overview = json.load(response)

    assert "dashboard" in html
    assert "DinoI18n" in i18n
    assert health == {
        "ok": True,
        "service": "dino-dashboard",
        "api_version": 1,
        "process_id": os.getpid(),
    }
    assert overview["active"]["running"] is False
    assert overview["metrics"]["counters"]["hunt"]["total"] == 0
    assert overview["hatch_boost_inventory"]["remaining"] == 100
    assert overview["hatch_boost_inventory"]["maximum"] == 100
    assert overview["hatch_boost_inventory"]["cost"] == 1
    assert overview["hatch_boost_inventory"]["enabled"] is False


def test_dashboard_cli_reports_an_occupied_port(tmp_path, capsys):
    from dino_bot.cli import main

    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = main(["--config", str(config), "dashboard", "--port", str(port)])
        assert listener.getsockname()[1] == port

    assert result == 1
    error = capsys.readouterr().err
    assert str(port) in error
    assert "請關閉舊版儀表板" in error
    assert "--port" in error
    assert "Traceback" not in error


def test_dashboard_updates_local_boost_inventory(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    server = DashboardServer(
        tmp_path,
        tmp_path / "logs",
        tmp_path / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )

    with server:
        body = json.dumps({"remaining": 73}).encode()
        update = Request(
            f"{server.url}/api/control/set-boost-stock",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Dino-Dashboard": "1",
            },
        )
        with urlopen(update, timeout=2) as response:  # noqa: S310
            result = json.load(response)
        with urlopen(f"{server.url}/api/overview", timeout=2) as response:  # noqa: S310
            overview = json.load(response)

    assert result["inventory"]["remaining"] == 73
    assert overview["hatch_boost_inventory"]["remaining"] == 73


def test_dashboard_sets_and_cancels_stop_timer_over_http(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    server = DashboardServer(
        tmp_path,
        tmp_path / "logs",
        tmp_path / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )
    server.controller.discover = lambda instance_id=None: {  # type: ignore[method-assign]
        "running": True,
        "mode": "hunt",
        "mode_label": "純狩獵",
        "port": 8765,
        "status": {},
        "workflow": {"stage": "hunt", "label": "狩獵"},
    }

    with server:
        set_request = Request(
            f"{server.url}/api/control/set-stop-timer?instance=main",
            data=json.dumps({"duration_seconds": 180}).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "X-Dino-Dashboard": "1"},
        )
        with urlopen(set_request, timeout=2) as response:  # noqa: S310
            result = json.load(response)
        overview_url = f"{server.url}/api/overview?instance=main"
        with urlopen(overview_url, timeout=2) as response:  # noqa: S310
            overview = json.load(response)
        cancel_request = Request(
            f"{server.url}/api/control/cancel-stop-timer?instance=main",
            method="POST",
            headers={"X-Dino-Dashboard": "1"},
        )
        with urlopen(cancel_request, timeout=2) as response:  # noqa: S310
            cancelled = json.load(response)

    assert result["action"] == "set-stop-timer"
    assert overview["stop_timer"]["active"] is True
    assert overview["instances"][0]["stop_timer"]["active"] is True
    assert cancelled["cancelled"] is True


def test_dashboard_toggles_periodic_boost(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    server = DashboardServer(
        tmp_path,
        tmp_path / "logs",
        tmp_path / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )

    with server:
        body = json.dumps({"enabled": True}).encode()
        update = Request(
            f"{server.url}/api/control/set-boost-enabled",
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Dino-Dashboard": "1",
            },
        )
        with urlopen(update, timeout=2) as response:  # noqa: S310
            result = json.load(response)

    assert result["inventory"]["enabled"] is True
    assert result["inventory"]["interval_seconds"] == 1800
    assert result["inventory"]["next_use_at"] == 0


def test_dashboard_reports_boost_visit_and_resumed_workflow(tmp_path: Path) -> None:
    log = tmp_path / "20260905.log"
    text = (
        "01:00:00 | INFO | Hatch+Hunt | egg cooldown 3600s | switching to hunt\n"
        "01:30:00 | INFO | Cooldown boost | due during hunt; returning to incubator\n"
        "01:30:10 | INFO | Cooldown boost | scheduled visit starting\n"
    )
    log.write_text(text, encoding="utf-8")
    assert _workflow_status(tmp_path, "hatch-hunt")["stage"] == "cooldown_boost"
    log.write_text(
        text + "01:30:30 | INFO | Cooldown boost | visit complete | resume=hatch\n",
        encoding="utf-8",
    )
    assert _workflow_status(tmp_path, "hatch-hunt")["stage"] == "cooldown_hunt"


def test_dashboard_controls_require_same_origin_header(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    server = DashboardServer(
        tmp_path,
        tmp_path / "logs",
        tmp_path / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )

    with server:
        missing_header = Request(
            f"{server.url}/api/control/stop",
            method="POST",
        )
        with pytest.raises(HTTPError) as rejected:
            urlopen(missing_header, timeout=2)  # noqa: S310

        remote = Request(
            f"{server.url}/api/control/stop",
            method="POST",
            headers={"Origin": "https://example.com", "X-Dino-Dashboard": "1"},
        )
        with pytest.raises(HTTPError) as forbidden:
            urlopen(remote, timeout=2)  # noqa: S310

        unknown = Request(
            f"{server.url}/api/control/unknown",
            method="POST",
            headers={"X-Dino-Dashboard": "1"},
        )
        with pytest.raises(HTTPError) as not_found:
            urlopen(unknown, timeout=2)  # noqa: S310

    assert rejected.value.code == 403
    assert forbidden.value.code == 403
    assert not_found.value.code == 404
    rejected.value.close()
    forbidden.value.close()
    not_found.value.close()


def test_dashboard_builds_noninteractive_runner_commands(tmp_path: Path) -> None:
    scripts = tmp_path / "app" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run-windows.ps1").write_text("", encoding="utf-8")
    (scripts / "run-hatch-windows.ps1").write_text("", encoding="utf-8")
    controller = DashboardController(tmp_path, tmp_path / "app" / "logs")

    hunt = controller._runner_command("hunt")
    combined = controller._runner_command("hatch-hunt")
    custom = controller._runner_command("custom-workflow")
    cave = controller._runner_command("hatch-stage", stage="cave")
    cave_after_switch = controller._runner_command(
        "hatch-stage",
        stage="cave",
        wait_for_existing_seconds=20,
    )

    assert hunt[:2] == ["powershell.exe", "-NoLogo"]
    assert "run-windows.ps1" in hunt[6]
    assert hunt[-2:] == ["-StatusPort", "8765"]
    assert "run-hatch-windows.ps1" in combined[6]
    assert "hatch-hunt" in combined
    assert combined[-4:] == ["-MaxActions", "0", "-MaxCycles", "0"]
    assert "run-hatch-windows.ps1" in custom[6]
    assert "custom-workflow" in custom
    assert "run-hatch-windows.ps1" in cave[6]
    assert "hatch-stage-cave" in cave
    assert "8765" in cave
    assert cave_after_switch[-2:] == ["-WaitForExistingSeconds", "20"]


def test_dashboard_diagnostics_includes_the_current_screenshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    config = app / "config.json"
    config.write_text("{}", encoding="utf-8")
    controller = DashboardController(tmp_path, app / "logs", config_path=config)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        dashboard_module.subprocess,
        "run",
        lambda command, **_kwargs: (
            commands.append(command)
            or SimpleNamespace(returncode=0, stdout="diagnostic ready", stderr="")
        ),
    )

    result = controller.run_tool("diagnostics")

    assert result["accepted"] is True
    assert commands and commands[0][-2:] == ["diagnostics", "--include-screenshot"]


def test_windows_launch_keeps_live_output_in_the_bot_console() -> None:
    source = inspect.getsource(DashboardController._launch)
    windows_branch, non_windows_branch = source.split("            launch_log =", 1)

    assert 'if os.name == "nt"' in windows_branch
    assert "stdout=" not in windows_branch
    assert "stderr=" not in windows_branch
    assert "stdout=stream" in non_windows_branch
    assert "stderr=subprocess.STDOUT" in non_windows_branch


def test_dashboard_records_a_concrete_clean_restart_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = DashboardController(tmp_path, tmp_path / "logs")
    instance = controller.instances[0]
    monkeypatch.setattr(
        controller,
        "_port_block_reason",
        lambda current: f"Port {current.status_port} 被 PID 4321 / unknown.exe 占用",
    )
    monkeypatch.setattr("dino_bot.dashboard._port_is_bindable", lambda port: False)
    monkeypatch.setattr("dino_bot.dashboard._process_exists", lambda pid: False)

    with pytest.raises(RuntimeError, match=r"PID 4321 / unknown\.exe"):
        controller._wait_for_clean_port(instance, 1234, timeout_seconds=0)


def test_port_check_ignores_a_time_wait_socket_the_server_could_reuse() -> None:
    # 剛停掉的 Bot 會在 status port 留下 TIME_WAIT。status server 用
    # allow_reuse_address 綁定，照樣起得來；檢查若比它嚴格，就會在沒有任何
    # LISTEN 程序的情況下把重啟擋掉。
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]
    server.listen(1)
    client = socket.create_connection(("127.0.0.1", port))
    accepted, _ = server.accept()
    server.close()
    accepted.close()  # 伺服端主動關閉，這一端進入 TIME_WAIT
    client.close()

    plain = socket.socket()
    try:
        plain.bind(("127.0.0.1", port))
    except OSError:
        pass
    else:
        plain.close()
        pytest.skip("這台機器沒有留下 TIME_WAIT，涵蓋不到該情境")
    finally:
        plain.close()

    assert dashboard_module._port_is_bindable(port)


def test_dashboard_clean_restart_waits_for_old_pid_even_after_port_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = DashboardController(tmp_path, tmp_path / "logs")
    instance = controller.instances[0]
    monkeypatch.setattr("dino_bot.dashboard._port_is_bindable", lambda port: True)
    monkeypatch.setattr("dino_bot.dashboard._process_exists", lambda pid: True)
    monkeypatch.setattr(
        controller,
        "_port_block_reason",
        lambda current: f"Port {current.status_port} 已釋放",
    )

    with pytest.raises(RuntimeError, match=r"舊 Bot PID 1234 尚未退出"):
        controller._wait_for_clean_port(instance, 1234, timeout_seconds=0)


def test_dashboard_operation_preserves_failure_reason_in_overview(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    server = DashboardServer(
        tmp_path,
        tmp_path / "logs",
        tmp_path / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )
    instance = server.controller.instances[0]
    server.controller._set_operation(
        instance,
        action="restart",
        state="failed",
        code="clean_restart_failed",
        message="Port 8765 被 PID 4321 / unknown.exe 占用",
    )

    overview = server._overview()

    assert overview["operation"]["code"] == "clean_restart_failed"
    assert "PID 4321" in overview["operation"]["message"]


def test_windows_dashboard_refuses_control_when_port_owner_identity_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = DashboardController(tmp_path, tmp_path / "logs")
    monkeypatch.setattr(dashboard_module.os, "name", "nt")
    monkeypatch.setattr(
        controller,
        "discover",
        lambda instance_id=None: {
            "running": True,
            "port": 8765,
            "process_id": 1234,
        },
    )
    monkeypatch.setattr(
        dashboard_module,
        "_windows_port_owner",
        lambda port: {
            "pid": 9999,
            "name": "unknown.exe",
            "command": "unknown.exe --listen 8765",
        },
    )

    with pytest.raises(RuntimeError, match=r"PID、main\.py、config 或 status-port"):
        controller.stop()


def test_dashboard_builds_commands_for_the_selected_instance(tmp_path: Path) -> None:
    app = tmp_path / "app"
    scripts = app / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "run-windows.ps1").write_text("", encoding="utf-8")
    (scripts / "run-hatch-windows.ps1").write_text("", encoding="utf-8")
    primary = app / "config.json"
    primary.write_text(json.dumps({"adb": {"serial": "127.0.0.1:16384"}}), encoding="utf-8")
    second = tmp_path / "instances" / "second" / "config.json"
    second.parent.mkdir(parents=True)
    second.write_text(json.dumps({"adb": {"serial": "127.0.0.1:16385"}}), encoding="utf-8")
    (tmp_path / "instances.json").write_text(
        json.dumps(
            {
                "instances": [
                    {
                        "id": "main",
                        "name": "主力",
                        "config": "app/config.json",
                        "status_port": 8765,
                        "allowed_modes": ["hunt", "hatch-hunt"],
                    },
                    {
                        "id": "second",
                        "name": "第二台",
                        "config": "instances/second/config.json",
                        "status_port": 8775,
                        "allowed_modes": ["hunt", "hatch-stage"],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    controller = DashboardController(tmp_path, app / "logs", config_path=primary)
    command = controller._runner_command("hunt", instance_id="second")

    assert "-ConfigPath" in command
    assert str(second) in command
    assert command[-2:] == ["-StatusPort", "8775"]
    assert [item.instance_id for item in controller.instances] == ["main", "second"]
    assert controller.instances[0].logs_dir == app / "logs"
    assert controller.instances[1].logs_dir == tmp_path / "instances" / "second" / "logs"
    with pytest.raises(RuntimeError, match="主力 不允許啟動 hatch-stage"):
        controller.start("hatch-stage", stage="cave", instance_id="main")


def test_dashboard_can_create_an_isolated_instance(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "config.json").write_text(
        json.dumps({"adb": {"serial": "127.0.0.1:16384"}}),
        encoding="utf-8",
    )
    (app / "assets").mkdir()
    (app / "assets" / "manifest.json").write_text("{}", encoding="utf-8")
    controller = DashboardController(tmp_path, app / "logs", config_path=app / "config.json")

    result = controller.add_instance(
        name="第二台",
        serial="127.0.0.1:16385",
        status_port=8775,
    )

    assert result["instance_id"] == "instance-2"
    config = json.loads(
        (tmp_path / "instances" / "instance-2" / "config.json").read_text(encoding="utf-8")
    )
    assert config["adb"]["serial"] == "127.0.0.1:16385"
    assert (tmp_path / "instances" / "instance-2" / "assets" / "manifest.json").is_file()
    registry = json.loads((tmp_path / "instances.json").read_text(encoding="utf-8"))
    assert registry["instances"][-1]["status_port"] == 8775


def test_dashboard_can_update_instance_settings_without_manual_file_edits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    config_path = app / "config.json"
    config_path.write_text(
        json.dumps({"adb": {"serial": "127.0.0.1:16384"}}),
        encoding="utf-8",
    )
    controller = DashboardController(tmp_path, app / "logs", config_path=config_path)
    monkeypatch.setattr(dashboard_module, "_get_json", lambda url, timeout=1.0: None)

    result = controller.update_instance(
        instance_id="main",
        name="主力新名稱",
        serial="127.0.0.1:16386",
        status_port=8786,
    )

    assert result["restarted"] is False
    assert result["status_port"] == 8786
    assert json.loads(config_path.read_text(encoding="utf-8"))["adb"]["serial"] == (
        "127.0.0.1:16386"
    )
    registry = json.loads((tmp_path / "instances.json").read_text(encoding="utf-8"))
    assert registry["instances"][0] == {
        "id": "main",
        "name": "主力新名稱",
        "config": "app/config.json",
        "status_port": 8786,
        "allowed_modes": [
            "custom-workflow",
            "hatch-hunt",
            "hatch-stage",
            "hunt",
        ],
    }


def test_dashboard_saves_a_canonical_per_instance_custom_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    config_path = app / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    controller = DashboardController(tmp_path, app / "logs", config_path=config_path)
    monkeypatch.setattr(controller, "discover", lambda instance_id=None: {"running": False})

    result = controller.set_custom_workflow(
        "main",
        ["hunt", "cave", "hatch", "collect", "attack"],
    )

    assert result["custom_workflow"]["stages"] == [
        "attack",
        "collect",
        "cave",
        "hatch",
        "hunt",
    ]
    assert result["restart_required"] is False
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["workflow"]["custom_stages"] == result["custom_workflow"]["stages"]
    assert controller.custom_workflow(controller.instances[0]) == result["custom_workflow"]


@pytest.mark.parametrize("optional_stages", [[], ["cave"]])
def test_dashboard_saves_a_custom_workflow_without_hunt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    optional_stages: list[str],
) -> None:
    """Unchecking 狩獵 must persist a hatch-only cycle, not be rejected."""

    app = tmp_path / "app"
    app.mkdir()
    config_path = app / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    controller = DashboardController(tmp_path, app / "logs", config_path=config_path)
    monkeypatch.setattr(controller, "discover", lambda instance_id=None: {"running": False})

    result = controller.set_custom_workflow("main", [*optional_stages, "hatch", "collect"])

    expected = ["collect", *optional_stages, "hatch"]
    assert result["custom_workflow"]["stages"] == expected
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["workflow"]["custom_stages"] == expected
    assert "hunt" not in saved["workflow"]["custom_stages"]


@pytest.mark.parametrize(
    "stages",
    [
        [],
        ["collect", "hunt"],
        ["collect", "hatch", "hunt", "hunt"],
        ["collect", "unknown", "hatch", "hunt"],
    ],
)
def test_dashboard_rejects_unsafe_custom_workflow(
    tmp_path: Path,
    stages: list[str],
) -> None:
    controller = DashboardController(tmp_path, tmp_path / "logs")

    with pytest.raises(ValueError):
        controller.set_custom_workflow("main", stages)


def test_dashboard_rejects_unknown_standalone_stage(tmp_path: Path) -> None:
    controller = DashboardController(tmp_path, tmp_path / "logs")

    with pytest.raises(RuntimeError, match="Unsupported Bot mode"):
        controller._runner_command("hatch-stage", stage="unknown")


def test_dashboard_workflow_reads_standalone_stage_feature(tmp_path: Path) -> None:
    log = tmp_path / "20260802.log"
    log.write_text(
        "20:10:00 | INFO | Feature | hatch-stage | stage=attack | "
        "bounded preflight + run + return\n",
        encoding="utf-8",
    )

    workflow = _workflow_status(tmp_path, "hatch-stage")
    assert workflow["stage"] == "nest_attack"
    assert workflow["label"] == "攻擊親代"


def test_dashboard_workflow_reads_the_complete_log_message(tmp_path: Path) -> None:
    log = tmp_path / "20260802.log"
    log.write_text(
        "20:10:22 | INFO | Planning | hatch_label at (95, 671), score=0.994\n"
        "20:10:34 | INFO | Planning | hatch_egg_pile at (506, 952), score=0.806\n"
        "20:10:50 | INFO | Hatch cave | capacity=350/350 | threshold=330 | cull=True\n",
        encoding="utf-8",
    )

    workflow = _workflow_status(tmp_path, "hatch-hunt")

    assert workflow["stage"] == "cave"
    assert workflow["label"] == "洞穴容量與淘汰"


def test_dashboard_workflow_advances_from_mass_through_collect_and_cave(
    tmp_path: Path,
) -> None:
    log = tmp_path / "20260802.log"
    log.write_text(
        "20:10:00 | INFO | Hatch auto-place | tag=量產 | sort=等級 | completed\n"
        "20:10:10 | INFO | Planning | hatch_collect_eggs_button at (640,1315) "
        "confidence=1.000\n",
        encoding="utf-8",
    )

    assert _workflow_status(tmp_path, "hatch-hunt")["stage"] == "collect"

    with log.open("a", encoding="utf-8") as stream:
        stream.write(
            "20:10:20 | INFO | Planning | hatch_cave_swipe at (450,1050) "
            "confidence=1.000\n"
        )

    workflow = _workflow_status(tmp_path, "hatch-hunt")
    assert workflow["stage"] == "cave"
    assert workflow["label"] == "洞穴容量與淘汰"


def test_dashboard_workflow_returns_to_hatch_after_management_cycle(
    tmp_path: Path,
) -> None:
    log = tmp_path / "20260802.log"
    log.write_text(
        "20:10:20 | INFO | Planning | hatch_cave_recenter at (842,1497) "
        "confidence=1.000\n"
        "20:10:30 | INFO | Hatch full | completed management cycle 1 | "
        "restarting Phase A\n",
        encoding="utf-8",
    )

    workflow = _workflow_status(tmp_path, "hatch-hunt")
    assert workflow["stage"] == "hatch"
    assert workflow["label"] == "檢查孵蛋"


def test_dashboard_scan_reports_devices_without_choosing_between_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dino_bot import adb_discovery
    from dino_bot.actions import AdbClient

    app = tmp_path / "app"
    app.mkdir()
    config_path = app / "config.json"
    config_path.write_text(
        json.dumps({"adb": {"serial": "127.0.0.1:16384"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        AdbClient, "_resolve_executable", staticmethod(lambda _: "adb")
    )
    monkeypatch.setattr(
        AdbClient,
        "discover",
        lambda self: [
            adb_discovery.DiscoveredDevice("127.0.0.1:5555", "device", hint="BlueStacks"),
            adb_discovery.DiscoveredDevice("127.0.0.1:62001", "device", hint="Nox"),
        ],
    )
    controller = DashboardController(tmp_path, app / "logs", config_path=config_path)

    result = controller.scan_adb()

    assert [device["serial"] for device in result["devices"]] == [
        "127.0.0.1:5555",
        "127.0.0.1:62001",
    ]
    assert result["configured_serial"] == "127.0.0.1:16384"
    # Two emulators answered; picking one here would silently drive the wrong
    # one, so the dashboard has to hand the choice back to the user.
    assert "2" in result["message"]
    assert json.loads(config_path.read_text(encoding="utf-8"))["adb"]["serial"] == (
        "127.0.0.1:16384"
    )


def tuning_controller(tmp_path: Path) -> DashboardController:
    """A controller whose single instance carries a complete runnable config."""

    app = tmp_path / "app"
    (app / "assets" / "hatch").mkdir(parents=True)
    (app / "assets" / "hatch" / "manifest.json").write_text(
        json.dumps({"reference_size": [900, 1600], "templates": []}),
        encoding="utf-8",
    )
    (app / "assets" / "manifest.json").write_text(
        json.dumps({"reference_size": [900, 1600], "templates": []}),
        encoding="utf-8",
    )
    (app / "config.json").write_text(
        json.dumps(
            {
                "hatch": {
                    "capacity_limit": 350,
                    "cull_threshold": 330,
                    "screening_growth_interval": 20,
                }
            }
        ),
        encoding="utf-8",
    )
    return DashboardController(tmp_path, app / "logs")


def test_dashboard_reports_the_effective_hatch_tuning(tmp_path: Path) -> None:
    controller = tuning_controller(tmp_path)

    limits = controller.hatch_tuning(controller.instances[0])

    assert limits == {
        "capacity_limit": 350,
        "cull_threshold": 330,
        "screening_growth_interval": 20,
        "allow_extreme_specialization_parent": False,
        "auto_place_specializations": False,
        "hatch_timing": "earliest",
        "collect_max_interval_seconds": 900,
    }


def test_dashboard_saves_hatch_tuning_to_the_instance_config(tmp_path: Path) -> None:
    # 上限要跟遊戲畫面的分母一致才會被採信,而分母會隨帳號進度變動,所以這是
    # 使用者會反覆調整的值——留在設定檔裡就得每次手動編輯。
    controller = tuning_controller(tmp_path)
    instance = controller.instances[0]

    result = controller.set_hatch_tuning(
        instance.instance_id,
        250,
        200,
        15,
        True,
        True,
    )

    assert result["accepted"] is True
    assert result["hatch_tuning"] == {
        "capacity_limit": 250,
        "cull_threshold": 200,
        "screening_growth_interval": 15,
        "allow_extreme_specialization_parent": True,
        "auto_place_specializations": True,
        "hatch_timing": "earliest",
        "collect_max_interval_seconds": 900,
    }
    saved = json.loads(instance.config_path.read_text(encoding="utf-8"))
    assert saved["hatch"]["capacity_limit"] == 250
    assert saved["hatch"]["cull_threshold"] == 200
    assert saved["hatch"]["screening_growth_interval"] == 15
    assert saved["hatch"]["allow_extreme_specialization_parent"] is True
    assert saved["hatch"]["auto_place_specializations"] is True
    assert controller.hatch_tuning(instance) == {
        "capacity_limit": 250,
        "cull_threshold": 200,
        "screening_growth_interval": 15,
        "allow_extreme_specialization_parent": True,
        "auto_place_specializations": True,
        "hatch_timing": "earliest",
        "collect_max_interval_seconds": 900,
    }


def test_dashboard_accepts_safe_population_equal_to_cap(tmp_path: Path) -> None:
    controller = tuning_controller(tmp_path)
    instance = controller.instances[0]
    controller.set_hatch_tuning(instance.instance_id, 250, 250, 20)
    tuning = controller.hatch_tuning(instance)
    assert tuning["capacity_limit"] == tuning["cull_threshold"] == 250


@pytest.mark.parametrize("cull_threshold", [251, 260])
def test_dashboard_refuses_a_cull_line_above_the_population_cap(
    tmp_path: Path,
    cull_threshold: int,
) -> None:
    controller = tuning_controller(tmp_path)
    instance = controller.instances[0]

    with pytest.raises(ValueError, match="cull_threshold"):
        controller.set_hatch_tuning(instance.instance_id, 250, cull_threshold, 20)

    saved = json.loads(instance.config_path.read_text(encoding="utf-8"))
    assert saved["hatch"]["capacity_limit"] == 350


@pytest.mark.parametrize(
    "capacity, cull, interval",
    [(0, 200, 20), (250, 0, 20), (-1, 200, 20), (250, -5, 20), (250, 200, 0)],
)
def test_dashboard_refuses_non_positive_hatch_tuning(
    tmp_path: Path,
    capacity: int,
    cull: int,
    interval: int,
) -> None:
    controller = tuning_controller(tmp_path)

    with pytest.raises(ValueError, match="greater than zero"):
        controller.set_hatch_tuning(
            controller.instances[0].instance_id, capacity, cull, interval
        )


def test_dashboard_refuses_hatch_tuning_that_is_not_integers(tmp_path: Path) -> None:
    controller = tuning_controller(tmp_path)
    instance_id = controller.instances[0].instance_id

    for capacity, cull, interval in (
        (250.5, 200, 20),
        (250, "200", 20),
        (True, 200, 20),
        (250, 200, None),
    ):
        with pytest.raises(ValueError, match="must be an integer"):
            controller.set_hatch_tuning(instance_id, capacity, cull, interval)


def test_dashboard_refuses_non_boolean_extreme_parent_switch(tmp_path: Path) -> None:
    controller = tuning_controller(tmp_path)

    with pytest.raises(ValueError, match="must be a boolean"):
        controller.set_hatch_tuning(
            controller.instances[0].instance_id,
            250,
            200,
            20,
            "true",  # type: ignore[arg-type]
        )


def test_dashboard_refuses_non_boolean_specialization_autoplace_switch(
    tmp_path: Path,
) -> None:
    controller = tuning_controller(tmp_path)

    with pytest.raises(ValueError, match="auto_place_specializations"):
        controller.set_hatch_tuning(
            controller.instances[0].instance_id,
            250,
            200,
            20,
            False,
            "true",  # type: ignore[arg-type]
        )


def test_dashboard_serves_and_accepts_hatch_tuning_over_http(tmp_path: Path) -> None:
    assets = tmp_path / "assets"
    write_assets(assets)
    app = tmp_path / "app"
    (app / "assets" / "hatch").mkdir(parents=True)
    for manifest in (
        app / "assets" / "hatch" / "manifest.json",
        app / "assets" / "manifest.json",
    ):
        manifest.write_text(
            json.dumps({"reference_size": [900, 1600], "templates": []}),
            encoding="utf-8",
        )
    (app / "config.json").write_text(
        json.dumps(
            {
                "hatch": {
                    "capacity_limit": 350,
                    "cull_threshold": 330,
                    "screening_growth_interval": 20,
                }
            }
        ),
        encoding="utf-8",
    )
    server = DashboardServer(
        tmp_path,
        app / "logs",
        app / "data" / "stats.sqlite3",
        port=0,
        assets=assets,
    )

    with server:
        with urlopen(f"{server.url}/api/overview", timeout=2) as response:  # noqa: S310
            before = json.load(response)
        update = Request(
            f"{server.url}/api/control/set-hatch-tuning",
            data=json.dumps(
                {
                    "capacity_limit": 250,
                    "cull_threshold": 200,
                    "screening_growth_interval": 15,
                    "allow_extreme_specialization_parent": True,
                    "auto_place_specializations": True,
                    "hatch_timing": "batch",
                    "collect_max_interval_seconds": 600,
                }
            ).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Dino-Dashboard": "1",
            },
        )
        with urlopen(update, timeout=2) as response:  # noqa: S310
            result = json.load(response)
        with urlopen(f"{server.url}/api/overview", timeout=2) as response:  # noqa: S310
            after = json.load(response)
        rejected = Request(
            f"{server.url}/api/control/set-hatch-tuning",
            data=json.dumps(
                {
                    "capacity_limit": 250,
                    "cull_threshold": 300,
                    "screening_growth_interval": 15,
                }
            ).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Dino-Dashboard": "1",
            },
        )
        with pytest.raises(HTTPError) as refused:
            urlopen(rejected, timeout=2)  # noqa: S310

    expected = {
        "capacity_limit": 250,
        "cull_threshold": 200,
        "screening_growth_interval": 15,
        "allow_extreme_specialization_parent": True,
        "auto_place_specializations": True,
        "hatch_timing": "batch",
        "collect_max_interval_seconds": 600,
    }
    assert before["hatch_tuning"]["capacity_limit"] == 350
    assert result["hatch_tuning"] == expected
    assert after["hatch_tuning"] == expected
    # 409 是這個 handler 對驗證錯誤的既有慣例。
    assert refused.value.code == 409
    refused.value.close()
    # 被拒絕的請求不能留下半套設定。
    saved = json.loads((app / "config.json").read_text(encoding="utf-8"))
    assert saved["hatch"] == expected


def test_dashboard_keeps_population_stop_status_while_hunting(tmp_path: Path):
    (tmp_path / "20260908.log").write_text(
        "01:00:00 | INFO | Hatch+Hunt | safe population reached; switching to hunt\n"
        "01:00:01 | INFO | Planning | target=dinosaur | x=300 y=700\n",
        encoding="utf-8",
    )
    state = _workflow_status(tmp_path, "custom-workflow")
    assert state["stage"] == "population_limit_hunt"
    assert state["cooldown_remaining_seconds"] is None


def test_dashboard_preserves_capacity_retry_status_during_hunt(tmp_path: Path):
    (tmp_path / '20260908.log').write_text(
        '12:29:55 | INFO | Hatch+Hunt | capacity recheck in 600s | switching to hunt\n'
        '12:30:00 | INFO | Planning | dinosaur at (300,700) confidence=1.000\n',
        encoding='utf-8',
    )
    state = _workflow_status(tmp_path, 'custom-workflow')
    assert state['stage'] == 'capacity_retry_hunt'
    assert state['label'] == '人口讀取失敗，狩獵後重試'


@pytest.mark.skipif(os.name == "nt", reason="zombies are a POSIX state")
def test_an_unreaped_exited_bot_does_not_count_as_running() -> None:
    import subprocess
    import time

    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not dashboard_module._is_zombie(child.pid):
            time.sleep(0.05)
        assert dashboard_module._is_zombie(child.pid)
        assert dashboard_module._process_exists(child.pid) is False
    finally:
        child.wait()


def test_monitor_reaps_the_launched_bot_once_the_start_check_ends(
    tmp_path, monkeypatch
):
    import threading

    controller = DashboardController(tmp_path, tmp_path / "logs")
    instance = controller.instances[0]
    reaped = threading.Event()
    process = SimpleNamespace(pid=4321, wait=reaped.set)
    monkeypatch.setattr(controller, "_wait_for_ready", lambda *args, **kwargs: None)

    controller._monitor_started(instance, "hunt", None, "start", process)

    assert reaped.wait(timeout=2)


def test_posix_launch_starts_a_fresh_warning_only_launch_log(tmp_path, monkeypatch):
    controller = DashboardController(tmp_path, tmp_path / "logs")
    instance = controller.instances[0]
    instance.logs_dir.mkdir(parents=True)
    launch_log = instance.logs_dir / "dashboard-launch-hunt.log"
    launch_log.write_text("previous run output\n", encoding="utf-8")
    captured: dict[str, object] = {}
    monkeypatch.setattr(dashboard_module.os, "name", "posix")
    monkeypatch.setattr(
        dashboard_module.subprocess,
        "Popen",
        lambda command, **kwargs: captured.update(kwargs) or SimpleNamespace(pid=1),
    )

    controller._launch("hunt", instance_id=instance.instance_id)

    assert launch_log.read_text(encoding="utf-8") == ""
    assert captured["env"][dashboard_module.CONSOLE_LEVEL_ENV] == "WARNING"


def test_launch_log_tail_reads_only_the_end_of_a_huge_file(tmp_path):
    controller = DashboardController(tmp_path, tmp_path / "logs")
    instance = controller.instances[0]
    instance.logs_dir.mkdir(parents=True)
    launch_log = instance.logs_dir / "dashboard-launch-hunt.log"
    filler = "x" * 1000 + "\n"
    launch_log.write_text(filler * 200 + "Traceback: boom\n", encoding="utf-8")

    tail = controller._launch_log_tail(instance, "hunt", lines=2)

    assert tail.endswith("Traceback: boom")


def test_dashboard_reports_default_tag_names(tmp_path: Path) -> None:
    controller = tuning_controller(tmp_path)

    tags = controller.tag_names(controller.instances[0])

    assert tags["names"] == {
        "attack": "攻擊特化",
        "hp": "HP特化",
        "top": "頂尖",
        "mass": "量產",
    }


def test_dashboard_saves_only_the_renamed_tags(tmp_path: Path) -> None:
    # 玩家在遊戲裡把標籤改名後,在儀表板填上去;沒改的維持預設、照舊用截圖比對。
    controller = tuning_controller(tmp_path)
    instance = controller.instances[0]

    result = controller.set_tag_names(
        instance.instance_id,
        {"attack": " attack ", "hp": "hp", "top": "頂尖", "mass": "量產"},
    )

    assert result["accepted"] is True
    saved = json.loads(instance.config_path.read_text(encoding="utf-8"))
    assert saved["hatch"]["tag_names"] == {"attack": "attack", "hp": "hp"}
    assert saved["hatch"]["capacity_limit"] == 350
    assert controller.tag_names(instance)["names"]["attack"] == "attack"

    # Going back to the game's names drops the override entirely.
    controller.set_tag_names(
        instance.instance_id,
        {"attack": "攻擊特化", "hp": "HP特化", "top": "頂尖", "mass": "量產"},
    )
    saved = json.loads(instance.config_path.read_text(encoding="utf-8"))
    assert "tag_names" not in saved["hatch"]


@pytest.mark.parametrize(
    "names",
    [
        {"attack": "hp", "hp": "HP"},  # two roles, one tag
        {"attack": "所有"},  # the built-in show-all entry
        {"attack": ""},
        {"speed": "spd"},
        {"attack": "x" * 21},
    ],
)
def test_dashboard_rejects_ambiguous_tag_names(tmp_path: Path, names: dict) -> None:
    controller = tuning_controller(tmp_path)
    instance = controller.instances[0]
    before = instance.config_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        controller.set_tag_names(instance.instance_id, names)

    assert instance.config_path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("timing", "interval"),
    [("soon", 900), ("earliest", -1), ("earliest", 90_000), ("earliest", True)],
)
def test_dashboard_rejects_bad_hatch_timing_values(
    tmp_path: Path, timing: str, interval: object
) -> None:
    controller = tuning_controller(tmp_path)
    instance = controller.instances[0]
    before = instance.config_path.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        controller.set_hatch_tuning(
            instance.instance_id, 350, 330, 20, None, None, timing, interval
        )

    assert instance.config_path.read_text(encoding="utf-8") == before
