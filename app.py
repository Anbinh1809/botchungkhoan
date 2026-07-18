"""Local dashboard and lifecycle controller for the paper-trading bot."""

import collections
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

from flask import Flask, jsonify, render_template, request

from adaptive_learning import (
    get_paper_readiness_snapshot,
    summarize_performance,
)
from config import (
    EXTERNAL_AI_ENABLED,
    SKYNET_EVOLUTION_ENABLED,
    LIVE_TRADING_ACKNOWLEDGED,
    MAX_LEVERAGE,
    PAPER_TRADING,
    SYMBOLS,
    get_ai_provider_status,
    get_futures_leverage_overview,
    get_learning_policy_status,
)
from skynet import run_skynet_evolution, validate_strategy_code


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

app = Flask(__name__)

BOT_PID_FILE = os.path.join(BASE_DIR, ".bot.pid")
ARBITRAGE_PID_FILE = os.path.join(BASE_DIR, ".arbitrage.pid")
SETTINGS_FILE = os.path.join(BASE_DIR, "settings.json")
bot_process = None
arbitrage_process = None
skynet_lock = threading.Lock()
lifecycle_lock = threading.RLock()


def load_json(file_path, default=None):
    if default is None:
        default = {}
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data
    except FileNotFoundError:
        return default
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not load %s: %s", file_path, exc)
        return default


def save_json(data, file_path):
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(file_path)),
            prefix=".dashboard-",
            suffix=".json.tmp",
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temp_path, file_path)
    except (OSError, TypeError, ValueError) as exc:
        logging.error("Could not save %s: %s", file_path, exc)
        raise
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _is_running(process):
    return process is not None and process.poll() is None


def _read_pid(pid_file):
    try:
        with open(pid_file, "r", encoding="ascii") as handle:
            return int(handle.read().strip())
    except (OSError, ValueError):
        return None


def _write_pid(pid_file, pid):
    temp_path = None
    try:
        fd, temp_path = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(pid_file)),
            prefix=".pid-",
            suffix=".tmp",
        )
        with os.fdopen(fd, "w", encoding="ascii") as handle:
            handle.write(str(pid))
        os.replace(temp_path, pid_file)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _clear_pid(pid_file):
    try:
        os.remove(pid_file)
    except FileNotFoundError:
        pass


def _pid_is_running(pid):
    if not pid or pid == os.getpid():
        return False
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.returncode == 0 and f'"{pid}"' in result.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _pid_matches_script(pid, script_name):
    """Reject stale/reused PID files before reporting or stopping a process."""
    if not _pid_is_running(pid):
        return False
    try:
        if os.name == "nt":
            command = (
                f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}'; "
                "if ($null -ne $p) { [Console]::Out.Write($p.CommandLine) }"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                capture_output=True,
                text=True,
                check=False,
            )
        else:
            result = subprocess.run(
                ["ps", "-p", str(pid), "-o", "args="],
                capture_output=True,
                text=True,
                check=False,
            )
    except (OSError, ValueError):
        return False
    script_pattern = re.compile(
        r"(?:^|[\s\"'/\\\\])"
        + re.escape(os.path.basename(script_name))
        + r"(?=$|[\s\"'])",
        re.IGNORECASE,
    )
    return result.returncode == 0 and bool(script_pattern.search(result.stdout or ""))


def _managed_process_running(process, pid_file, script_name):
    return _is_running(process) or _pid_matches_script(_read_pid(pid_file), script_name)


def _spawn(script_name):
    return subprocess.Popen([sys.executable, script_name], cwd=BASE_DIR)


def _stop_process(process, pid_file, script_name):
    if _is_running(process):
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    else:
        pid = _read_pid(pid_file)
        if _pid_matches_script(pid, script_name):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T"], check=False)
            else:
                os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 10
            while _pid_matches_script(pid, script_name) and time.monotonic() < deadline:
                time.sleep(0.2)
            if _pid_matches_script(pid, script_name):
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=False)
                else:
                    os.kill(pid, signal.SIGKILL)
        elif pid:
            logging.warning("Ignoring stale or mismatched PID %s in %s", pid, pid_file)
    _clear_pid(pid_file)
    return None


def _has_local_positions(file_name):
    positions = load_json(os.path.join(BASE_DIR, file_name), {})
    return isinstance(positions, dict) and bool(positions)


def _setting_bool(value, field_name):
    """Parse dashboard settings without Python's surprising ``bool('false')`` behavior."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    raise ValueError(f"{field_name} must be a boolean.")


def _normalized_settings(payload):
    if not isinstance(payload, dict):
        raise ValueError("Settings payload must be a JSON object.")
    spot = _setting_bool(payload.get("trade_spot", False), "trade_spot")
    futures = _setting_bool(payload.get("trade_futures", False), "trade_futures")
    if spot == futures:
        raise ValueError("Choose exactly one trading market: Spot or Futures.")
    try:
        leverage = max(1, min(MAX_LEVERAGE, int(payload.get("leverage", 10))))
    except (TypeError, ValueError) as exc:
        raise ValueError("Leverage must be a whole number.") from exc
    return {"trade_spot": spot, "trade_futures": futures, "leverage": leverage}


def _current_settings():
    stored = load_json(SETTINGS_FILE, {})
    try:
        return _normalized_settings(stored)
    except ValueError:
        return {"trade_spot": True, "trade_futures": False, "leverage": 10}


def _settings_payload(settings):
    requested_leverage = settings["leverage"]
    leverage_overview = get_futures_leverage_overview(SYMBOLS)
    return {
        **settings,
        "max_leverage": MAX_LEVERAGE,
        "futures_leverage_caps": {
            symbol: details["max_leverage"]
            for symbol, details in leverage_overview.items()
        },
        "futures_effective_leverages": {
            symbol: min(requested_leverage, details["max_leverage"])
            for symbol, details in leverage_overview.items()
        },
        "futures_leverage_details": leverage_overview,
    }


def _tail_log(limit=180):
    log_path = os.path.join(BASE_DIR, "bot.log")
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
            return [line.strip() for line in collections.deque(handle, limit) if line.strip()]
    except FileNotFoundError:
        return []
    except OSError as exc:
        logging.warning("Could not read bot log: %s", exc)
        return []


def _dashboard_payload():
    positions = load_json(os.path.join(BASE_DIR, "positions.json"), {})
    pnl = load_json(os.path.join(BASE_DIR, "pnl.json"), {})
    performance = load_json(os.path.join(BASE_DIR, "performance_history.json"), {})
    trades = performance.get("trades", []) if isinstance(performance, dict) else []
    equity_curve = performance.get("equity_curve", []) if isinstance(performance, dict) else []
    summary = summarize_performance(trades, equity_curve)
    adaptive_history_data = load_json(os.path.join(BASE_DIR, "adaptive_history.json"), {"history": []})
    adaptive_history = adaptive_history_data.get("history", []) if isinstance(adaptive_history_data, dict) else []
    adaptive_params = load_json(os.path.join(BASE_DIR, "adaptive_params.json"), {})
    ml_health = load_json(os.path.join(BASE_DIR, "ml_health.json"), {})
    dqn_health = load_json(os.path.join(BASE_DIR, "dqn_health.json"), {})
    ai_status = load_json(os.path.join(BASE_DIR, "ai_status.json"), {})
    readiness = get_paper_readiness_snapshot()
    return {
        "mode": "paper" if PAPER_TRADING else "live",
        "positions": positions if isinstance(positions, dict) else {},
        "pnl": pnl if isinstance(pnl, dict) else {},
        "logs": _tail_log(),
        "performance": {
            "summary": summary,
            "recent_trades": trades[-12:] if isinstance(trades, list) else [],
            "equity_curve": equity_curve[-80:] if isinstance(equity_curve, list) else [],
        },
        "learning": {
            "adaptive_params": adaptive_params if isinstance(adaptive_params, dict) else {},
            "adaptive_history": adaptive_history[-20:] if isinstance(adaptive_history, list) else [],
            "ml": ml_health if isinstance(ml_health, dict) else {},
            "dqn": dqn_health if isinstance(dqn_health, dict) else {},
            "ai": ai_status if isinstance(ai_status, dict) else {},
            "ai_providers": get_ai_provider_status(),
            "policy": get_learning_policy_status(),
            "paper_readiness": readiness,
        },
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    with lifecycle_lock:
        positions = load_json(os.path.join(BASE_DIR, "positions.json"), {})
        return jsonify(
            {
                "running": _managed_process_running(bot_process, BOT_PID_FILE, "main.py"),
                "arbitrage_running": _managed_process_running(arbitrage_process, ARBITRAGE_PID_FILE, "arbitrage_bot.py"),
                "mode": "paper" if PAPER_TRADING else "live",
                "paper_trading": PAPER_TRADING,
                "position_count": len(positions) if isinstance(positions, dict) else 0,
            }
        )


@app.route("/api/data")
def get_data():
    return jsonify(_dashboard_payload())


@app.route("/api/learning")
def get_learning():
    return jsonify(_dashboard_payload()["learning"])


@app.route("/api/start", methods=["POST"])
def start_bot():
    global bot_process
    with lifecycle_lock:
        if _managed_process_running(arbitrage_process, ARBITRAGE_PID_FILE, "arbitrage_bot.py"):
            return jsonify({"status": "error", "message": "Stop arbitrage before starting the strategy bot."}), 409
        if _managed_process_running(bot_process, BOT_PID_FILE, "main.py"):
            return jsonify({"status": "error", "message": "Strategy bot is already running."}), 409
        if not PAPER_TRADING:
            if not LIVE_TRADING_ACKNOWLEDGED:
                return jsonify(
                    {
                        "status": "error",
                        "message": "Live trading is locked until LIVE_TRADING_ACK is explicitly configured.",
                    }
                ), 409
            readiness = get_paper_readiness_snapshot()
            if not readiness.get("all_criteria_met"):
                return jsonify(
                    {
                        "status": "error",
                        "message": (
                            "Live trading remains blocked until the Paper checklist passes "
                            f"({readiness.get('passed_criteria', 0)}/{readiness.get('total_criteria', 0)})."
                        ),
                    }
                ), 409
        bot_process = _spawn("main.py")
        _write_pid(BOT_PID_FILE, bot_process.pid)
        return jsonify({"status": "success", "message": "Strategy bot started."})


@app.route("/api/stop", methods=["POST"])
def stop_bot():
    global bot_process
    with lifecycle_lock:
        if not PAPER_TRADING and _has_local_positions("positions.json"):
            return jsonify(
                {
                    "status": "error",
                    "message": "Cannot hard-stop while live local positions exist.",
                }
            ), 409
        bot_process = _stop_process(bot_process, BOT_PID_FILE, "main.py")
        return jsonify({"status": "success", "message": "Strategy bot stopped."})


@app.route("/api/arbitrage/start", methods=["POST"])
def start_arbitrage():
    global arbitrage_process
    with lifecycle_lock:
        if _managed_process_running(bot_process, BOT_PID_FILE, "main.py"):
            return jsonify({"status": "error", "message": "Stop the strategy bot before starting arbitrage."}), 409
        if _managed_process_running(arbitrage_process, ARBITRAGE_PID_FILE, "arbitrage_bot.py"):
            return jsonify({"status": "error", "message": "Arbitrage bot is already running."}), 409
        if not PAPER_TRADING and not LIVE_TRADING_ACKNOWLEDGED:
            return jsonify(
                {
                    "status": "error",
                    "message": "Live arbitrage is locked until LIVE_TRADING_ACK is explicitly configured.",
                }
            ), 409
        arbitrage_process = _spawn("arbitrage_bot.py")
        _write_pid(ARBITRAGE_PID_FILE, arbitrage_process.pid)
        return jsonify({"status": "success", "message": "Arbitrage bot started."})


@app.route("/api/arbitrage/stop", methods=["POST"])
def stop_arbitrage():
    global arbitrage_process
    with lifecycle_lock:
        if not PAPER_TRADING and _has_local_positions("arbitrage_positions.json"):
            return jsonify(
                {
                    "status": "error",
                    "message": "Cannot hard-stop while live arbitrage hedges exist.",
                }
            ), 409
        arbitrage_process = _stop_process(arbitrage_process, ARBITRAGE_PID_FILE, "arbitrage_bot.py")
        return jsonify({"status": "success", "message": "Arbitrage bot stopped."})


@app.route("/api/settings", methods=["GET", "POST"])
def manage_settings():
    if request.method == "POST":
        try:
            settings = _normalized_settings(request.get_json(silent=True))
            save_json(settings, SETTINGS_FILE)
        except (ValueError, OSError, TypeError) as exc:
            return jsonify({"status": "error", "message": str(exc)}), 400
        return jsonify(
            {
                "status": "success",
                "message": "Settings saved.",
                "settings": _settings_payload(settings),
            }
        )
    return jsonify(_settings_payload(_current_settings()))


@app.route("/api/skynet/evolve", methods=["POST"])
def skynet_evolve():
    if not SKYNET_EVOLUTION_ENABLED or not EXTERNAL_AI_ENABLED:
        return jsonify(
            {
                "status": "disabled",
                "message": "AI tự sửa code đã tắt; bot chỉ học từ ML/DQN cục bộ.",
            }
        ), 409
    if not skynet_lock.acquire(blocking=False):
        return jsonify({"status": "error", "message": "Skynet evolution is already running."}), 409

    def run_in_background():
        try:
            result = run_skynet_evolution()
            logging.info("Skynet evolution completed: %s", result.get("status"))
        except Exception as exc:
            logging.error("Skynet evolution failed: %s", exc)
        finally:
            skynet_lock.release()

    threading.Thread(target=run_in_background, daemon=True).start()
    return jsonify({"status": "processing", "message": "Skynet evolution is running for review."})


@app.route("/api/skynet/approve", methods=["POST"])
def skynet_approve():
    if not SKYNET_EVOLUTION_ENABLED or not EXTERNAL_AI_ENABLED:
        return jsonify(
            {
                "status": "disabled",
                "message": "Không thể áp dụng strategy do AI tạo khi chế độ AI ngoài đang tắt.",
            }
        ), 409
    if not skynet_lock.acquire(blocking=False):
        return jsonify(
            {"status": "error", "message": "Wait for the current Skynet review to finish."}
        ), 409
    pending_path = os.path.join(BASE_DIR, "pending_strategy.py")
    strategy_path = os.path.join(BASE_DIR, "strategy.py")
    try:
        if not os.path.exists(pending_path):
            return jsonify({"status": "error", "message": "No pending strategy is available."}), 404
        with open(pending_path, "r", encoding="utf-8") as handle:
            candidate = handle.read()
        valid, reason = validate_strategy_code(candidate)
        if not valid:
            return jsonify({"status": "error", "message": f"Strategy rejected: {reason}"}), 400
        temp_path = f"{strategy_path}.pending"
        with open(temp_path, "w", encoding="utf-8") as handle:
            handle.write(candidate)
        os.replace(temp_path, strategy_path)
        os.remove(pending_path)
        return jsonify({"status": "success", "message": "Reviewed strategy approved."})
    except OSError as exc:
        logging.error("Could not approve strategy: %s", exc)
        return jsonify({"status": "error", "message": "Could not approve strategy."}), 500
    finally:
        skynet_lock.release()


if __name__ == "__main__":
    os.makedirs(os.path.join(BASE_DIR, "templates"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, "static"), exist_ok=True)
    if not os.path.exists(SETTINGS_FILE):
        save_json({"trade_spot": True, "trade_futures": False, "leverage": 10}, SETTINGS_FILE)
    port = int(os.getenv("BOT_DASHBOARD_PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
