"""Run `lerobot-record` with a clear start/reset banner, beeps and a running timer.

Usage: identical to `lerobot-record`, just swap the command:

    python record_with_timer.py --robot.type=bi_so_follower ... --dataset.episode_time_s=30

Only what is printed/beeped changes. Recording, dataset writing and upload are LeRobot's own code.
LeRobot announces phases through `log_say`; this wrapper wraps that function (in the record
module only), so nothing inside the installed lerobot package is edited.
"""

import re
import sys
import threading
import time

from lerobot.scripts import lerobot_record

EPISODE_TICK_S = 5  # print elapsed time every N seconds while recording
RESET_TICK_S = 2  # print remaining time every N seconds during reset


def _arg_float(name: str, default: float) -> float:
    """Read `--dataset.<name>=<value>` from argv; fall back to LeRobot's default."""
    for arg in sys.argv[1:]:
        match = re.fullmatch(rf"--dataset\.{name}=([0-9.]+)", arg)
        if match:
            return float(match.group(1))
    return default


EPISODE_TIME_S = _arg_float("episode_time_s", 60)
RESET_TIME_S = _arg_float("reset_time_s", 60)

_stop = threading.Event()


def _beep(freq: int, ms: int) -> None:
    """Non-blocking beep (Windows only; silently skipped elsewhere)."""
    try:
        import winsound

        threading.Thread(target=winsound.Beep, args=(freq, ms), daemon=True).start()
    except ImportError:
        pass


def _stop_timer() -> None:
    _stop.set()


def _start_timer(label: str, total_s: float, tick_s: float, count_down: bool) -> None:
    """Print a progress line every `tick_s` seconds until stopped or `total_s` is reached."""
    global _stop
    _stop.set()  # stop any previous timer
    stop = _stop = threading.Event()
    start = time.perf_counter()

    def run() -> None:
        while not stop.wait(tick_s):
            elapsed = time.perf_counter() - start
            if elapsed >= total_s:
                return
            shown = total_s - elapsed if count_down else elapsed
            suffix = "s left" if count_down else f"/ {total_s:.0f} s"
            print(f"      [{label}] {shown:4.0f} {suffix}", flush=True)

    threading.Thread(target=run, daemon=True).start()


def _banner(text: str) -> None:
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}", flush=True)


_original_log_say = lerobot_record.log_say


def log_say_with_timer(text: str, *args, **kwargs):
    if text.startswith("Recording episode"):
        _banner(f">>> {text.upper()} - GO! ({EPISODE_TIME_S:.0f} s, Right arrow = finish early)")
        _beep(1200, 250)
        _start_timer("recording", EPISODE_TIME_S, EPISODE_TICK_S, count_down=False)
    elif text == "Reset the environment":
        _stop_timer()
        _banner(f"||| RESET - place the blocks ({RESET_TIME_S:.0f} s, Right arrow = skip)")
        _beep(500, 250)
        _start_timer("reset", RESET_TIME_S, RESET_TICK_S, count_down=True)
    elif text in ("Re-record episode", "Stop recording", "Exiting"):
        _stop_timer()
    return _original_log_say(text, *args, **kwargs)


lerobot_record.log_say = log_say_with_timer

if __name__ == "__main__":
    lerobot_record.main()
