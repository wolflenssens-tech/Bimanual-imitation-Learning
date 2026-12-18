"""Keyboard and leader-arm takeover for RLT. Started as a copy of the HIL-SERL one; the two are independent.

  enter = success (ends the run)     delete = fail (ends the run)     esc or q = quit
  tab = pause / resume               space = start / stop correcting while paused

On pause the leader arms move to the pose of the robot, so there is no jump when you take over.
"""
import enum
import threading

import numpy as np

from lerobot.common.control_utils import teleop_smooth_move_to, teleop_supports_feedback
from lerobot.utils import keyboard_input


class Phase(enum.Enum):
    AUTO = "policy drives"
    PAUSED = "paused"
    HUMAN = "you drive"


NEXT = {(Phase.AUTO, "pause"): Phase.PAUSED, (Phase.PAUSED, "pause"): Phase.AUTO,
        (Phase.PAUSED, "correct"): Phase.HUMAN, (Phase.HUMAN, "correct"): Phase.PAUSED}
KEYS = {"enter": "success", "delete": "fail", "tab": "pause", "space": "correct", "esc": "quit", "q": "quit"}


class Keyboard:
    """Collects key presses. NOTE: on Windows it hears keys typed in ANY window."""

    def __init__(self):
        self._events: list[str] = []
        self._lock = threading.Lock()
        self._listener = None

    def start(self) -> None:
        if keyboard_input.keyboard is not None:  # LeRobot does not know the Delete key
            keyboard_input._PYNPUT_KEY_NAMES[keyboard_input.keyboard.Key.delete] = "delete"
        self._listener = keyboard_input.create_key_listener(self.press)
        if self._listener is None:
            raise RuntimeError("no keyboard available: start this in a normal terminal")

    def press(self, key: str) -> None:
        if key in KEYS:
            with self._lock:
                self._events.append(KEYS[key])

    def take(self) -> list[str]:
        with self._lock:
            events, self._events = self._events, []
        return events

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()


class Takeover:
    def __init__(self, teleop, joint_names: list[str], handover_s: float = 2.0):
        if teleop is not None and not teleop_supports_feedback(teleop):
            raise ValueError("these leader arms cannot be moved by the computer, so a smooth takeover is impossible")
        self.teleop, self.joint_names, self.handover_s = teleop, joint_names, handover_s
        self.phase = Phase.AUTO

    def event(self, name: str, joints: np.ndarray) -> bool:
        """Returns True if the phase changed."""
        new = NEXT.get((self.phase, name))
        if new is None or (new is Phase.HUMAN and self.teleop is None):
            return False
        if self.teleop is not None:
            if new is Phase.PAUSED and self.phase is Phase.AUTO:
                teleop_smooth_move_to(self.teleop, dict(zip(self.joint_names, map(float, joints), strict=True)),
                                      duration_s=self.handover_s)
            elif new is Phase.PAUSED:
                self.teleop.enable_torque()
            else:
                self.teleop.disable_torque()
        self.phase = new
        print(f"  [{new.value}]", flush=True)
        return True

    def leader(self) -> np.ndarray:
        action = self.teleop.get_action()
        return np.array([action[j] for j in self.joint_names], dtype=np.float32)

    def release(self) -> None:
        """End of a run: leaders free, next run starts with the policy."""
        if self.teleop is not None and self.phase is not Phase.AUTO:
            self.teleop.disable_torque()
        self.phase = Phase.AUTO
