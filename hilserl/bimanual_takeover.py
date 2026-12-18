"""Leader takeover for the bimanual env, the same handover lerobot's DAgger uses (plan step 3).

Phases and keys (enter = pause/resume, space = correction, esc or q = stop):
  AUTONOMOUS --enter--> PAUSED --space--> CORRECTING --space--> PAUSED --enter--> AUTONOMOUS
  Reward comes from the classifier only; there are no success / rerecord keys.

  AUTONOMOUS : the policy's action drives the followers; leaders are free (torque off).
  AUTONOMOUS -> PAUSED : followers hold; both leader arms are driven smoothly to the follower pose
                         (teleop_smooth_move_to), so there is no jump.
  PAUSED -> CORRECTING : leader torque off; you move the leaders, followers copy them (is_intervention=True).
  CORRECTING -> PAUSED : leader torque on again (leaders hold pose).
  PAUSED -> AUTONOMOUS : leader torque off, policy resumes.

Reuses lerobot.common.control_utils (teleop_smooth_move_to, teleop_supports_feedback) and
lerobot.utils.keyboard_input.create_key_listener, like lerobot/rollout/strategies/dagger.py.
"""
import enum
import threading

import numpy as np

from lerobot.common.control_utils import teleop_smooth_move_to, teleop_supports_feedback
from lerobot.utils.keyboard_input import create_key_listener


class Phase(enum.Enum):
    AUTONOMOUS = "autonomous"
    PAUSED = "paused"
    CORRECTING = "correcting"


_TRANSITIONS = {
    (Phase.AUTONOMOUS, "pause_resume"): Phase.PAUSED,
    (Phase.PAUSED, "pause_resume"): Phase.AUTONOMOUS,
    (Phase.PAUSED, "correction"): Phase.CORRECTING,
    (Phase.CORRECTING, "correction"): Phase.PAUSED,
}


class LeaderTakeover:
    def __init__(self, teleop, joint_names: list[str], pause_resume="enter", correction="space",
                 handover_s: float = 2.0):
        if not teleop_supports_feedback(teleop):
            raise ValueError("teleop must support feedback/torque (bi_so_leader does) for a smooth handover")
        self.teleop = teleop
        self.joint_names = joint_names
        self.keys = {pause_resume: "pause_resume", correction: "correction"}
        self.handover_s = handover_s
        self.phase = Phase.AUTONOMOUS
        self._pending: list[str] = []
        self._lock = threading.Lock()
        self.stop_requested = threading.Event()
        self._listener = None
        self._last_action: np.ndarray | None = None  # last action sent to the followers

    # ---- keyboard -------------------------------------------------------------------------------
    def start(self):
        self._listener = create_key_listener(
            self.press,
            controls_help=", ".join(f"{k}={v}" for k, v in self.keys.items()) + ", esc/q=stop",
        )
        if self._listener is None:
            raise RuntimeError("no keyboard backend available (need an interactive terminal)")

    def stop(self):
        if self._listener is not None:
            self._listener.stop()

    def press(self, key: str) -> None:
        """Route a key name; also callable directly (tests)."""
        if key in ("esc", "q"):
            self.stop_requested.set()
            return
        event = self.keys.get(key)
        if event is not None:
            with self._lock:
                self._pending.append(event)

    # ---- control --------------------------------------------------------------------------------
    @property
    def is_intervention(self) -> bool:
        return self.phase == Phase.CORRECTING

    def act(self, policy_action: np.ndarray, current_follower_action: np.ndarray) -> np.ndarray:
        """Return the 12-dim action to send this step. Applies pending key transitions first.

        `current_follower_action` = the follower's current joint positions (used to hold still while PAUSED
        and as the pose the leaders are driven to).
        """
        with self._lock:
            pending, self._pending = self._pending, []
        for event in pending:
            new = _TRANSITIONS.get((self.phase, event))
            if new is not None:
                self._transition(self.phase, new, current_follower_action)
                self.phase = new

        if self.phase == Phase.CORRECTING:
            leader = self.teleop.get_action()
            action = np.array([leader[j] for j in self.joint_names], dtype=np.float32)
        elif self.phase == Phase.PAUSED:
            action = np.asarray(current_follower_action, dtype=np.float32)  # hold
        else:
            action = np.asarray(policy_action, dtype=np.float32)
        self._last_action = action
        return action

    def _transition(self, old: Phase, new: Phase, follower_pose: np.ndarray) -> None:
        if (old, new) == (Phase.AUTONOMOUS, Phase.PAUSED):
            target = {j: float(v) for j, v in zip(self.joint_names, follower_pose, strict=True)}
            teleop_smooth_move_to(self.teleop, target, duration_s=self.handover_s)  # leaders -> follower pose
        elif (old, new) == (Phase.PAUSED, Phase.CORRECTING):
            self.teleop.disable_torque()
        elif (old, new) == (Phase.CORRECTING, Phase.PAUSED):
            self.teleop.enable_torque()
        elif (old, new) == (Phase.PAUSED, Phase.AUTONOMOUS):
            self.teleop.disable_torque()

    def end_episode(self) -> None:
        """Episode over (success or time limit): leave correction/pause, leaders free, next episode starts autonomous."""
        with self._lock:
            self._pending = []
        if self.phase != Phase.AUTONOMOUS:
            try:
                self.teleop.disable_torque()
            except Exception:
                pass
            self.phase = Phase.AUTONOMOUS

    def shutdown(self) -> None:
        self.stop()
        if self.phase != Phase.AUTONOMOUS:  # leave the leaders free
            try:
                self.teleop.disable_torque()
            except Exception:
                pass
