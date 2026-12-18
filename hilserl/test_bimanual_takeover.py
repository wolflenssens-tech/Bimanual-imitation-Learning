"""Fake-leader tests for bimanual_takeover.LeaderTakeover (no hardware, no keyboard).
Run:  .venv\\Scripts\\python.exe test_bimanual_takeover.py"""
import numpy as np

import bimanual_takeover as bt
from bimanual_takeover import LeaderTakeover, Phase

JOINTS = [f"{s}_{j}.pos" for s in ("left", "right") for j in ("a", "b")]


class FakeLeader:
    feedback_features = {j: float for j in JOINTS}

    def __init__(self):
        self.torque = False
        self.pose = {j: 5.0 for j in JOINTS}
        self.log = []

    def enable_torque(self):
        self.torque = True
        self.log.append("on")

    def disable_torque(self):
        self.torque = False
        self.log.append("off")

    def get_action(self):
        return dict(self.pose)

    def send_feedback(self, fb):
        self.pose.update(fb)


def test_full_cycle():
    leader = FakeLeader()
    t = LeaderTakeover(leader, JOINTS, handover_s=0.1)
    pol, fol = np.full(4, 1.0, np.float32), np.full(4, 2.0, np.float32)

    assert np.allclose(t.act(pol, fol), pol) and not t.is_intervention  # AUTONOMOUS: policy drives

    t.press("enter")  # -> PAUSED: follower holds, leaders driven to follower pose
    assert np.allclose(t.act(pol, fol), fol) and t.phase == Phase.PAUSED
    assert all(abs(v - 2.0) < 1e-6 for v in leader.pose.values()) and leader.torque

    t.press("space")  # -> CORRECTING: torque off, leader action drives, intervention flag on
    leader.pose = {j: 9.0 for j in JOINTS}
    assert np.allclose(t.act(pol, fol), 9.0) and t.is_intervention and not leader.torque

    t.press("space")  # -> PAUSED, torque on (applied on the next act())
    assert np.allclose(t.act(pol, fol), fol)  # holds
    assert t.phase == Phase.PAUSED and leader.torque and not t.is_intervention

    t.press("enter")  # -> AUTONOMOUS, torque off, policy again
    assert np.allclose(t.act(pol, fol), pol) and t.phase == Phase.AUTONOMOUS and not leader.torque


def test_invalid_keys_and_stop():
    t = LeaderTakeover(FakeLeader(), JOINTS, handover_s=0.1)
    t.press("space")  # not allowed from AUTONOMOUS
    t.act(np.zeros(4), np.zeros(4))
    assert t.phase == Phase.AUTONOMOUS
    t.press("s"); t.press("r")  # unmapped keys are ignored
    t.act(np.zeros(4), np.zeros(4))
    assert t.phase == Phase.AUTONOMOUS and not t.stop_requested.is_set()
    t.press("esc")
    assert t.stop_requested.is_set()


def test_requires_actuated_teleop():
    class Passive:
        feedback_features = {}
    try:
        LeaderTakeover(Passive(), JOINTS)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_end_episode_leaves_correction_and_clears_keys():
    leader = FakeLeader()
    t = LeaderTakeover(leader, JOINTS, handover_s=0.1)
    pol, fol = np.zeros(4, np.float32), np.ones(4, np.float32)
    t.press("enter"); t.act(pol, fol); t.press("space"); t.act(pol, fol)
    assert t.is_intervention
    t.press("enter")  # a key pressed right at the end must not leak into the next episode
    t.end_episode()
    assert t.phase == Phase.AUTONOMOUS and not leader.torque
    assert np.allclose(t.act(pol, fol), pol)  # next episode: the policy drives again


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
