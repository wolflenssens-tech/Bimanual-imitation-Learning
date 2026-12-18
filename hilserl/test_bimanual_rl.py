"""Fake robot / leader / policy tests for bimanual_rl (no hardware, no gRPC).
Run:  .venv\\Scripts\\python.exe test_bimanual_rl.py"""
from types import SimpleNamespace

import numpy as np
import torch

from bimanual_env import BimanualRobotEnv
from bimanual_rl import ActorLoop, convert_offline_actions_to_delta, delta_to_target, target_to_delta
from bimanual_takeover import LeaderTakeover, Phase
from test_bimanual_env import JOINTS, FakeBiRobot
from test_bimanual_takeover import FakeLeader

KEYS = ["observation.state", "observation.images.top"]
MAXD = 5.0


def make_loop(prob=lambda obs: 0.0, hold=2):
    robot = FakeBiRobot()
    leader = FakeLeader()
    leader.feedback_features = {j: float for j in JOINTS}
    leader.pose = {j: 0.0 for j in JOINTS}  # FakeLeader's default pose uses the takeover test's joint names
    env = BimanualRobotEnv(robot, fps=1000, max_episode_steps=50)
    take = LeaderTakeover(leader, env.joint_names, handover_s=0.1)
    loop = ActorLoop(env, take, lambda obs: np.full(12, 0.5, np.float32), prob, KEYS, MAXD, success_threshold=0.7,
                     hold_steps=hold)
    loop.reset()
    return loop, robot, leader, take


def test_conversions():
    s = np.zeros(12)
    assert np.allclose(delta_to_target(np.full(12, 0.5), s, MAXD), 2.5)
    assert np.allclose(delta_to_target(np.full(12, 9.0), s, MAXD), 5.0)  # clipped to 1.0 * max_delta
    assert np.allclose(target_to_delta(np.full(12, 100.0), s, MAXD), 1.0)
    assert np.allclose(target_to_delta(np.full(12, -2.5), s, MAXD), -0.5)


def test_autonomous_step_records_delta_transition():
    loop, robot, _, _ = make_loop()
    r = loop.step()
    assert np.allclose(list(robot.sent[-1].values()), 2.5)  # state 0 + 0.5 * 5
    t = r.transition
    assert t is not None and not r.is_intervention and not r.done
    assert t["action"].shape == (1, 12) and torch.allclose(t["action"], torch.full((1, 12), 0.5))
    assert t["state"]["observation.state"].shape == (1, 12)
    assert t["state"]["observation.images.top"].shape == (1, 3, 128, 128)
    assert set(t["next_state"]) == set(KEYS) and t["complementary_info"]["is_intervention"] is False


def test_pause_drops_transition_then_correction_is_intervention():
    loop, robot, leader, take = make_loop()
    loop.step()
    take.press("enter")
    r = loop.step()  # handover step: PAUSED, nothing recorded
    assert take.phase == Phase.PAUSED and r.transition is None
    r = loop.step()  # still paused: follower holds
    assert r.transition is None
    take.press("space")
    loop.step()  # transition step: dropped
    cur = loop.obs["observation.state"]
    leader.pose = {j: float(cur[i] + 10.0) for i, j in enumerate(JOINTS)}  # leader 10 deg ahead
    r = loop.step()
    assert take.phase == Phase.CORRECTING and r.is_intervention and r.transition is not None
    assert torch.allclose(r.transition["action"], torch.ones(1, 12))  # 10 deg / 5 clipped to 1.0
    assert r.transition["complementary_info"]["is_intervention"] is True


def test_success_after_hold_steps_terminates():
    loop, *_ = make_loop(prob=lambda obs: 0.9, hold=2)
    r1 = loop.step()
    assert not r1.done and r1.reward == 0.0
    r2 = loop.step()
    assert r2.done and r2.reward == 1.0 and r2.transition["done"] is True


def test_truncation_at_max_steps():
    loop, *_ = make_loop()
    res = [loop.step() for _ in range(50)]
    assert res[-1].truncated and not any(r.truncated for r in res[:-1])


def test_offline_action_conversion():
    n = 4
    buf = SimpleNamespace(
        size=n,
        states={"observation.state": torch.zeros(n + 2, 12)},
        actions=torch.tensor([[2.5] * 12, [-100.0] * 12, [0.0] * 12, [5.0] * 12, [7.0] * 12, [7.0] * 12]),
    )
    convert_offline_actions_to_delta(buf, MAXD)
    assert torch.allclose(buf.actions[:4, 0], torch.tensor([0.5, -1.0, 0.0, 1.0]))
    assert buf.actions[4, 0] == 7.0  # beyond buffer.size untouched



def test_fire_dumper_saves_limited_pngs(tmp_path=None):
    import os
    import tempfile

    from bimanual_rl import FireDumper

    d = tempfile.mkdtemp()
    keys = ["observation.images.left_wrist", "observation.images.right_wrist", "observation.images.top"]
    obs = {k: np.full((128, 128, 3), 100 + i, np.uint8) for i, k in enumerate(keys)}
    dm = FireDumper(d, every=2, max_files=3)
    saved = [dm.maybe(obs, keys, 0.9, i) for i in range(10)]
    assert saved[:4] == [True, False, True, False] and sum(saved) == 3  # every 2nd, capped at 3
    files = sorted(os.listdir(d))
    assert len(files) == 3 and files[0] == "step000000_p0.90.png"
    import cv2
    assert cv2.imread(os.path.join(d, files[0])).shape == (128, 384, 3)  # 3 tiles side by side
    assert FireDumper("", 1, 5).maybe(obs, keys, 0.9, 0) is False  # disabled when dump_dir is empty


def test_reset_countdown():
    import threading

    from bimanual_rl import reset_countdown

    said, slept = [], []
    stop, shut = threading.Event(), threading.Event()
    assert reset_countdown(3, stop, shut, say=said.append, sleep=slept.append) is True
    assert "RESET THE ENVIRONMENT" in said[0] and [m for m in said if "starts in" in m] == [
        "    next episode starts in 3 s", "    next episode starts in 2 s", "    next episode starts in 1 s"]
    assert slept == [1.0, 1.0, 1.0] and "GO" in said[-1]
    stop.set()  # q/esc during the countdown: do not start the next episode
    assert reset_countdown(8, stop, shut, say=lambda m: None, sleep=lambda s: None) is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
