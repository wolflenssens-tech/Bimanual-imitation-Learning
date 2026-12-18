"""Fake-robot tests for classifier/record_classifier.py; writes real (temporary) LeRobot datasets.
Run: .venv\\Scripts\\python.exe hilserl\\test_bimanual_recorder.py"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "classifier"))

import record_classifier as rc
from bimanual_env import BimanualRobotEnv
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from test_bimanual_env import JOINTS, FakeBiRobot

rc.beep = lambda freq: None


class Robot(FakeBiRobot):
    robot_type = "bi_so_follower"


class Leader:
    """Presses keys at chosen calls: {call number: key}. One call = one step (reset_time_s=0, so no reset steps)."""

    def __init__(self, keys, script, crash_at=None):
        self.keys, self.script, self.crash_at, self.n = keys, script, crash_at, 0

    def get_action(self):
        self.n += 1
        if self.n == self.crash_at:
            raise TimeoutError("camera stuck")
        if self.n in self.script:
            self.keys.press(self.script[self.n])
        return {j: float(self.n) for j in JOINTS}


def setup(root, script, resume=False, crash_at=None, **kw):
    cfg = SimpleNamespace(repo_id="test/rec", task="stack", num_episodes=2, episode_time_s=1e9, success_time_s=0.0, reset_time_s=0.0,
                          fps=10, resume=resume, push_to_hub=False, private=True)
    cfg.__dict__.update(kw)
    env = BimanualRobotEnv(Robot(), fps=10)
    env.dt = 0.0  # no waiting in tests
    keys = rc.Keys()
    return env, Leader(keys, script, crash_at), rc.open_dataset(cfg, env, root), keys, cfg


def column(ds, name):
    return np.asarray(ds.hf_dataset.with_format("numpy")[name]).reshape(-1)


def test_labels_and_reload():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp) / "ds"
        # ep 0: right arrow in step 3, then success_time_s = 3 steps; the up arrow in step 5 must be ignored.
        # ep 1: up arrow in its 4th step.  The clock counts steps, so the lengths are exact.
        env, leader, ds, keys, cfg = setup(root, {3: "right", 5: "up", 10: "up"}, success_time_s=3)
        assert rc.record(env, leader, ds, keys, cfg, clock=lambda: leader.n) == 2
        ds.finalize()
        back = LeRobotDataset("test/rec", root=root)
        assert back.fps == 10 and back.meta.total_episodes == 2
        assert list(column(back, "episode_index")) == [0] * 6 + [1] * 4
        assert list(column(back, "next.reward")) == [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
        assert list(column(back, "next.done")) == [False] * 5 + [True] + [False] * 3 + [True]
        x = back[4]  # recorded state is the one before the action: state = previous action
        assert float(x["action"][0]) == 5.0 and float(x["observation.state"][0]) == 4.0
        for cam in ("top", "left_wrist", "right_wrist"):
            assert tuple(x[f"observation.images.{cam}"].shape) == (3, 128, 128)


def test_resume_appends():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp) / "ds"
        env, leader, ds, keys, cfg = setup(root, {4: "up"}, num_episodes=1)
        assert rc.record(env, leader, ds, keys, cfg) == 1
        ds.finalize()
        env, leader, ds, keys, cfg = setup(root, {2: "right"}, resume=True, num_episodes=1, success_time_s=3)
        assert rc.record(env, leader, ds, keys, cfg, clock=lambda: leader.n) == 1
        ds.finalize()
        back = LeRobotDataset("test/rec", root=root)
        assert list(column(back, "episode_index")) == [0] * 4 + [1] * 5
        assert list(column(back, "next.reward")) == [0] * 4 + [0, 0, 1, 1, 1]
        try:
            setup(root, {}, resume=True, fps=30)
            raise AssertionError("fps mismatch must be refused")
        except SystemExit:
            pass


def test_time_limit_saves_as_failed():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env, leader, ds, keys, cfg = setup(Path(tmp) / "ds", {}, num_episodes=1, episode_time_s=3)
        assert rc.record(env, leader, ds, keys, cfg, clock=lambda: leader.n) == 1
        ds.finalize()
        assert list(column(LeRobotDataset("test/rec", root=Path(tmp) / "ds"), "next.reward")) == [0, 0, 0]


def test_main_keeps_saved_episodes_after_crash():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        home = Path(tmp)
        keys = rc.Keys()
        leader = Leader(keys, {4: "up"}, crash_at=7)  # ep 0 saved, crash inside ep 1
        leader.connect = leader.disconnect = lambda: None
        leader.is_connected = True
        listener = SimpleNamespace(stop=lambda: None)
        patches = dict(HF_LEROBOT_HOME=home, Keys=lambda: keys, make_teleoperator_from_config=lambda c: leader,
                       make_robot_from_config=lambda c: Robot(), create_key_listener=lambda f: listener)
        old = {k: getattr(rc, k) for k in patches}
        for k, v in patches.items():
            setattr(rc, k, v)
        try:
            cfg = rc.RecordConfig(robot=None, teleop=None, repo_id="test/rec", reset_time_s=0.0, episode_time_s=1e9)
            try:
                rc.main.__wrapped__(cfg)
                raise AssertionError("the camera error must still be shown")
            except TimeoutError:
                pass
            back = LeRobotDataset("test/rec", root=home / "test/rec")
            assert back.meta.total_episodes == 1 and len(back) == 4
            try:
                rc.check_target(cfg, home / "test/rec")
                raise AssertionError("an existing dataset must be refused without --resume")
            except SystemExit:
                pass
        finally:
            for k, v in old.items():
                setattr(rc, k, v)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
