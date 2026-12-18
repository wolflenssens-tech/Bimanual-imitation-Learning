"""Fake-robot tests for bimanual_env.BimanualRobotEnv (no hardware).  Run: .venv\\Scripts\\python.exe test_bimanual_env.py"""
import numpy as np

from bimanual_env import BimanualRobotEnv

JOINTS = [f"{s}_{j}.pos" for s in ("left", "right") for j in
          ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]


def _raises(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


class FakeBiRobot:
    cameras = {"wrist": None, "top": None}  # like the real BiSOFollower: both arms' `wrist` collide here
    action_features = {j: float for j in JOINTS}
    observation_features = {**{j: float for j in JOINTS}, "left_wrist": (640, 480, 3),
                            "right_wrist": (640, 480, 3), "top": (480, 640, 3)}

    def __init__(self):
        self.is_connected = False
        self.pos = {j: 0.0 for j in JOINTS}
        self.sent = []

    def connect(self):
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        obs = dict(self.pos)
        obs["top"] = np.zeros((480, 640, 3), np.uint8)
        obs["left_wrist"] = np.zeros((640, 480, 3), np.uint8)
        obs["right_wrist"] = np.zeros((640, 480, 3), np.uint8)
        return obs

    def send_action(self, a):
        self.sent.append(dict(a))
        self.pos.update(a)
        return a


def test_obs_action_shapes():
    env = BimanualRobotEnv(FakeBiRobot(), fps=1000)
    obs, info = env.reset()
    assert obs["observation.state"].shape == (12,)
    assert sorted(k for k in obs if "images" in k) == [f"observation.images.{c}" for c in ("left_wrist", "right_wrist", "top")]
    for cam in ("top", "left_wrist", "right_wrist"):  # wrists are portrait in, still 128x128 out
        assert obs[f"observation.images.{cam}"].shape == (128, 128, 3)
    assert env.action_space.shape == (12,)
    assert env.observation_space.contains(obs)


def test_step_sends_12_joints_in_order():
    r = FakeBiRobot()
    env = BimanualRobotEnv(r, fps=1000)
    env.reset()
    a = np.arange(12, dtype=np.float32)
    obs, rew, term, trunc, info = env.step(a)
    assert list(r.sent[-1]) == JOINTS and list(r.sent[-1].values()) == list(a)
    assert rew == 0.0 and not term and not trunc
    assert np.allclose(obs["observation.state"], a)
    _raises(lambda: env.step(np.zeros(7, np.float32)))


def test_truncation_and_reset_pose():
    r = FakeBiRobot()
    pose = {j: 10.0 for j in JOINTS}
    env = BimanualRobotEnv(r, reset_pose=pose, reset_time_s=0.1, fps=1000, max_episode_steps=2)
    obs, _ = env.reset()
    assert np.allclose(obs["observation.state"], 10.0)
    env.step(obs["observation.state"])
    _, _, _, trunc, _ = env.step(obs["observation.state"])
    assert trunc
    _raises(lambda: BimanualRobotEnv(FakeBiRobot(), reset_pose={"left_gripper.pos": 1.0}))


def test_camera_stall_is_retried_then_raises():
    class Flaky(FakeBiRobot):
        stalls = 2
        def get_observation(self):
            if self.stalls > 0:
                self.stalls -= 1
                raise TimeoutError("latest frame is too old")
            return super().get_observation()
    env = BimanualRobotEnv(Flaky(), fps=1000)
    env.OBS_RETRY_WAIT_S = 0
    obs, _ = env.reset()  # 2 stalls, then a good frame: no exception
    assert obs["observation.state"].shape == (12,)
    dead = Flaky(); dead.stalls = 99
    env2 = BimanualRobotEnv(dead, fps=1000); env2.OBS_RETRY_WAIT_S = 0
    try:
        env2.reset(); raise AssertionError("should have raised")
    except TimeoutError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
