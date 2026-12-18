"""Fake tests for bimanual_run_policy / bimanual_push_model. Run: .venv\\Scripts\\python.exe test_bimanual_run.py"""
import json
import os
import tempfile

import numpy as np

from bimanual_env import BimanualRobotEnv
from bimanual_push_model import next_version_name
from bimanual_run_policy import META_FILE, read_meta, run_episode
from test_bimanual_env import FakeBiRobot


def test_next_version_name():
    assert next_version_name([], "wolfL") == "wolfL/bimanual_hilserl_v001"
    ex = ["wolfL/bimanual_hilserl_v001", "wolfL/bimanual_hilserl_v009", "wolfL/other_v500", "x/bimanual_hilserl_v77"]
    assert next_version_name(ex, "wolfL") == "wolfL/bimanual_hilserl_v010"


def test_run_episode_applies_deltas_until_truncation():
    robot = FakeBiRobot()
    env = BimanualRobotEnv(robot, fps=1000, max_episode_steps=7)
    steps = run_episode(env, lambda obs: np.full(12, 1.0, np.float32), 2.0)
    assert steps == 7 and len(robot.sent) >= 7
    assert np.allclose(list(robot.sent[0].values()), 2.0)  # state 0 + 1.0 * 2 deg


def test_run_episode_stop():
    env = BimanualRobotEnv(FakeBiRobot(), fps=1000, max_episode_steps=50)
    n = {"i": 0}

    def stop():
        n["i"] += 1
        return n["i"] > 3

    assert run_episode(env, lambda o: np.zeros(12, np.float32), 5.0, stop) == 3


def test_read_meta_local():
    with tempfile.TemporaryDirectory() as d:
        assert read_meta(d) == {}
        json.dump({"max_delta_deg": 2.0}, open(os.path.join(d, META_FILE), "w"))
        assert read_meta(d)["max_delta_deg"] == 2.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
