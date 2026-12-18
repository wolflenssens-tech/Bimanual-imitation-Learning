"""Fake tests for bimanual_best (best-checkpoint tracking, stop message, push). Run: .venv\\Scripts\\python.exe test_bimanual_best.py"""
import os
import tempfile
import threading

from bimanual_best import STOP_KEY, BestTracker
from bimanual_takeover import LeaderTakeover
from test_bimanual_takeover import FakeLeader


def make_ckpt(root, step):
    d = os.path.join(root, "checkpoints", f"{step:06d}")
    os.makedirs(os.path.join(d, "pretrained_model"))
    for f in ("config.json", "model.safetensors"):
        open(os.path.join(d, "pretrained_model", f), "w").write(str(step))
    return d


def test_best_is_kept_and_pushed_once():
    pushed = []
    with tempfile.TemporaryDirectory() as root:
        t = BestTracker(root, lambda folder: pushed.append(open(os.path.join(folder, "config.json")).read()) or "r/v001")
        for r in (0, 0, 1, 1):  # mean 0.5 at checkpoint 1
            t.handle_message({"Episodic reward": r})
        assert t.on_checkpoint(make_ckpt(root, 1000))
        for r in (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0):  # window of 20 now all zero
            t.handle_message({"Episodic reward": r})
        assert not t.on_checkpoint(make_ckpt(root, 2000))  # worse: not kept
        for r in [1.0] * 20:
            t.handle_message({"Episodic reward": r})
        assert t.on_checkpoint(make_ckpt(root, 3000))  # mean 1.0: kept
        assert t.finish() == "r/v001" and t.finish() is None  # pushes once
        assert pushed == ["3000"]


def test_stop_message_sets_shutdown_and_is_not_an_episode():
    t, ev = BestTracker(None, lambda f: "x"), threading.Event()
    t.shutdown_event = ev
    assert not t.handle_message({"Episodic reward": 1.0})
    assert t.handle_message({"Interaction step": 5, STOP_KEY: True})
    assert ev.is_set() and len(t.rewards) == 1


def test_finish_without_checkpoint_pushes_nothing_and_push_failure_does_not_raise():
    called = []
    t = BestTracker("x", lambda f: called.append(f))
    assert t.finish() is None and not called
    with tempfile.TemporaryDirectory() as root:
        def boom(folder):
            raise RuntimeError("no login")
        t2 = BestTracker(root, boom)
        t2.on_checkpoint(make_ckpt(root, 1))
        assert t2.finish() is None  # logged, not raised


def test_q_and_esc_both_request_stop():
    leader = FakeLeader()
    leader.feedback_features = {j: float for j in leader.pose}
    take = LeaderTakeover(leader, list(leader.pose))
    take.press("q")
    assert take.stop_requested.is_set()
    take.stop_requested.clear()
    take.press("esc")
    assert take.stop_requested.is_set()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
