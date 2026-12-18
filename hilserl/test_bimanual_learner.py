"""Checks that the patched learner functions accept the way lerobot's learner actually calls them (keyword arguments by the real
parameter names), plus the delta conversion through the patch. Run: .venv\\Scripts\\python.exe test_bimanual_learner.py"""
import inspect
from types import SimpleNamespace

import torch

import lerobot.rl.learner as real
from bimanual_best import BestTracker
from bimanual_learner import build_patches


def test_patched_functions_accept_lerobots_keyword_calls():
    patches = build_patches(real, BestTracker(None, lambda f: "x"), 5.0)
    for name, patched in patches.items():
        params = inspect.signature(getattr(real, name)).parameters  # the ORIGINAL (lerobot) signature
        kwargs = {p: None for p in params}  # lerobot calls these with keyword arguments
        inspect.signature(patched).bind(**kwargs)  # raises TypeError if a parameter name does not match


def test_delta_conversion_through_the_patch():
    n = 3
    buf = SimpleNamespace(size=n, states={"observation.state": torch.zeros(n, 12)}, actions=torch.full((n, 12), 10.0))
    fake = SimpleNamespace(initialize_offline_replay_buffer=lambda cfg, device, storage_device: buf,
                           process_interaction_message=real.process_interaction_message,
                           save_training_checkpoint=real.save_training_checkpoint,
                           add_actor_information_and_train=real.add_actor_information_and_train)
    patched = build_patches(fake, BestTracker(None, lambda f: "x"), 5.0)["initialize_offline_replay_buffer"]
    out = patched(cfg=SimpleNamespace(resume=False), device="cpu", storage_device="cpu")  # keyword call like lerobot's
    assert out is buf and torch.allclose(buf.actions, torch.ones(n, 12))  # (10 - 0) / 5 = 2 -> clipped to 1
    buf.actions.fill_(10.0)
    patched(cfg=SimpleNamespace(resume=True), device="cpu", storage_device="cpu")
    assert torch.allclose(buf.actions, torch.full((n, 12), 10.0))  # resumed: not converted again


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
