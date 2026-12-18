"""Bimanual HIL-SERL ACTOR (runs on the laptop next to the robot). Like lerobot.rl.actor, but with the bimanual env,
delta joint actions, the classifier reward and the DAgger-style leader takeover (see bimanual_rl.py).

  python bimanual_actor.py --config_path=SO-101.hilserl.yaml --policy.device=cpu

The learner runs separately (bimanual_learner.py, e.g. on asylyx) and the two talk over gRPC
(policy.actor_learner_config.learner_host / learner_port).  Keys: enter = pause/resume, space = correction, esc = stop.
"""
import lerobot.rl.actor as lerobot_actor
from bimanual_rl import BimanualRLConfig, act_with_policy_bimanual
from lerobot.cameras import opencv  # noqa: F401
from lerobot.configs import parser
from lerobot.robots import bi_so_follower  # noqa: F401
from lerobot.teleoperators import bi_so_leader  # noqa: F401


@parser.wrap()
def main(cfg: BimanualRLConfig):
    lerobot_actor.act_with_policy = act_with_policy_bimanual  # actor_cli calls this module-level name directly
    lerobot_actor.actor_cli.__wrapped__(cfg)  # skip lerobot's own config parsing, reuse its queues / gRPC threads


if __name__ == "__main__":
    main()
