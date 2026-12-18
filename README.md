# Bi-manual RL

Teach two SO-101 arms to work together, with the robot on a laptop and the policy on a remote GPU server.

![Two follower arms above the workspace with two blocks](docs/images/follower-workspace.jpeg)

The example task is bimanual block stacking: *"Place a block in front, then stack another block on top of it."*
Everything runs on [LeRobot](https://github.com/huggingface/lerobot) 0.7.0. This repository holds the configs, scripts and
guides to record data, train on a server, run inference over an SSH tunnel, and improve the policy with human corrections.

## How it works

```mermaid
flowchart LR
  subgraph laptop["Laptop, next to the robot"]
    R["2 follower arms<br/>3 cameras"] --> C["lerobot-rollout<br/>SO-101.yaml"]
    C --> R
  end
  subgraph server["GPU server (ours is called Asylyx)"]
    S["lerobot-policy-server<br/>inference-server.yaml"]
  end
  C -- "joints + images" --> T(("SSH tunnel<br/>port 7447"))
  T --> S
  S -- "chunks of 12 joint targets" --> T
  T --> C
  H["Hugging Face Hub<br/>datasets and models"] --> S
```

The laptop needs no GPU. The server listens on its own localhost only, so the tunnel is the only way in.

## Run a policy on the robot

You need the [hardware](docs/01-hardware.md), an SSH login on a GPU machine, and LeRobot on both.

**Install, on both machines** (Python 3.12 or newer):

```
git clone https://github.com/wolflenssens-tech/Bi-manual-RL.git
cd Bi-manual-RL
pip install "lerobot[core-scripts,feetech,training,remote]==0.7.0"
```

**1. Open the tunnel and start the server.** From the laptop:

```
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:7447:127.0.0.1:7447 <user>@<gpu-server>
```

In that SSH session, inside the cloned repository:

```
lerobot-policy-server --config_path=configs/server/inference-server.yaml
```

**2. Start the robot.** In a second terminal on the laptop:

```
lerobot-rollout --config_path=configs/robot/SO-101.yaml --duration=90
```

Change the COM ports and camera numbers in `SO-101.yaml` to yours first. Keep a hand near the power switch on the first run.
Details and settings: [Inference](docs/04-inference.md).

## Guides

| # | Guide | What you do |
|---|---|---|
| 1 | [Hardware](docs/01-hardware.md) | Connect and calibrate the arms and cameras |
| 2 | [Recording](docs/02-recording.md) | Teleoperate, record and filter a dataset |
| 3 | [Training](docs/03-training.md) | Train ACT, SmolVLA or pi0.5 on a server or Slurm cluster |
| 4 | [Inference](docs/04-inference.md) | Run the policy remotely, and correct it with DAgger |
| 5 | [HIL-SERL](docs/05-hil-serl.md) | Online RL with a learned reward (experimental) |

## What is in here

| Folder | Contents |
|---|---|
| `configs/robot/` | Laptop configs: inference, DAgger, HIL-SERL and the live classifier test |
| `configs/server/` | Policy server config |
| `configs/training/` | Reward classifier training config |
| `training/` | Slurm script for pi0.5 |
| `data_tools/` | Record with a timer, replay, find bad episodes, trim idle tails |
| `hilserl/` | Bimanual actor, learner, leader takeover and tests |
| `hilserl/classifier/` | Build, relabel and evaluate the reward classifier dataset |
| `calibration/` | Calibration of our four arms, as an example |

## Status

| Part | State |
|---|---|
| Recording, ACT training, remote inference, DAgger | In use on our setup |
| Reward classifier | Works in our live test; no held-out test set yet |
| HIL-SERL actor and learner | Experimental: passes tests with fake hardware, no finished training run on the robot yet |

## Models and data

On Hugging Face, [wolfL](https://huggingface.co/wolfL):
[ACT](https://huggingface.co/wolfL/bimanual_act_v3) ·
[SmolVLA](https://huggingface.co/wolfL/bimanual_smolvla_v3) ·
[reward classifier](https://huggingface.co/wolfL/bimanual_reward_classifier) ·
[block stacking dataset](https://huggingface.co/datasets/wolfL/bimanual_block_stacking_v5)

Made by [Wolf Lenssens](https://github.com/wolflenssens-tech). Questions and fixes are welcome as GitHub issues.

## License

Copyright 2026 Wolf Lenssens. Licensed under [Apache-2.0](LICENSE).
