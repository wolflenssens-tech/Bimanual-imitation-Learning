# Bi-manual RL

Teach two SO-101 arms to work together. The robot runs from a laptop and the policy runs on a remote GPU server.

<p align="center">
  <img src="docs/images/stacking.gif" alt="Two robot arms stack one block on another, seen from the left wrist, top and right wrist cameras" width="100%">
  <br>
  <sub>A training demonstration at double speed: left wrist, top and right wrist camera.</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/models?author=wolfL&sort=created"><img src="https://img.shields.io/badge/Newest_models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Newest models on Hugging Face"></a>
  <a href="https://huggingface.co/datasets?author=wolfL&sort=created"><img src="https://img.shields.io/badge/Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Datasets on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4ea1ff?style=for-the-badge" alt="Apache 2.0 license"></a>
</p>

The example task is *"Place a block in front, then stack another block on top of it."* Everything runs on [LeRobot](https://github.com/huggingface/lerobot) 0.7.0.

## How it works

You record demonstrations, train a policy on them and run it on the robot. When it makes a mistake, you take over by hand. That correction becomes new training data.

<img src="docs/images/learning-loop.svg" alt="Record, filter, train, run and correct, then train again" width="100%">

The laptop needs no GPU. The server only listens on its own localhost, so the robot reaches it through an SSH tunnel.

<img src="docs/images/setup.svg" alt="The laptop sends images and joint positions through an SSH tunnel to the GPU server, which returns joint targets" width="100%">

## Run a policy on the robot

You need the [hardware](docs/01-hardware.md) and an SSH login on a GPU machine. LeRobot goes on both.

### Install on both machines

Use Python 3.12 or newer.

```
git clone https://github.com/wolflenssens-tech/Bi-manual-RL.git
cd Bi-manual-RL
pip install "lerobot[core-scripts,feetech,training,remote]==0.7.0"
```

### Start the server

Open the tunnel from the laptop:

```
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:7447:127.0.0.1:7447 <user>@<gpu-server>
```

Then run this in the same SSH session, inside the cloned repository:

```
lerobot-policy-server --config_path=configs/server/inference-server.yaml
```

### Start the robot

Put your own COM ports and camera numbers in `SO-101.yaml` first. Then open a second terminal on the laptop:

```
lerobot-rollout --config_path=configs/robot/SO-101.yaml --duration=90
```

Keep a hand near the power switch on the first run. The [inference guide](docs/04-inference.md) explains the settings.

## Improve a policy with RLT (experimental)

A trained SmolVLA gets a small RL head that learns from every run. SmolVLA itself never changes. You press a key for success or fail, and the head learns while you reset the blocks.

<img src="docs/images/rlt-loop.svg" alt="SmolVLA plans a move, a small RL head adjusts it by at most 5 degrees, the robot runs it, you press success or fail, and the head learns" width="100%">

The code, guide and full explanation are in their own repository: **[smolvla-RL](https://github.com/wolflenssens-tech/smolvla-RL)**. It uses the same arms, cameras and server as this one.

| | [HIL-SERL](docs/05-hil-serl.md) | RLT |
|---|---|---|
| Starts from | A policy that knows nothing | A trained SmolVLA |
| Reward | A classifier looks at the cameras | You press success or fail |
| Learns | While the robot runs | After each run |

## Guides

| # | Guide | What you do |
|---|---|---|
| 1 | [Hardware](docs/01-hardware.md) | Connect and calibrate the arms and cameras |
| 2 | [Recording](docs/02-recording.md) | Teleoperate, record and filter a dataset |
| 3 | [Training](docs/03-training.md) | Train ACT, SmolVLA or pi0.5 on a server or Slurm cluster |
| 4 | [Inference](docs/04-inference.md) | Run the policy remotely and correct it with DAgger |
| 5 | [HIL-SERL](docs/05-hil-serl.md) | Online RL with a learned reward (experimental) |

## What is in here

| Folder | Contents |
|---|---|
| `configs/robot/` | Laptop configs for inference, DAgger, HIL-SERL and the live classifier test |
| `configs/server/` | Policy server config |
| `configs/training/` | Reward classifier training config |
| `training/` | Slurm script for pi0.5 |
| `data_tools/` | Record with a timer, replay, find bad episodes, trim idle tails |
| `hilserl/` | Bimanual actor, learner, leader takeover and tests |
| `hilserl/classifier/` | Record, relabel and evaluate the reward classifier dataset |
| `calibration/` | Calibration files of our four arms, as an example |

## Status

| Part | State |
|---|---|
| Recording, ACT training, remote inference, DAgger | In use on our setup |
| Reward classifier | Works in our live test, not yet tested on held-out data |
| HIL-SERL actor and learner | Experimental. Tested with fake hardware, no finished training run on the robot yet |

Made by [Wolf Lenssens](https://github.com/wolflenssens-tech). Questions and fixes are welcome as GitHub issues.

## License

Copyright 2026 Wolf Lenssens. Licensed under [Apache-2.0](LICENSE).
