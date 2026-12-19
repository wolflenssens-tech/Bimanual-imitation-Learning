# Bimanual imitation learning

A tutorial for teaching two SO-101 robot arms to work together. You start with moving the arms by hand and end with a policy that runs on its own. After that you can improve it with DAgger and reinforcement learning.

<p align="center">
  <img src="docs/images/stacking.gif" alt="Two robot arms stack one block on another, seen from the left wrist, top and right wrist cameras" width="100%">
  <br>
  <sub>One of my demonstrations at double speed: left wrist, top and right wrist camera.</sub>
</p>

<p align="center">
  <a href="https://huggingface.co/models?author=wolfL&sort=created"><img src="https://img.shields.io/badge/Newest_models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Newest models on Hugging Face"></a>
  <a href="https://huggingface.co/datasets?author=wolfL&sort=created"><img src="https://img.shields.io/badge/Datasets-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Datasets on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-4ea1ff?style=for-the-badge" alt="Apache 2.0 license"></a>
</p>

The example task is *"Place a block in front, then stack another block on top of it."* Everything runs on [LeRobot](https://github.com/huggingface/lerobot) 0.7.0.

## How it works

You show the task a lot of times with the leader arms. A policy learns to copy you: it gets the camera images and joint positions and predicts where the joints should go next. When it makes a mistake on the robot, you take over and use that correction as new training data.

<img src="docs/images/learning-loop.svg" alt="Record, filter, train, run and correct, then train again" width="100%">

The policy runs on a GPU server and the robot runs from a laptop, so the laptop needs no GPU.

<img src="docs/images/setup.svg" alt="The laptop sends images and joint positions through an SSH tunnel to the GPU server, which returns joint targets" width="100%">

## Basics

Do these in order. At the end the robot runs your own policy.

| Step | Guide | What you do |
|---|---|---|
| 1 | [Setup](docs/01-setup.md) | Install LeRobot, connect the arms and cameras, calibrate |
| 2 | [Teleoperation](docs/02-teleoperation.md) | Move the robot with the leader arms |
| 3 | [Recording](docs/03-recording.md) | Record demonstrations and filter out the bad ones |
| 4 | [Training](docs/04-training.md) | Train ACT, SmolVLA or pi0.5 |
| 5 | [Inference](docs/05-inference.md) | Run the policy on the robot |

## Advanced

These improve a policy or train one with reinforcement learning. Start with DAgger, because it uses the same training as the basics.

| Step | Guide | How it learns |
|---|---|---|
| 6 | [DAgger](docs/06-dagger.md) | You correct the policy while it runs and train again on the corrections |
| 7 | [HIL-SERL](docs/07-hil-serl.md) (experimental) | A new policy learns on the robot. A classifier decides what counts as a success |
| 8 | [RLT](docs/08-rlt.md) (experimental) | A small network adjusts a trained SmolVLA. You press success or fail after each run |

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
| `calibration/` | Calibration files of my four arms, as an example |

## Status

| Part | State |
|---|---|
| Recording, ACT training, remote inference, DAgger | I use this on my setup |
| Reward classifier | Works in my live test, not yet tested on held-out data |
| HIL-SERL actor and learner | Experimental. Tested with fake hardware, no finished training run on the robot yet |

Made by [Wolf Lenssens](https://github.com/wolflenssens-tech). Questions and fixes are welcome as GitHub issues.

## License

Copyright 2026 Wolf Lenssens. Licensed under [Apache-2.0](LICENSE).
