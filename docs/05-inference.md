# 5. Inference

Inference means running the trained policy on the robot. The laptop sends images and joint positions to the GPU server. The server sends back an action chunk: the joint targets for the next steps.

<img src="images/setup.svg" alt="The laptop sends images and joint positions through an SSH tunnel to the GPU server, which returns joint targets" width="100%">

## Run the policy

### 1. Start the server

The server only listens on its own localhost, so the laptop reaches it through an SSH tunnel. Open the tunnel from the laptop:

```
ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:7447:127.0.0.1:7447 <user>@<gpu-server>
```

Set your model in `model.repo_or_path` in [`inference-server.yaml`](../configs/server/inference-server.yaml) on the server. Then run this in the same SSH session, inside the cloned repository:

```
lerobot-policy-server --config_path=configs/server/inference-server.yaml
```

### 2. Start the robot

Put your own COM ports and camera numbers in [`SO-101.yaml`](../configs/robot/SO-101.yaml) first. Then open a second terminal on the laptop:

```
lerobot-rollout --config_path=configs/robot/SO-101.yaml --duration=90
```

Keep a hand near the power switch on the first run.

## The two files must agree

The laptop and the server each read their own config file. These parts must match:

| | Laptop: `configs/robot/SO-101.yaml` | Server: `configs/server/inference-server.yaml` |
|---|---|---|
| Address | `inference.endpoint` | `zenoh.listen_endpoints` |
| Deployment name | `inference.deployment` | `deployment` |
| Units | `inference.semantics` | `semantics` |
| Cameras | names and sizes | `features` |

To switch to another model, change only `model.repo_or_path` on the server and restart it. The model must use the same 12 joints and the
same three cameras. Private models need `hf auth login` on the server.

## Settings worth tuning

| Setting | File | Mine | Effect |
|---|---|---|---|
| `execution.n_action_steps` | server | 15 | Steps per chunk. Lower reacts faster but moves less smoothly |
| `blend_steps`, `blend_weight` | laptop | 10, 0.5 | Smooths the change from one chunk to the next |
| `max_relative_target` | laptop | 10 | Limits each joint to 10 degrees per step. Keep it on |
| `task` | laptop | block stacking | Use the exact text from your dataset |

## Without a server

A small model such as ACT can run on the laptop. Use the robot arguments from [Recording](03-recording.md) with:

```
lerobot-rollout --strategy.type=base --policy.path=<hf-user>/<model> --device=cpu --fps=30 --duration=30 --task="<task>" <robot arguments>
```

## Problems

| Symptom | Check |
|---|---|
| Rollout cannot connect | Is the tunnel open? Has the server finished loading the model? |
| Tunnel closes at once | Port 7447 is in use on the laptop. Close the old SSH session |
| Arms shake | Raise `n_action_steps` and keep blending on |
| Policy ignores the block | Are the wrist cameras swapped, or have the camera numbers changed? |

That is the end of the basics. If the policy works but still makes mistakes, continue with [DAgger](06-dagger.md).
