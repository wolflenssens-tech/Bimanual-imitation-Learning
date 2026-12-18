# 4. Inference

The [README](../README.md#run-a-policy-on-the-robot) has the commands. The laptop and the server each read their own config file.

<img src="images/setup.svg" alt="The laptop sends images and joint positions through an SSH tunnel to the GPU server, which returns joint targets" width="100%">

## The two files must agree

| | Laptop: `configs/robot/SO-101.yaml` | Server: `configs/server/inference-server.yaml` |
|---|---|---|
| Address | `inference.endpoint` | `zenoh.listen_endpoints` |
| Deployment name | `inference.deployment` | `deployment` |
| Units | `inference.semantics` | `semantics` |
| Cameras | names and sizes | `features` |

To switch model, change only `model.repo_or_path` on the server and restart it. The model must use the same 12 joints and the
same three cameras. Private models need `hf auth login` on the server.

## Settings worth tuning

| Setting | File | Ours | Effect |
|---|---|---|---|
| `execution.n_action_steps` | server | 15 | Steps per chunk. Lower reacts faster but moves less smoothly |
| `blend_steps`, `blend_weight` | laptop | 10, 0.5 | Smooths the change from one chunk to the next |
| `max_relative_target` | laptop | 10 | Limits each joint to 10 degrees per step. Keep it on |
| `task` | laptop | block stacking | Use the exact text from your dataset |

## Without a server

A small model such as ACT can run on the laptop. Use the robot arguments from [Recording](02-recording.md) with:

```
lerobot-rollout --strategy.type=base --policy.path=<hf-user>/<model> --device=cpu --fps=30 --duration=30 --task="<task>" <robot arguments>
```

## DAgger: correct the policy while it runs

The policy drives. When it is about to fail, you take over with the leader arms. Your correction is saved as training data.

The server stays the same. Only the laptop config changes. Set `dataset.repo_id` to your own account first.

```
lerobot-rollout --config_path=configs/robot/SO-101.dagger.yaml
```

| Key | Action |
|---|---|
| Enter | Pause or resume the policy. On pause, the leaders move to match the followers |
| Space | Start or stop a correction |
| U | Upload the corrections to Hugging Face |
| Esc | End the session |

For one correction, press Enter, then Space. Move the arms. Press Space and Enter again to hand back control.

If you take over near the end, finish the task and return the arms to their start position. Keep only successful corrections.

Remove the `intervention` column before you merge the corrections into your dataset:

```
lerobot-edit-dataset --repo_id=<hf-user>/<rollout dataset> --new_repo_id=<hf-user>/<new name> --operation.type=remove_feature --operation.feature_names="['intervention']"
```

Then [train](03-training.md) again. Repeat this for a few rounds.

## Problems

| Symptom | Check |
|---|---|
| Rollout cannot connect | Is the tunnel open? Has the server finished loading the model? |
| Tunnel closes at once | Port 7447 is in use on the laptop. Close the old SSH session |
| Arms shake | Raise `n_action_steps` and keep blending on |
| Policy ignores the block | Are the wrist cameras swapped, or have the camera numbers changed? |

Next: [HIL-SERL](05-hil-serl.md)
