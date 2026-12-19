# 4. Training

Training runs on the GPU server. It downloads your dataset from Hugging Face and uploads the finished model there, so run `hf auth login` on the server first.

## Which model

| Model | Use it when |
|---|---|
| ACT | You start. It is your baseline |
| SmolVLA | ACT roughly works and you want more capacity on a normal GPU server |
| pi0.5 | You have an A100-class GPU and a clean dataset |

Diffusion needs the same frame size for all cameras. It does not work here, because the wrist cameras are rotated.

Start with ACT. It trains fastest and shows if your data is good enough. If ACT cannot roughly do the task, fix the data before you try a bigger model.

## ACT

```bash
lerobot-train \
  --dataset.repo_id=<hf-user>/<dataset> \
  --policy.type=act --policy.device=cuda \
  --policy.repo_id=<hf-user>/<model> \
  --output_dir=outputs/act_100k --job_name=act_100k \
  --batch_size=8 --num_workers=8 --steps=100000 --save_freq=20000
```

## SmolVLA

Needs `pip install "lerobot[smolvla]==0.7.0"`.

```bash
lerobot-train \
  --dataset.repo_id=<hf-user>/<dataset> \
  --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda \
  --policy.repo_id=<hf-user>/<model> \
  --output_dir=outputs/smolvla --job_name=smolvla \
  --batch_size=32 --steps=20000
```

## pi0.5 on a Slurm cluster

[`training/train_pi05.sh`](../training/train_pi05.sh) is written for DelftBlue (one A100, 24 hours). On another cluster, change the
`#SBATCH` lines, the `module load` line and the dataset owner (`wolfL`). It expects a conda environment called `lerobot` with
`lerobot[training,pi]`.

Compute nodes have no internet. Download the dataset and the base model on the login node first:

```bash
export HF_HOME=/scratch/$USER/hf
hf download lerobot/pi05_base
hf download <hf-user>/<dataset> --repo-type dataset --local-dir /scratch/$USER/datasets/<dataset>
sbatch --account=<your-account> training/train_pi05.sh <dataset> <run-name>
```

| Job state | What to do |
|---|---|
| `PENDING` | Wait. `squeue -j <job> --start` shows the expected start |
| `RUNNING` | Leave it |
| `FAILED` | `grep -nE "Error\|Traceback\|out of memory" train_<job>.out` |
| `COMPLETED` | Upload the model with the command below |

```bash
hf upload <hf-user>/<model> /scratch/$USER/outputs/<run-name>/checkpoints/last/pretrained_model
```

Next: [Inference](05-inference.md)
