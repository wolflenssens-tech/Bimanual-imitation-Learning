"""Push a HIL-SERL checkpoint to the Hugging Face Hub under a NEW versioned repo name every time:
wolfL/bimanual_hilserl_v001, _v002, ... (private). Never overwrites an existing repo.

  python bimanual_push_model.py --checkpoint ~/outputs/train/<run>/checkpoints/last/pretrained_model
  (add --dry-run to only print the name it would use)

Also uploads bimanual_meta.json (max_delta_deg, fps) because the policy acts in delta space and the run script
must use the same step size.  Needs `hf auth login` (or HF_TOKEN) on the machine where you run it.
"""
import argparse
import json
import os
import re
import tempfile

from huggingface_hub import HfApi

PREFIX = "bimanual_hilserl"


def next_version_name(existing_repo_ids: list[str], owner: str, prefix: str = PREFIX) -> str:
    pat = re.compile(rf"^{re.escape(owner)}/{re.escape(prefix)}_v(\d+)$")
    versions = [int(m.group(1)) for r in existing_repo_ids if (m := pat.match(r))]
    return f"{owner}/{prefix}_v{max(versions, default=0) + 1:03d}"


def push_folder(folder: str, max_delta_deg: float = 5.0, fps: int = 10, dry_run: bool = False) -> str:
    """Push a pretrained_model folder to a NEW private versioned repo; returns the repo id."""
    folder = os.path.realpath(os.path.expanduser(folder))  # resolves the `last` symlink
    for f in ("config.json", "model.safetensors"):
        if not os.path.exists(os.path.join(folder, f)):
            raise FileNotFoundError(f"{folder} has no {f}: point it at a checkpoint's pretrained_model folder")

    api = HfApi()
    owner = api.whoami()["name"]
    existing = [m.id for m in api.list_models(author=owner, search=PREFIX)]
    repo_id = next_version_name(existing, owner)
    print(f"new repo: {repo_id}  (from {folder})")
    if dry_run:
        return repo_id

    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=False)
    api.upload_folder(repo_id=repo_id, repo_type="model", folder_path=folder, commit_message="HIL-SERL checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "bimanual_meta.json")
        with open(p, "w") as f:
            json.dump({"max_delta_deg": max_delta_deg, "fps": fps}, f)
        api.upload_file(path_or_fileobj=p, path_in_repo="bimanual_meta.json", repo_id=repo_id, repo_type="model")
    print(f"pushed (private): https://huggingface.co/{repo_id}")
    return repo_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="folder with config.json + model.safetensors (pretrained_model/)")
    ap.add_argument("--max-delta-deg", type=float, default=5.0, help="must equal max_delta_deg used in training")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    try:
        push_folder(args.checkpoint, args.max_delta_deg, args.fps, args.dry_run)
    except FileNotFoundError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
