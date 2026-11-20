"""Upload checkpoints to the Hugging Face Hub (glue code — intentionally complete).

The assignment requires every trained model to be on HF, with links in the
README and the writeup. The code.iiit.ac.in repo has a tiny storage quota, so
upload a minimal folder per checkpoint:

    model.safetensors   (or model.pt)
    config.json         (your TransformerConfig as JSON)
    tokenizer.json / tokenizer_config.json

Do NOT upload wandb logs, optimizer state, or raw training data.
Run `hf auth login` once before using this module.
"""
from __future__ import annotations

from pathlib import Path


def upload_checkpoint(
    local_dir: str | Path,
    repo_id: str,
    commit_message: str = "assignment 2 checkpoint",
) -> str:
    """Upload a local checkpoint folder to an HF model repo. Returns the URL.

    Example:
        url = upload_checkpoint("checkpoints/part1/moe_top1/final",
                                "your-hf-username/anlp-a2-moe-top1")
    """
    from huggingface_hub import HfApi  # local import: keep module importable offline

    local_dir = Path(local_dir)
    if not local_dir.is_dir():
        raise FileNotFoundError(f"checkpoint dir not found: {local_dir}")

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return f"https://huggingface.co/{repo_id}"
