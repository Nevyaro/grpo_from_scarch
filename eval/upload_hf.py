"""Upload the chosen GRPO adapter and its model card to a public Hugging Face repo.

  python -m eval.upload_hf --adapter <folder with adapter_model.safetensors>

Needs a Kaggle secret HF_TOKEN with write access.
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi
from kaggle_secrets import UserSecretsClient

from grpo.data import REPO

NAME = "qwen2.5-1.5b-gsm8k-grpo-lora"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    adapter = Path(ap.parse_args().adapter)
    api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
    repo = f"{api.whoami()['name']}/{NAME}"
    api.create_repo(repo, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        api.upload_file(path_or_fileobj=str(adapter / name), path_in_repo=name, repo_id=repo)
    card = (REPO / "hf" / "model_card.md").read_text().replace("REPO_ID", repo)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
    print(f"https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
