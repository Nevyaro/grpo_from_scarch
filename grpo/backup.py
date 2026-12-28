"""Copies a training run to a private Hugging Face repo, so a closed session loses at most a few steps."""
import os
import shutil
import tempfile
import time
from pathlib import Path


def _token():
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except ImportError:  # not on Kaggle
        return os.environ.get("HF_TOKEN")


class Backup:
    def __init__(self, repo_name: str, run_name: str):
        """Creates the repo and writes one small file, so a bad token fails before any GPU work."""
        from huggingface_hub import HfApi

        self.api = HfApi(token=_token())
        self.repo = f"{self.api.whoami()['name']}/{repo_name}"
        self.run = run_name
        self._retry(lambda: self.api.create_repo(self.repo, private=True, exist_ok=True))
        self._retry(lambda: self.api.upload_file(path_or_fileobj=b"ok\n", path_in_repo=f"{run_name}/started.txt",
                                                 repo_id=self.repo))

    def _retry(self, send, tries=5, wait=10):
        """Two runs writing to one repo can collide; wait a little and send again."""
        for attempt in range(1, tries + 1):
            try:
                return send()
            except Exception:
                if attempt == tries:
                    raise
                time.sleep(wait * attempt)

    def upload(self, ckpt: Path, results: Path) -> bool:
        """A failed upload is printed, not raised: training goes on and the next save tries again."""
        try:
            for folder, part in ((ckpt, "ckpt"), (results, "results")):
                if folder.exists():
                    self._retry(lambda: self.api.upload_folder(repo_id=self.repo, folder_path=str(folder),
                                                               path_in_repo=f"{self.run}/{part}"))
            print(f"[backup] uploaded to {self.repo}/{self.run}", flush=True)
            return True
        except Exception as e:
            print(f"[backup] FAILED, training continues: {e}", flush=True)
            return False

    def download(self, ckpt: Path, results: Path):
        with tempfile.TemporaryDirectory() as tmp:
            self.api.snapshot_download(self.repo, allow_patterns=[f"{self.run}/*"], local_dir=tmp)
            for part, folder in (("ckpt", ckpt), ("results", results)):
                source = Path(tmp) / self.run / part
                if source.exists():
                    shutil.copytree(source, folder, dirs_exist_ok=True)
