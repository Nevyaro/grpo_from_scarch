"""Phase 6: score the frozen GRPO and SFT models on the test sets, once.

  python -m eval.final_eval

Models were chosen on validation BEFORE this run (DECISIONS.md D17). Base-model results already
exist from Phase 1 with the same settings and are not re-run. Finished outputs are skipped, so
after a crash you can run it again without scoring anything twice.
"""
import glob
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from eval.compare import compare
from grpo.data import REPO

#        name    checkpoint folder  validation accuracy it was chosen with
MODELS = [("grpo", "main_lr5e5", 0.842), ("sft", "sft_lr5e5", 0.718)]
ZIPS = ["main_lr5e5.zip", "sft.zip"]
UNPACKED = Path("/kaggle/working/adapters")
PREDS = REPO / "results" / "preds"


def find_adapter(run: str, roots) -> str | None:
    for root in roots:
        hits = sorted(glob.glob(f"{root}/**/checkpoints/{run}/best/adapter_config.json", recursive=True))
        if hits:
            return str(Path(hits[0]).parent)
    return None


def unpack_zips():
    """Adapters can come from an added Kaggle input, or from the private Hugging Face backup."""
    zips = [z for name in ZIPS for z in glob.glob(f"/kaggle/input/**/{name}", recursive=True)]
    missing = [name for name in ZIPS if not any(z.endswith(name) for z in zips)]
    try:
        from huggingface_hub import HfApi, hf_hub_download
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
        repo = HfApi(token=token).whoami()["name"] + "/grpo-main-backup"
        files = HfApi(token=token).list_repo_files(repo)
        zips += [hf_hub_download(repo, name, token=token) for name in missing if name in files]
    except Exception as e:  # no secret or no repo: the Kaggle inputs may be enough
        print(f"[final] Hugging Face backup not used ({type(e).__name__})")
    for z in zips:
        zipfile.ZipFile(z).extractall(UNPACKED / Path(z).stem)


def run(module: str, *args: str):
    print(f"\n===== {module} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-m", module, *args], check=True, cwd=REPO)


def main():
    import lm_eval.tasks.ifeval.utils  # noqa: F401  fail now, not after an hour of GPU time

    unpack_zips()
    adapters = {name: find_adapter(folder, ["/kaggle/input", str(UNPACKED)]) for name, folder, _ in MODELS}
    print("[final] adapters:", adapters)
    missing = [folder for name, folder, _ in MODELS if not adapters[name]]
    if missing:
        sys.exit(f"[final] adapter not found for {missing}: add that notebook's output as an input")

    # 1) both adapters must reproduce their validation score before the test set is touched
    for name, _, expected in MODELS:
        out = f"{name}_valcheck"
        if not (PREDS / f"{out}.csv").exists():
            run("eval.gsm8k_eval", "--split", "val", "--prompt", "fewshot", "--adapter", adapters[name],
                "--run-name", out, "--show", "0")
        got = json.loads((PREDS / f"{out}.summary.json").read_text())["acc_strict"]
        print(f"[final] {name}: validation {100 * got:.1f}, expected {100 * expected:.1f}")
        if abs(got - expected) > 0.01:
            sys.exit(f"[final] STOP: {name} does not reproduce. Test set not touched. Send this output.")

    # 2) the test sets
    for name, _, _ in MODELS:
        jobs = [(f"{name}_test_fewshot", "eval.gsm8k_eval", ["--split", "test", "--prompt", "fewshot"]),
                (f"{name}_math500_fewshot", "eval.math500_eval", []),
                (f"{name}_ifeval", "eval.ifeval_eval", [])]
        for out, module, extra in jobs:
            if not (PREDS / f"{out}.csv").exists():
                run(module, *extra, "--adapter", adapters[name], "--run-name", out, "--show", "0", "--log")

    # 3) paired comparisons
    lines = ["| test set | comparison (A to B) | A | B | B minus A, 95% CI |", "|---|---|---|---|---|"]
    for title, suffix in [("GSM8K test", "test_fewshot"), ("MATH-500", "math500_fewshot"), ("IFEval", "ifeval")]:
        for a, b in [("base", "grpo"), ("base", "sft"), ("sft", "grpo")]:
            r = compare(PREDS / f"{a}_{suffix}.csv", PREDS / f"{b}_{suffix}.csv")
            lines.append(f"| {title} | {a} to {b} | {100 * r['a']:.1f} | {100 * r['b']:.1f} "
                         f"| {100 * r['mean']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] |")
    table = "\n".join(lines)
    (REPO / "results" / "final.md").write_text("# Final evaluation (greedy, paired bootstrap, 10,000 resamples)\n\n" + table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
