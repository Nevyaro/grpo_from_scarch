"""Where does rollout time go? Times the current rollout and two changes. One GPU.

  python -m eval.rollout_bench        # writes results/rollout_bench.md

The adapter is merged into the base model for the last test, in memory only. Nothing is trained or saved.
"""
import time

import torch
from transformers import GenerationConfig

from grpo.data import REPO
from grpo.policy import load_policy, rollout
from grpo.prompt import build_fewshot_prompt
from grpo.train import training_rows

MODEL = "Qwen/Qwen2.5-1.5B"
ADAPTER = "Nevyaro/qwen2.5-1.5b-gsm8k-grpo-lora"
QUESTIONS, GROUP, BATCHES = 4, 8, 5


def timed(fn):
    sync = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    sync()
    start = time.time()
    out = fn()
    sync()
    return out, time.time() - start


@torch.no_grad()
def fixed_steps(model, tok, prompts, steps):
    """Exactly `steps` decode steps with no stop-string check."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    model.generation_config = GenerationConfig()
    cfg = GenerationConfig(min_new_tokens=steps, max_new_tokens=steps, do_sample=True, temperature=1.0, top_p=1.0,
                           top_k=0, use_cache=True, pad_token_id=tok.pad_token_id, eos_token_id=None)
    model.generate(input_ids=enc.input_ids.repeat_interleave(GROUP, 0),
                   attention_mask=enc.attention_mask.repeat_interleave(GROUP, 0), generation_config=cfg)


@torch.no_grad()
def prefill(model, tok, prompts):
    """Reading the prompts once per answer, as generate() does before the first new token."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    model(input_ids=enc.input_ids.repeat_interleave(GROUP, 0),
          attention_mask=enc.attention_mask.repeat_interleave(GROUP, 0), use_cache=True, logits_to_keep=1)


def main():
    rows = training_rows()
    batches = [[build_fewshot_prompt(r["question"]) for r in rows[i * QUESTIONS:(i + 1) * QUESTIONS]]
               for i in range(BATCHES)]
    model, tok = load_policy(MODEL, adapter_dir=ADAPTER)
    model.eval()
    rollout(model, tok, batches[0], GROUP, max_new_tokens=32)  # warm-up

    def run(model):
        seconds, steps, tokens = [], [], 0
        for i, prompts in enumerate(batches):
            torch.manual_seed(i)
            ro, s = timed(lambda: rollout(model, tok, prompts, GROUP))
            seconds.append(s)
            steps.append(ro["gen_mask"].shape[1])
            tokens += int(ro["lengths"].sum())
            print(f"  batch {i + 1}: {s:.1f}s, {steps[-1]} decode steps", flush=True)
        return seconds, steps, tokens

    def greedy(model):
        return [t for p in batches for t in rollout(model, tok, p, group_size=1, greedy=True)["texts"]]

    print("1. current rollout", flush=True)
    now = run(model)
    before_greedy = greedy(model)
    print("2. prompt reading only", flush=True)
    read = sum(timed(lambda: prefill(model, tok, p))[1] for p in batches)
    print("3. same number of steps, no stop-string check", flush=True)
    nostop = 0.0
    for i, (prompts, n) in enumerate(zip(batches, now[1])):
        torch.manual_seed(i)
        nostop += timed(lambda: fixed_steps(model, tok, prompts, n))[1]
    print("4. adapter merged into the base model", flush=True)
    merged = model.merge_and_unload()
    fast = run(merged)
    after_greedy = greedy(merged)
    same = sum(a == b for a, b in zip(before_greedy, after_greedy))

    total_steps = sum(now[1])
    lines = ["# Rollout timing", "",
             f"{BATCHES} batches of {QUESTIONS} questions x {GROUP} answers, V1 adapter, "
             f"{torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}, torch {torch.__version__}.", "",
             "| Test | Seconds per batch | ms per decode step | New tokens per second |", "|---|---|---|---|",
             f"| Current rollout | {sum(now[0]) / BATCHES:.1f} | {1000 * sum(now[0]) / total_steps:.0f} | {now[2] / sum(now[0]):.0f} |",
             f"| Same steps, no stop-string check | {nostop / BATCHES:.1f} | {1000 * nostop / total_steps:.0f} | - |",
             f"| Adapter merged | {sum(fast[0]) / BATCHES:.1f} | {1000 * sum(fast[0]) / sum(fast[1]):.0f} | {fast[2] / sum(fast[0]):.0f} |",
             "", f"Prompt reading: {read / BATCHES:.2f} s per batch.",
             f"Greedy answers identical before and after merging: {same} of {len(before_greedy)}.", ""]
    (REPO / "results" / "rollout_bench.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
