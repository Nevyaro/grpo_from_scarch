"""Supervised fine-tuning (SFT) baseline: the comparison for GRPO.

Same model, LoRA rank, training questions and order, questions per step, number of steps and
validation as the GRPO runs. The difference: it copies GSM8K's written solutions instead of
being rewarded for its own answers.

  python -m grpo.sft --run-name sft_lr2e5 --lr 2e-5
"""
import argparse
import json
import random
import re
import time

import torch

from grpo.data import REPO, load_gsm8k
from grpo.policy import load_policy
from grpo.prompt import build_fewshot_prompt, format_demo
from grpo.train import training_rows
from grpo.validate import validate


def target_text(raw_answer: str, gold: float) -> str:
    """GSM8K solution rewritten in the project's format, without the <<calculator>> notes."""
    reasoning = re.sub(r"<<.*?>>", "", raw_answer.split("####")[0])
    reasoning = " ".join(reasoning.split())
    answer = str(int(gold)) if float(gold).is_integer() else str(gold)
    return " " + format_demo(reasoning, answer)  # leading space: it follows "Assistant:"


def build_batch(tok, prompts, targets):
    """Right-padded ids, mask and labels. Only the solution (and end token) is learned."""
    rows = []
    for p, t in zip(prompts, targets):
        head = tok(p, add_special_tokens=False).input_ids
        tail = tok(t, add_special_tokens=False).input_ids + [tok.eos_token_id]
        rows.append((head + tail, [-100] * len(head) + tail))
    width = max(len(ids) for ids, _ in rows)
    ids = torch.tensor([i + [tok.pad_token_id] * (width - len(i)) for i, _ in rows])
    mask = torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i, _ in rows])
    labels = torch.tensor([l + [-100] * (width - len(l)) for _, l in rows])
    return ids, mask, labels


def sft_step(model, tok, optimizer, scaler, prompts, targets):
    device = next(model.parameters()).device
    ids, mask, labels = (x.to(device) for x in build_batch(tok, prompts, targets))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    scaler.step(optimizer)
    scaler.update()
    return {"loss": float(loss.detach()), "grad_norm": float(norm)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--questions", type=int, default=4)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = REPO / "results" / "runs" / args.run_name
    ckpt = REPO / "checkpoints" / args.run_name
    run.mkdir(parents=True, exist_ok=False)  # never mix two runs in one log
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))

    model, tok = load_policy(args.model, args.lora_rank)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    rows = training_rows()
    random.shuffle(rows)  # same seed, so the same questions in the same order as GRPO
    val_rows = load_gsm8k("val")
    best = -1.0

    for step in range(args.steps):
        t0 = time.time()
        batch = [rows[(step * args.questions + i) % len(rows)] for i in range(args.questions)]
        stats = sft_step(model, tok, optimizer, scaler, [build_fewshot_prompt(r["question"]) for r in batch],
                         [target_text(r["raw_answer"], r["gold"]) for r in batch])
        stats.update(step=step + 1, seconds=round(time.time() - t0, 1))
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(stats) + "\n")
        if (step + 1) % 10 == 0:
            print(f"step {step + 1:>4}  loss {stats['loss']:.3f}  grad {stats['grad_norm']:.3f}", flush=True)

        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            v, df = validate(model, tok, val_rows)
            v["step"] = step + 1
            with open(run / "val.jsonl", "a") as f:
                f.write(json.dumps(v) + "\n")
            df.to_csv(run / f"val_step{step + 1}.csv", index=False)
            line = f"VAL step {step + 1}: accuracy {100 * v['acc']:.1f}  format {100 * v['format']:.1f}"
            if "diff" in v:
                line += f"  | base {100 * v['base_acc']:.1f}, difference {100 * v['diff']:+.1f}"
            print(line, flush=True)
            if v["acc"] > best:
                best = v["acc"]
                model.save_pretrained(ckpt / "best")
                print("  new best saved", flush=True)


if __name__ == "__main__":
    main()
