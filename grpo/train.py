"""Training script.

  Smoke run    : python -m grpo.train --run-name smoke --overfit 16 --steps 3
  Overfit test : python -m grpo.train --run-name overfit16 --overfit 16 --steps 50 --lr 5e-5
  Main run     : python -m grpo.train --run-name main --steps 300 --lr 2e-5 --val-every 50
  With backup  : add --hub grpo-v2-backup (private repo). After a lost session, repeat with --resume.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from grpo.backup import Backup
from grpo.data import REPO, load_gsm8k
from grpo.policy import load_policy, rollout
from grpo.prompt import build_fewshot_prompt
from grpo.rewards import SCORERS, score
from grpo.trainer import train_step
from grpo.validate import validate


def training_rows():
    drop = set(json.loads((REPO / "results" / "contamination.json").read_text())["train_idx_to_drop"])
    return [r for r in load_gsm8k("train") if r["idx"] not in drop]


def pick_informative(model, tok, rows, wanted, group_size, max_new_tokens):
    """Questions the base model gets right sometimes but not always: only those give a learning signal."""
    picked = []
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        ro = rollout(model, tok, [build_fewshot_prompt(r["question"]) for r in batch], group_size, max_new_tokens)
        for i, r in enumerate(batch):
            right = sum(score(t, r["gold"])["correct"] for t in ro["texts"][i * group_size:(i + 1) * group_size])
            if 0 < right < group_size:
                picked.append(r)
        print(f"[pick] looked at {start + len(batch)}, kept {len(picked)}/{wanted}", flush=True)
        if len(picked) >= wanted:
            return picked[:wanted]
    return picked


def rng_state():
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {"python": random.getstate(), "torch": torch.get_rng_state(), "cuda": cuda}


def set_rng_state(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def keep_up_to(path, step):
    """Drop log rows written after the saved step, so a resumed run does not list a step twice."""
    if path.exists():
        rows = [line for line in path.read_text().splitlines() if json.loads(line)["step"] <= step]
        path.write_text("".join(line + "\n" for line in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--overfit", type=int, default=0, help="train on this many fixed questions")
    ap.add_argument("--questions", type=int, default=4, help="questions per step")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--reward", choices=sorted(SCORERS), default="strict",
                    help="gold_anywhere is deliberately weak (Phase 5 demo only)")
    ap.add_argument("--kl-weight", type=float, default=0.04)
    ap.add_argument("--updates", type=int, default=1)
    ap.add_argument("--no-std", action="store_true", help="E3: do not divide advantages by the group spread")
    ap.add_argument("--average", choices=["per_answer", "per_token"], default="per_answer", help="E6")
    ap.add_argument("--clip-high", type=float, help="E7: upper clip limit, e.g. 0.28 (needs --updates 2 or more)")
    ap.add_argument("--drop-uniform", action="store_true", help="E8: replace all-right or all-wrong questions")
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--val-every", type=int, default=0, help="0 = no validation")
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--max-hours", type=float, default=11.0, help="save and stop before the session limit")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hub", help="name of a private Hugging Face repo to back the run up to")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    run = REPO / "results" / "runs" / args.run_name
    ckpt = REPO / "checkpoints" / args.run_name
    run.mkdir(parents=True, exist_ok=True)

    hub = Backup(args.hub, args.run_name) if args.hub else None
    if args.resume and hub and not (ckpt / "state.pt").exists():
        hub.download(ckpt, run)

    state = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False) if args.resume else None
    model, tok = load_policy(args.model, args.lora_rank, adapter_dir=ckpt if args.resume else None)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    rows = training_rows()
    random.shuffle(rows)
    start = 0
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, rows = state["step"], state["rows"]
        for name in ("log.jsonl", "val.jsonl"):
            keep_up_to(run / name, start)
    elif args.overfit:
        rows = pick_informative(model, tok, rows, args.overfit, args.group_size, args.max_new_tokens)
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))

    val_rows = load_gsm8k("val")[: args.val_size] if args.val_every else []
    done = [json.loads(l) for l in open(run / "val.jsonl")] if (run / "val.jsonl").exists() else []
    best = max((v["acc"] for v in done), default=-1.0)

    def run_validation(step):
        nonlocal best
        v, df = validate(model, tok, val_rows, max_new_tokens=args.max_new_tokens)
        v["step"] = step
        with open(run / "val.jsonl", "a") as f:
            f.write(json.dumps(v) + "\n")
        df.to_csv(run / f"val_step{step}.csv", index=False)
        line = f"VAL step {step}: accuracy {100 * v['acc']:.1f}  format {100 * v['format']:.1f}"
        if "diff" in v:
            line += (f"  | base {100 * v['base_acc']:.1f}, difference {100 * v['diff']:+.1f} "
                     f"[{100 * v['diff_lo']:+.1f}, {100 * v['diff_hi']:+.1f}]")
        print(line, flush=True)
        if step > 0 and v["acc"] > best:
            best = v["acc"]
            model.save_pretrained(ckpt / "best")
            print(f"  new best, saved to {ckpt / 'best'}", flush=True)

    if args.val_every and start == 0:
        run_validation(0)  # before any update: should match the baseline

    if state and "rng" in state:
        set_rng_state(state["rng"])  # same random draws as a run that never stopped
    cursor = state.get("cursor", start * args.questions) if state else 0  # next training question

    def next_batch(n):
        nonlocal cursor
        batch = [rows[(cursor + i) % len(rows)] for i in range(n)]
        cursor += n
        return [build_fewshot_prompt(r["question"]) for r in batch], [r["gold"] for r in batch]

    began = time.time()
    for step in range(start, args.steps):
        t0 = time.time()
        prompts, golds = next_batch(args.questions)
        stats, samples = train_step(
            model, tok, optimizer, scaler, prompts, golds, group_size=args.group_size, micro_batch=args.micro_batch,
            divide_by_std=not args.no_std, average=args.average, clip_high=args.clip_high,
            next_batch=next_batch if args.drop_uniform else None,
            max_new_tokens=args.max_new_tokens, kl_weight=args.kl_weight, updates=args.updates,
            scorer=SCORERS[args.reward])
        stats.update(step=step + 1, seconds=round(time.time() - t0, 1),
                     peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(stats) + "\n")
        print("step {step:>4}  reward {reward:.3f}  correct {correct:.2f}  zero-spread {zero_spread:.2f}  "
              "kl {kl:.4f}  ratio {ratio:.3f}  clip {clip_frac:.4f}  len {length:.0f}  grad {grad_norm:.3f}  {seconds}s  {peak_gb}GB".format(**stats), flush=True)

        out_of_time = time.time() - began > args.max_hours * 3600
        last = step + 1 == args.steps or out_of_time
        saved = (step + 1) % args.save_every == 0 or last
        if saved:
            model.save_pretrained(ckpt)
            torch.save({"step": step + 1, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "rows": rows, "rng": rng_state(), "cursor": cursor}, ckpt / "state.pt")
            with open(run / "samples.txt", "a") as f:
                for text, gold, r in samples[:10]:
                    f.write(f"\n--- step {step + 1}  gold={gold}  reward={r}\n{text}\n")

        if args.val_every and ((step + 1) % args.val_every == 0 or last):
            run_validation(step + 1)
        if hub and saved:
            hub.upload(ckpt, run)
        if out_of_time:
            print(f"time limit reached at step {step + 1}; rerun with --resume to continue")
            break

    log = [json.loads(l) for l in open(run / "log.jsonl")]
    k = min(10, len(log))
    avg = lambda part, key: sum(x[key] for x in part) / len(part)
    print(f"\nfirst {k} steps: reward {avg(log[:k], 'reward'):.3f}, correct {avg(log[:k], 'correct'):.3f}")
    print(f"last  {k} steps: reward {avg(log[-k:], 'reward'):.3f}, correct {avg(log[-k:], 'correct'):.3f}")


if __name__ == "__main__":
    main()
