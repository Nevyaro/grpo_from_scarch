"""The roadmap's SFT baseline: fine-tune on the BASE model's own correct answers.

  python -m grpo.sft_rs

Matched to GRPO by answers generated: the same 1200 training questions (GRPO's 300 steps x 4),
8 sampled answers each = 9600, temperature 1.0. Only correct answers are kept. Then 300 updates
with the same LoRA settings, once per learning rate (2e-5 and 5e-5, as GRPO had). The best
checkpoint by validation is scored on the test sets once.
"""
import gc
import json
import random
import time

import torch

from eval.compare import compare
from eval.final_eval import PREDS, run as run_module
from grpo.data import REPO, load_gsm8k
from grpo.policy import load_policy, rollout
from grpo.prompt import build_fewshot_prompt
from grpo.rewards import score
from grpo.sft import build_batch
from grpo.train import training_rows
from grpo.validate import validate

SEED, STEPS, PER_STEP, GROUP, GEN_QUESTIONS, MICRO, VAL_EVERY = 0, 300, 4, 8, 8, 4, 50
LRS = {"sftrs_lr2e5": 2e-5, "sftrs_lr5e5": 5e-5}
DATA = REPO / "results" / "runs" / "sftrs_data.jsonl"


def chosen_rows():
    """The same questions, in the same order, that the GRPO runs trained on."""
    random.seed(SEED)
    rows = training_rows()
    random.shuffle(rows)
    return rows[: STEPS * PER_STEP]


def keep_correct(texts, hit_limit, gold):
    return [" " + t for t, h in zip(texts, hit_limit) if score(t, gold, bool(h))["correct"]]


def generate(rows):
    torch.manual_seed(SEED)
    model, tok = load_policy("Qwen/Qwen2.5-1.5B")
    done = []
    with model.disable_adapter():  # the untouched base model writes the answers
        for start in range(0, len(rows), GEN_QUESTIONS):
            batch = rows[start:start + GEN_QUESTIONS]
            ro = rollout(model, tok, [build_fewshot_prompt(r["question"]) for r in batch], GROUP, 400)
            for i, r in enumerate(batch):
                part = slice(i * GROUP, (i + 1) * GROUP)
                done.append({"idx": r["idx"], "answers": keep_correct(ro["texts"][part], ro["hit_limit"][part], r["gold"])})
            if (start // GEN_QUESTIONS + 1) % 10 == 0:
                kept = sum(len(d["answers"]) for d in done)
                print(f"[gen] {len(done)}/{len(rows)} questions, {kept} correct answers", flush=True)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text("".join(json.dumps(d) + "\n" for d in done))


def update(model, tok, optimizer, scaler, prompts, targets):
    """One optimizer step on every kept answer of this step's questions. Loss = mean per learned token."""
    device = next(model.parameters()).device
    total = sum(len(tok(t, add_special_tokens=False).input_ids) + 1 for t in targets)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_value = 0.0
    for s in range(0, len(targets), MICRO):
        ids, mask, labels = (x.to(device) for x in build_batch(tok, prompts[s:s + MICRO], targets[s:s + MICRO]))
        # Scores over the whole vocabulary are large, so make them only where a token is learned:
        # skip the shared prompt part, then convert only the learned positions to float32.
        first = int((labels != -100).int().argmax(dim=1).min()) - 1  # predicts the first learned token
        keep = ids.shape[1] - first
        with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep).logits
            wanted = labels[:, first + 1:]
            learned = wanted != -100
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1][learned].float(), wanted[learned], reduction="sum") / total
        scaler.scale(loss).backward()
        loss_value += float(loss.detach())
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    scaler.step(optimizer)
    scaler.update()
    return loss_value


def train(name, lr, rows, answers):
    gc.collect()
    torch.cuda.empty_cache()  # free the previous model
    torch.manual_seed(SEED)
    out = REPO / "results" / "runs" / name
    ckpt = REPO / "checkpoints" / name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps({"lr": lr, "steps": STEPS, "seed": SEED, "generated": len(rows) * GROUP,
                                                 "kept": sum(map(len, answers.values()))}, indent=2))
    model, tok = load_policy("Qwen/Qwen2.5-1.5B")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    val_rows = load_gsm8k("val")
    best = -1.0
    for step in range(STEPS):
        t0 = time.time()
        pairs = [(build_fewshot_prompt(r["question"]), a)
                 for r in rows[step * PER_STEP:(step + 1) * PER_STEP] for a in answers[r["idx"]]]
        loss = update(model, tok, optimizer, scaler, *map(list, zip(*pairs))) if pairs else None
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps({"step": step + 1, "loss": loss, "answers": len(pairs), "seconds": round(time.time() - t0, 1)}) + "\n")
        if step == 0 or (step + 1) % 25 == 0:
            print(f"{name} step {step + 1:>4}  loss {loss}  answers {len(pairs)}  "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB", flush=True)
        if (step + 1) % VAL_EVERY == 0:
            v, df = validate(model, tok, val_rows)
            v["step"] = step + 1
            with open(out / "val.jsonl", "a") as f:
                f.write(json.dumps(v) + "\n")
            df.to_csv(out / f"val_step{step + 1}.csv", index=False)
            print(f"VAL {name} step {step + 1}: accuracy {100 * v['acc']:.1f}  format {100 * v['format']:.1f}", flush=True)
            if v["acc"] > best:
                best = v["acc"]
                model.save_pretrained(ckpt / "best")
    return best


def evaluate(adapter):
    for out, module, extra in [("sftrs_test_fewshot", "eval.gsm8k_eval", ["--split", "test", "--prompt", "fewshot"]),
                               ("sftrs_math500_fewshot", "eval.math500_eval", []),
                               ("sftrs_ifeval", "eval.ifeval_eval", [])]:
        run_module(module, *extra, "--adapter", adapter, "--run-name", out, "--show", "0", "--log")
    lines = ["| test set | comparison (A to B) | A | B | B minus A, 95% CI |", "|---|---|---|---|---|"]
    for title, suffix in [("GSM8K test", "test_fewshot"), ("MATH-500", "math500_fewshot"), ("IFEval", "ifeval")]:
        for a, b in [("base", "sftrs"), ("sftrs", "grpo")]:
            r = compare(PREDS / f"{a}_{suffix}.csv", PREDS / f"{b}_{suffix}.csv")
            lines.append(f"| {title} | {a} to {b} | {100 * r['a']:.1f} | {100 * r['b']:.1f} "
                         f"| {100 * r['mean']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] |")
    table = "\n".join(lines)
    (REPO / "results" / "sft_rs.md").write_text(
        "# SFT on the base model's own correct answers (added after the first test run; GRPO was already frozen)\n\n"
        + table + "\n")
    print("\n" + table)


def main():
    import lm_eval.tasks.ifeval.utils  # noqa: F401  fail now, not hours later

    rows = chosen_rows()
    if DATA.exists() and len(DATA.read_text().splitlines()) == len(rows):
        print(f"[gen] reusing {DATA.name}", flush=True)
    else:
        generate(rows)
    answers = {d["idx"]: d["answers"] for d in map(json.loads, DATA.read_text().splitlines())}
    best = {name: train(name, lr, rows, answers) for name, lr in LRS.items()}
    winner = max(best, key=best.get)
    print(f"[sftrs] validation: {best}; chosen: {winner}", flush=True)
    evaluate(str(REPO / "checkpoints" / winner / "best"))


if __name__ == "__main__":
    main()
