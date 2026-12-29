"""V2 Phase 3: the reference setting (main_lr5e5, seed 0) trained with TRL's GRPOTrainer.

Same model, LoRA setup, prompt, training questions in the same order, reward, group size, learning rate,
KL weight, clip, token limit and validation code as grpo/train.py. The training loop is TRL's.
"""
import argparse
import json
import random

import torch
from datasets import Dataset
from peft import PeftModel  # noqa: F401  (load_policy returns one)
from transformers import TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from grpo.backup import Backup
from grpo.data import REPO, load_gsm8k
from grpo.policy import STOP_STRINGS, load_policy
from grpo.prompt import build_fewshot_prompt
from grpo.rewards import score
from grpo.train import keep_up_to, training_rows
from grpo.validate import validate

MAX_NEW = 400


class CutAtPad(GRPOTrainer):
    """A batch is padded after an answer stops at </answer>; TRL only masks after EOS, so cut the padding."""

    def _generate_single_turn(self, prompt_ids, images, num_generations):
        ids, logps, sampling_mask = super()._generate_single_turn(prompt_ids, images, num_generations)
        pad = self._tokenizer.pad_token_id
        return [c[:c.index(pad)] if pad in c else c for c in ids], logps, sampling_mask


def reward_func(prompts, completions, completion_ids, gold, **kwargs):
    return [score(text, g, len(ids) >= MAX_NEW)["reward"] for text, ids, g in zip(completions, completion_ids, gold)]


class ValidateAndBackUp(TrainerCallback):
    def __init__(self, model, tok, rows, every, run, out, hub):
        self.model, self.tok, self.rows, self.every = model, tok, rows, every
        self.run, self.out, self.hub = run, out, hub

    def check(self, step):
        v, df = validate(self.model, self.tok, self.rows, max_new_tokens=MAX_NEW)
        v["step"] = step
        with open(self.run / "val.jsonl", "a") as f:
            f.write(json.dumps(v) + "\n")
        df.to_csv(self.run / f"val_step{step}.csv", index=False)
        print(f"VAL step {step}: accuracy {100 * v['acc']:.1f}  format {100 * v['format']:.1f}", flush=True)
        self.model.train()

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step == 0:
            self.check(0)

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = dict(logs or {}, step=state.global_step)
        if "reward" not in logs:
            return
        with open(self.run / "log.jsonl", "a") as f:
            f.write(json.dumps(logs) + "\n")
        print(f"step {state.global_step:>4}  reward {logs['reward']:.3f}  kl {logs.get('kl', 0):.4f}", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == args.max_steps:
            self.check(state.global_step)

    def on_save(self, args, state, control, **kwargs):
        if self.hub:
            self.hub.upload(self.out, self.run)


def main(argv=None, device="cuda"):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="trl_ref")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--val-size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hub")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    set_seed(args.seed)
    run = REPO / "results" / "runs" / args.run_name
    out = REPO / "checkpoints" / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    hub = Backup(args.hub, args.run_name) if args.hub else None
    if hub and not get_last_checkpoint(str(out)):
        hub.download(out, run)
    last = get_last_checkpoint(str(out))
    if last:
        step = int(last.rsplit("-", 1)[1])
        print(f"resuming from step {step}")
        for name in ("log.jsonl", "val.jsonl"):
            keep_up_to(run / name, step)

    cuda = device == "cuda"
    model, tok = load_policy(args.model, 32, device=device, dtype=torch.float16 if cuda else torch.float32)

    rows = training_rows()
    random.seed(args.seed)
    random.shuffle(rows)  # the same order grpo/train.py uses
    data = Dataset.from_list([{"prompt": build_fewshot_prompt(r["question"]), "gold": r["gold"]} for r in rows])

    config = GRPOConfig(
        output_dir=str(out), max_steps=args.steps, seed=args.seed,
        learning_rate=5e-5, lr_scheduler_type="constant", weight_decay=0.0, max_grad_norm=1.0,
        per_device_train_batch_size=8, gradient_accumulation_steps=4,  # 32 answers = 4 questions x 8
        num_generations=8, max_completion_length=MAX_NEW, temperature=1.0, top_p=1.0, top_k=0,
        beta=0.04, epsilon=0.2, scale_rewards="group", loss_type="grpo", shuffle_dataset=False,
        generation_kwargs={"stop_strings": STOP_STRINGS},
        fp16=cuda, bf16=False, use_cpu=not cuda, gradient_checkpointing=True,
        logging_steps=1, save_steps=args.save_every, save_total_limit=1,
        report_to="none", disable_tqdm=True, remove_unused_columns=False,
    )
    plain_generate = model.generate
    model.generate = lambda *a, **k: plain_generate(*a, **{"tokenizer": tok, **k})  # stop_strings needs it

    val_rows = load_gsm8k("val")[: args.val_size]
    trainer = CutAtPad(model=model, reward_funcs=reward_func, args=config, train_dataset=data,
                       processing_class=tok,
                       callbacks=[ValidateAndBackUp(model, tok, val_rows, args.val_every, run, out, hub)])
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))
    trainer.train(resume_from_checkpoint=last)


if __name__ == "__main__":
    main()
