---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B
library_name: peft
pipeline_tag: text-generation
datasets:
- openai/gsm8k
language:
- en
tags:
- grpo
- lora
---

# Qwen2.5-1.5B GSM8K GRPO (LoRA adapter)

LoRA adapter for [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B), trained with a from-scratch GRPO loop
on GSM8K with an exact-match reward. Code, predictions and limits: https://github.com/Nevyaro/grpo_from_scarch

## Results (greedy, strict accuracy %)

| test set | base | this adapter | difference, 95% CI |
|---|---|---|---|
| GSM8K test | 64.5 | 73.2 | +8.7 [+6.4, +11.1] |
| MATH-500 | 34.4 | 40.4 | +6.0 [+2.6, +9.4] |
| IFEval | 26.1 | 24.4 | -1.7 [-3.7, +0.4] (no clear change) |
| SVAMP | 71.7 | 78.2 | +6.5 [+4.1, +8.9] |

## Later experiments
A follow-up (replacing questions whose sampled answers were all right or all wrong; 3 seeds) raised best-checkpoint
validation accuracy from 83.6 to 85.7 (3 seeds each) but did not beat this adapter on test (GSM8K 71.5 against 73.2).
This adapter therefore remains the released one. Details are in the code repository under `results/v2.md`.

## Settings
LoRA rank 32, 300 steps, 4 questions x 8 answers, temperature 1.0, learning rate 5e-5, KL weight 0.04, one update per
batch. Training data: GSM8K train without 500 validation and 11 overlapping questions. Step 250 chosen on validation.

## Use
The model expects the few-shot prompt from the code repository (run from a clone of it):

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from grpo.prompt import build_fewshot_prompt

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float16).to("cuda")
model = PeftModel.from_pretrained(base, "REPO_ID").eval()

q = "Maya has 15 stickers and gives 4 to each of her 3 friends. How many are left?"
x = tok(build_fewshot_prompt(q), return_tensors="pt").to("cuda")
out = model.generate(**x, max_new_tokens=400, do_sample=False,
                     stop_strings=["</answer>", "\nUser:"], tokenizer=tok)
print(tok.decode(out[0, x.input_ids.shape[1]:], skip_special_tokens=True))
```

## Limitations
The released adapter comes from a single training run. Trained only on grade-school math word problems. It can give wrong reasoning and
wrong answers. It uses one update per batch, so PPO-style clipping is inactive. Not evaluated for safety.

## License
The base model is released under Apache-2.0. GSM8K is the training dataset.
