"""The same rollout batches in vLLM. vLLM needs its own environment, so this runs in three steps.

  python -m eval.vllm_bench prep            # normal Python: saves prompts and Hugging Face greedy answers
  /tmp/vl/bin/python eval/vllm_bench.py run # vLLM environment: times the rollouts
  python -m eval.vllm_bench check           # normal Python: compares accuracy, writes results/vllm_bench.md
"""
import json
import sys
import time

MODEL = "Qwen/Qwen2.5-1.5B"
ADAPTER = "Nevyaro/qwen2.5-1.5b-gsm8k-grpo-lora"
STOP = ["</answer>", "\nUser:"]  # as grpo/policy.py
QUESTIONS, GROUP, BATCHES = 4, 8, 5
IN, OUT = "/tmp/vllm_in.json", "/tmp/vllm_out.json"


def prep():
    from grpo.policy import load_policy, rollout
    from grpo.prompt import build_fewshot_prompt
    from grpo.train import training_rows

    rows = training_rows()[:QUESTIONS * BATCHES]  # the questions rollout_bench used
    prompts = [build_fewshot_prompt(r["question"]) for r in rows]
    model, tok = load_policy(MODEL, adapter_dir=ADAPTER)
    hf = []
    for i in range(0, len(prompts), QUESTIONS):
        hf += rollout(model, tok, prompts[i:i + QUESTIONS], group_size=1, greedy=True)["texts"]
    with open(IN, "w") as f:
        json.dump({"prompts": prompts, "golds": [r["gold"] for r in rows], "hf": hf}, f)
    print(f"saved {len(prompts)} prompts to {IN}")


def run():
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    with open(IN) as f:
        prompts = json.load(f)["prompts"]
    lora = LoRARequest("v1", 1, snapshot_download(ADAPTER))
    llm = LLM(model=MODEL, dtype="float16", enable_lora=True, max_lora_rank=32, max_model_len=1536,
              gpu_memory_utilization=0.85, enforce_eager=False)

    def params(**kw):
        return SamplingParams(max_tokens=400, stop=STOP, include_stop_str_in_output=True, **kw)

    batches = [prompts[i:i + QUESTIONS] for i in range(0, len(prompts), QUESTIONS)]
    llm.generate(batches[-1], params(n=GROUP, temperature=1.0), lora_request=lora)  # warm-up
    llm.reset_prefix_cache()
    seconds, tokens = 0.0, 0
    for i, batch in enumerate(batches):
        start = time.time()
        out = llm.generate(batch, params(n=GROUP, temperature=1.0, seed=i), lora_request=lora)
        took = time.time() - start
        seconds += took
        tokens += sum(len(a.token_ids) for o in out for a in o.outputs)
        print(f"batch {i + 1}: {took:.1f}s", flush=True)
    greedy = llm.generate(prompts, params(temperature=0.0), lora_request=lora)
    with open(OUT, "w") as f:
        json.dump({"version": vllm.__version__, "seconds": seconds / len(batches), "rate": tokens / seconds,
                   "greedy": [o.outputs[0].text for o in greedy]}, f)


def check():
    from grpo.answers import truncate_completion
    from grpo.data import REPO
    from grpo.rewards import score

    with open(IN) as f:
        data = json.load(f)
    with open(OUT) as f:
        out = json.load(f)
    vl = [truncate_completion(t) for t in out["greedy"]]
    right = [sum(score(t, g)["correct"] for t, g in zip(texts, data["golds"])) for texts in (data["hf"], vl)]
    n = len(vl)
    lines = ["# vLLM rollout timing", "",
             f"vLLM {out['version']}, one T4, same {BATCHES} batches of {QUESTIONS} questions x {GROUP} answers.", "",
             f"- Seconds per batch: {out['seconds']:.1f} (Hugging Face generate: 21.8, see rollout_bench.md)",
             f"- New tokens per second: {out['rate']:.0f} (Hugging Face: 173)",
             f"- Greedy answers identical to Hugging Face: {sum(a == b for a, b in zip(data['hf'], vl))} of {n}",
             f"- Greedy answers correct: Hugging Face {right[0]} of {n}, vLLM {right[1]} of {n}", ""]
    (REPO / "results" / "vllm_bench.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    {"prep": prep, "run": run, "check": check}[sys.argv[1]]()
