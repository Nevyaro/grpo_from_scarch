"""vLLM speed per decode step, with and without the adapter and compilation. Every answer is exactly 200 tokens.

  python -m eval.vllm_bench prep                        # normal Python: saves the prompts
  /tmp/vl/bin/python eval/vllm_diag.py MODE             # MODE: lora, base, compiled, lora-compiled
"""
import json
import sys
import time


def main():
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    mode = sys.argv[1]
    use_lora = mode.startswith("lora")
    with open("/tmp/vllm_in.json") as f:
        prompts = json.load(f)["prompts"]
    lora = LoRARequest("v1", 1, snapshot_download("Nevyaro/qwen2.5-1.5b-gsm8k-grpo-lora")) if use_lora else None
    llm = LLM(model="Qwen/Qwen2.5-1.5B", dtype="float16", max_model_len=1536, gpu_memory_utilization=0.85,
              enable_lora=use_lora, max_lora_rank=32, enforce_eager=not mode.endswith("compiled"))
    p = SamplingParams(n=8, temperature=1.0, max_tokens=200, min_tokens=200, ignore_eos=True)
    llm.generate(prompts[:4], p, lora_request=lora)  # warm-up
    for i in range(3):
        llm.reset_prefix_cache()
        start = time.time()
        llm.generate(prompts[i * 4:i * 4 + 4], p, lora_request=lora)
        t = time.time() - start
        print(f"RESULT {mode} run {i + 1}: {t:.1f}s, {1000 * t / 200:.0f} ms per step, {32 * 200 / t:.0f} tokens/s",
              flush=True)


if __name__ == "__main__":
    main()
