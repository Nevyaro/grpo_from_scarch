# Faster rollouts: vLLM on one T4

## Real rollout batches: before and after
vLLM 0.36.0, compilation on, V1 adapter, same 5 batches of 4 questions x 8 answers as `rollout_bench.md`.

| | Hugging Face generate | vLLM |
|---|---|---|
| Seconds per batch | 21.8 | 10.8 |
| New tokens per second | 173 | 355 |
| Greedy answers correct, of 20 | 13 | 13 |

Greedy answers identical: 20 of 20. vLLM batch times: 7.2, 10.3, 12.7, 13.9, 9.9 s.

## What made the difference (`eval/vllm_diag.py`, every answer 200 tokens, 3 runs each)
| vLLM setup | ms per decode step | Tokens per second |
|---|---|---|
| Adapter, compilation off | 102-106 | 303-312 |
| Adapter, compilation on | 58-61 | 527-552 |
| No adapter, compilation off | 48-49 | 654-661 |
| No adapter, compilation on | 34-36 | 899-942 |

With compilation off, the first real test took 22.0 s per batch: no gain over Hugging Face.

## Next steps
vLLM is not used by the training loop. That would need the adapter sent to vLLM after every update and a second GPU.
Engine start-up time and adapter reload time were not measured. A V1-setting step took about 46 s with about 22 s of
rollout (seeds 1 and 2), so a 10.8 s rollout would give about 35 s per step if the other costs stayed the same. That is
an estimate, not a measurement. mini-vLLM does not support sampling or LoRA yet, so it was not benchmarked here.
