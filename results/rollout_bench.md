# Rollout timing

5 batches of 4 questions x 8 answers, V1 adapter, Tesla T4, torch 2.11.0+cu130.

| Test | Seconds per batch | ms per decode step | New tokens per second |
|---|---|---|---|
| Current rollout | 21.8 | 102 | 173 |
| Same steps, no stop-string check | 20.8 | 98 | - |
| Adapter merged | 18.4 | 87 | 205 |

Prompt reading: 4.07 s per batch.
Greedy answers identical before and after merging: 20 of 20.
