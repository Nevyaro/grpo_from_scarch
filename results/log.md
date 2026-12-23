# Results log

One row per run, failed runs included. Every number on the resume must trace back to a row here.
Accuracy is shown as `percent [95% bootstrap CI]`. "strict" = number inside `<answer>` tags (the number that counts).
"lenient" = last number anywhere (diagnostic only). "format" = exactly one think block then one answer block.
"limit" = share of completions that used all their tokens.

| date | run | model | split | prompt | n | strict acc | lenient acc | format | limit | settings |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-23 | smoke_val_zero | Qwen/Qwen2.5-1.5B | val | zero | 64 | 40.6 [28.1, 53.1] | 68.8 [57.8, 79.7] | 50.0 | 1.6 | greedy, max_new_tokens=400, fp16, batch 32; SMOKE RUN (first 64 val questions), not for resume |
