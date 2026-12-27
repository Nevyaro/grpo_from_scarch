# lm-evaluation-harness cross-check, GRPO model, first 400 GSM8K test questions

- lm_eval exact_match,strict-match: 66.0
- lm_eval exact_match,flexible-extract: 66.2
- own evaluator, same questions, base_test_fewshot: 67.5
- own evaluator, same questions, grpo_test_fewshot: 76.5
- lm_eval base model, same questions (Phase 1): 60.8
