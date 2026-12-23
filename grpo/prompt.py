"""The ONE prompt template used by everything: baseline, training rollouts, final eval.

If you change this file, every number measured before the change is no longer
comparable with numbers measured after it. Log the change in DECISIONS.md.

Run `python -m grpo.prompt` to print an example (needs no GPU, no downloads).
"""

SYSTEM_TEXT = (
    "A conversation between User and Assistant. The User asks a math problem, "
    "and the Assistant solves it. The Assistant first thinks through the problem "
    "step by step inside <think> </think> tags, then gives only the final numeric "
    "answer inside <answer> </answer> tags."
)

# Three worked examples for the few-shot baseline. Written by hand for this project
# (they are NOT taken from GSM8K), so they cannot leak test questions.
# Each item: (question, reasoning, final answer)
FEWSHOT_EXAMPLES = [
    (
        "A bakery makes 12 muffins per tray. It bakes 5 trays and sells 38 muffins. "
        "How many muffins are left?",
        "12 muffins per tray times 5 trays is 12 * 5 = 60 muffins. "
        "After selling 38, there are 60 - 38 = 22 muffins left.",
        "22",
    ),
    (
        "Sam buys 3 notebooks at $4 each and a pen for $2. He pays with a $20 bill. "
        "How much change does he get?",
        "3 notebooks cost 3 * 4 = 12 dollars. Adding the pen, the total is 12 + 2 = 14 dollars. "
        "The change is 20 - 14 = 6 dollars.",
        "6",
    ),
    (
        "A tank holds 240 liters. It is 3/4 full. How many liters of water are in it?",
        "One quarter of 240 is 240 / 4 = 60 liters. Three quarters is 60 * 3 = 180 liters.",
        "180",
    ),
]


def format_demo(reasoning: str, answer: str) -> str:
    """The exact shape we want the model to write (one line)."""
    return f"<think> {reasoning} </think> <answer> {answer} </answer>"


def build_prompt(question: str) -> str:
    """Zero-shot prompt. The model continues after 'Assistant:'."""
    return f"{SYSTEM_TEXT}\n\nUser: {question.strip()}\nAssistant:"


def build_fewshot_prompt(question: str) -> str:
    """Same instruction, plus three worked examples in front."""
    demos = "\n\n".join(
        f"User: {q}\nAssistant: {format_demo(r, a)}" for q, r, a in FEWSHOT_EXAMPLES
    )
    return f"{SYSTEM_TEXT}\n\n{demos}\n\nUser: {question.strip()}\nAssistant:"


if __name__ == "__main__":
    q = "Maya has 15 stickers and gives 4 to each of her 3 friends. How many stickers does she have left?"
    print("=" * 20, "ZERO-SHOT", "=" * 20)
    print(build_prompt(q))
    print()
    print("=" * 20, "FEW-SHOT", "=" * 20)
    print(build_fewshot_prompt(q))
