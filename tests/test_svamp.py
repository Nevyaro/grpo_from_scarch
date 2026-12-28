from grpo.data import load_svamp


def test_svamp_loads_completely():
    rows = load_svamp()
    assert len(rows) == 1000 and len({r["idx"] for r in rows}) == 1000
    first = next(r for r in rows if r["idx"] == 1)
    assert first["gold"] == 51.0
    assert first["question"].endswith("on each pack. How much do you have to pay to buy each pack?")
