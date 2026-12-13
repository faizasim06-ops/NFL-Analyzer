"""Score bug text parsing (OCR tokens as RapidOCR returns them: text, confidence, centre x, centre y)."""

from nflclip.scoreboard import parse_tokens

ESPN = [("10", 1.0, 733, 975), ("2nd&GOAL", 0.98, 935, 948), ("21", 1.0, 1135, 976), ("2ND", 0.99, 847, 999),
        ("5:52", 0.97, 937, 1001), ("40", 1.0, 1025, 1001), ("5-7", 0.99, 438, 1016), ("76-5", 0.9, 1432, 1017)]


def test_espn_goal_to_go():
    f = {k: v for k, (v, _) in parse_tokens(ESPN).items()}
    assert f["down"] == 2 and f["goal_to_go"] is True and "distance" not in f
    assert f["quarter"] == 2 and f["clock"] == "5:52"
    assert f["score"] == (10, 21)  # the play clock (40) and records aren't scores


def test_down_and_distance_spaced():
    f = {k: v for k, (v, _) in parse_tokens([("3rd", 0.9, 10, 10), ("&", 0.9, 30, 10), ("8", 0.9, 40, 10)]).items()}
    assert f["down"] == 3 and f["distance"] == 8 and f["goal_to_go"] is False


def test_nothing_from_noise():
    assert parse_tokens([("ESPN", 0.9, 0, 0), ("MNF", 0.9, 0, 0)]) == {}
