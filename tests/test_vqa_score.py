import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from vqa_score import clean_prediction, exact_match, normalize, vqa_accuracy


def test_normalize():
    assert normalize("Two dogs.") == "2 dogs"
    assert normalize("The Kitchen!") == "kitchen"
    assert normalize("3.5") == "3.5"


def test_clean_prediction():
    assert clean_prediction("Yes, there is a cat.") == "yes"
    assert clean_prediction("no\nbecause ...") == "no"
    assert clean_prediction("Kitchen.") == "Kitchen"
    assert clean_prediction("") == ""


def test_vqa_accuracy_official_leave_one_out():
    answers = ["2"] * 3 + ["3"] * 7
    # 3 humans said "2": each LOO subset has 2 or 3 matches -> (7*1 + 3*2/3)/10 = 0.9
    assert abs(vqa_accuracy("two", answers) - 0.9) < 1e-9
    assert vqa_accuracy("3", answers) == 1.0
    assert vqa_accuracy("5", answers) == 0.0


def test_exact_match():
    assert exact_match("Yes.", "yes") == 1.0
    assert exact_match("a cow", "cow") == 1.0
    assert exact_match("horse", "cow") == 0.0


def test_contains_match():
    from vqa_score import contains_match

    assert contains_match("There are two zebras.", "2") == 1.0
    assert contains_match("A brown cow standing.", "cow") == 1.0
    assert contains_match("No, it is not.", "no") == 1.0
    assert contains_match("Maybe, but no.", "no") == 0.0
    assert contains_match("cows", "cow") == 0.0
