import pytest

from docmt_eval.segment import join_sentences, split_sentences


@pytest.mark.parametrize(
    "text, expected",
    [
        ("One. Two! Three?", ["One.", "Two!", "Three?"]),
        ("Dr. Smith arrived. He left.", ["Dr. Smith arrived.", "He left."]),
        ("It costs 3.50 euros. Cheap.", ["It costs 3.50 euros.", "Cheap."]),
        ("See e.g. this one. Next.", ["See e.g. this one.", "Next."]),
        ("J. R. R. Tolkien wrote it. Yes.", ["J. R. R. Tolkien wrote it.", "Yes."]),
        ("Am 3. Mai kam er. Gut.", ["Am 3. Mai kam er.", "Gut."]),
        ('He said "Stop." Then he left.', ['He said "Stop."', "Then he left."]),
        ("今天天气很好。我们去公园吧！", ["今天天气很好。", "我们去公园吧！"]),
        ("Line one\nLine two", ["Line one", "Line two"]),
        ("lowercase after period. continues here", ["lowercase after period. continues here"]),
    ],
)
def test_regex_splitter(text, expected):
    assert split_sentences(text) == expected


def test_other_splitters():
    text = "A b. C d.\nE f."
    assert split_sentences(text, "line") == ["A b. C d.", "E f."]
    assert split_sentences(text, "none") == ["A b. C d. E f."]
    assert split_sentences(text, lambda t: t.split("."))[:2] == ["A b", "C d"]
    with pytest.raises(ValueError):
        split_sentences(text, "nope")


def test_join_sentences():
    assert join_sentences(["A.", "B."]) == "A. B."
    assert join_sentences(["你好。", "再见。"]) == "你好。再见。"
    assert join_sentences(["", "A."]) == "A."


def test_newline_modes():
    text = "This sentence is wrapped\nover two lines. Next one."
    assert split_sentences(text) == ["This sentence is wrapped", "over two lines.", "Next one."]
    assert split_sentences(text, newlines="join") == [
        "This sentence is wrapped over two lines.",
        "Next one.",
    ]
    assert split_sentences("一行\n二行。", newlines="join") == ["一行二行。"]
    with pytest.raises(ValueError):
        split_sentences(text, newlines="keep")
