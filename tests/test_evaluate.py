import json

import pytest

from docmt_eval import evaluate, evaluate_document
from docmt_eval.cli import main
from docmt_eval.io import read_documents, read_jsonl

REF_DOCS = [
    ["The committee met on Tuesday.", "Members raised concerns about costs.", "The vote was postponed."],
    ["It rained all day.", "Nobody went outside.", "The streets were empty."],
]
HYP_DOCS = [
    "The committee met on Tuesday. Members raised concerns about costs and the vote was postponed.",
    "It rained the whole day. Nobody went out. The streets were empty.",
]


def test_perfect_output_scores_100():
    res = evaluate([" ".join(d) for d in REF_DOCS], [REF_DOCS])
    assert res["bleu"] == pytest.approx(100.0)
    assert res["chrf"] == pytest.approx(100.0)
    assert res["ter"] == pytest.approx(0.0)
    assert res.stats["shapes"] == {"1-1": 6}


def test_evaluate_corpus():
    res = evaluate(HYP_DOCS, [REF_DOCS], metrics=["bleu", "chrf", "chrf++", "ter"], segment_level=True)
    assert 20 < res["bleu"] < 100
    assert set(res.scores) == {"bleu", "chrf", "chrf++", "ter"}
    assert res.stats["documents"] == 2
    assert len(res.scores["chrf"].segment_scores) == len(res.segments)
    assert "1-2" in res.stats["shapes"]
    assert json.dumps(res.to_dict(with_segments=True))
    assert "bleu" in str(res)


def test_multiple_references():
    ref_b = [["The committee convened on Tuesday.", "Costs worried members.", "The vote was delayed."],
             ["Rain fell all day.", "No one went outside.", "The streets were deserted."]]
    one = evaluate(HYP_DOCS, [REF_DOCS])
    two = evaluate(HYP_DOCS, [REF_DOCS, ref_b])
    assert two["bleu"] >= one["bleu"]
    assert all(len(s.refs) == 2 for s in two.segments)


def test_evaluate_document_string_reference():
    res = evaluate_document("A cat sat. A dog ran.", "A cat sat. A dog ran away.")
    assert res.stats["shapes"] == {"1-1": 2}


def test_mismatched_documents():
    with pytest.raises(ValueError):
        evaluate(HYP_DOCS[:1], [REF_DOCS])


def test_unknown_metric():
    with pytest.raises(ValueError):
        evaluate(HYP_DOCS, [REF_DOCS], metrics=["meteor"])


@pytest.fixture
def fake_comet(monkeypatch):
    """Stand-in for unbabel-comet so the integration runs without PyTorch."""
    import sys
    import types

    calls = []

    class Model:
        def predict(self, data, batch_size, gpus, progress_bar, **kw):
            calls.append(data)
            scores = [0.5 if d["mt"] else 0.0 for d in data]
            return types.SimpleNamespace(scores=scores, system_score=sum(scores) / len(scores))

    mod = types.ModuleType("comet")
    mod.download_model = lambda name: f"/models/{name}"
    mod.load_from_checkpoint = lambda path: Model()
    monkeypatch.setitem(sys.modules, "comet", mod)
    return calls


def test_comet(fake_comet):
    src = [["Der Ausschuss tagte am Dienstag.", "Die Kosten besorgten die Mitglieder.", "Die Abstimmung wurde verschoben."],
           ["Es regnete den ganzen Tag.", "Niemand ging hinaus.", "Die Straßen waren leer."]]
    res = evaluate(HYP_DOCS, [REF_DOCS, REF_DOCS], src, metrics=["comet"], segment_level=True)
    assert len(fake_comet) == 2  # one pass per reference
    first = fake_comet[0][0]
    assert first["src"] == src[0][0] and first["ref"] == REF_DOCS[0][0]
    assert res["comet"] == pytest.approx(0.5)
    assert res.scores["comet"].extra == {"ref1": 0.5, "ref2": 0.5}


def test_comet_needs_source(fake_comet):
    with pytest.raises(ValueError):
        evaluate(HYP_DOCS, [REF_DOCS], metrics=["comet"])


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_read_documents(tmp_path):
    p = _write(tmp_path, "r.txt", "a\nb\n\n\nc\n")
    assert read_documents(p) == [["a", "b"], ["c"]]
    assert read_documents(p, "none") == [["a", "b", "c"]]
    assert read_documents(p, "line") == [["a"], ["b"], [], [], ["c"]]


def test_read_jsonl(tmp_path):
    p = _write(tmp_path, "d.jsonl", '{"hyp": "x", "refs": ["a", "b"], "src": "s"}\n{"hyp": "y", "refs": ["c", "d"], "src": "t"}\n')
    hyps, refs, srcs = read_jsonl(p)
    assert hyps == ["x", "y"] and refs == [["a", "c"], ["b", "d"]] and srcs == ["s", "t"]


def test_cli(tmp_path, capsys):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    out = tmp_path / "aligned.jsonl"
    assert main(["-s", hyp, "-r", ref, "--json", "-o", str(out), "-m", "bleu", "chrf"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert set(result["scores"]) == {"bleu", "chrf"}
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines and "scores" in lines[0]

    assert main(["-s", hyp, "-r", ref, "--align-only"]) == 0
    tsv = capsys.readouterr().out.splitlines()
    assert all(len(row.split("\t")) == 4 for row in tsv)

    assert main(["-s", hyp, "-r", ref, "-a", "length", "--band", "0"]) == 0
    assert "bleu" in capsys.readouterr().out


def test_unescape_and_read_documents(tmp_path):
    from docmt_eval.io import unescape

    assert unescape(r"a\nb\tc\\nd") == "a\nb\tc\\nd"
    p = _write(tmp_path, "h.txt", r"First line.\nSecond line." + "\n")
    assert read_documents(p) == [["First line.\nSecond line."]]
    assert read_documents(p, unescape_newlines=False) == [[r"First line.\nSecond line."]]


def test_read_jsonl_documents(tmp_path):
    from docmt_eval.io import read_jsonl_documents

    p = _write(tmp_path, "d.jsonl", '"A.\\nB."\n["C.", "D."]\n{"hyp": "E.", "src": "x"}\n')
    assert read_jsonl_documents(p) == ["A.\nB.", ["C.", "D."], "E."]
    assert read_jsonl_documents(p, keys=("src",))[2] == "x"
    bad = _write(tmp_path, "bad.jsonl", '{"foo": 1}\n')
    with pytest.raises(ValueError):
        read_jsonl_documents(bad)


def test_newlines_in_evaluation():
    hyp = ["The committee met on Tuesday.\nMembers raised concerns about costs. The vote was postponed."]
    ref = [[["The committee met on Tuesday.", "Members raised concerns about costs.", "The vote was postponed."]]]
    assert evaluate(hyp, ref).stats["shapes"] == {"1-1": 3}
    # a line break in the middle of a sentence: "join" repairs it
    wrapped = ["The committee met on\nTuesday. Members raised concerns about costs. The vote was postponed."]
    assert evaluate(wrapped, ref, newlines="join").stats["shapes"] == {"1-1": 3}


def test_cli_jsonl_files_and_unescape(tmp_path, capsys):
    hyp = _write(tmp_path, "hyp.jsonl", "".join(json.dumps({"hyp": d.replace(". ", ".\n", 1)}) + "\n" for d in HYP_DOCS))
    ref = _write(tmp_path, "ref.jsonl", "".join(json.dumps(d) + "\n" for d in REF_DOCS))
    assert main(["-s", hyp, "-r", ref, "--align-only"]) == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 5 and all(len(r.split("\t")) == 4 for r in rows)

    txt = _write(tmp_path, "hyp.txt", "\n\n".join(d.replace(". ", ".\\n") for d in HYP_DOCS) + "\n")
    reft = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    assert main(["-s", txt, "-r", reft, "--hyp-split", "line", "--json", "-m", "chrf"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["alignment"]["hyp_sentences"] == 5
    assert main(["-s", txt, "-r", reft, "--no-unescape", "--hyp-split", "line", "--json", "-m", "chrf"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["alignment"]["hyp_sentences"] == 2


def test_tsv_escapes_newlines(capsys):
    from docmt_eval.cli import write_segments
    from docmt_eval.core import AlignedSegment
    from docmt_eval.evaluate import EvalResult

    seg = AlignedSegment(doc=0, hyp="a\tb\nc", refs=["d\\e"], hyp_ids=[0], ref_ids=[[0]])
    write_segments(EvalResult({}, [seg]), None)
    assert capsys.readouterr().out == "0\t1-1\ta\\tb\\nc\td\\\\e\n"
