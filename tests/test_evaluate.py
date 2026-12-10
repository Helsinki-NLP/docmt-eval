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
    assert res.scores["comet"].extra == {"ref1": 0.5, "ref2": 0.5, "unweighted": 0.5}
    assert "weighting:ref" in res.scores["comet"].signature


SRC_DOCS = [["Der Ausschuss tagte am Dienstag.", "Die Kosten besorgten die Mitglieder.", "Die Abstimmung wurde verschoben."],
            ["Es regnete den ganzen Tag.", "Niemand ging hinaus.", "Die Straßen waren leer."]]


@pytest.fixture
def length_comet(monkeypatch):
    """Fake COMET whose segment score is 1.0 for long references (>20 chars), else 0.0."""
    import sys
    import types

    class Model:
        def predict(self, data, batch_size, gpus, progress_bar, **kw):
            scores = [1.0 if len(d["ref"]) > 20 else 0.0 for d in data]
            return types.SimpleNamespace(scores=scores, system_score=sum(scores) / len(scores))

    mod = types.ModuleType("comet")
    mod.download_model = lambda name: f"/models/{name}"
    mod.load_from_checkpoint = lambda path: Model()
    monkeypatch.setitem(sys.modules, "comet", mod)


def _expected(res, weight):
    from docmt_eval.metrics import _segment_weights

    hyps = [s.hyp for s in res.segments]
    refs = [s.refs[0] for s in res.segments]
    w = _segment_weights(hyps, refs, weight)
    sc = [1.0 if len(r) > 20 else 0.0 for r in refs]
    return sum(a * b for a, b in zip(sc, w)) / sum(w)


@pytest.mark.parametrize("weight", ["ref", "mean", "hyp", "none"])
def test_comet_weighting(length_comet, weight):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"],
                   segment_level=True, comet_weighting=weight)
    r = res.scores["comet"]
    seg = r.segment_scores
    assert r.score == pytest.approx(_expected(res, weight))
    assert f"weighting:{weight}" in r.signature
    if weight == "none":
        assert r.score == pytest.approx(sum(seg) / len(seg))
        assert "unweighted" not in r.extra
    else:
        assert r.extra["unweighted"] == pytest.approx(sum(seg) / len(seg))
    # segment-level scores do not depend on the weighting
    assert seg == [1.0 if len(s.refs[0]) > 20 else 0.0 for s in res.segments]


def test_comet_weighting_default_is_ref(length_comet):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"])
    assert res["comet"] == pytest.approx(_expected(res, "ref"))
    assert res["comet"] != pytest.approx(res.scores["comet"].extra["unweighted"])


def test_segment_weights():
    from docmt_eval.metrics import _segment_weights, _weighted_mean

    hyps, refs = ["abcd", "", "ab"], ["ab", "abcdef", ""]
    assert _segment_weights(hyps, refs, "ref") == [2.0, 6.0, 1.0]  # empty side -> 1
    assert _segment_weights(hyps, refs, "hyp") == [4.0, 1.0, 2.0]
    assert _segment_weights(hyps, refs, "mean") == [3.0, 3.0, 1.0]
    assert _segment_weights(hyps, refs, "none") == [1.0, 1.0, 1.0]
    assert _weighted_mean([1.0, 0.0, 1.0], [2.0, 6.0, 1.0]) == pytest.approx(3 / 9)
    with pytest.raises(ValueError):
        _segment_weights(hyps, refs, "words")


def test_comet_weighting_multi_ref_uses_pivot(length_comet):
    short = [["x."] * len(d) for d in REF_DOCS]  # even merged segments score 0
    res = evaluate(HYP_DOCS, [REF_DOCS, short], SRC_DOCS, metrics=["comet"])
    r = res.scores["comet"]
    assert r.extra["ref2"] == 0.0
    assert r.extra["ref1"] == pytest.approx(_expected(res, "ref"))
    assert r.score == pytest.approx(r.extra["ref1"] / 2)


def test_cli_comet_weighting(tmp_path, capsys, length_comet):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    src = _write(tmp_path, "src.txt", "\n\n".join("\n".join(d) for d in SRC_DOCS) + "\n")
    from docmt_eval.cli import build_parser

    assert build_parser().parse_args(["-s", hyp, "-r", ref]).comet_weighting == "ref"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-s", hyp, "-r", ref, "--comet-weighting", "words"])
    for w in ("ref", "none"):
        assert main(["-s", hyp, "-r", ref, "--src", src, "-m", "comet", "--json",
                     "--comet-weighting", w]) == 0
        out = json.loads(capsys.readouterr().out)
        assert f"weighting:{w}" in out["scores"]["comet"]["signature"]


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


# ---------------------------------------------------------------- merging

def _seg(doc, hyp, ref, src=None, i=0):
    from docmt_eval import AlignedSegment

    return AlignedSegment(doc=doc, hyp=hyp, refs=[ref], src=src, hyp_ids=[i] if hyp else [],
                          ref_ids=[[i]], src_ids=[i] if src is not None else None)


def test_approx_tokens():
    from docmt_eval.merge import approx_tokens

    assert approx_tokens("") == 0
    assert approx_tokens("The cat sat.") == 4          # 3 short words + "."
    assert approx_tokens("Internationalisation") == 4  # 20 letters / 5
    assert approx_tokens("12345") == 2
    assert approx_tokens("猫が座った") == pytest.approx(3.5)


def test_merge_segments_greedy():
    from docmt_eval.merge import merge_segments

    count = lambda t: len(t.split())  # noqa: E731
    segs = [_seg(0, "a b", "a b", "x", 0), _seg(0, "c", "c d e", "y", 1),
            _seg(0, "f g h i", "f g", "z", 2), _seg(1, "j", "j", "w", 0)]
    out = merge_segments(segs, 5, count)
    # seg 0+1: longest side (ref) 2+3=5 <= 5; adding seg 2 -> hyp 3+4=7 > 5; doc 1 separate
    assert [s.hyp for s in out] == ["a b c", "f g h i", "j"]
    assert out[0].refs == ["a b c d e"] and out[0].src == "x y"
    assert out[0].hyp_ids == [0, 1] and out[0].ref_ids == [[0, 1]] and out[0].src_ids == [0, 1]
    assert out[0].shape == "2-2"
    assert [s.doc for s in out] == [0, 0, 1]
    # a single segment over the limit stays alone; off = unchanged
    assert [s.hyp for s in merge_segments(segs, 1, count)] == ["a b", "c", "f g h i", "j"]
    assert merge_segments(segs, None) == segs and merge_segments(segs, 0) == segs


def test_merge_keeps_empty_sides():
    from docmt_eval.merge import merge_segments

    segs = [_seg(0, "", "Omitted sentence here.", None, 0), _seg(0, "Kept.", "Kept.", None, 1)]
    out = merge_segments(segs, 100)
    assert len(out) == 1 and out[0].hyp == "Kept." and out[0].hyp_ids == [1]
    assert out[0].refs == ["Omitted sentence here. Kept."]


def test_evaluate_merge_tokens():
    plain = evaluate(HYP_DOCS, [REF_DOCS], metrics=["chrf"])
    merged = evaluate(HYP_DOCS, [REF_DOCS], metrics=["chrf"], merge_tokens=1000)
    assert merged.stats["segments"] == 2  # one per document
    assert plain.stats["segments"] > 2
    assert merged.stats["hyp_sentences"] == plain.stats["hyp_sentences"]
    assert merged["chrf"] == pytest.approx(plain["chrf"], abs=2.0)


def test_merge_tokenizer_unknown():
    from docmt_eval.merge import make_token_counter

    with pytest.raises(ValueError):
        make_token_counter("words")


def test_cli_merge_tokens(tmp_path, capsys):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    from docmt_eval.cli import build_parser

    a = build_parser().parse_args(["-s", hyp, "-r", ref])
    assert a.merge_tokens == 0 and a.merge_tokenizer == "approx"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["-s", hyp, "-r", ref, "--merge-tokenizer", "words"])
    assert main(["-s", hyp, "-r", ref, "--json", "-m", "chrf", "--merge-tokens", "64"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["alignment"]["segments"] == 2
