import os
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
    res = evaluate(HYP_DOCS, [REF_DOCS, REF_DOCS], src, metrics=["comet"], segment_level=True,
                   comet_cache=False, comet_weighting="ref")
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


def test_comet_weighting_default_is_none(length_comet):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"])
    assert res["comet"] == pytest.approx(_expected(res, "none"))
    assert res["comet"] != pytest.approx(_expected(res, "ref"))
    assert "weighting:none" in res.scores["comet"].signature
    assert "unweighted" not in res.scores["comet"].extra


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
    res = evaluate(HYP_DOCS, [REF_DOCS, short], SRC_DOCS, metrics=["comet"],
                   comet_weighting="ref")
    r = res.scores["comet"]
    assert r.extra["ref2"] == 0.0
    assert r.extra["ref1"] == pytest.approx(_expected(res, "ref"))
    assert r.score == pytest.approx(r.extra["ref1"] / 2)


def test_cli_comet_weighting(tmp_path, capsys, length_comet):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    src = _write(tmp_path, "src.txt", "\n\n".join("\n".join(d) for d in SRC_DOCS) + "\n")
    from docmt_eval.cli import build_parser

    assert build_parser().parse_args(["-s", hyp, "-r", ref]).comet_weighting == "none"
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


# --------------------------------------------------------------------------
# Doc-COMET


@pytest.fixture
def context_comet(monkeypatch):
    """Fake COMET with the context API (avg pooling, enable_context, tokenizer)."""
    import sys
    import types

    log = {"calls": [], "loads": 0}

    class Tokenizer:
        sep_token = "</s>"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

    class Model:
        hparams = types.SimpleNamespace(pool="avg")
        encoder = types.SimpleNamespace(tokenizer=Tokenizer())

        def __init__(self):
            self.use_context = False

        def enable_context(self):
            self.use_context = True

        def predict(self, data, batch_size, gpus, progress_bar, **kw):
            log["calls"].append((self.use_context, data))
            # score = 1 if the segment (after the last separator) is non-empty
            scores = [1.0 if d["mt"].split("</s>")[-1].strip() else 0.0 for d in data]
            return types.SimpleNamespace(scores=scores, system_score=sum(scores) / len(scores))

    def load(path):
        log["loads"] += 1
        return Model()

    mod = types.ModuleType("comet")
    mod.download_model = lambda name: f"/models/{name}"
    mod.load_from_checkpoint = load
    monkeypatch.setitem(sys.modules, "comet", mod)
    return log


def _segments(res):
    return [(s.doc, s.src, s.hyp, s.refs[0]) for s in res.segments]


def test_doc_comet_is_default_system_score(context_comet):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS)
    assert list(res.scores) == ["doc-comet", "bleu", "chrf", "ter"]
    assert res.primary == "doc-comet"
    assert res.system_score == res["doc-comet"]
    assert res.to_dict()["system_score"]["metric"] == "doc-comet"
    assert "* system score (doc-comet)" in res.format(verbose=True)
    concise = str(res)
    assert "system score" not in concise and "model:" not in concise and "shapes" not in concise
    assert concise.splitlines()[0].split() == ["doc-comet", f"{res['doc-comet']:.4f}"]
    assert not res.notes


def test_doc_comet_context_inputs(context_comet):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet"])
    (use_context, data), = context_comet["calls"]
    assert use_context
    segs = _segments(res)
    for i, (doc, src, hyp, ref) in enumerate(segs):
        prev = [s for s in segs[max(0, i - 2):i] if s[0] == doc]
        # source gets source context, hypothesis and reference get reference context
        assert data[i]["src"] == " </s> ".join([p[1] for p in prev] + [src])
        assert data[i]["ref"] == " </s> ".join([p[3] for p in prev] + [ref])
        assert data[i]["mt"] == " </s> ".join([p[3] for p in prev] + [hyp])
    # context never crosses a document boundary
    first_of_doc2 = next(i for i, s in enumerate(segs) if s[0] == 1)
    assert "</s>" not in data[first_of_doc2]["src"]
    assert "context:2|mt-context:ref" in res.scores["doc-comet"].signature


@pytest.mark.parametrize("mt_context", ["hyp", "none"])
def test_doc_comet_mt_context(context_comet, mt_context):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet"],
                   doc_comet_mt_context=mt_context, doc_comet_context=1)
    (_, data), = context_comet["calls"]
    segs = _segments(res)
    second = data[1]
    if mt_context == "hyp":
        assert second["mt"] == f"{segs[0][2]} </s> {segs[1][2]}"
    else:
        assert second["mt"] == segs[1][2]
    assert second["ref"] == f"{segs[0][3]} </s> {segs[1][3]}"


def test_doc_comet_and_comet_share_model(context_comet):
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"])
    assert context_comet["loads"] == 1
    # plain COMET runs first and without context; Doc-COMET with context
    assert [c[0] for c in context_comet["calls"]] == [False, True]
    assert list(res.scores) == ["doc-comet", "comet"]  # requested order kept


def test_doc_comet_trims_long_context():
    from docmt_eval.core import AlignedSegment
    from docmt_eval.metrics import doc_comet_inputs

    segs = [AlignedSegment(doc=0, hyp=f"h{i}", refs=[" ".join(["w"] * 10)], src=f"s{i}")
            for i in range(3)]
    data = doc_comet_inputs(segs, [s.hyp for s in segs], [s.refs[0] for s in segs],
                            context=2, count_tokens=lambda t: len(t.split()), max_tokens=25)
    # 10 tokens + 2 per separator: only one context segment fits next to 10
    assert data[2]["ref"].count("</s>") == 1
    assert data[2]["src"].count("</s>") == 2


def test_doc_comet_needs_avg_pooling(context_comet, monkeypatch):
    import sys

    model_cls = type(sys.modules["comet"].load_from_checkpoint("x"))
    monkeypatch.setattr(model_cls, "hparams", __import__("types").SimpleNamespace(pool="cls"))
    with pytest.raises(ValueError, match="average pooling"):
        evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet"])


def test_default_without_source_or_comet(monkeypatch):
    import docmt_eval.metrics as M

    with pytest.warns(UserWarning, match="no source"):
        res = evaluate(HYP_DOCS, [REF_DOCS])
    assert list(res.scores) == ["bleu", "chrf", "ter"] and res.notes
    assert res.primary is None and res.system_score is None
    assert "system score" not in str(res)
    monkeypatch.setattr(M, "comet_available", lambda: False)
    with pytest.warns(UserWarning, match="not installed"):
        res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS)
    assert "doc-comet" not in res.scores


def test_cli_default_metrics(tmp_path, capsys, context_comet):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    src = _write(tmp_path, "src.txt", "\n\n".join("\n".join(d) for d in SRC_DOCS) + "\n")
    assert main(["-s", hyp, "-r", ref, "--src", src, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["system_score"]["metric"] == "doc-comet"
    assert list(out["scores"]) == ["doc-comet", "bleu", "chrf", "ter"]
    assert main(["-s", hyp, "-r", ref]) == 0
    text = capsys.readouterr().out
    assert "note: no source" in text and "doc-comet" not in text.split("note")[0]
    with pytest.raises(SystemExit):
        main(["-s", hyp, "-r", ref, "-m", "doc-comet"])


# --------------------------------------------------------------------------
# COMET score cache


def test_score_cache_unit(tmp_path):
    from docmt_eval.cache import ScoreCache

    cache = ScoreCache(tmp_path / "sub" / "c.sqlite")
    calls = []

    def predict(items):
        calls.append(list(items))
        return [len(d["mt"]) for d in items]

    data = [{"src": "s", "mt": "aa", "ref": "r"}, {"src": "s", "mt": "b", "ref": "r"},
            {"src": "s", "mt": "aa", "ref": "r"}]
    assert cache.score("m1", data, predict) == [2.0, 1.0, 2.0]
    assert len(calls[0]) == 2  # duplicates scored once
    assert cache.score("m1", data, predict) == [2.0, 1.0, 2.0]
    assert len(calls) == 1 and cache.hits == 3
    cache.score("m2", data[:1], predict)  # another model/namespace is a miss
    assert len(calls) == 2 and len(cache) == 3
    cache.close()
    # persisted on disk
    again = ScoreCache(tmp_path / "sub" / "c.sqlite")
    assert again.score("m1", data[1:2], predict) == [1.0] and len(calls) == 2


def test_comet_cache_avoids_model(context_comet):
    first = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"])
    n_calls, n_loads = len(context_comet["calls"]), context_comet["loads"]
    assert first.scores["comet"].extra["cache_hits"] == 0
    second = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"])
    # plain COMET fully cached: no prediction and no model load
    assert len(context_comet["calls"]) == n_calls and context_comet["loads"] == n_loads
    assert second["comet"] == first["comet"]
    assert second.scores["comet"].extra["cache_scored"] == 0
    # Doc-COMET is cached separately (context inputs, context pooling)
    third = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet"])
    assert len(context_comet["calls"]) == n_calls
    assert third["doc-comet"] == first["doc-comet"]


def test_comet_cache_partial_and_off(context_comet, tmp_path):
    path = str(tmp_path / "own.sqlite")
    one = evaluate(HYP_DOCS[:1], [REF_DOCS[:1]], SRC_DOCS[:1], metrics=["comet"], comet_cache=path)
    both = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"], comet_cache=path)
    n1 = len(one.segments)
    # the second run only scores the segments of the new document
    assert both.scores["comet"].extra["cache_hits"] == n1
    assert both.scores["comet"].extra["cache_scored"] == len(both.segments) - n1
    assert len(context_comet["calls"][-1][1]) == len(both.segments) - n1
    off = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"], comet_cache=False)
    assert len(context_comet["calls"][-1][1]) == len(both.segments)
    assert "cache_hits" not in off.scores["comet"].extra


def test_cli_cache_options(tmp_path, capsys, context_comet):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    src = _write(tmp_path, "src.txt", "\n\n".join("\n".join(d) for d in SRC_DOCS) + "\n")
    db = tmp_path / "cli.sqlite"
    assert main(["-s", hyp, "-r", ref, "--src", src, "-m", "comet", "--comet-cache", str(db)]) == 0
    assert db.exists()
    n = len(context_comet["calls"])
    assert main(["-s", hyp, "-r", ref, "--src", src, "-m", "comet", "--comet-cache", str(db)]) == 0
    assert len(context_comet["calls"]) == n
    assert main(["-s", hyp, "-r", ref, "--src", src, "-m", "comet", "--no-comet-cache"]) == 0
    assert len(context_comet["calls"]) == n + 1
    capsys.readouterr()


# --------------------------------------------------------------------------
# Shareable packs


def test_pack_build_install_and_use(context_comet, tmp_path):
    from docmt_eval import cache as C

    producer = str(tmp_path / "producer.sqlite")
    evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"], comet_cache=producer)
    n_calls = len(context_comet["calls"])
    info = C.build_pack(tmp_path / "wmt-test.sqlite", [producer], description="test pack")
    assert int(info["entries"]) > 0 and len(info["sha256"]) == 64
    assert info["name"] == "wmt-test" and info["description"] == "test pack"
    installed = C.install_pack(tmp_path / "wmt-test.sqlite", sha256=info["sha256"])
    assert C.list_packs() == [installed]

    # a fresh user: empty local cache, but the pack answers everything
    res = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"],
                   comet_cache=str(tmp_path / "fresh.sqlite"))
    assert len(context_comet["calls"]) == n_calls
    extra = res.scores["comet"].extra
    assert extra["cache_pack_hits"] == extra["cache_hits"] == len(res.segments)
    # pack hits are not copied into the local cache
    assert len(C.ScoreCache(tmp_path / "fresh.sqlite", packs=[])) == 0
    # with caching off, packs are not used either
    evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"], comet_cache=False)
    assert len(context_comet["calls"]) == n_calls + 1
    C.remove_pack("wmt-test")
    assert C.list_packs() == []


def test_pack_checks(tmp_path):
    from docmt_eval import cache as C

    c = C.ScoreCache(tmp_path / "c.sqlite", packs=[])
    c.put_many({"k": 1.0})
    c.close()
    info = C.build_pack(tmp_path / "p.sqlite", [tmp_path / "c.sqlite"])
    with pytest.raises(ValueError, match="checksum"):
        C.install_pack(tmp_path / "p.sqlite", sha256="0" * 64)
    bad = tmp_path / "bad.sqlite"
    bad.write_bytes(b"not a database at all" * 100)
    with pytest.raises(ValueError, match="not a docmt-eval"):
        C.install_pack(bad)
    with pytest.raises(FileExistsError):
        C.build_pack(tmp_path / "p.sqlite", [tmp_path / "c.sqlite"])
    # metadata cannot smuggle a path into the install location
    target = C.install_pack(tmp_path / "p.sqlite", name="../../evil")
    assert os.path.dirname(target) == C.default_packs_dir()
    assert C.ScoreCache(tmp_path / "x.sqlite").get_many(["k"]) == {"k": 1.0}
    assert info["entries"] == "1"


def test_cache_cli(tmp_path, capsys):
    from docmt_eval import cache as C

    c = C.ScoreCache(C.default_cache_path(), packs=[])
    c.put_many({"a": 0.5, "b": 0.25})
    c.close()
    out = tmp_path / "rel" / "demo.sqlite"
    out.parent.mkdir()
    assert main(["cache", "pack", str(out), "--description", "demo"]) == 0
    sha = (tmp_path / "rel" / "demo.sqlite.sha256").read_text().split()[0]
    assert sha == C.file_sha256(out)
    # download from a URL (file:// here; https in practice), checksum from <url>.sha256
    assert main(["cache", "download", out.as_uri()]) == 0
    assert "installed" in capsys.readouterr().out
    assert [os.path.basename(p) for p in C.list_packs()] == ["demo.sqlite"]
    (tmp_path / "rel" / "demo.sqlite.sha256").write_text("0" * 64 + "  demo.sqlite\n")
    with pytest.raises(SystemExit, match="checksum"):
        main(["cache", "download", out.as_uri(), "--name", "other"])
    assert main(["cache", "list"]) == 0
    listing = capsys.readouterr().out
    assert "entries: 2" in listing and "demo.sqlite" in listing and "1 installed" in listing
    assert main(["cache", "remove", "demo"]) == 0
    with pytest.raises(SystemExit):
        main(["cache", "remove", "demo"])


def test_pack_paths_with_special_characters(tmp_path):
    from docmt_eval import cache as C

    d = tmp_path / "my packs #1 ?%"
    d.mkdir()
    c = C.ScoreCache(d / "c.sqlite", packs=[])
    c.put_many({"k": 2.0})
    c.close()
    C.build_pack(d / "p.sqlite", [d / "c.sqlite"])
    assert C.ScoreCache(tmp_path / "l.sqlite", packs=[d / "p.sqlite"]).get_many(["k"]) == {"k": 2.0}


def test_cache_line_in_text_output(context_comet, tmp_path):
    db = str(tmp_path / "t.sqlite")
    first = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"], comet_cache=db)
    n = len(first.segments)
    assert f"COMET cache: doc-comet 0 cached, {n} scored; comet 0 cached, {n} scored  [{db}]" in first.format(verbose=True)
    assert "COMET cache" not in str(first)
    second = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"], comet_cache=db)
    assert f"doc-comet {n} cached, 0 scored; comet {n} cached, 0 scored" in second.format(True)
    assert second.stats["comet_cache"] == db
    off = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["comet"], comet_cache=False)
    assert "COMET cache" not in off.format(True) and off.stats["comet_cache"] == "off"


def test_cli_verbose(tmp_path, capsys, context_comet):
    hyp = _write(tmp_path, "hyp.txt", "\n\n".join(HYP_DOCS) + "\n")
    ref = _write(tmp_path, "ref.txt", "\n\n".join("\n".join(d) for d in REF_DOCS) + "\n")
    src = _write(tmp_path, "src.txt", "\n\n".join("\n".join(d) for d in SRC_DOCS) + "\n")
    assert main(["-s", hyp, "-r", ref, "--src", src, "-m", "doc-comet", "chrf"]) == 0
    out = capsys.readouterr().out
    assert "model:" not in out and "COMET cache" not in out and "nrefs" not in out
    assert main(["-s", hyp, "-r", ref, "--src", src, "-m", "doc-comet", "chrf", "-v"]) == 0
    out = capsys.readouterr().out
    assert "model:Unbabel/wmt22-comet-da" in out and "COMET cache: doc-comet" in out
    assert "* system score (doc-comet)" in out and "shapes" in out


@pytest.fixture
def light_comet(context_comet, monkeypatch, tmp_path):
    """Like context_comet, but with a real checkpoint layout and a fake
    transformers, so Doc-COMET can get the tokenizer without loading the model."""
    import sys
    import types

    snap = tmp_path / "snapshot"
    (snap / "checkpoints").mkdir(parents=True)
    (snap / "checkpoints" / "model.ckpt").write_text("x")
    (snap / "hparams.yaml").write_text(
        "class_identifier: regression_metric\npool: avg\npretrained_model: xlm-roberta-large\n"
    )
    sys.modules["comet"].download_model = lambda name: str(snap / "checkpoints" / "model.ckpt")
    tok_mod = types.ModuleType("transformers")
    model_cls = type(sys.modules["comet"].load_from_checkpoint("x"))
    context_comet["loads"] = 0
    tok_mod.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: model_cls.encoder.tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", tok_mod)
    pytest.importorskip("yaml")
    return context_comet


def test_doc_comet_cached_run_skips_model(light_comet, tmp_path):
    db = str(tmp_path / "c.sqlite")
    first = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet"], comet_cache=db)
    assert light_comet["loads"] == 1
    second = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"],
                      comet_cache=db)
    # doc-comet fully cached, comet not: one load for comet only
    assert light_comet["loads"] == 2
    assert second["doc-comet"] == first["doc-comet"]
    third = evaluate(HYP_DOCS, [REF_DOCS], SRC_DOCS, metrics=["doc-comet", "comet"],
                     comet_cache=db)
    assert light_comet["loads"] == 2  # everything cached: the model is never loaded
    assert third["comet"] == second["comet"]
    # the context and its pooling were still used when the model did run
    assert [c[0] for c in light_comet["calls"]] == [True, False]
