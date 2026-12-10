import random

import pytest

from docmt_eval.align import AlignConfig, Bead, align
from docmt_eval.core import Aligner, _merge_on_pivot

REF = [
    "The committee met on Tuesday to discuss the new budget.",
    "Several members raised concerns about rising costs.",
    "The chair proposed postponing the final vote.",
    "This proposal was accepted by a narrow majority.",
    "A new meeting will take place next month.",
    "Until then, all departments must submit revised figures.",
    "The press was not allowed to attend the session.",
    "Observers expect a heated debate in the coming weeks.",
]


def shapes(beads):
    return [b.shape for b in beads]


@pytest.mark.parametrize("method", ["length", "lexical", "combined"])
def test_identity(method):
    beads = align(REF, REF, method=method)
    assert shapes(beads) == ["1-1"] * len(REF)


@pytest.mark.parametrize("method", ["lexical", "combined"])
@pytest.mark.parametrize("similarity", ["chrf", "bleu"])
def test_merge_and_split(method, similarity):
    hyp = [
        REF[0],
        REF[1][:-1] + " and " + REF[2][0].lower() + REF[2][1:],  # 1 hyp = 2 refs
        REF[3],
        "A new meeting will take place.",  # 2 hyps = 1 ref
        "It is planned for next month.",
        REF[5],
        REF[6],
        REF[7],
    ]
    beads = align(hyp, REF, method=method, similarity=similarity)
    assert shapes(beads) == ["1-1", "1-2", "1-1", "2-1", "1-1", "1-1", "1-1"]


def test_omission_does_not_shift():
    hyp = REF[:3] + REF[4:]
    beads = align(hyp, REF)
    # every hypothesis sentence is linked to its own reference sentence
    for b in beads:
        for i in b.a_range:
            assert REF.index(hyp[i]) in b.b_range


def test_empty_sides():
    assert align([], []) == []
    assert shapes(align([], ["a", "b"])) == ["0-1", "0-1"]
    assert shapes(align(["a"], [])) == ["1-0"]


def test_band_fallback_and_full_search():
    rng = random.Random(0)
    hyp = [s for s in REF if rng.random() > 0.3]
    a = align(hyp, REF, band=1)
    b = align(hyp, REF, band=None)
    assert a[-1].a_end == len(hyp) and a[-1].b_end == len(REF)
    assert b[-1].a_end == len(hyp) and b[-1].b_end == len(REF)


def test_config_validation():
    with pytest.raises(ValueError):
        AlignConfig(method="magic")
    with pytest.raises(ValueError):
        AlignConfig(max_merge=7)


def test_merge_on_pivot():
    # text 1 merges pivot 0+1; text 2 merges pivot 2+3; 1-0 bead attaches left
    b1 = [Bead(0, 1, 0, 2), Bead(1, 2, 2, 3), Bead(2, 3, 3, 4), Bead(3, 4, 4, 4)]
    b2 = [Bead(0, 1, 0, 1), Bead(1, 2, 1, 2), Bead(2, 3, 2, 4)]
    units, assigned = _merge_on_pivot(4, [b1, b2])
    assert units == [(0, 2), (2, 4)]
    assert assigned[0] == [[0], [1, 2, 3]]
    assert assigned[1] == [[0, 1], [2]]


def test_aligner_multi_ref_and_source():
    ref_b = [REF[0] + " " + REF[1]] + REF[2:]  # second reference merges 0+1
    src = ["S%d quelque chose de long comme une phrase" % i for i in range(len(REF))]
    hyp = " ".join(REF[:4]) + "\n" + " ".join(REF[4:])
    segs = Aligner().align_document(hyp, [REF, ref_b], src)
    assert segs[0].refs == [REF[0] + " " + REF[1], ref_b[0]]
    assert segs[0].src_ids == [0, 1]
    assert len(segs) == len(REF) - 1
    assert all(len(s.refs) == 2 for s in segs)
    assert " ".join(s.hyp for s in segs) == " ".join(REF)
