import subprocess
import sys

import pytest

from rot_extensions.negative_sampling import (
    NegativeSampleConfig,
    RotSample,
    batch_preference_ranks,
    make_order_negatives,
    preference_ranks_from_negatives,
)


def test_make_order_negatives_preserves_positive_and_marks_corruption():
    sample = RotSample(
        sample_id="case-1",
        question="q",
        steps=("look", "compare", "answer"),
        answer="a",
    )

    negatives = make_order_negatives(sample, NegativeSampleConfig(max_negatives_per_sample=3))

    assert len(negatives) == 3
    assert sample.steps == ("look", "compare", "answer")
    assert all(item.steps != sample.steps for item in negatives)
    assert all(item.metadata["is_negative"] for item in negatives)
    assert {item.metadata["corruption_family"] for item in negatives} == {
        "adjacent_swap",
        "rotation",
        "reverse",
    }
    assert [item.metadata["severity"] for item in negatives] == [1, 2, 3]


def test_adjacent_swaps_cover_late_positions_for_long_cot():
    sample = RotSample(
        sample_id="long",
        question="q",
        steps=tuple(str(index) for index in range(10)),
    )

    negatives = make_order_negatives(
        sample,
        NegativeSampleConfig(
            include_reverse=False,
            include_rotation=False,
            max_negatives_per_sample=3,
            max_adjacent_swaps_per_sample=3,
        ),
    )

    assert [item.metadata["corruption"] for item in negatives] == [
        "swap_0_1",
        "swap_4_5",
        "swap_8_9",
    ]


def test_adjacent_swap_count_is_not_silently_reduced():
    sample = RotSample(
        sample_id="dense",
        question="q",
        steps=tuple(str(index) for index in range(6)),
    )

    negatives = make_order_negatives(
        sample,
        NegativeSampleConfig(
            include_reverse=False,
            include_rotation=False,
            max_negatives_per_sample=5,
            max_adjacent_swaps_per_sample=5,
        ),
    )

    corruptions = [item.metadata["corruption"] for item in negatives]
    assert len(corruptions) == 5
    assert len(set(corruptions)) == 5


def test_zero_max_negatives_returns_empty_list():
    """`max_negatives_per_sample=0` means "generate no negatives," not "the
    length check never gets a chance to run because it's evaluated after the
    first append." Regression test for a check-after-append ordering bug."""

    sample = RotSample(sample_id="case-3", question="q", steps=("look", "compare", "answer"))

    negatives = make_order_negatives(sample, NegativeSampleConfig(max_negatives_per_sample=0))

    assert negatives == []


def test_negative_max_counts_are_rejected():
    with pytest.raises(ValueError, match="max_negatives_per_sample"):
        NegativeSampleConfig(max_negatives_per_sample=-1)
    with pytest.raises(ValueError, match="max_adjacent_swaps_per_sample"):
        NegativeSampleConfig(max_adjacent_swaps_per_sample=-1)


def test_default_sample_id_is_stable_across_processes():
    """`hash()` on strings is randomized per process by default (PYTHONHASHSEED),
    so a fallback id built from it would silently differ every run for the
    same input -- breaking reproducibility of both the sample id and the
    negative ids derived from it. Verified with a golden value (pins the
    algorithm, not just self-consistency) and across three fresh
    subprocesses (catches exactly the cross-process randomization bug)."""

    sample = RotSample.from_mapping({"question": "q", "steps": ["a", "b", "c"]})
    assert sample.sample_id == "778fa1b6c4e4b353"

    code = (
        "from rot_extensions.negative_sampling import RotSample\n"
        "print(RotSample.from_mapping({'question': 'q', 'steps': ['a', 'b', 'c']}).sample_id)\n"
    )
    ids = set()
    for _ in range(3):
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        ids.add(result.stdout.strip())
    assert ids == {"778fa1b6c4e4b353"}


def test_preference_ranks_are_extracted_from_negative_metadata():
    sample = RotSample(
        sample_id="case-2",
        question="q",
        steps=("look", "compare", "answer"),
    )

    negatives = make_order_negatives(sample, NegativeSampleConfig(max_negatives_per_sample=3))

    assert preference_ranks_from_negatives(negatives) == (1.0, 2.0, 3.0)
    assert batch_preference_ranks([negatives, negatives]) == (
        (1.0, 2.0, 3.0),
        (1.0, 2.0, 3.0),
    )


def test_from_mapping_splits_cot_lines():
    sample = RotSample.from_mapping(
        {
            "id": "x",
            "question": "q",
            "cot": "First inspect.\nThen reason.\nFinal answer.",
            "answer": "42",
        }
    )

    assert sample.steps == ("First inspect.", "Then reason.", "Final answer.")
    assert sample.answer == "42"
