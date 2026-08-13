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
