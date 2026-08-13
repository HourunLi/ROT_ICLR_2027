from rot_extensions.negative_sampling import (
    NegativeSampleConfig,
    RotSample,
    make_order_negatives,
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
    assert {item.metadata["corruption"] for item in negatives} == {
        "reverse",
        "swap_0_1",
        "swap_1_2",
    }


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
