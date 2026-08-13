"""Order-aware negative sampling for rendered reasoning trajectories.

The baseline Render-of-Thought pipeline aligns language-model hidden states with
rendered visual CoT embeddings. This module adds VideoComp-style temporal
disruptions so a model must prefer the correct reasoning order over plausible
but logically inverted render sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class RotSample:
    """A rendered-reasoning sample before tensorization.

    Attributes:
        sample_id: Stable sample id.
        question: User/task prompt.
        steps: Ordered textual reasoning steps or rendered image references.
        answer: Final target answer.
        metadata: Extra fields carried through from the dataset.
    """

    sample_id: str
    question: str
    steps: tuple[str, ...]
    answer: str | None = None
    metadata: Mapping[str, Any] | None = None

    @classmethod
    def from_mapping(cls, item: Mapping[str, Any]) -> "RotSample":
        """Build a sample from RoT-style JSONL records."""

        steps = item.get("steps")
        cot = item.get("cot")
        if steps is None and isinstance(cot, str):
            steps = _split_cot(cot)
        if steps is None:
            raise ValueError("sample must contain `steps` or a string `cot` field")

        sample_id = str(item.get("id", item.get("sample_id", "")))
        if not sample_id:
            sample_id = str(abs(hash((item.get("question", ""), tuple(steps)))))

        metadata = {
            key: value
            for key, value in item.items()
            if key not in {"id", "sample_id", "question", "steps", "cot", "answer"}
        }
        return cls(
            sample_id=sample_id,
            question=str(item.get("question", "")),
            steps=tuple(str(step) for step in steps),
            answer=None if item.get("answer") is None else str(item.get("answer")),
            metadata=metadata,
        )


@dataclass(frozen=True)
class NegativeSampleConfig:
    """Controls which temporal corruptions are generated."""

    include_reverse: bool = True
    include_adjacent_swap: bool = True
    include_rotation: bool = True
    max_negatives_per_sample: int = 3


def make_order_negatives(
    sample: RotSample,
    config: NegativeSampleConfig | None = None,
) -> list[RotSample]:
    """Create VideoComp-style order-disrupted negatives for one RoT sample."""

    config = config or NegativeSampleConfig()
    if len(sample.steps) < 2:
        return []

    candidates: list[tuple[str, tuple[str, ...]]] = []

    if config.include_reverse:
        candidates.append(("reverse", tuple(reversed(sample.steps))))

    if config.include_adjacent_swap:
        for index in range(len(sample.steps) - 1):
            swapped = list(sample.steps)
            swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
            candidates.append((f"swap_{index}_{index + 1}", tuple(swapped)))

    if config.include_rotation and len(sample.steps) > 2:
        candidates.append(("rotate_left", sample.steps[1:] + sample.steps[:1]))

    negatives: list[RotSample] = []
    seen = {sample.steps}
    for corruption, steps in candidates:
        if steps in seen:
            continue
        seen.add(steps)
        metadata = dict(sample.metadata or {})
        metadata.update({"is_negative": True, "corruption": corruption})
        negatives.append(
            replace(
                sample,
                sample_id=f"{sample.sample_id}::neg::{corruption}",
                steps=steps,
                metadata=metadata,
            )
        )
        if len(negatives) >= config.max_negatives_per_sample:
            break
    return negatives


def batch_with_order_negatives(
    samples: Iterable[RotSample | Mapping[str, Any]],
    config: NegativeSampleConfig | None = None,
) -> list[RotSample]:
    """Return positives followed by their generated order negatives."""

    output: list[RotSample] = []
    for item in samples:
        sample = item if isinstance(item, RotSample) else RotSample.from_mapping(item)
        output.append(sample)
        output.extend(make_order_negatives(sample, config))
    return output


def _split_cot(cot: str) -> tuple[str, ...]:
    """Split a textual CoT into coarse renderable steps."""

    normalized = cot.replace("\r\n", "\n").strip()
    if not normalized:
        return tuple()

    lines = [line.strip(" -\t") for line in normalized.split("\n") if line.strip()]
    if len(lines) > 1:
        return tuple(lines)

    clauses = [part.strip() for part in normalized.split(". ") if part.strip()]
    return tuple(clauses) if clauses else (normalized,)
