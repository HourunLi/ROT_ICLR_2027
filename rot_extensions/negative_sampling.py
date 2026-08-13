"""Order-aware negative sampling for rendered reasoning trajectories.

The baseline Render-of-Thought pipeline aligns language-model hidden states with
rendered visual CoT embeddings. This module adds VideoComp-style temporal
disruptions so a model must prefer the correct reasoning order over plausible
but logically inverted render sequences.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping


def _require_non_negative_int(value: Any, name: str) -> None:
    """Validate a config count field is a non-negative `int`.

    `bool` is excluded even though it is technically an `int` subclass in
    Python, since `max_negatives_per_sample=True` is almost certainly a
    mistake rather than a deliberate `1`. A `float` such as `2.5` would
    otherwise pass a bare `< 0` check silently: it still compares against
    `len(negatives)` in `make_order_negatives`'s loop guard, just with
    fractional semantics nobody asked for, and it crashes downstream in
    `_spread_indices` (`range()` requires an `int`) if used for
    `max_adjacent_swaps_per_sample` instead.
    """

    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"`{name}` must be an int, got {type(value).__name__} ({value!r})")
    if value < 0:
        raise ValueError(f"`{name}` must be >= 0, got {value}")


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

        sample_id = _first_usable_id(item.get("id"), item.get("sample_id"))
        if sample_id is None:
            sample_id = _stable_sample_id(item.get("question", ""), steps)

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
    """Controls which temporal corruptions are generated.

    `max_negatives_per_sample=0` is valid and means "generate no negatives"
    (e.g. for a point-alignment-only ablation). Negative counts are rejected;
    a count below zero is not a meaningful "fewer than none" request.
    """

    include_reverse: bool = True
    include_adjacent_swap: bool = True
    include_rotation: bool = True
    max_negatives_per_sample: int = 3
    max_adjacent_swaps_per_sample: int = 3

    def __post_init__(self) -> None:
        _require_non_negative_int(self.max_negatives_per_sample, "max_negatives_per_sample")
        _require_non_negative_int(self.max_adjacent_swaps_per_sample, "max_adjacent_swaps_per_sample")


def make_order_negatives(
    sample: RotSample,
    config: NegativeSampleConfig | None = None,
) -> list[RotSample]:
    """Create VideoComp-style order-disrupted negatives for one RoT sample."""

    config = config or NegativeSampleConfig()
    if len(sample.steps) < 2:
        return []

    buckets: dict[int, list[tuple[str, str, tuple[str, ...]]]] = {}

    if config.include_reverse:
        _add_candidate(
            buckets,
            severity=3,
            corruption_family="reverse",
            corruption="reverse",
            steps=tuple(reversed(sample.steps)),
        )

    if config.include_adjacent_swap:
        for index in _spread_indices(
            len(sample.steps) - 1,
            config.max_adjacent_swaps_per_sample,
        ):
            swapped = list(sample.steps)
            swapped[index], swapped[index + 1] = swapped[index + 1], swapped[index]
            _add_candidate(
                buckets,
                severity=1,
                corruption_family="adjacent_swap",
                corruption=f"swap_{index}_{index + 1}",
                steps=tuple(swapped),
            )

    if config.include_rotation and len(sample.steps) > 2:
        _add_candidate(
            buckets,
            severity=2,
            corruption_family="rotation",
            corruption="rotate_left",
            steps=sample.steps[1:] + sample.steps[:1],
        )

    negatives: list[RotSample] = []
    if config.max_negatives_per_sample <= 0:
        return negatives

    seen = {sample.steps}
    for severity, corruption_family, corruption, steps in _balanced_candidates(buckets):
        if len(negatives) >= config.max_negatives_per_sample:
            break
        if steps in seen:
            continue
        seen.add(steps)
        metadata = dict(sample.metadata or {})
        metadata.update(
            {
                "is_negative": True,
                "corruption": corruption,
                "corruption_family": corruption_family,
                "severity": severity,
                "preference_rank": severity,
            }
        )
        negatives.append(
            replace(
                sample,
                sample_id=f"{sample.sample_id}::neg::{corruption}",
                steps=steps,
                metadata=metadata,
            )
        )
    return negatives


def _add_candidate(
    buckets: dict[int, list[tuple[str, str, tuple[str, ...]]]],
    *,
    severity: int,
    corruption_family: str,
    corruption: str,
    steps: tuple[str, ...],
) -> None:
    buckets.setdefault(severity, []).append((corruption_family, corruption, steps))


def _balanced_candidates(
    buckets: dict[int, list[tuple[str, str, tuple[str, ...]]]]
) -> Iterable[tuple[int, str, str, tuple[str, ...]]]:
    """Yield one item per severity before cycling back for extras."""

    severities = sorted(buckets)
    while any(buckets.values()):
        for severity in severities:
            bucket = buckets.get(severity, [])
            if bucket:
                corruption_family, corruption, steps = bucket.pop(0)
                yield severity, corruption_family, corruption, steps


def _spread_indices(num_positions: int, max_count: int) -> list[int]:
    """Select adjacent-swap positions across the whole reasoning chain."""

    if num_positions <= 0 or max_count <= 0:
        return []
    count = min(num_positions, max_count)
    if count == 1:
        return [num_positions // 2]

    indices: list[int] = []
    used: set[int] = set()
    for raw_index in (
        round(index * (num_positions - 1) / (count - 1)) for index in range(count)
    ):
        index = _nearest_unused_index(raw_index, used, num_positions)
        used.add(index)
        indices.append(index)
    return sorted(indices)


def _nearest_unused_index(index: int, used: set[int], num_positions: int) -> int:
    """Find a deterministic unused swap index near an evenly spaced target."""

    if index not in used:
        return index

    for offset in range(1, num_positions):
        lower = index - offset
        if lower >= 0 and lower not in used:
            return lower
        upper = index + offset
        if upper < num_positions and upper not in used:
            return upper
    raise RuntimeError("no unused adjacent-swap index available")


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


def preference_ranks_from_negatives(
    negatives: Iterable[RotSample | Mapping[str, Any]],
) -> tuple[float, ...]:
    """Extract VideoComp-style severity ranks from one anchor's negatives.

    Use this in the collator after grouping an anchor with its rendered negative
    samples. Lower ranks mean milder corruptions and should stay more similar
    than higher-ranked, more severe corruptions.
    """

    return tuple(_extract_preference_rank(item) for item in negatives)


def batch_preference_ranks(
    negative_groups: Iterable[Iterable[RotSample | Mapping[str, Any]]],
) -> tuple[tuple[float, ...], ...]:
    """Extract rank rows for a batch of anchor-grouped negatives."""

    rows = tuple(preference_ranks_from_negatives(group) for group in negative_groups)
    lengths = {len(row) for row in rows}
    if len(lengths) > 1:
        raise ValueError(
            "all negative groups must have the same size before tensorization; "
            f"got group sizes {sorted(lengths)}"
        )
    return rows


def negative_rank_tensor(
    negative_groups: Iterable[Iterable[RotSample | Mapping[str, Any]]],
    *,
    device: Any | None = None,
) -> Any:
    """Return a `[batch, negatives]` float tensor from grouped negative metadata."""

    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - optional train dep.
        raise ModuleNotFoundError("PyTorch is required to build rank tensors") from exc

    return torch.as_tensor(batch_preference_ranks(negative_groups), dtype=torch.float32, device=device)


def _extract_preference_rank(item: RotSample | Mapping[str, Any]) -> float:
    metadata: Mapping[str, Any]
    if isinstance(item, RotSample):
        metadata = item.metadata or {}
    elif isinstance(item.get("metadata"), Mapping):
        metadata = item["metadata"]
    else:
        metadata = item

    for key in ("preference_rank", "severity"):
        if key in metadata:
            return float(metadata[key])
    raise ValueError("negative sample metadata must include `preference_rank` or `severity`")


def _first_usable_id(*candidates: Any) -> str | None:
    """Return the first candidate that is present and non-empty, as a string.

    `dict.get("id", fallback)` only uses `fallback` when the key is *absent*,
    not when its value is `None` -- so a record like `{"id": None,
    "sample_id": "sid"}` (a common shape for partially-annotated data) would
    previously resolve to the literal string `"None"` and silently ignore
    the valid `sample_id`, with multiple such records all colliding on the
    same `"None"` id. This treats `None` and `""` as "not usable" for every
    candidate, in order, instead of only checking the first.
    """

    for candidate in candidates:
        if candidate is None:
            continue
        text = str(candidate)
        if text:
            return text
    return None


def _stable_sample_id(question: Any, steps: Iterable[Any]) -> str:
    """Deterministic fallback id, stable across processes and runs.

    Python's built-in `hash()` on strings is randomized per process (a
    security feature, `PYTHONHASHSEED`) unless explicitly disabled, so using
    it here would silently reassign a different id to the same
    (question, steps) pair on every run -- including to the negatives
    generated from it, since `make_order_negatives` derives negative ids from
    `sample.sample_id`. `repr()` on the tuple gives an unambiguous (quote
    -escaped) encoding, so distinct inputs cannot collide by concatenation.
    """

    canonical = repr((str(question), tuple(str(step) for step in steps)))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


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
