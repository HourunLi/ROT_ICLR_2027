"""Create order-disrupted RoT negatives from JSONL CoT data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rot_extensions.negative_sampling import (
    NegativeSampleConfig,
    RotSample,
    make_order_negatives,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input JSONL file.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL file.")
    parser.add_argument("--max-negatives", default=3, type=int)
    parser.add_argument("--max-adjacent-swaps", default=3, type=int)
    parser.add_argument("--no-reverse", action="store_true")
    parser.add_argument("--no-adjacent-swap", action="store_true")
    parser.add_argument("--no-rotation", action="store_true")
    args = parser.parse_args()

    config = NegativeSampleConfig(
        include_reverse=not args.no_reverse,
        include_adjacent_swap=not args.no_adjacent_swap,
        include_rotation=not args.no_rotation,
        max_negatives_per_sample=args.max_negatives,
        max_adjacent_swaps_per_sample=args.max_adjacent_swaps,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    positives = 0
    negatives = 0

    with args.input.open("r", encoding="utf-8") as reader, args.output.open(
        "w",
        encoding="utf-8",
    ) as writer:
        for line_number, line in enumerate(reader, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw: dict[str, Any] = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc}") from exc

            sample = RotSample.from_mapping(raw)
            writer.write(json.dumps(_to_json(sample, is_negative=False), ensure_ascii=False) + "\n")
            positives += 1

            for negative in make_order_negatives(sample, config):
                writer.write(json.dumps(_to_json(negative, is_negative=True), ensure_ascii=False) + "\n")
                negatives += 1

    print(f"wrote {positives} positives and {negatives} negatives to {args.output}")


def _to_json(sample: RotSample, *, is_negative: bool) -> dict[str, Any]:
    metadata = dict(sample.metadata or {})
    metadata["is_negative"] = is_negative
    return {
        "id": sample.sample_id,
        "question": sample.question,
        "steps": list(sample.steps),
        "cot": "\n".join(sample.steps),
        "answer": sample.answer,
        **metadata,
    }


if __name__ == "__main__":
    main()
