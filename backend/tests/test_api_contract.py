import json
import re
from pathlib import Path
from typing import get_args

from pydantic import TypeAdapter

from backend.core.schemas import StreamMessage

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "docs/api_contract.md"


def load_examples():
    content = CONTRACT.read_text(encoding="utf-8-sig")

    blocks = re.findall(
        r"^```json\s*\n(.*?)\n```",
        content,
        flags=re.MULTILINE | re.DOTALL,
    )

    return [json.loads(block) for block in blocks]


def test_contract_covers_all_stream_types():
    examples = load_examples()

    expected_types = {
        model.model_fields["message_type"].default
        for model in get_args(StreamMessage)
    }

    documented_types = [
        example["message_type"]
        for example in examples
    ]

    assert set(documented_types) == expected_types
    assert len(documented_types) == len(expected_types)


def test_documented_messages_match_frozen_schema():
    adapter = TypeAdapter(StreamMessage)

    for example in load_examples():
        validated = adapter.validate_python(example)

        assert validated.model_dump(mode="json") == example
