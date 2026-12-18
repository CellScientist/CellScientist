"""Bounded, field-level diagnostics shared by tools and contract validation."""

from collections import Counter
from typing import Any

from jsonschema import Draft7Validator, ValidationError


def schema_errors(schema: dict, value: Any) -> list[str]:
    errors = []
    positions = {}
    repetitions = Counter()
    for error in Draft7Validator(schema).iter_errors(value):
        path = ".".join(map(str, error.absolute_path)) or "<root>"
        if error.validator == "type":
            detail = f"received {type(error.instance).__name__} is not of type {error.validator_value!r}"
        elif error.validator in ("enum", "const"):
            detail = "value must match the schema's allowed choices"
        elif error.validator == "contains":
            detail = "must contain at least one item matching the required schema"
        else:
            detail = error.message[:240]
        group_path = tuple("*" if isinstance(p, int) else p for p in error.absolute_path)
        group = (group_path, detail)
        if group in positions:
            repetitions[positions[group]] += 1
        else:
            positions[group] = len(errors)
            errors.append(f"field {path}: {detail}")
    for index, count in repetitions.items():
        errors[index] += f"; same error in {count} other array items"
    return errors


def format_errors(errors: list[str], limit: int = 16) -> str:
    """Group repeated element-type errors without echoing generated narratives."""
    counts = Counter(errors)
    unique = list(counts)
    lines = [f"- {message}" + (f" ({counts[message]} occurrences)" if counts[message] > 1 else "")
             for message in unique[:limit]]
    if len(unique) > limit:
        lines.append(f"- {len(unique) - limit} additional errors; fix the same schema throughout.")
    return "\n".join(lines)


class SchemaErrors(ValidationError):
    def __init__(self, errors: list[str]):
        self.issues = errors
        super().__init__(format_errors(errors))
