"""Structured, pre-experiment scientific contract for generated research ideas."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable

from ai_scientist.schema_validation import schema_errors, format_errors


RESEARCH_CONTRACT_KEY = "Research Contract"
RESEARCH_CONTRACT_VERSION = "1.0"
MAX_REQUIRED_FALSIFICATION_TESTS = 2

REQUIRED_CONTRACT_FIELDS = (
    "version",
    "research_question",
    "hypothesis",
    "unit_of_inference",
    "target_population",
    "comparison_groups",
    "data_source_constraints",
    "primary_estimand",
    "primary_metric",
    "full_data_decision_rule",
    "resampling_validation_rule",
    "multiplicity_control",
    "covariates_and_exposures",
    "data_feasibility_checks",
    "falsification_tests",
    "success_criteria",
    "failure_criteria",
    "required_raw_records",
    "assumptions",
    "evidence_basis",
)

REQUIRED_PRIMARY_METRIC_FIELDS = (
    "name",
    "formula",
    "numerator",
    "denominator",
    "aggregation",
    "analysis_unit",
    "direction",
    "interpretation",
)

REQUIRED_DECISION_RULE_FIELDS = (
    "statistical_threshold",
    "effect_threshold",
    "direction_requirement",
    "multiplicity_scope",
)

REQUIRED_RESAMPLING_RULE_FIELDS = REQUIRED_DECISION_RULE_FIELDS + (
    "valid_resample_definition",
    "pass_fraction",
)


def _text_or_list_schema() -> dict[str, Any]:
    """Keep the historical string/list representation of prose fields."""
    return {"type": ["string", "array"], "items": {"type": "string"}}


def _object_array_schema(required: list[str]) -> dict[str, Any]:
    return {
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "properties": {name: {"type": "string", "minLength": 1, "pattern": r"\S"} for name in required},
            "required": required,
            "additionalProperties": True,
        },
    }


def idea_json_schema() -> dict[str, Any]:
    """Shared structural contract for provider requests and runtime validation.

    The final validator also enforces cross-field rules and Topic-specific facts.
    """
    text_fields = {
        name: {"type": "string", "minLength": 1, "pattern": r"\S"}
        for name in (
            "Name",
            "Title",
            "Short Hypothesis",
            "Related Work",
            "Abstract",
        )
    }
    text_fields["Experiments"] = _text_or_list_schema()
    text_fields["Risk Factors and Limitations"] = _text_or_list_schema()

    metric_fields = REQUIRED_PRIMARY_METRIC_FIELDS
    decision_fields = REQUIRED_DECISION_RULE_FIELDS
    data_source_properties: dict[str, Any] = {
        "primary_data": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "synthetic_data_policy": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "primary_data_paths": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "role": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "identifier_column": {"type": "string"},
                },
                "required": ["path", "role"],
                "additionalProperties": True,
            },
        },
        "required_native_tools": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 1, "pattern": r"\S"},
        },
        "required_native_tool_calls": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "tool_name": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "arguments": {"type": "object"},
                },
                "required": ["tool_name", "arguments"],
                "additionalProperties": True,
            },
        },
    }
    contract_properties: dict[str, Any] = {
        "version": {"type": "string", "const": RESEARCH_CONTRACT_VERSION},
        "research_question": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "hypothesis": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "unit_of_inference": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "target_population": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "comparison_groups": _object_array_schema(
            ["name", "inclusion", "exclusion"]
        ),
        "data_source_constraints": {
            "type": "object",
            "properties": data_source_properties,
            "required": ["primary_data", "synthetic_data_policy"],
            "additionalProperties": True,
        },
        "primary_estimand": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "primary_metric": {
            "type": "object",
            "properties": {
                name: {"type": "string", "minLength": 1, "pattern": r"\S"}
                for name in metric_fields
            },
            "required": list(metric_fields),
            "additionalProperties": True,
        },
        "full_data_decision_rule": {
            "type": "object",
            "properties": {
                name: {"type": "string", "minLength": 1, "pattern": r"\S"}
                for name in decision_fields
            },
            "required": list(decision_fields),
            "additionalProperties": True,
        },
        "resampling_validation_rule": {
            "type": "object",
            "properties": {
                **{
                    name: {"type": "string", "minLength": 1, "pattern": r"\S"}
                    for name in decision_fields
                },
                "valid_resample_definition": {"type": "string", "minLength": 1, "pattern": r"\S"},
                "pass_fraction": {"type": ["string", "number"]},
            },
            "required": list(decision_fields)
            + ["valid_resample_definition", "pass_fraction"],
            "additionalProperties": True,
        },
        "multiplicity_control": {"type": "string", "minLength": 1, "pattern": r"\S"},
        "covariates_and_exposures": {"type": "array", "minItems": 1, "items": {"type": ["string", "object"]}},
        "data_feasibility_checks": _object_array_schema(
            ["check", "minimum_requirement", "failure_response"]
        ),
        "falsification_tests": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "test": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "rationale": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "acceptance_criterion": {"type": "string", "minLength": 1, "pattern": r"\S"},
                    "required": {"type": "boolean"},
                },
                "required": [
                    "test",
                    "rationale",
                    "acceptance_criterion",
                    "required",
                ],
                "additionalProperties": True,
            },
        },
        "success_criteria": {"type": "array", "minItems": 1, "items": {"type": ["string", "object"]}},
        "failure_criteria": {"type": "array", "minItems": 1, "items": {"type": ["string", "object"]}},
        "required_raw_records": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1, "pattern": r"\S"}},
        "assumptions": {"type": "array", "minItems": 1, "items": {"type": ["string", "object"]}},
        "evidence_basis": _object_array_schema(
            ["source", "finding", "contract_implication"]
        ),
    }
    return {
        "type": "object",
        "properties": {
            **text_fields,
            "Research Contract": {
                "type": "object",
                "properties": contract_properties,
                "required": list(REQUIRED_CONTRACT_FIELDS),
                "additionalProperties": True,
            },
        },
        "required": [*text_fields, "Research Contract"],
        "additionalProperties": True,
    }


def _require_nonempty_mapping(
    value: Any, field: str, required_fields: Iterable[str]
) -> Dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field} must be a non-empty object")
    missing = [name for name in required_fields if not value.get(name)]
    if missing:
        raise ValueError(f"{field} is missing non-empty fields: {', '.join(missing)}")
    return value


def _require_nonempty_list(value: Any, field: str) -> list[Any]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty array")
    return value


def scientific_contract_errors(contract: Any) -> list[str]:
    """Check explicit structured flags, without interpreting narrative strings.

    Scientific prose and recommendations belong to the LLM's reasoning/review.
    A keyword's presence cannot distinguish a requirement from its negation.
    """
    if not isinstance(contract, dict):
        return []
    errors = []
    tests = contract.get("falsification_tests")
    if isinstance(tests, list):
        # A missing or malformed `required` value is a schema error.  Do not
        # infer false, count it as absent, or issue a second semantic error
        # before the model has supplied the structured choice.
        if any(
            not isinstance(test, dict) or not isinstance(test.get("required"), bool)
            for test in tests
        ):
            return errors
        count = sum(isinstance(t, dict) and t.get("required") is True for t in tests)
        if count > MAX_REQUIRED_FALSIFICATION_TESTS:
            errors.append(f"falsification_tests: at most {MAX_REQUIRED_FALSIFICATION_TESTS} required tests are allowed")
        elif count == 0:
            errors.append("falsification_tests: must contain at least one required test")
    return errors


def validate_research_contract(idea: Dict[str, Any]) -> Dict[str, Any]:
    """Validate that an idea fixes its scientific semantics before experiments."""
    if not isinstance(idea, dict) or not idea:
        raise ValueError("idea must be a non-empty JSON object")

    contract = idea.get(RESEARCH_CONTRACT_KEY)
    errors = schema_errors(idea_json_schema()["properties"][RESEARCH_CONTRACT_KEY], contract)
    errors.extend(scientific_contract_errors(contract))
    if errors:
        raise ValueError(RESEARCH_CONTRACT_KEY + ":\n" + format_errors(errors))
    if str(contract["version"]) != RESEARCH_CONTRACT_VERSION:
        raise ValueError(
            f"{RESEARCH_CONTRACT_KEY}.version must be "
            f"{RESEARCH_CONTRACT_VERSION!r}"
        )
    _require_nonempty_mapping(
        contract["primary_metric"],
        f"{RESEARCH_CONTRACT_KEY}.primary_metric",
        REQUIRED_PRIMARY_METRIC_FIELDS,
    )
    _require_nonempty_mapping(
        contract["full_data_decision_rule"],
        f"{RESEARCH_CONTRACT_KEY}.full_data_decision_rule",
        REQUIRED_DECISION_RULE_FIELDS,
    )
    _require_nonempty_mapping(
        contract["resampling_validation_rule"],
        f"{RESEARCH_CONTRACT_KEY}.resampling_validation_rule",
        REQUIRED_RESAMPLING_RULE_FIELDS,
    )
    source_constraints = _require_nonempty_mapping(
        contract["data_source_constraints"],
        f"{RESEARCH_CONTRACT_KEY}.data_source_constraints",
        ("primary_data", "synthetic_data_policy"),
    )
    if not str(source_constraints["synthetic_data_policy"]).strip():
        raise ValueError("synthetic_data_policy must explicitly state what is allowed")
    if "primary_data_paths" in source_constraints:
        primary_data_paths = _require_nonempty_list(
            source_constraints["primary_data_paths"],
            f"{RESEARCH_CONTRACT_KEY}.data_source_constraints.primary_data_paths",
        )
        for index, source in enumerate(primary_data_paths):
            _require_nonempty_mapping(
                source,
                (
                    f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                    f"primary_data_paths[{index}]"
                ),
                ("path", "role"),
            )
            identifier_column = source.get("identifier_column", "")
            if identifier_column is not None and not isinstance(identifier_column, str):
                raise ValueError(
                    f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                    f"primary_data_paths[{index}].identifier_column must be a string when provided"
                )

    required_tools = source_constraints.get("required_native_tools")
    required_calls = source_constraints.get("required_native_tool_calls")
    if required_tools is not None:
        tools = _require_nonempty_list(
            required_tools,
            f"{RESEARCH_CONTRACT_KEY}.data_source_constraints.required_native_tools",
        )
        if not all(isinstance(name, str) and name.strip() for name in tools):
            raise ValueError(
                f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                "required_native_tools must contain non-empty tool names"
            )
        normalized_tools = [name.strip() for name in tools]
        if len(set(normalized_tools)) != len(normalized_tools):
            raise ValueError(
                f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                "required_native_tools must not contain duplicates"
            )
        if required_calls is not None:
            calls = _require_nonempty_list(
                required_calls,
                f"{RESEARCH_CONTRACT_KEY}.data_source_constraints.required_native_tool_calls",
            )
            call_names: list[str] = []
            for index, call in enumerate(calls):
                item = _require_nonempty_mapping(
                    call,
                    (
                        f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                        f"required_native_tool_calls[{index}]"
                    ),
                    ("tool_name", "arguments"),
                )
                if not isinstance(item["tool_name"], str) or not item["tool_name"].strip():
                    raise ValueError(
                        f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                        f"required_native_tool_calls[{index}].tool_name must be a non-empty string"
                    )
                if not isinstance(item["arguments"], dict):
                    raise ValueError(
                        f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                        f"required_native_tool_calls[{index}].arguments must be an object"
                    )
                call_names.append(item["tool_name"].strip())
            if call_names != normalized_tools:
                raise ValueError(
                    f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
                    "required_native_tool_calls must match required_native_tools "
                    "exactly and in the same order"
                )
    elif required_calls is not None:
        raise ValueError(
            f"{RESEARCH_CONTRACT_KEY}.data_source_constraints."
            "required_native_tool_calls requires required_native_tools"
        )

    for field in (
        "comparison_groups",
        "covariates_and_exposures",
        "data_feasibility_checks",
        "falsification_tests",
        "success_criteria",
        "failure_criteria",
        "required_raw_records",
        "assumptions",
        "evidence_basis",
    ):
        _require_nonempty_list(contract[field], f"{RESEARCH_CONTRACT_KEY}.{field}")

    for index, item in enumerate(contract["data_feasibility_checks"]):
        _require_nonempty_mapping(
            item,
            f"{RESEARCH_CONTRACT_KEY}.data_feasibility_checks[{index}]",
            ("check", "minimum_requirement", "failure_response"),
        )
    required_falsification_count = 0
    for index, item in enumerate(contract["falsification_tests"]):
        test = _require_nonempty_mapping(
            item,
            f"{RESEARCH_CONTRACT_KEY}.falsification_tests[{index}]",
            ("test", "rationale", "acceptance_criterion"),
        )
        if "required" not in test or not isinstance(test["required"], bool):
            raise ValueError(
                f"{RESEARCH_CONTRACT_KEY}.falsification_tests[{index}].required "
                "must be boolean"
            )
        required_falsification_count += int(test["required"])
    if required_falsification_count > MAX_REQUIRED_FALSIFICATION_TESTS:
        raise ValueError(
            f"{RESEARCH_CONTRACT_KEY}.falsification_tests may contain at most "
            f"{MAX_REQUIRED_FALSIFICATION_TESTS} required tests; move additional "
            "robustness analyses to Stage 4 sensitivity analysis or future work"
        )
    if required_falsification_count == 0:
        raise ValueError(
            f"{RESEARCH_CONTRACT_KEY}.falsification_tests must contain at least "
            "one required test"
        )
    for index, record in enumerate(contract["required_raw_records"]):
        if not isinstance(record, str) or not record.strip():
            raise ValueError(
                f"{RESEARCH_CONTRACT_KEY}.required_raw_records[{index}] must be "
                "a non-empty string"
            )
    for index, item in enumerate(contract["evidence_basis"]):
        _require_nonempty_mapping(
            item,
            f"{RESEARCH_CONTRACT_KEY}.evidence_basis[{index}]",
            ("source", "finding", "contract_implication"),
        )

    return idea


_LOCAL_DATA_PATH_PATTERN = re.compile(
    r"(?<![}\w])/(?:[^\s`\"']+/)*[^\s`\"']+\.(?:csv\.gz|tsv\.gz|txt\.gz|h5ad|h5|hdf5?|hdf|loom|mtx(?:\.gz)?|parquet|feather|arrow|xlsx?|rds|rdata|rda|jsonl?|ndjson|zip|tar\.gz|csv|tsv|txt)"
)


def topic_local_data_paths(workshop_description: str) -> set[str]:
    """Extract exact local scientific-data paths explicitly listed by a Topic Seed."""
    return {
        match.group(0).rstrip(".,;:)")
        for match in _LOCAL_DATA_PATH_PATTERN.finditer(workshop_description or "")
    }


def topic_required_native_tools(workshop_description: str) -> list[str]:
    """Read a Topic Seed's explicitly numbered native-tool call plan.

    Topic Seeds opt into this machine-readable convention with the phrase
    ``provider-native calls in this order`` followed by numbered backticked tool
    names. Other numbered scientific prose is intentionally ignored.
    """
    marker = re.search(
        r"provider-native calls?\s+in\s+this\s+order",
        workshop_description or "",
        flags=re.IGNORECASE,
    )
    if not marker:
        return []
    tools: list[str] = []
    expected_number = 1
    active = False
    for line in (workshop_description[marker.end() :]).splitlines():
        match = re.match(r"\s*\d+\.\s+`([A-Za-z][A-Za-z0-9_]*)`", line)
        if match:
            number = int(re.match(r"\s*(\d+)", line).group(1))
            if number != expected_number:
                if active:
                    break
                continue
            tools.append(match.group(1))
            expected_number += 1
            active = True
            continue
        # Argument bullets and blank lines belong to the current numbered item.
        # A non-indented paragraph marks the end of the call-plan block.
        if active and line.strip() and not line.startswith((" ", "\t")):
            break
    return tools


def validate_topic_data_paths(
    idea: Dict[str, Any],
    workshop_description: str,
    *,
    enforce_native_tool_plan: bool = True,
) -> Dict[str, Any]:
    """Keep Topic Seed data paths fixed, optionally enforcing its initial tool plan."""
    topic_paths = topic_local_data_paths(workshop_description)
    contract = idea.get(RESEARCH_CONTRACT_KEY) or {}
    constraints = contract.get("data_source_constraints") or {}
    required_topic_tools = topic_required_native_tools(workshop_description)
    if not topic_paths:
        if (
            enforce_native_tool_plan
            and required_topic_tools
            and constraints.get("required_native_tools") != required_topic_tools
        ):
            raise ValueError(
                "finalized Research Contract changed the Topic Seed native-tool "
                "plan: expected "
                + repr(required_topic_tools)
                + ", received "
                + repr(constraints.get("required_native_tools"))
                + "; preserve every required provider-native call in order"
            )
        return idea
    declared_entries = constraints.get("primary_data_paths") or []
    declared_paths = {
        str(entry.get("path", "")).strip()
        for entry in declared_entries
        if isinstance(entry, dict)
    }
    missing = sorted(topic_paths - declared_paths)
    if missing:
        raise ValueError(
            "finalized Research Contract dropped local Topic Seed path(s): "
            + ", ".join(missing)
            + "; include every path in data_source_constraints.primary_data_paths "
            "with its role and inspected identifier_column"
        )
    undeclared = sorted(declared_paths - topic_paths)
    if undeclared:
        raise ValueError(
            "finalized Research Contract added primary path(s) not declared by "
            "the Topic Seed: "
            + ", ".join(undeclared)
            + "; derived tool outputs belong only in "
            "required_native_tool_calls[*].arguments.output_path"
        )
    if enforce_native_tool_plan and required_topic_tools:
        declared_tools = constraints.get("required_native_tools")
        if declared_tools != required_topic_tools:
            raise ValueError(
                "finalized Research Contract changed the Topic Seed native-tool "
                "plan: expected "
                + repr(required_topic_tools)
                + ", received "
                + repr(declared_tools)
                + "; preserve every required provider-native call in order"
            )
    return idea


SCIENTIFIC_CONTRACT_PROMPT = """
Before finalizing, convert the research question into a Research Contract using
the retrieved literature/knowledge and your own scientific reasoning. This is a
pre-experiment commitment: do not tune it to results that have not been run.

The final idea must include a `Research Contract` object with exactly these
scientific components:

- research_question, hypothesis, unit_of_inference, target_population
- comparison_groups: explicit included and excluded groups
- primary_estimand
- primary_metric: name, formula, numerator, denominator, aggregation,
  analysis_unit, direction, and the exact interpretation supported by the value
- full_data_decision_rule: statistical_threshold, effect_threshold,
  direction_requirement, multiplicity_scope
- resampling_validation_rule: the same four fields plus
  valid_resample_definition and pass_fraction. Do not silently make this rule
  weaker than the full-data rule; explain any necessary difference.
- multiplicity_control and covariates_and_exposures
- data_feasibility_checks: objects with check, minimum_requirement, and
  failure_response
- falsification_tests: objects with test, rationale, acceptance_criterion, and
  required (boolean). Choose at most two required, execution-critical tests that
  can run from frozen upstream artifacts. Put other robustness analyses in Stage 4
  sensitivity analysis or future work; do not expand Stage 3 into a general script.
- success_criteria, failure_criteria, required_raw_records, assumptions
- evidence_basis: objects with source, finding, and contract_implication. Cite
  the retrieved evidence that caused each important design choice.

The contract must define what a negative or underpowered result means. Required
raw records must be sufficient to recompute every headline metric at its true
unit of inference, including each valid resampling unit rather than summaries
alone. Record measured values, unit assignments, seeds, parameters, and native tool
receipts, but never request SHA-256, checksums, file/content hashes, code-tree hashes,
or other file-integrity fingerprints.

Keep the implementation boundary explicit: Stage 1 prepares data and computes the
single primary analysis; Stage 2 performs resampling validation; Stage 3 runs only
the required falsification controls; Stage 4 runs sensitivity/ablation analyses.
Plotting and manuscript writing happen after those modules and must consume their
saved artifacts rather than recomputing the study.
""".strip()


# Legacy full-contract callers still receive the same data/path requirements.
RESEARCH_CONTRACT_PROMPT = (
    SCIENTIFIC_CONTRACT_PROMPT
    + '\n\n- version: "1.0"\n'
    + """- data_source_constraints: primary_data and synthetic_data_policy. When the Topic
  Seed provides local file paths, also include primary_data_paths as an array of
  objects with the exact path, its role, and the identifier_column confirmed by
  data inspection. This array contains only original source paths explicitly
  declared by the Topic Seed. Never add native-tool outputs, runtime artifacts,
  placeholder paths, or newly invented local paths, and never replace an exact
  source path with a dataset nickname.
  When native analysis tools are required, include required_native_tools and a
  required_native_tool_calls array in the same order. Each call has tool_name and
  exact schema-valid arguments fixed before experiments. Output paths may use the
  literal {native_artifact_dir} placeholder; do not leave scientific parameters
  such as batch keys, thresholds, dimensions, epochs, or seeds for runtime guessing.
  Every preprocessing or raw-data sensitivity run needed by the contract must be
  listed in this call plan. Stage 2-4 consume frozen Stage 1 artifacts and cannot
  invent another raw-data/native preprocessing call later.
  If the Topic Seed specifies a numbered provider-native call plan, the declared
  tool list and call order must match it exactly; omitting a tool is a contract
  violation, not a discretionary simplification.
"""
)
