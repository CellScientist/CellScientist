"""Compile execution facts without making scientific choices for the model."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

from ai_scientist.precontract_feasibility import validate_candidate_source_identifiers
from ai_scientist.research_contract import (
    RESEARCH_CONTRACT_VERSION,
    topic_local_data_paths,
    topic_required_native_tools,
    validate_research_contract,
    validate_topic_data_paths,
)
from ai_scientist.tools.registry import NATIVE_ARTIFACT_OUTPUT_NAMES, ToolRegistry
from ai_scientist.tools.single_cell import single_cell_tools
from ai_scientist.schema_validation import format_errors, schema_errors


# Adapter I/O types, not rules for selecting biological variables or methods.
_OUTPUTS = {
    **NATIVE_ARTIFACT_OUTPUT_NAMES,
    "HarmonyIntegration": "harmony_integrated.h5ad",
    "PseudobulkDonorSummary": "pseudobulk_donor_summary.csv",
    "CompositionAnalysis": "composition_analysis.csv",
}
_COLUMN_ARGUMENTS = {
    "batch_key", "identifier_column", "profile_column", "groupby",
    "subset_column", "unit_column", "label_column",
}
REAL_DATA_POLICY = (
    "Use only real observed Topic Seed data. Synthetic or simulated patients, "
    "cells, clonotypes, outcomes, labels, counts, neighborhoods and injected effects "
    "are prohibited in primary, auxiliary, validation and falsification experiments. "
    "Resampling observed experimental units is allowed."
)


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}


def _validate(schema: dict, value: Any, label: str) -> None:
    errors = schema_errors(schema, value)
    if errors:
        raise ValueError(label + ":\n" + format_errors(errors))


class CandidateContractCompiler:
    """Expose constrained scientific bindings; fill paths, names and call order."""

    def __init__(self, topic: str, feasibility: Mapping[str, Any],
                 required_native_tools: Sequence[str] = ()):
        self.topic = topic
        self.feasibility = feasibility
        inspected = {
            str(Path(s["path"]).expanduser().resolve()): s
            for s in feasibility.get("sources", []) if isinstance(s, Mapping) and s.get("path")
        }
        self.sources = {}
        for index, path in enumerate(sorted(topic_local_data_paths(topic))):
            source = inspected.get(str(Path(path).expanduser().resolve()))
            if source is None or source.get("status") != "ready":
                raise ValueError(f"Topic Seed source is not ready: {path}")
            # Preserve the exact spelling declared in the Topic Seed, even for symlinks.
            self.sources[f"source_{index}"] = {**source, "path": path}
        configured = [str(n).strip() for n in required_native_tools if str(n).strip()]
        seed_tools = topic_required_native_tools(topic)
        self.tools = configured or seed_tools
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("required native tools must not contain duplicates")
        if configured and seed_tools and configured != seed_tools:
            raise ValueError("CLI native tool order conflicts with the Topic Seed plan")
        self.registry = ToolRegistry(single_cell_tools())
        for name in self.tools:
            self.registry.get(name)  # Unknown tools fail before any LLM request.
        self.bindings_schema = self._bindings_schema()
        self.choice_properties = self._choice_properties()

    def _choice_properties(self) -> dict:
        """Project only actual choices into the model interface.

        A sole compatible input is a fact. An adapter with no other parameters
        requires no model-generated entry at all. Scientific defaults remain
        explicit choices; they are never silently selected by this projection.
        """
        properties = {}
        if self.sources:
            properties["source_bindings"] = self.bindings_schema["properties"]["sources"]
        settings = {}
        for name, spec in self.bindings_schema["properties"]["native_parameters"]["properties"].items():
            params = copy.deepcopy(spec["properties"]["parameters"]["properties"])
            input_schema = spec["properties"]["input_ref"]
            if len(input_schema["enum"]) > 1:
                params["input_ref"] = copy.deepcopy(input_schema)
            if params:
                settings[name] = _object(params)
        if settings:
            properties["native_settings"] = _object(settings)
        return properties

    def expand_choices(self, choices: Mapping[str, Any]) -> dict:
        """Restore fixed inputs and empty parameter objects without altering science."""
        _validate(_object(self.choice_properties), choices, "execution choices")
        native = {}
        settings = choices.get("native_settings", {})
        for name, spec in self.bindings_schema["properties"]["native_parameters"]["properties"].items():
            params = dict(settings.get(name, {}))
            inputs = spec["properties"]["input_ref"]["enum"]
            input_ref = params.pop("input_ref") if len(inputs) > 1 else inputs[0]
            native[name] = {"input_ref": input_ref, "parameters": params}
        return {"sources": copy.deepcopy(choices.get("source_bindings", {})),
                "native_parameters": native}

    def binding_errors(self, bindings: Any) -> list[str]:
        """Collect column/input errors for every tool, independent of other fields."""
        if not isinstance(bindings, Mapping):
            return []
        refs = {ref: s.get("columns", []) for ref, s in self.sources.items()}
        native = bindings.get("native_parameters")
        if not isinstance(native, Mapping):
            return []
        errors = []
        for name in self.tools:
            selection = native.get(name, {})
            if not isinstance(selection, Mapping):
                continue
            ref = selection.get("input_ref")
            if not isinstance(ref, str) or ref not in refs:
                continue
            columns = refs[ref]
            params = selection.get("parameters", {})
            if isinstance(params, Mapping):
                for key, value in params.items():
                    values = value if key == "unit_columns" and isinstance(value, list) else [value] if key in _COLUMN_ARGUMENTS else []
                    for column in values:
                        if isinstance(column, str) and column and column not in columns:
                            errors.append(f"native_settings.{name}.{key}: {column!r} is absent from selected input {ref}")
            if name in _OUTPUTS:
                refs[name] = columns
        return errors

    def _compatible_refs(self, name: str, refs: Mapping[str, str]) -> list[str]:
        suffixes = ((".csv", ".tsv", ".txt", ".csv.gz", ".tsv.gz", ".txt.gz")
                    if name == "InspectTabularData" else (".h5ad",))
        return [ref for ref, path in refs.items() if path.lower().endswith(suffixes)]

    def _bindings_schema(self) -> dict:
        source_properties = {}
        for ref, source in self.sources.items():
            source_properties[ref] = _object({
                "role": {"type": "string", "minLength": 1},
                "identifier_column": {
                    "type": "string", "enum": ["", *source.get("columns", [])],
                    "description": "Choose the real identifier for this design; empty means index/no metadata identifier. Explain that choice in role.",
                },
            })
        refs = {ref: source["path"] for ref, source in self.sources.items()}
        all_columns = sorted({str(c) for s in self.sources.values() for c in s.get("columns", [])})
        native_properties = {}
        for name in self.tools:
            choices = self._compatible_refs(name, refs)
            if not choices:
                raise ValueError(f"{name} has no compatible inspected source or preceding output")
            schema = copy.deepcopy(self.registry.schema_for(self.registry.get(name)))
            params = schema["properties"]
            params.pop("input_path", None)
            if "output_path" in params and name not in _OUTPUTS:
                raise ValueError(f"No registered output identity for {name}")
            params.pop("output_path", None)
            for key, spec in params.items():
                if key in _COLUMN_ARGUMENTS:
                    optional_empty = spec.get("default") == ""
                    spec["enum"] = ([""] if optional_empty else []) + all_columns
                    if not spec["enum"]:
                        raise ValueError(f"{name}.{key} requires inspected metadata columns")
                elif key == "unit_columns":
                    spec["items"] = {"type": "string", "enum": all_columns} if all_columns else {"type": "string"}
            # Require explicit selection of every scientific parameter, including
            # adapter defaults, so experiments cannot silently guess them later.
            native_properties[name] = _object({
                "input_ref": {"type": "string", "enum": choices},
                "parameters": _object(params),
            })
            if name in _OUTPUTS:
                refs[name] = _OUTPUTS[name]
        return _object({"sources": _object(source_properties),
                        "native_parameters": _object(native_properties)})

    def context(self) -> str:
        import json
        return json.dumps({
            "source_references": {ref: {"path": s["path"], "columns": s.get("columns", [])}
                                  for ref, s in self.sources.items()},
            "required_native_tools_in_order": self.tools,
            "synthetic_data_policy": REAL_DATA_POLICY,
        }, ensure_ascii=False)

    def compile(self, proposal: Mapping[str, Any], contract_draft: Mapping[str, Any],
                bindings: Mapping[str, Any]) -> dict[str, Any]:
        _validate(self.bindings_schema, bindings, "execution bindings")
        entries = []
        for ref, source in self.sources.items():
            binding = bindings["sources"][ref]
            entries.append({"path": source["path"], **binding})
        refs = {ref: {"path": s["path"], "columns": s.get("columns", [])}
                for ref, s in self.sources.items()}
        calls = []
        for name in self.tools:
            selection = bindings["native_parameters"][name]
            source = refs[selection["input_ref"]]
            arguments = {"input_path": source["path"], **selection["parameters"]}
            for key, value in selection["parameters"].items():
                selected = value if key == "unit_columns" else [value] if key in _COLUMN_ARGUMENTS else []
                for column in selected:
                    if column and column not in source["columns"]:
                        raise ValueError(f"{name}.{key}: {column!r} is absent from selected input {selection['input_ref']}")
            if name in _OUTPUTS:
                arguments["output_path"] = "{native_artifact_dir}/" + _OUTPUTS[name]
                refs[name] = {"path": arguments["output_path"], "columns": source["columns"]}
            _validate(self.registry.schema_for(self.registry.get(name)), arguments, name)
            calls.append({"tool_name": name, "arguments": arguments})
        constraints = {
            "primary_data": "; ".join(f"{e['role']}: {e['path']}" for e in entries) or "Observed data described by the Topic Seed",
            "synthetic_data_policy": REAL_DATA_POLICY,
        }
        if entries:
            constraints["primary_data_paths"] = entries
        if self.tools:
            constraints.update(required_native_tools=list(self.tools), required_native_tool_calls=calls)
        contract = copy.deepcopy(dict(contract_draft))
        contract.update(version=RESEARCH_CONTRACT_VERSION, data_source_constraints=constraints)
        idea = {**copy.deepcopy(dict(proposal)), "Research Contract": contract}
        validate_research_contract(idea)
        validate_topic_data_paths(idea, self.topic)
        return validate_candidate_source_identifiers(idea, self.feasibility)
