import argparse
import json
import os
import os.path as osp
import traceback
import copy
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import sys

sys.path.append(osp.join(osp.dirname(__file__), ".."))
from ai_scientist.llm import (
    AVAILABLE_LLMS,
    create_client,
    get_response_from_llm_with_tools,
)

from ai_scientist.tools.semantic_scholar import SemanticScholarSearchTool
from ai_scientist.tools.domain_knowledge_tools import (
    UnifiedKnowledgeSearchTool,
)
from ai_scientist.tools.base_tool import BaseTool
from ai_scientist.tools.registry import ToolRegistry
from ai_scientist.tools.single_cell import single_cell_tools
from ai_scientist.domain_knowledge import ScientificKnowledgeLayer
from ai_scientist.knowledge_reranker import LLMQueryExpander
from ai_scientist.observability import archive_phase, get_active_archive, start_archive
from ai_scientist.precontract_feasibility import (
    build_dataset_card,
    compile_precontract_feasibility,
    dataset_card_prompt_context,
    validate_candidate_source_identifiers,
    validate_dataset_card_columns,
)
from ai_scientist.candidate_contract import CandidateContractCompiler
from ai_scientist.research_contract import (
    idea_json_schema,
    SCIENTIFIC_CONTRACT_PROMPT,
    scientific_contract_errors,
    topic_local_data_paths,
    validate_research_contract,
    validate_topic_data_paths,
)
from ai_scientist.schema_validation import schema_errors

# Create tool instances
semantic_scholar_tool = SemanticScholarSearchTool()
scientific_knowledge_tool = UnifiedKnowledgeSearchTool()


# Compatibility alias: all callers now obtain the same contract schema.
_finalize_idea_schema = idea_json_schema


def _scientific_proposal_schema() -> Dict[str, Any]:
    """Keep the seven original narrative fields, without duplicating science."""
    schema = copy.deepcopy(_finalize_idea_schema())
    schema["properties"].pop("Research Contract")
    schema["required"].remove("Research Contract")
    schema["additionalProperties"] = False
    return schema


def _contract_draft_schema() -> Dict[str, Any]:
    """Scientific contract schema without deterministic data/tool fields."""
    contract = copy.deepcopy(
        _finalize_idea_schema()["properties"]["Research Contract"]
    )
    contract["properties"].pop("data_source_constraints", None)
    contract["properties"].pop("version", None)
    contract["required"] = [
        field for field in contract["required"] if field not in ("data_source_constraints", "version")
    ]
    def close_objects(schema):
        if isinstance(schema, dict):
            if "properties" in schema:
                schema["additionalProperties"] = False
            for value in schema.values():
                close_objects(value)
        elif isinstance(schema, list):
            for value in schema:
                close_objects(value)
    close_objects(contract)
    return contract


class FinalizeScientificProposalTool(BaseTool):
    """Terminal tool for the compact narrative proposal pass."""

    def __init__(self):
        super().__init__(
            name="FinalizeScientificProposal",
            description=(
                "Finalize only the scientific proposal. Do not include a Research "
                "Contract, data paths, identifiers, native tools or tool arguments."
            ),
            parameters=[
                {"name": "proposal", "type": "dict", "description": "Scientific proposal."}
            ],
        )
        self.json_schema = {
            "type": "object",
            "properties": {"proposal": _scientific_proposal_schema()},
            "required": ["proposal"],
            "additionalProperties": False,
        }

    def use_tool(self, proposal: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(proposal, dict) or not proposal:
            raise ValueError("proposal must be a non-empty object")
        return proposal


class BuildResearchContractTool(BaseTool):
    """Validate and compile a candidate; return errors for a bounded local repair."""

    def __init__(self, compiler: CandidateContractCompiler, proposal: Dict[str, Any]):
        super().__init__(
            name="BuildResearchContract",
            description=(
                "Return scientific contract fields directly as function arguments, "
                "plus source_bindings/native_settings when the schema requires them. "
                "There is no contract or bindings wrapper. Only return the listed "
                "fields; paths, fixed inputs and output names are compiler-owned."
            ),
            parameters=[],
        )
        self.compiler = compiler
        self.proposal = proposal
        self.last_failure_phase = None
        self.json_schema = _contract_draft_schema()
        self.json_schema["properties"].update(compiler.choice_properties)
        self.json_schema["required"].extend(compiler.choice_properties)

    def argument_errors(self, arguments: Any) -> list[str]:
        errors = scientific_contract_errors(arguments)
        if isinstance(arguments, dict):
            choices = {k: arguments[k] for k in self.compiler.choice_properties if k in arguments}
            try:
                bindings = self.compiler.expand_choices(choices)
            except ValueError:
                pass  # Schema diagnostics already report the invalid choices.
            else:
                errors.extend(self.compiler.binding_errors(bindings))
        self.last_failure_phase = "contract_compilation_failed" if errors else None
        return errors

    def argument_shape(self) -> dict:
        """Show the exact nesting with neutral type placeholders, not chosen values."""
        def shape(spec):
            if "properties" in spec:
                return {key: shape(value) for key, value in spec["properties"].items()}
            if spec.get("type") == "array":
                return [shape(spec.get("items", {}))]
            return "<" + str(spec.get("type", "value")) + ">"
        return shape(self.json_schema)

    def use_tool(self, **arguments: Any) -> Dict[str, Any]:
        self.last_failure_phase = None
        try:
            contract = dict(arguments)
            choices = {k: contract.pop(k) for k in self.compiler.choice_properties}
            bindings = self.compiler.expand_choices(choices)
            return self.compiler.compile(self.proposal, contract, bindings)
        except ValueError:
            self.last_failure_phase = "contract_compilation_failed"
            raise


CONTRACT_SEMANTIC_BLOCKS = {
    "core": (
        "research_question", "hypothesis", "unit_of_inference",
        "target_population", "comparison_groups", "primary_estimand",
        "primary_metric",
    ),
    "inference": (
        "full_data_decision_rule", "resampling_validation_rule",
        "multiplicity_control", "covariates_and_exposures",
        "data_feasibility_checks",
    ),
    "controls": (
        "falsification_tests", "success_criteria", "failure_criteria",
        "required_raw_records", "assumptions", "evidence_basis",
    ),
    "bindings": ("source_bindings", "native_settings"),
}


def _block_schema(fields: Sequence[str], compiler: CandidateContractCompiler | None = None) -> dict:
    """Expose one semantic decision block to the provider.

    The compiler may add only execution-choice schemas.  It never supplies a
    biological value or defaults a semantic field; those remain model choices.
    """
    contract = _contract_draft_schema()["properties"]
    properties = {name: copy.deepcopy(contract[name]) for name in fields if name in contract}
    required = [name for name in fields if name in properties]
    if compiler is not None:
        for name in compiler.choice_properties:
            properties[name] = copy.deepcopy(compiler.choice_properties[name])
            required.append(name)
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


class ContractSemanticBlockTool(BaseTool):
    """Generate one independently repairable semantic contract block."""

    def __init__(self, block: str, compiler: CandidateContractCompiler | None = None):
        if block not in CONTRACT_SEMANTIC_BLOCKS:
            raise ValueError(f"unknown contract semantic block: {block}")
        self.block = block
        self.compiler = compiler
        super().__init__(
            name="BuildContract" + block.capitalize(),
            description=(
                "Generate the complete semantic fields in this block. Every value "
                "must be chosen from the scientific evidence and proposal; do not "
                "invent defaults or let the compiler decide biological meaning."
            ),
            parameters=[],
        )
        self.json_schema = _block_schema(CONTRACT_SEMANTIC_BLOCKS[block], compiler)

    def argument_errors(self, arguments: Any) -> list[str]:
        # These are dependent checks only after this block has passed its own
        # schema.  Missing semantic fields are repaired by the block loop.
        if schema_errors(self.json_schema, arguments):
            return []
        errors: list[str] = []
        if self.block == "controls":
            errors.extend(scientific_contract_errors(arguments))
        if self.block == "bindings" and self.compiler is not None:
            choices = {key: arguments[key] for key in self.compiler.choice_properties}
            try:
                errors.extend(self.compiler.binding_errors(self.compiler.expand_choices(choices)))
            except ValueError:
                pass
        return errors

    def use_tool(self, **arguments: Any) -> Dict[str, Any]:
        return dict(arguments)


class ReviewResearchContractTool(BaseTool):
    """Evidence-bound semantic review; it never edits or defaults a contract."""

    def __init__(self):
        super().__init__(
            name="ReviewResearchContract",
            description="Review a complete Research Contract for evidenced semantic inconsistencies.",
            parameters=[],
        )
        self.json_schema = {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["proceed", "revise", "insufficient_information"],
                },
                "summary": {"type": "string"},
                "errors": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "properties": {
                            "block": {
                                "type": "string",
                                "enum": list(CONTRACT_SEMANTIC_BLOCKS),
                            },
                            "location": {"type": "string"},
                            "error": {"type": "string"},
                            "evidence": {"type": "string"},
                            "correction": {"type": "string"},
                        },
                        "required": ["block", "location", "error", "evidence", "correction"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["decision", "summary", "errors"],
            "additionalProperties": False,
        }

    def use_tool(self, **arguments: Any) -> Dict[str, Any]:
        return dict(arguments)


class FinalizeIdeaTool(BaseTool):
    """Terminal adapter that lets native function calling finish a proposal."""

    def __init__(self):
        super().__init__(
            name="FinalizeIdea",
            description=(
                "Finalize the proposal. The function arguments MUST be one object "
                "with exactly this outer shape: {\"idea\": {\"Name\": ..., "
                "\"Title\": ..., \"Short Hypothesis\": ..., \"Related Work\": ..., "
                "\"Abstract\": ..., \"Experiments\": ..., \"Risk Factors and Limitations\": ..., "
                "\"Research Contract\": {...}}}. Do not pass the idea fields at the "
                "top level and never call this tool with {}."
            ),
            parameters=[
                {
                    "name": "idea",
                    "type": "dict",
                    "description": "The complete IDEA JSON object.",
                }
            ],
        )
        # ToolRegistry exposes this nested schema verbatim to the provider.
        # Keeping it beside the adapter prevents the legacy flat parameter
        # metadata from silently erasing the Research Contract structure.
        self.json_schema = {
            "type": "object",
            "properties": {"idea": _finalize_idea_schema()},
            "required": ["idea"],
            "additionalProperties": False,
        }

    def use_tool(self, idea: Dict[str, Any]) -> Dict[str, Any]:
        return validate_research_contract(idea)

# Load the unified knowledge layer for proactive prompt injection.
try:
    domain_kb = ScientificKnowledgeLayer()
except Exception as e:
    print(f"Warning: failed to load scientific knowledge layer: {e}")
    domain_kb = None


def configure_knowledge_retrieval(
    client: Any,
    model: str,
) -> None:
    """Share one configured embedding retriever across prompts and tools."""
    global domain_kb
    try:
        if domain_kb is None:
            domain_kb = ScientificKnowledgeLayer()
        domain_kb.set_query_expander(LLMQueryExpander(client=client, model=model))
        scientific_knowledge_tool.kb = domain_kb
    except Exception as exc:
        print(f"Warning: failed to configure embedding knowledge retrieval: {exc}")

# Define tools at the top of the file
tool_registry = ToolRegistry([
    semantic_scholar_tool,
    scientific_knowledge_tool,
    FinalizeIdeaTool(),
    *single_cell_tools(),
])

# Candidate formation has a deliberately narrow protocol. Dataset facts are
# already frozen by precontract feasibility, and the topic knowledge bundle
# already includes online/local literature. Exposing the full registry here
# lets a model issue unbounded overlapping searches before finalization.
scientific_candidate_tool_registry = ToolRegistry(
    [scientific_knowledge_tool, FinalizeScientificProposalTool()]
)
# Kept as a compatibility alias for callers that imported the old registry.
candidate_tool_registry = scientific_candidate_tool_registry

tools = list(tool_registry.tools)

# Create a tools dictionary for easy lookup
tools_dict = {tool.name: tool for tool in tools if isinstance(tool, BaseTool)}

# Create a string with the tool descriptions
tool_descriptions = tool_registry.describe_for_prompt()

# Extract tool names for the prompt
tool_names = [f'"{name}"' for name in tool_registry.names]
tool_names_str = ", ".join(tool_names)


def configure_topic_tool_roots(workshop_description: str) -> List[str]:
    """Allow tools to read only directories explicitly referenced by the Topic Seed."""
    topic_paths = topic_local_data_paths(workshop_description)
    existing_roots = [
        root
        for root in os.environ.get("AI_SCIENTIST_TOOL_ROOTS", "").split(os.pathsep)
        if root
    ]
    declared_parent_roots = sorted(
        {str(Path(path).expanduser().resolve().parent) for path in topic_paths}
    )
    roots = list(dict.fromkeys([*existing_roots, *declared_parent_roots]))
    if roots:
        os.environ["AI_SCIENTIST_TOOL_ROOTS"] = os.pathsep.join(roots)
    return roots

# Define the initial idea generation prompt
idea_generation_prompt = """{workshop_description}

{precontract_feasibility_context}

Here are the proposals that you have already generated:

'''
{prev_ideas_string}
'''

{domain_knowledge_context}

Begin by generating an interestingly new high-level research proposal that differs from what you have previously proposed.
"""


def _proposal_system_prompt() -> str:
    return (
        "Propose a creative and feasible scientific study that answers the Topic "
        "Seed and differs from earlier candidates. Use retrieved literature and "
        "scientific knowledge as optional sources of inspiration, prior-work "
        "awareness, and methodological guidance; the proposal need not be derived "
        "from an existing publication. It may instead originate from the biological "
        "question, observed data structure, or your own scientific reasoning. "
        "Generate only the seven narrative proposal fields. Specify the question, "
        "hypothesis, target population, independent analysis unit, comparisons and "
        "proposed experiments clearly in that narrative. Respect all Topic Seed "
        "constraints. Call SearchScientificKnowledge, then FinalizeScientificProposal. "
        "The Research Contract and execution bindings are generated in a separate "
        "pass. Do not generate those objects now or claim unrun results."
    )


def _contract_system_prompt() -> str:
    return SCIENTIFIC_CONTRACT_PROMPT + """
Formalize the supplied proposal; do not redesign it or perform more searches.
Call BuildResearchContract with the scientific fields directly at the top level.
The supplied argument shape is the exact output structure: replace type
placeholders with values of the indicated JSON types. Do not add a contract,
bindings or parameters wrapper. The compiler supplies version, data paths and
fixed native arguments; do not output them. source_bindings and native_settings
are needed only when shown in the schema. In source_bindings, choose the role
and identifier from inspected columns; an empty identifier means index/no metadata
identifier and requires an explanation in role. Select every exposed scientific
parameter deliberately, including adapter defaults. Never select a batch column
merely because it appears first. Follow exact Topic parameters and explain choices
in the contract. Input references are exposed only when multiple inputs are legal.
required_raw_records is an array of nonempty strings: each string describes the
record and its contents. Do not substitute objects for strings.
Stage 2-4 consume frozen Stage 1 artifacts. Do not require additional raw-data
preprocessing absent from this configured native plan. If a validation error is
returned, correct all listed invalid fields while preserving the proposal.
"""


def candidate_contract_prompt(proposal, topic, feasibility_context, knowledge_context, tool):
    """Use the same request in production and isolated real-provider diagnostics."""
    return (
        "TOPIC SEED:\n" + topic + "\n\n" + feasibility_context +
        "\n\nKNOWLEDGE EVIDENCE:\n" + knowledge_context +
        "\n\nEXECUTION REFERENCES:\n" + tool.compiler.context() +
        "\n\nSCIENTIFIC PROPOSAL:\n" + json.dumps(proposal, ensure_ascii=False) +
        "\n\nEXACT FUNCTION ARGUMENT SHAPE (replace type placeholders):\n" +
        json.dumps(tool.argument_shape(), ensure_ascii=False)
    )


def _contract_block_prompt(
    block: str,
    proposal: Mapping[str, Any],
    topic: str,
    feasibility_context: str,
    knowledge_context: str,
    compiler: CandidateContractCompiler,
    previous: Mapping[str, Any],
    tool: ContractSemanticBlockTool,
    feedback: str = "",
) -> str:
    return (
        "TOPIC SEED:\n" + topic + "\n\n"
        + feasibility_context + "\n\nKNOWLEDGE EVIDENCE:\n"
        + knowledge_context + "\n\nSCIENTIFIC PROPOSAL:\n"
        + json.dumps(proposal, ensure_ascii=False) + "\n\n"
        + "ALREADY GENERATED CONTRACT BLOCKS:\n"
        + json.dumps(previous, ensure_ascii=False) + "\n\n"
        + "EXECUTION REFERENCES (facts and available choices):\n"
        + compiler.context() + "\n\n"
        + "CURRENT BLOCK: " + block + "\n"
        + "Generate every field in this block. Scientific choices, including "
        + "whether a falsification test is required, must be made explicitly by "
        + "you. The compiler will only add fixed execution facts and will never "
        + "fill a missing semantic value.\n\n"
        + "EXACT ARGUMENT SHAPE:\n"
        + json.dumps(tool.json_schema, ensure_ascii=False)
        + ("\n\nCORRECTION FEEDBACK:\n" + feedback if feedback else "")
    )


def _review_contract_semantics(
    *, idea: Mapping[str, Any], proposal: Mapping[str, Any], topic: str,
    feasibility_context: str, knowledge_context: str, client: Any, model: str,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    tool = ReviewResearchContractTool()
    prompt = (
        "Review the complete pre-experiment contract below. Interpret scientific "
        "meaning; do not apply keyword rules. Return `revise` only for a concrete "
        "error supported by the supplied evidence. Return `insufficient_information` "
        "when the evidence cannot decide; that result permits continuation.\n\n"
        "TOPIC:\n" + topic + "\n\nPROPOSAL:\n"
        + json.dumps(proposal, ensure_ascii=False) + "\n\nCONTRACT:\n"
        + json.dumps(idea.get("Research Contract", {}), ensure_ascii=False)
        + "\n\nMEASURED FEASIBILITY:\n" + feasibility_context
        + "\n\nRETRIEVED EVIDENCE:\n" + knowledge_context
    )
    value, _history, loop = get_response_from_llm_with_tools(
        prompt=prompt,
        client=client,
        model=model,
        system_message=(
            "You are a scientific contract reviewer. Judge semantic consistency "
            "from evidence, never from keyword presence. Do not redesign a study "
            "just because its result might be negative."
        ),
        registry=ToolRegistry([tool]),
        msg_history=[],
        # Allow the reviewer to repair an incomplete structured response
        # (for example, a revise item missing evidence) before rejecting the
        # candidate.  This is a bounded three-round semantic review budget.
        max_tool_rounds=3,
        terminal_tools=(tool.name,),
        final_tool_name=tool.name,
        final_tool_start_round=1,
        max_tokens=5000,
    )
    if stats is not None:
        stats["rounds"] = stats.get("rounds", 0) + loop.rounds
    if loop.terminal_tool != tool.name or not isinstance(value, dict):
        raise ValueError(
            "contract semantic review did not return a structured decision: "
            + "; ".join(filter(None, [loop.error, *(r.error for r in loop.tool_results if not r.ok)]))
        )
    if value.get("decision") == "revise":
        value["errors"] = [
            issue for issue in value.get("errors", [])
            if isinstance(issue, Mapping)
            and str(issue.get("error", "")).strip()
            and str(issue.get("evidence", "")).strip()
        ]
        if not value["errors"]:
            value["decision"] = "insufficient_information"
    return value


def _generate_contract_blocks(
    *,
    proposal: Mapping[str, Any],
    topic: str,
    feasibility_context: str,
    knowledge_context: str,
    compiler: CandidateContractCompiler,
    client: Any,
    model: str,
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate semantic blocks separately, then compile them losslessly.

    This path deliberately keeps the legacy BuildResearchContractTool available
    for callers that need compatibility. Production CLI enables this path so a
    missing nested field only repairs its block and no rule invents its value.
    """
    blocks: dict[str, Any] = {}
    for block in ("core", "inference", "controls", "bindings"):
        tool = ContractSemanticBlockTool(block, compiler if block == "bindings" else None)
        feedback = ""
        for attempt in range(2):
            prompt = _contract_block_prompt(
                block, proposal, topic, feasibility_context, knowledge_context,
                compiler, blocks, tool, feedback,
            )
            value, _history, loop = get_response_from_llm_with_tools(
                prompt=prompt,
                client=client,
                model=model,
                system_message=(
                    SCIENTIFIC_CONTRACT_PROMPT
                    + "\nGenerate only the requested semantic block. Supply every required field "
                    "yourself; the compiler cannot choose a semantic default."
                ),
                registry=ToolRegistry([tool]),
                msg_history=[],
                max_tool_rounds=1,
                terminal_tools=(tool.name,),
                final_tool_name=tool.name,
                final_tool_start_round=1,
                max_tokens=6000,
            )
            if stats is not None:
                stats["rounds"] = stats.get("rounds", 0) + loop.rounds
            if loop.terminal_tool == tool.name and isinstance(value, dict):
                blocks[block] = value
                break
            failures = [result.error for result in loop.tool_results if not result.ok]
            feedback = "; ".join(filter(None, failures)) or loop.error or "block tool did not complete"
        else:
            raise ValueError(f"contract semantic block {block} failed: {feedback}")

    semantic_contract: dict[str, Any] = {}
    for block in ("core", "inference", "controls"):
        semantic_contract.update(blocks[block])
    choices = {key: blocks["bindings"][key] for key in compiler.choice_properties}
    bindings = compiler.expand_choices(choices)
    idea = compiler.compile(proposal, semantic_contract, bindings)
    review = _review_contract_semantics(
        idea=idea, proposal=proposal, topic=topic,
        feasibility_context=feasibility_context,
        knowledge_context=knowledge_context, client=client, model=model, stats=stats,
    )
    archive = get_active_archive()
    if archive is not None:
        archive.record("contract_semantic_review", review)
    if review.get("decision") == "revise":
        # The reviewer names the affected block explicitly.  Routing uses that
        # structured name; no keyword parser guesses what an issue means.
        for block in dict.fromkeys(issue["block"] for issue in review["errors"]):
            tool = ContractSemanticBlockTool(block, compiler if block == "bindings" else None)
            feedback = json.dumps(
                [issue for issue in review["errors"] if issue["block"] == block],
                ensure_ascii=False,
            )
            for attempt in range(2):
                value, _history, loop = get_response_from_llm_with_tools(
                    prompt=_contract_block_prompt(
                        block, proposal, topic, feasibility_context, knowledge_context,
                        compiler, blocks, tool, feedback,
                    ),
                    client=client, model=model,
                    system_message=(
                        SCIENTIFIC_CONTRACT_PROMPT
                        + "\nCorrect the evidenced error and regenerate only the requested block."
                    ),
                    registry=ToolRegistry([tool]), msg_history=[], max_tool_rounds=1,
                    terminal_tools=(tool.name,), final_tool_name=tool.name,
                    final_tool_start_round=1,
                    max_tokens=6000,
                )
                if stats is not None:
                    stats["rounds"] = stats.get("rounds", 0) + loop.rounds
                if loop.terminal_tool == tool.name and isinstance(value, dict):
                    blocks[block] = value
                    break
                failures = [result.error for result in loop.tool_results if not result.ok]
                feedback += "\nSTRUCTURAL FEEDBACK: " + (
                    "; ".join(filter(None, failures)) or loop.error or "block tool did not complete"
                )
            else:
                raise ValueError(f"contract semantic revision of {block} failed: {feedback}")
        semantic_contract = {}
        for block in ("core", "inference", "controls"):
            semantic_contract.update(blocks[block])
        choices = {key: blocks["bindings"][key] for key in compiler.choice_properties}
        idea = compiler.compile(proposal, semantic_contract, compiler.expand_choices(choices))
        if archive is not None:
            archive.record("contract_semantic_revision_completed", {
                "blocks": list(dict.fromkeys(issue["block"] for issue in review["errors"])),
                "structural_validation": "passed",
            })
    return idea


def _generate_temp_free_idea(
    idea_fname: str,
    client: Any,
    model: str,
    workshop_description: str,
    max_num_generations: int = 20,
    reload_ideas: bool = True,
    use_native_tool_calling: bool = True,
    required_native_tools: Sequence[str] = (),
    precontract_feasibility: Mapping[str, Any] | None = None,
    dataset_card: Mapping[str, Any] | None = None,
    dataset_card_path: str | Path | None = None,
) -> List[Dict]:
    """Generate an independent candidate pool.

    Candidate generation has separate narrative and contract passes per candidate. The
    Topic Seed is expanded once by the LLM, retrieved once by the local bge-m3
    index, and reused by every native knowledge-tool call. Candidate output is
    never sent through an idea-reflection prompt. Scientific reflection starts
    after a root Stage 1 probe in :class:`IdeaEvolutionController`.
    """
    if not use_native_tool_calling:
        raise ValueError(
            "Textual ACTION/ARGUMENTS tool simulation is disabled; use the "
            "provider-native tool protocol."
        )
    configure_topic_tool_roots(workshop_description)
    precontract_path = Path(idea_fname).with_suffix(".precontract_feasibility.json")
    if precontract_feasibility is None:
        precontract_feasibility = compile_precontract_feasibility(
            workshop_description,
            precontract_path,
        )
    else:
        precontract_feasibility = copy.deepcopy(dict(precontract_feasibility))
        precontract_path.parent.mkdir(parents=True, exist_ok=True)
        precontract_path.write_text(
            json.dumps(precontract_feasibility, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
    card_path = (
        Path(dataset_card_path).expanduser().resolve()
        if dataset_card_path is not None
        else Path(idea_fname).with_suffix(".dataset_card.json").resolve()
    )
    if dataset_card is None:
        dataset_card = build_dataset_card(
            precontract_feasibility,
            model=model,
            output_path=card_path,
            validation_path=card_path.with_name("dataset_card_validation.json"),
        )
    else:
        dataset_card = copy.deepcopy(dict(dataset_card))
        validation = validate_dataset_card_columns(
            dataset_card, precontract_feasibility
        )
        card_path.parent.mkdir(parents=True, exist_ok=True)
        if not card_path.is_file():
            card_path.write_text(
                json.dumps(dataset_card, ensure_ascii=True, indent=2),
                encoding="utf-8",
            )
        validation_path = card_path.with_name("dataset_card_validation.json")
        if not validation_path.is_file():
            validation_path.write_text(
                json.dumps(validation, ensure_ascii=True, indent=2),
                encoding="utf-8",
            )
    compiler = CandidateContractCompiler(
        workshop_description, precontract_feasibility, required_native_tools
    )
    precontract_context = dataset_card_prompt_context(dataset_card)
    active_archive = get_active_archive()
    if active_archive is not None:
        active_archive.record(
            "precontract_feasibility",
            {
                "path": str(precontract_path.resolve()),
                "status": precontract_feasibility["status"],
                "source_count": len(precontract_feasibility["sources"]),
                "sources": precontract_feasibility["sources"],
            },
        )
        active_archive.record(
            "dataset_card_reused",
            {
                "path": str(card_path),
                "schema_version": dataset_card.get("schema_version"),
                "source_count": len(dataset_card.get("sources", [])),
            },
        )
    configure_knowledge_retrieval(
        client=client,
        model=model,
    )
    tool_registry.protocol_healthcheck()
    idea_str_archive = []
    # load ideas from file
    if reload_ideas and osp.exists(idea_fname):
        try:
            with open(idea_fname, "r") as f:
                content = f.read().strip()
                if content:  # 只有在文件非空时才解析
                    idea_str_content = json.loads(content)
                    for idea in idea_str_content:
                        validate_research_contract(idea)
                        validate_topic_data_paths(idea, workshop_description)
                        idea = validate_candidate_source_identifiers(idea, precontract_feasibility)
                        idea_str_archive.append(json.dumps(idea, ensure_ascii=False))
                    print(f"Loaded {len(idea_str_archive)} ideas from {idea_fname}")
                else:
                    print(f"Empty ideas file {idea_fname}. Starting from scratch.")
        except json.JSONDecodeError as e:
            print(f"Failed to parse {idea_fname}: {e}. Starting from scratch.")
    else:
        print(f"No ideas found in {idea_fname}. Starting from scratch.")

    # This bundle is keyed only by the Topic Seed and is therefore invariant
    # across candidates. Expand and retrieve it once before the loop.
    if domain_kb is None:
        raise RuntimeError(
            "The unified embedding knowledge layer could not be initialized"
        )
    topic_knowledge_context = domain_kb.get_unified_context(
        f"{workshop_description}\n\n{precontract_context}",
        include_literature=True,
        use_query_expansion=True,
    )
    scientific_knowledge_tool.freeze_context(
        topic_knowledge_context,
        retrieval_info=domain_kb.last_retrieval_info,
    )
    if active_archive is not None:
        active_archive.record(
            "topic_knowledge_precomputed",
            {
                "retrieval": dict(domain_kb.last_retrieval_info),
                "cached_for_candidate_tool_calls": True,
            },
        )

    def compact_previous_ideas() -> str:
        """Expose only diversity-relevant fields from prior candidates."""
        summaries = []
        for raw_idea in idea_str_archive:
            try:
                idea = json.loads(raw_idea)
            except (TypeError, json.JSONDecodeError):
                continue
            contract = idea.get("Research Contract") or {}
            data_constraints = contract.get("data_source_constraints") or {}
            summaries.append(
                {
                    "Name": idea.get("Name"),
                    "Title": idea.get("Title"),
                    "Short Hypothesis": idea.get("Short Hypothesis"),
                    "research_question": contract.get("research_question"),
                    "primary_data": data_constraints.get("primary_data"),
                    "primary_estimand": contract.get("primary_estimand"),
                }
            )
        return json.dumps(summaries, ensure_ascii=False, indent=2)

    def persist_candidates() -> None:
        """Persist each accepted candidate so a run can be resumed safely."""
        payload = [json.loads(raw_idea) for raw_idea in idea_str_archive]
        destination = Path(idea_fname)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        os.replace(temporary, destination)

    for gen_idx in range(max_num_generations):
        print()
        print(f"Generating proposal {gen_idx + 1}/{max_num_generations}")
        phase = "scientific_proposal_generation_failed"
        contract_tool = None
        try:
            prompt_text = idea_generation_prompt.format(
                workshop_description=workshop_description,
                prev_ideas_string=compact_previous_ideas(),
                domain_knowledge_context=topic_knowledge_context,
                precontract_feasibility_context=precontract_context,
            )
            proposal_value, _msg_history, tool_loop = get_response_from_llm_with_tools(
                prompt=prompt_text,
                client=client,
                model=model,
                system_message=_proposal_system_prompt(),
                registry=scientific_candidate_tool_registry,
                msg_history=[],
                max_tool_rounds=3,
                terminal_tools=("FinalizeScientificProposal",),
                required_tool_names=("SearchScientificKnowledge",),
                required_tool_arguments={
                    "SearchScientificKnowledge": {
                        "query": workshop_description,
                        "top_k": 10,
                        "focus": "research",
                    }
                },
                final_tool_name="FinalizeScientificProposal",
                final_tool_start_round=2,
            )
            if tool_loop.terminal_tool != "FinalizeScientificProposal":
                failures = [r.error for r in tool_loop.tool_results if not r.ok]
                raise ValueError("; ".join(filter(None, [tool_loop.error, *failures]))
                                 or "model did not call FinalizeScientificProposal")
            research_tools = {"SearchScientificKnowledge"}
            if not any(r.ok and r.tool_name in research_tools for r in tool_loop.tool_results):
                raise ValueError("no successful knowledge search")
            proposal = proposal_value
            phase = "contract_generation_failed"
            contract_loop = None
            contract_stats: dict[str, int] = {}
            if os.environ.get("AI_SCIENTIST_CONTRACT_MODE", "legacy").casefold() == "blocks":
                idea = _generate_contract_blocks(
                    proposal=proposal,
                    topic=workshop_description,
                    feasibility_context=precontract_context,
                    knowledge_context=topic_knowledge_context,
                    compiler=compiler,
                    client=client,
                    model=model,
                    stats=contract_stats,
                )
            else:
                contract_tool = BuildResearchContractTool(compiler, proposal)
                contract_prompt = candidate_contract_prompt(
                    proposal, workshop_description, precontract_context,
                    topic_knowledge_context, contract_tool,
                )
                idea, _history2, contract_loop = get_response_from_llm_with_tools(
                    prompt=contract_prompt,
                    client=client,
                    model=model,
                    system_message=_contract_system_prompt(),
                    registry=ToolRegistry([contract_tool]),
                    msg_history=[],
                    max_tool_rounds=2,
                    terminal_tools=("BuildResearchContract",),
                    final_tool_name="BuildResearchContract",
                    final_tool_start_round=1,
                )
                if contract_loop.terminal_tool != "BuildResearchContract":
                    phase = contract_tool.last_failure_phase or phase
                    failures = [r.error for r in contract_loop.tool_results if not r.ok]
                    raise ValueError("; ".join(filter(None, [contract_loop.error, *failures]))
                                     or "model did not call BuildResearchContract")
            phase = "candidate_validation_failed"
            validate_research_contract(idea)
            validate_topic_data_paths(idea, workshop_description)
            idea = validate_candidate_source_identifiers(idea, precontract_feasibility)
            idea_str_archive.append(json.dumps(idea, ensure_ascii=False))
            persist_candidates()
            print(f"Proposal finalized by two-pass native generation: {idea}")
            if active_archive is not None:
                active_archive.record(
                    "candidate_generated",
                    {
                        "candidate_index": gen_idx,
                        "accepted_index": len(idea_str_archive) - 1,
                        "name": idea.get("Name"),
                        "tool_rounds": tool_loop.rounds + (contract_loop.rounds if contract_loop else contract_stats.get("rounds", 0)),
                        "proposal_rounds": tool_loop.rounds,
                        "contract_rounds": contract_loop.rounds if contract_loop else contract_stats.get("rounds", 0),
                        "research_searches": sum(
                            1 for result in tool_loop.tool_results
                            if result.ok and result.tool_name in research_tools
                        ),
                    },
                )
        except Exception as exc:
            print(f"Failed to generate proposal: {type(exc).__name__}: {exc}")
            traceback.print_exc()
            if active_archive is not None:
                active_archive.record(
                    "candidate_generation_failed",
                    {"candidate_index": gen_idx, "phase": phase, "exception_type": type(exc).__name__, "exception": str(exc)},
                )
            continue

    persist_candidates()
    # Save ideas
    ideas = [json.loads(idea_str) for idea_str in idea_str_archive]

    print(f"Stored {len(ideas)} ideas in {idea_fname}")
    return ideas


def generate_temp_free_idea(*args, **kwargs) -> List[Dict]:
    """Run ideation with a standalone raw audit archive when needed."""
    previous_tool_roots = os.environ.get("AI_SCIENTIST_TOOL_ROOTS")
    archive = get_active_archive()
    owned = archive is None
    if owned:
        archive = start_archive(
            kind="ideation",
            metadata={
                "model": kwargs.get("model"),
                "max_num_generations": kwargs.get("max_num_generations"),
                "candidate_reflection_rounds": 0,
                "candidate_generation_protocol": "scientific_proposal_then_contract_compilation",
                "tool_protocol": "native" if kwargs.get("use_native_tool_calling", True) else "text",
            },
        )
    archive.record("workflow_start", {"workflow": "ideation"})
    try:
        with archive_phase("ideation"):
            result = _generate_temp_free_idea(*args, **kwargs)
        archive.record("workflow_end", {"workflow": "ideation", "ideas": len(result)})
        return result
    except Exception as exc:
        archive.record(
            "workflow_error",
            {"workflow": "ideation", "exception_type": type(exc).__name__, "exception": str(exc)},
        )
        raise
    finally:
        # The knowledge tool is a module-level singleton shared by the
        # candidate registry. Never let one completed run leak its frozen
        # Topic Seed bundle or its local embedding model into later stages.
        scientific_knowledge_tool.clear_frozen_context()
        released_layers = []
        for layer in (domain_kb, scientific_knowledge_tool.kb):
            if layer is None or id(layer) in released_layers:
                continue
            release = getattr(layer, "release_embedding_resources", None)
            if callable(release):
                release()
            released_layers.append(id(layer))
        if archive is not None:
            archive.record(
                "embedding_resources_released",
                {"layers_released": len(released_layers)},
            )
        if previous_tool_roots is None:
            os.environ.pop("AI_SCIENTIST_TOOL_ROOTS", None)
        else:
            os.environ["AI_SCIENTIST_TOOL_ROOTS"] = previous_tool_roots
        if owned:
            archive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate AI scientist proposals - template free"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-5.6-sol",
        choices=AVAILABLE_LLMS,
        help="Model to use for AI Scientist.",
    )
    parser.add_argument(
        "--max-num-generations",
        type=int,
        default=20,
        help="Maximum number of proposal generations.",
    )
    parser.add_argument(
        "--workshop-file",
        type=str,
        required=True,
        help="Path to the workshop description file.",
    )
    parser.add_argument(
        "--tool-protocol",
        choices=["native"],
        default="native",
        help="Use provider-native function/tool calling (required).",
    )
    parser.add_argument(
        "--required-native-tools",
        default="",
        help="Comma-separated native tools fixed before candidate generation.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            "Do not load proposals from an existing sibling JSON file; replace "
            "it with proposals generated from the current Topic Seed."
        ),
    )
    args = parser.parse_args()

    # Create the LLM client
    client, client_model = create_client(args.model)

    from ai_scientist.topic_input import read_topic
    workshop_description = read_topic(args.workshop_file)
    print(f"Using workshop description from {args.workshop_file} for idea generation.")
    print(f"Workshop description:\n{workshop_description}")

    # Create output filename by replacing .md/.txt extension with .json
    idea_fname = args.workshop_file
    for ext in [".md", ".txt"]:
        if idea_fname.endswith(ext):
            idea_fname = idea_fname[: -len(ext)] + ".json"
            break
    else:
        idea_fname = idea_fname + ".json"

    print("Starting idea generation for", args.workshop_file)
    print("Output will be saved to", idea_fname)
    ideas = generate_temp_free_idea(
        idea_fname=idea_fname,
        client=client,
        model=client_model,
        workshop_description=workshop_description,
        max_num_generations=args.max_num_generations,
        reload_ideas=not args.fresh,
        use_native_tool_calling=args.tool_protocol == "native",
        required_native_tools=[n.strip() for n in args.required_native_tools.split(",") if n.strip()],
    )
    print(f"{args.workshop_file} generated {len(ideas)} ideas.")
