"""Replay successful scientific proposals through the current real contract stage.

No response is repaired or converted here. Only the original proposal, source
inspection and knowledge evidence are reused; the configured provider generates
new arguments through the production prompt, registry and compiler.
"""

import argparse
import json
import os
import socket
import time
from pathlib import Path

from ai_scientist.candidate_contract import CandidateContractCompiler
from ai_scientist.llm import create_client, get_response_from_llm_with_tools
from ai_scientist.observability import start_archive
from ai_scientist.perform_ideation_temp_free import (
    BuildResearchContractTool, _contract_system_prompt, candidate_contract_prompt,
)
from ai_scientist.precontract_feasibility import feasibility_prompt_context
from ai_scientist.tools.registry import ToolRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count", default=3, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--required-native-tools", default="")
    args = parser.parse_args()
    events = [json.loads(line) for line in (args.source_run / "audit_archive/events.jsonl").open()]
    proposals = [e["payload"]["output"] for e in events if e["event_type"] == "tool_call"
                 and e["payload"].get("tool_name") == "FinalizeScientificProposal" and e["payload"].get("ok")]
    original = next(e["payload"]["request"] for e in events if e["event_type"] == "llm_call"
                    and any(t.get("function", {}).get("name") == "BuildResearchContract"
                            for t in e["payload"].get("request", {}).get("tools", [])))
    prompt = original["messages"][1]["content"]
    topic = prompt.split("TOPIC SEED:\n", 1)[1].split("\n\nPRE-CONTRACT LOCAL DATA FEASIBILITY", 1)[0]
    knowledge = prompt.split("\n\nKNOWLEDGE EVIDENCE:\n", 1)[1].split("\n\nEXECUTION REFERENCES:", 1)[0]
    feasibility = json.loads((args.source_run / "generated_candidates.precontract_feasibility.json").read_text())
    compiler = CandidateContractCompiler(topic, feasibility, args.required_native_tools.split(","))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {"model": args.model, "job_id": os.environ.get("PBS_JOBID"),
                "hostname": socket.gethostname(), "source_run": str(args.source_run)}
    archive = start_archive("contract_validation", args.output_dir / "audit_archive", metadata=metadata)
    client, model = create_client(args.model)
    # Keep a diagnostic provider outage finite; never expose credentials.
    if hasattr(client, "with_options"):
        client = client.with_options(timeout=480, max_retries=0)
    summary, accepted = [], []
    try:
        for index in range(args.start, min(len(proposals), args.start + args.count)):
            proposal = proposals[index]
            tool = BuildResearchContractTool(compiler, proposal)
            started = time.monotonic()
            print(f"Generating contract {index + 1}: {proposal['Name']}", flush=True)
            try:
                idea, _, loop = get_response_from_llm_with_tools(
                    prompt=candidate_contract_prompt(proposal, topic, feasibility_prompt_context(feasibility), knowledge, tool),
                    client=client, model=model, system_message=_contract_system_prompt(),
                    registry=ToolRegistry([tool]), max_tool_rounds=2,
                    terminal_tools=("BuildResearchContract",), final_tool_name="BuildResearchContract",
                    final_tool_start_round=1,
                )
                ok = loop.terminal_tool == "BuildResearchContract"
                row = {"index": index, "name": proposal["Name"], "ok": ok, "rounds": loop.rounds,
                       "errors": [r.error for r in loop.tool_results if not r.ok], "loop_error": loop.error}
                if ok:
                    accepted.append(idea)
            except Exception as exc:
                row = {"index": index, "name": proposal["Name"], "ok": False,
                       "error": f"{type(exc).__name__}: {exc}"}
            row["duration_s"] = round(time.monotonic() - started, 2)
            summary.append(row)
            archive.record("contract_validation_result", row)
            for name, payload in (("summary.json", {**metadata, "results": summary}), ("candidates.json", accepted)):
                path = args.output_dir / name
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
                temporary.replace(path)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        archive.close()
    if not summary or not all(row["ok"] for row in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
