#!/usr/bin/env python3
"""Resume an interrupted selected lineage without editing its research contract."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from ai_scientist.topic_input import read_topic
from ai_scientist.idea_evolution import (
    EvolutionConfig, IdeaEvolutionController, IdeaNode, KnowledgeBackedMutator,
    NativeIdeaReasoner, SubprocessPipelineRunner,
)
from ai_scientist.perform_ideation_temp_free import tool_registry
from ai_scientist.pipeline_outcome import PipelineOutcome
from ai_scientist.observability import start_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--source-archive', type=Path,
                        help='Read prior lineage from here and write recovery to a fresh archive.')
    parser.add_argument('--interruption-info', type=Path,
                        help='Verified checkpoint metadata from prepare_interrupted_checkpoint.py.')
    parser.add_argument('--topic-file', required=True, type=Path)
    parser.add_argument('--idea-id', required=True)
    parser.add_argument('--model', default='gpt-5.6-sol')
    parser.add_argument('--writeup-type', choices=['icbinb', 'normal'], default='icbinb')
    parser.add_argument('--required-native-tools', default='')
    parser.add_argument('--restart-main-stage', action='store_true',
                        help='Regenerate Stage 1 implementation through the normal agent; preserve its original scientific contract.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive = args.archive.resolve()
    source = args.source_archive.resolve() if args.source_archive else archive
    archive.mkdir(parents=True, exist_ok=True)
    saved = json.loads((source/'idea_lineage.json').read_text())
    nodes = [IdeaNode(**value) for value in saved['nodes']]
    selected = next(n for n in nodes if n.idea_id == args.idea_id)
    backup = archive/'resume_checkpoints'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup.mkdir(parents=True)
    shutil.copy2(source/'idea_lineage.json', backup/'idea_lineage.json')
    if source == archive:
        shutil.copytree(source/'idea_states', backup/'idea_states')
    else:
        shutil.copy2(source/'candidate_pool.json', archive/'candidate_pool.json')
    source_data_card = source/'dataset_card.json'
    data_card_path = None
    dataset_card = {}
    if source_data_card.is_file():
        data_card_path = archive/'dataset_card.json'
        if source_data_card.resolve() != data_card_path.resolve():
            shutil.copy2(source_data_card, data_card_path)
        dataset_card = json.loads(data_card_path.read_text())
    interruption = json.loads(args.interruption_info.read_text()) if args.interruption_info else None
    if interruption:
        if interruption['idea_id'] != selected.idea_id:
            raise ValueError('Interruption checkpoint belongs to a different idea')
        selected.resume_context = {
            'interrupted_checkpoint': interruption['checkpoint'],
            'resume_from_stage': interruption['stage'],
            'reuse_data_bundle': interruption['data_bundle'],
        }
        args.restart_main_stage = interruption['stage'] == 1
    start_archive(kind='idea_evolution_recovery', archive_dir=archive/'audit_archive',
                  metadata={'source_archive': str(source), 'interruption': interruption})
    reasoner = NativeIdeaReasoner(args.model, dataset_card=dataset_card)
    runner = SubprocessPipelineRunner(
        project_root=root, archive_dir=archive, model=args.model,
        writeup_type=args.writeup_type, defer_writeup=True,
        data_card_path=data_card_path,
        required_native_tools=[v.strip() for v in args.required_native_tools.split(',') if v.strip()],
    )
    controller = IdeaEvolutionController(
        candidates=json.loads((archive/'candidate_pool.json').read_text()),
        root_selector=reasoner.select_roots, probe_runner=runner.run_probe,
        reflector=reasoner.reflect, promote_selector=reasoner.select_promoted_root,
        full_reflector=reasoner.reflect_full, terminal_reflector=reasoner.review_terminal,
        writeup_runner=runner.run_writeup,
        main_stage_runner=runner.run_main_stage if args.restart_main_stage else None,
        full_runner=runner.run_full,
        mutator=KnowledgeBackedMutator(
            model=args.model, original_topic=read_topic(args.topic_file), archive_dir=archive,
            dataset_card=dataset_card,
            available_native_tools=[{'name': tool.name, 'description': tool.description,
                                     'arguments': tool_registry.schema_for(tool)}
                                    for tool in tool_registry.tools
                                    if getattr(tool, 'telemetry_kind', None) == 'analysis_tool'],
        ),
        archive_dir=archive, config=EvolutionConfig(**saved['config']),
    )
    controller.nodes = nodes
    controller.events = saved['events']
    controller.evaluated_states = saved['evaluated_idea_states']
    if not args.restart_main_stage and not selected.resume_context and not selected.scientific_mutation:
        manifest = json.loads((archive/'idea_states'/selected.idea_id/'stage1_attempt_0_manifest.json').read_text())
        selected.resume_context = {'resume_manager_path': manifest['manager_path'],
                                   'reuse_data_bundle': manifest['data_bundle_dir'],
                                   'resume_from_stage': 2}
    controller._record('interrupted_lineage_resumed', idea_id=selected.idea_id,
                       restart_main_stage=args.restart_main_stage, checkpoint=str(backup),
                       research_contract_changed=False)
    outcome = (PipelineOutcome.load(archive/'pipeline_status.json')
               if (archive/'pipeline_status.json').exists()
               else PipelineOutcome(archive/'pipeline_status.json'))
    outcome.set_phase('automatic_lineage_recovery', selected_idea_id=selected.idea_id)
    try:
        probe = controller._latest_usable_probe(selected) or controller._reused_probe(selected)
        # A verified checkpoint resumes an already-started selected lineage.
        # Post-main mutations can have saved Stage 2-4 work without ever owning
        # a separate probe. Do not invent a successful probe or repeat one.
        if probe is None and interruption is None:
            raise ValueError('Selected lineage has no usable archived probe')
        success, reason = controller._run_promoted_lineage(selected, probe=probe)
        result = controller.final_run or {}
        pdf = (result.get('writeup') or {}).get('paper_pdf') or (result.get('manifest') or {}).get('paper_pdf')
        outcome.finish('succeeded' if success else 'controlled_failure',
                       phase='complete' if success else 'automatic_lineage_recovery',
                       reason=reason, paper_pdf=pdf,
                       details={'final_idea_id': controller.final_idea_id,
                                'lineage_path': str(controller.lineage_path), 'full_run':result})
        return 0 if success else 1
    except Exception as exc:
        outcome.finish_exception('infra_failure', phase=outcome.payload['phase'],
                                 exception=exc, include_traceback=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
