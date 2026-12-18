"""Recover a stopped experiment's manager state and latest saved node journals.

No model calls or scientific changes: selected upstream modules come from the
persisted manager/completion record, and current nodes from journal.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
from pathlib import Path

from omegaconf import OmegaConf

from ai_scientist.treesearch.agent_manager import AgentManager, Stage, StageTransition
from ai_scientist.treesearch.journal import Journal
from ai_scientist.treesearch.utils.serialize import load_json


def stage_number(name: str) -> int:
    return int(name.split("_", 1)[0])


def prepare(source: Path, destination: Path) -> dict:
    source = source.resolve()
    destination = destination.resolve()
    lineage = json.loads((source / 'idea_lineage.json').read_text())
    event = next(e for e in reversed(lineage['events'])
                 if e['event'] in ('main_stage_started', 'full_run_started'))
    node = next(n for n in lineage['nodes'] if n['idea_id'] == event['idea_id'])
    mode = 'stage1' if event['event'] == 'main_stage_started' else 'full'
    candidates = []
    for attempt in range(event['attempt'], -1, -1):
        path = source / 'idea_states' / node['idea_id'] / f'{mode}_attempt_{attempt}_manifest.json'
        if path.is_file():
            manifest = json.loads(path.read_text())
            if manifest.get('idea_dir') and (Path(manifest['idea_dir']) / 'bfts_config.yaml').is_file():
                candidates.append((path, manifest))
    if not candidates:
        raise ValueError('No persisted experiment for the interrupted lineage')
    manifest_path, manifest = candidates[0]
    experiment = Path(manifest['idea_dir'])
    logs = experiment / 'logs' / '0-run'
    contexts = [node.get('resume_context') or {}, node.get('scientific_mutation') or {}]
    checkpoints = sorted(logs.glob('stage_*/checkpoint.pkl'), key=lambda p: p.stat().st_mtime, reverse=True)
    fallback_managers = [logs / 'manager.pkl'] + [Path(c['resume_manager_path']) for c in contexts if c.get('resume_manager_path')]
    state = None
    baseline = None
    for path in checkpoints + fallback_managers:
        if not path.is_file():
            continue
        with path.open('rb') as stream:
            value = pickle.load(stream)
        if isinstance(value, dict):
            state = value
        else:
            state = {k: getattr(value, k) for k in (
                'journals', 'stage_history', 'task_desc', 'cfg', 'workspace_dir',
                'current_stage', 'completed_stages', 'selected_stage_nodes', 'failure_reason')}
            state['action_ledger_path'] = str(value.action_ledger.path)
        baseline = str(path)
        break
    saved_cfgs = sorted(logs.glob('stage_*/config.yaml'), key=lambda p: p.stat().st_mtime, reverse=True)
    if saved_cfgs:
        cfg = OmegaConf.load(saved_cfgs[0])
    elif state is not None:
        cfg = copy.deepcopy(state['cfg'])
    else:
        raise ValueError('No saved runtime configuration')
    cfg.log_dir = str(logs)
    cfg.workspace_dir = str(experiment / '0-run')
    if state is None:
        state = {'journals': {}, 'stage_history': [], 'task_desc': node['idea'],
                 'completed_stages': [], 'selected_stage_nodes': {}, 'failure_reason': None}
    state['cfg'] = cfg
    state['workspace_dir'] = Path(cfg.workspace_dir)
    state['task_desc'] = node['idea']
    state['action_ledger_path'] = str(logs / 'action_ledger.json')
    state['failure_reason'] = None
    restored = {}
    for journal_path in logs.glob('stage_*/journal.json'):
        name = journal_path.parent.name.removeprefix('stage_')
        journal = load_json(journal_path, Journal)
        state['journals'][name] = journal
        restored[name] = len(journal.nodes)
    completion_path = logs / 'stage_completion.json'
    completion = json.loads(completion_path.read_text()) if completion_path.is_file() else {}
    for field in ('completed_stages', 'selected_stage_nodes'):
        if field in completion:
            state[field] = completion[field]
    state['selected_stage_nodes'] = {int(k): v for k, v in state['selected_stage_nodes'].items()}
    name = completion.get('current_stage')
    # Older stage_completion.json was saved before advancing current_stage.
    # A name already marked complete is not the interruption boundary.
    if name is None or name in state['completed_stages']:
        incomplete = [n for n in state['journals'] if n not in state['completed_stages']]
        name = max(incomplete, key=lambda n: stage_number(n)) if incomplete else None
    if name is None:
        next_number = max([int(n) for n in state['selected_stage_nodes']] or [0]) + 1
        if next_number > 4:
            raise ValueError('Analysis is complete; use the paper recovery entrypoint')
        stage_names = {1: 'experimental_analysis', 2: 'resampling_validation', 3: 'falsification_controls', 4: 'sensitivity_validation'}
        name = f'{next_number}_{stage_names[next_number]}_1_first_attempt'
    number = stage_number(name)
    state['journals'].setdefault(name, Journal())
    # Use the real-data goals from the existing manager implementation.
    import os
    previous = os.environ.get('AI_SCIENTIST_REQUIRED_DATA_PATH')
    os.environ['AI_SCIENTIST_REQUIRED_DATA_PATH'] = 'checkpoint-recovery'
    try:
        template = AgentManager(json.dumps(node['idea']), cfg, Path(cfg.workspace_dir))
    finally:
        if previous is None:
            os.environ.pop('AI_SCIENTIST_REQUIRED_DATA_PATH', None)
        else:
            os.environ['AI_SCIENTIST_REQUIRED_DATA_PATH'] = previous
    state['current_stage'] = Stage(name=name, description='interruption recovery',
        goals=template.main_stage_goals[number], max_iterations=int(getattr(cfg.agent.stages, f'stage{number}_max_iters')),
        num_drafts=0, stage_number=number)
    if number > 1:
        for previous_number in range(1, number):
            if previous_number not in state['selected_stage_nodes']:
                raise ValueError(f'Missing selected upstream Stage {previous_number}')
        previous_name = next(n for n in state['completed_stages'] if stage_number(n) == number - 1)
        if not state['stage_history'] or state['stage_history'][-1].to_stage != name:
            state['stage_history'].append(StageTransition(previous_name, name, 'Recover saved stage after scheduler interruption', {}))
    bundle_candidates = [logs / 'stage_1a_data_preparation'] + [Path(c['reuse_data_bundle']) for c in contexts if c.get('reuse_data_bundle')]
    bundle = next((p for p in bundle_candidates if (p / 'provenance_manifest.json').is_file()), None)
    if bundle is None:
        raise ValueError('Missing frozen Stage 1A bundle')
    for selected_number, selected_id in state['selected_stage_nodes'].items():
        if not any(str(n.id) == str(selected_id) for stage, journal in state['journals'].items()
                   if stage_number(stage) == selected_number for n in journal.nodes):
            raise ValueError(f'Selected upstream node missing at Stage {selected_number}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('wb') as stream:
        pickle.dump(state, stream)
    info = {'source_archive': str(source), 'source_manifest': str(manifest_path),
            'baseline_checkpoint': baseline, 'idea_id': node['idea_id'], 'stage': number,
            'checkpoint': str(destination), 'data_bundle': str(bundle),
            'completed_stages': state['completed_stages'], 'selected_stage_nodes': state['selected_stage_nodes'],
            'restored_journal_nodes': restored,
            'current_nodes': len(state['journals'][name].nodes),
            'saved_nodes_total': sum(len(j.nodes) for j in state['journals'].values())}
    destination.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
    return info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), indent=2))
