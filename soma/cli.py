"""Command-line interface for Soma's evolvable neural AGENTS.md & multi-agent router.

Usage:
  python -m soma decide --title "Fix auth token leak in prod" --touches-prod
  python -m soma prioritize tasks.json
  python -m soma reflect --title "Fix CSS overlap" --actual-priority P0 --rework-rounds 2
  python -m soma history
  python -m soma rollback v0
  python -m soma status
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

from soma.constitution import HardConstitution
from soma.decision import SomaDecisionBrain
from soma.evolution import EvolutionEngine, checkpoint_exists, resolve_checkpoint_paths
from soma.schema import CollabTopology, ObjectiveOutcome, Priority, ReviewLens, TaskItem, TaskType

DEFAULT_STATE_PATH = Path('.soma/brain.pt')


def _load_or_init(state_path: Path) -> EvolutionEngine:
    if checkpoint_exists(state_path) or state_path.exists():
        return EvolutionEngine.load(state_path)
    return EvolutionEngine(SomaDecisionBrain())


def _task_from_dict(raw: dict[str, Any], index: int = 0) -> TaskItem:
    return TaskItem(
        task_id=str(raw.get('task_id', f'task-{index + 1}')),
        title=str(raw['title']),
        description=str(raw.get('description', '')),
        files=tuple(raw.get('files', ())),
        tags=tuple(raw.get('tags', ())),
        estimated_files=int(raw.get('estimated_files', max(1, len(raw.get('files', ()))))),
        touches_prod=bool(raw.get('touches_prod', False)),
        touches_auth_or_data=bool(raw.get('touches_auth_or_data', False)),
        has_tests=bool(raw.get('has_tests', True)),
        user_urgency=float(raw.get('user_urgency', 0.0)),
        dt_hours=float(raw.get('dt_hours', 1.0)),
        recent_rework_rate=float(raw.get('recent_rework_rate', 0.0)),
        recent_interrupt_rate=float(raw.get('recent_interrupt_rate', 0.0)),
        command_preview=str(raw.get('command_preview', '')),
    )


def _format_decision(d) -> str:
    flags = ', '.join(f'{v.rule_id}({v.severity})' for v in d.constitution_flags)
    flag_str = f' | guard=[{flags}]' if flags else ''
    lenses = ','.join(l.value for l in d.selected_lenses) if d.selected_lenses else 'none'
    return (
        f'[{d.priority.name} score={d.priority_score:.2f}] '
        f'type={d.task_type.value} topology={d.topology.value} lenses=[{lenses}] '
        f'rework_risk={d.rework_risk:.2f} blocked={d.blocked} '
        f'ver={d.active_version} ({d.latency_ms:.2f}ms){flag_str}'
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='python -m soma',
        description='Soma: Evolvable neural decision brain replacing bloated AGENTS.md rules.',
    )
    p.add_argument('--state', type=Path, default=DEFAULT_STATE_PATH, help='Path to persisted brain state')
    p.add_argument('--policy', type=Path, default=None, help='Optional read-only JSON hard-constitution policy file')
    p.add_argument('--json', action='store_true', dest='as_json', help='Emit machine-readable JSON')
    sub = p.add_subparsers(dest='command', required=True)

    # decide
    d = sub.add_parser('decide', help='Classify, rank P0-P3, and select topology for a single task')
    d.add_argument('--id', dest='task_id', default='cli-1')
    d.add_argument('--title', required=True)
    d.add_argument('--desc', default='')
    d.add_argument('--files', nargs='*', default=[])
    d.add_argument('--tags', nargs='*', default=[])
    d.add_argument('--touches-prod', action='store_true')
    d.add_argument('--touches-auth', action='store_true')
    d.add_argument('--no-tests', action='store_true')
    d.add_argument('--urgency', type=float, default=0.0)
    d.add_argument('--dt-hours', type=float, default=None)
    d.add_argument('--session', default='default', help='Named session for continuous-time interest state')
    d.add_argument('--commit-state', action='store_true', help='Update and persist session interest state')
    d.add_argument('--now-ts', type=float, default=None, help='Optional unix timestamp override')
    d.add_argument('--command-preview', default='')

    # prioritize
    pr = sub.add_parser('prioritize', help='Sort a JSON list or JSONL file of tasks from P0 to P3')
    pr.add_argument('tasks_file', type=Path)

    # reflect
    rf = sub.add_parser('reflect', help='Ingest objective post-task feedback and evolve fast weights')
    rf.add_argument('--id', dest='task_id', default='reflect-1')
    rf.add_argument('--title', required=True)
    rf.add_argument('--desc', default='')
    rf.add_argument('--tags', nargs='*', default=[])
    rf.add_argument('--touches-prod', action='store_true')
    rf.add_argument('--no-tests', action='store_true')
    rf.add_argument('--actual-type', choices=[t.value for t in TaskType], default=None)
    rf.add_argument('--actual-priority', choices=[p.name for p in Priority], default=None)
    rf.add_argument('--preferred-topology', choices=[tp.value for tp in CollabTopology], default=None)
    rf.add_argument('--rework-rounds', type=int, default=0)
    rf.add_argument('--interrupted', action='store_true')
    rf.add_argument('--rejected', action='store_true')
    rf.add_argument('--tests-failed', action='store_true')
    rf.add_argument('--critic-caught', action='store_true')
    rf.add_argument('--accepted-lenses', nargs='*', choices=[l.value for l in ReviewLens], default=[])
    rf.add_argument('--rejected-lenses', nargs='*', choices=[l.value for l in ReviewLens], default=[])
    rf.add_argument('--missed-lenses', nargs='*', choices=[l.value for l in ReviewLens], default=[])
    rf.add_argument('--reason', default='cli_reflection')

    # history / rollback / status
    sub.add_parser('history', help='List evolved fast-adapter versions and shadow metrics')

    rb = sub.add_parser('rollback', help='Rollback fast-adapter weights to a prior version')
    rb.add_argument('version', help='Version label, e.g. v0 or v3')

    rs = sub.add_parser('reset-state', help='Clear persisted short-term interest state without affecting fast weights')
    rs.add_argument('--session', default=None, help='Session name to clear (omit to clear all sessions)')

    sub.add_parser('status', help='Print active version, memory budget, and constitution summary')
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    engine = _load_or_init(args.state)
    constitution = HardConstitution.from_policy_file(args.policy) if args.policy else HardConstitution()

    if args.command == 'decide':
        task = TaskItem(
            task_id=args.task_id,
            title=args.title,
            description=args.desc,
            files=tuple(args.files),
            tags=tuple(args.tags),
            estimated_files=max(1, len(args.files)),
            touches_prod=args.touches_prod,
            touches_auth_or_data=args.touches_auth,
            has_tests=not args.no_tests,
            user_urgency=args.urgency,
            dt_hours=1.0 if args.dt_hours is None else args.dt_hours,
            command_preview=args.command_preview,
        )
        decision = engine.decide_in_session(
            task,
            session_id=args.session,
            now_ts=args.now_ts,
            update_state=args.commit_state,
            constitution=constitution,
            dt_hours=args.dt_hours,
        )
        if args.commit_state:
            engine.save(args.state)
        if args.as_json:
            print(json.dumps(asdict(decision), ensure_ascii=False, default=str))
        else:
            print(_format_decision(decision))
        return 0

    if args.command == 'prioritize':
        text = args.tasks_file.read_text(encoding='utf-8').strip()
        if text.startswith('['):
            raw_items = json.loads(text)
        else:
            raw_items = [json.loads(line) for line in text.splitlines() if line.strip()]
        tasks = [_task_from_dict(item, i) for i, item in enumerate(raw_items)]
        ranked = engine.brain.prioritize(tasks, constitution=constitution)
        if args.as_json:
            print(json.dumps([asdict(d) for d in ranked], ensure_ascii=False, default=str))
        else:
            by_id = {t.task_id: t for t in tasks}
            for idx, d in enumerate(ranked, start=1):
                print(f'{idx}. {d.task_id}: {by_id[d.task_id].title} -> {_format_decision(d)}')
        return 0

    if args.command == 'reflect':
        task = TaskItem(
            task_id=args.task_id,
            title=args.title,
            description=args.desc,
            tags=tuple(args.tags),
            touches_prod=args.touches_prod,
            has_tests=not args.no_tests,
        )
        outcome = ObjectiveOutcome(
            task_id=args.task_id,
            actual_task_type=TaskType(args.actual_type) if args.actual_type else None,
            actual_priority=Priority[args.actual_priority] if args.actual_priority else None,
            preferred_topology=(
                CollabTopology(args.preferred_topology) if args.preferred_topology else None
            ),
            user_interrupted=args.interrupted,
            user_rejected=args.rejected,
            rework_rounds=args.rework_rounds,
            tests_passed=not args.tests_failed,
            critic_caught_defect=args.critic_caught,
            accepted_lenses=tuple(ReviewLens(x) for x in args.accepted_lenses),
            rejected_lenses=tuple(ReviewLens(x) for x in args.rejected_lenses),
            missed_lenses=tuple(ReviewLens(x) for x in args.missed_lenses),
        )
        diff = engine.reflect_and_evolve([(task, outcome)], reason=args.reason)
        engine.save(args.state)
        if args.as_json:
            print(json.dumps(asdict(diff), ensure_ascii=False))
        else:
            status = 'ACCEPTED' if diff.accepted else 'REJECTED'
            print(
                f'[{status}] {diff.parent_version} -> {diff.version} '
                f'delta_l2={diff.weight_delta_l2:.4f} adapter={diff.adapter_bytes}B '
                f'sha={diff.checkpoint_sha256} | {diff.reason}'
            )
            if diff.preference_shifts:
                print('  shifts:', ', '.join(f'{k}={v:+.4f}' for k, v in diff.preference_shifts.items()))
        return 0

    if args.command == 'history':
        rows = [
            {
                'version': r.version,
                'parent': r.parent_version,
                'active': r.version == engine.brain.active_version,
                'sha': r.checkpoint_sha256,
                'delta_l2': r.weight_delta_l2,
                'shadow_composite': r.shadow_metrics.get('composite'),
                'reason': r.reason,
            }
            for r in engine.versions
        ]
        if args.as_json:
            print(json.dumps(rows, ensure_ascii=False))
        else:
            for r in rows:
                mark = '*' if r['active'] else ' '
                print(
                    f"{mark} {r['version']} ({r['sha']}) "
                    f"shadow={r['shadow_composite']} delta={r['delta_l2']} | {r['reason']}"
                )
        return 0

    if args.command == 'rollback':
        rec = engine.rollback(args.version)
        engine.save(args.state)
        if args.as_json:
            print(json.dumps({'active_version': rec.version, 'sha': rec.checkpoint_sha256}))
        else:
            print(f'Rolled back to {rec.version} ({rec.checkpoint_sha256})')
        return 0

    if args.command == 'reset-state':
        engine.reset_session_state(args.session)
        engine.save(args.state)
        payload = {
            'reset_session': args.session or '*',
            'active_version': engine.brain.active_version,
            'sha': engine.brain.fast_adapter.state_sha256(),
            'remaining_sessions': sorted(engine.sessions_meta.keys()),
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            target = args.session or 'all sessions'
            print(
                f"Reset short-term interest state for {target} "
                f"(active_version={payload['active_version']}, sha={payload['sha']})"
            )
        return 0

    if args.command == 'status':
        sessions_summary = {
            sid: {
                'step_count': int(meta.get('step_count', 0)),
                'last_event_ts': meta.get('last_event_ts'),
            }
            for sid, meta in sorted(engine.sessions_meta.items())
        }
        info = {
            'active_version': engine.brain.active_version,
            'versions_count': len(engine.versions),
            'replay_samples': len(engine.replay_buffer),
            'shadow_anchors': len(engine.shadow_anchors),
            'fast_adapter_bytes': engine.brain.fast_bytes(),
            'interest_state_bytes': engine.brain.state_bytes(),
            'hard_constitution_rules': len(constitution.rules),
            'state_path': str(args.state),
            'sessions': sessions_summary,
        }
        if args.as_json:
            print(json.dumps(info, ensure_ascii=False))
        else:
            for k, v in info.items():
                if k == 'sessions':
                    if not v:
                        print('sessions: {}')
                    else:
                        print('sessions:')
                        for sid, smeta in v.items():
                            print(
                                f"  - {sid}: step_count={smeta['step_count']} "
                                f"last_event_ts={smeta['last_event_ts']}"
                            )
                else:
                    print(f'{k}: {v}')
        return 0

    return 1


if __name__ == '__main__':
    raise SystemExit(main())
