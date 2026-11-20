"""Deterministic choice of one source per sid when render outputs exist in several output directories: all seven files
in one directory and non-empty, re-validated with the full acceptance checks; files from different runs are never mixed.
Old outputs are only read; the index records the source, the policy fingerprint and rejected candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chainreaction.offcenter.color_policy import load_policy
from chainreaction.offcenter.render_report import _row

SUFFIX = {'mp4': '.mp4', 'first_frame': '__f0.png', 'render_meta': '__render.json',
          'scene_spec': '__spec.json', 'depth0': '__depth0.npy',
          'depth0_ray': '__depth0_ray.npy', 'props0': '__props0.npy'}
RULE = ('all seven files non-empty in one directory; outputs with a complete passing acceptance first, then by run number and normalised directory path; each candidate is re-validated with the full acceptance checks and the first that passes wins; outputs of different runs are never mixed')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_task(path):
    for component in reversed(Path(path).parts):
        match = re.fullmatch(r'task_(\d+)', component)
        if match:
            return int(match[1])
    return None


def put(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


class RenderSelector:
    def __init__(self, roots, *, color_policy_file=None, color_policy_sha256=None, blender=None):
        self.roots = sorted({Path(root).resolve() for root in roots}, key=str)
        if not self.roots:
            raise ValueError('at least one render output root is required')
        if color_policy_sha256 and not color_policy_file:
            raise ValueError('a policy SHA requires a policy file')
        self.policy = load_policy(color_policy_file, color_policy_sha256) if color_policy_file else None
        self.blender = blender
        self.contexts = {}
        self.acceptance_cache = {}; self.policy_cache = {}

    def context(self, parent, root):
        key = (str(parent), str(root))
        if key in self.contexts:
            return self.contexts[key]
        candidates = list(dict.fromkeys([root, parent, *list(root.parents)[:3], *list(parent.parents)[:3]]))
        acceptance, acceptance_path, policy, policy_path, policy_error = {}, None, self.policy, None, None
        for directory in candidates:
            path = directory / 'acceptance.jsonl'
            if acceptance_path is None and path.is_file():
                try:
                    if path not in self.acceptance_cache:
                        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                        data = {r['sid']: r for r in records}
                        if len(data) != len(records):
                            raise ValueError('duplicate sid in acceptance')
                        self.acceptance_cache[path] = data
                    acceptance = self.acceptance_cache[path]
                    acceptance_path = str(path)
                except (OSError, ValueError, KeyError):
                    acceptance = {}; acceptance_path = str(path)
            path = directory / 'color_policy.json'
            if policy is None and path.is_file():
                try:
                    if path not in self.policy_cache:self.policy_cache[path] = load_policy(path)
                    policy = self.policy_cache[path]; policy_path = str(path)
                except (OSError, ValueError) as exc:
                    policy_error = type(exc).__name__
        result = {'acceptance': acceptance, 'acceptance_file': acceptance_path,
                  'policy': policy, 'policy_file': policy_path, 'policy_error': policy_error}
        self.contexts[key] = result
        return result

    def candidates(self, item):
        result = {}; sid = item['sid']
        for root in self.roots:
            for parent in (root / 'videos' / item['mid'], root / item['mid'], root / sid, root):
                files = {key: parent / (sid + suffix) for key, suffix in SUFFIX.items()}
                if not any(p.is_file() or p.is_symlink() for p in files.values()):
                    continue
                canonical = str(parent.resolve())
                if canonical in result:
                    continue
                missing = [key for key, path in files.items() if not path.is_file() or path.stat().st_size <= 0]
                source_tasks = {source_task(path.resolve()) for path in files.values() if path.is_file()}
                source_tasks.discard(None)
                mixed_tasks = sorted(source_tasks) if len(source_tasks) > 1 else []
                ctx = self.context(parent, root)
                old = ctx['acceptance'].get(sid, {})
                gates = old.get('gates') or {}
                passed_before = (old.get('passed') is True and old.get('status') == 'accepted'
                                 and bool(gates) and all(g.get('passed') is True for g in gates.values()))
                result[canonical] = {'files': files, 'context': ctx,
                    'record': {'directory': canonical, 'source_root': str(root), 'source_task': source_task(root) or source_task(parent) or source_task(files['render_meta'].resolve()),
                               'complete_nonempty_seven': not missing, 'missing_or_empty': missing,
                               'mixed_source_tasks': mixed_tasks,
                               'prior_acceptance_passed': passed_before, 'prior_acceptance_file': ctx['acceptance_file']}}
        return sorted(result.values(), key=lambda r: (
            not r['record']['prior_acceptance_passed'],
            r['record']['source_task'] if r['record']['source_task'] is not None else float('inf'),
            r['record']['directory']))

    def select(self, item, validator=None):
        """validator may add depth / prompt checks of the assembly; on failure the next complete candidate is tried (no mixing)."""
        records = []; chosen = None; payload = None; chosen_files = None
        for candidate in self.candidates(item):
            record = dict(candidate['record']); files = candidate['files']; ctx = candidate['context']
            if not record['complete_nonempty_seven']:
                record['status'] = 'incomplete'; records.append(record); continue
            if record['mixed_source_tasks']:
                record.update(status='rejected', reason='the seven files point to different runs; mixing is not allowed')
                records.append(record); continue
            if chosen is not None:
                record['status'] = 'not_selected_lower_priority'; records.append(record); continue
            policy = ctx['policy']
            if policy is None:
                record.update(status='unverified', reason='no verifiable policy file; seven files and an ok receipt are not enough')
                records.append(record); continue
            record['color_policy_sha256'] = policy['policy_sha256']
            try:
                acceptance, _ = _row(item, files['render_meta'], None, blender=self.blender, color_policy=policy)
                record['revalidation'] = acceptance
                if not acceptance['passed']:
                    record['status'] = 'rejected'; records.append(record); continue
                proposed = validator(files) if validator else None
            except Exception as exc:
                record.update(status='rejected', reason=type(exc).__name__ + ': ' + str(exc))
                records.append(record); continue
            record['status'] = 'selected'
            record['additional_assembly_validation'] = validator is not None
            record['files'] = {key: {'path': str(path.resolve()), 'size_bytes': path.stat().st_size}
                               for key, path in files.items()}
            record['render_meta_sha256'] = sha(files['render_meta'])
            record['spec_sha256'] = sha(files['scene_spec'])
            chosen, chosen_files, payload = record, files, proposed
            records.append(record)
        report = {'sid': item['sid'], 'selected': chosen, 'candidates': records,
                  'candidate_count': len(records), 'duplicate_complete_count': max(0, sum(r['complete_nonempty_seven'] for r in records)-1)}
        return chosen_files, report, payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--render-roots', nargs='+', type=Path, required=True)
    p.add_argument('--color-policy-file', type=Path)
    p.add_argument('--color-policy-sha256')
    p.add_argument('--blender', type=Path, help='without ffprobe: probe the actual videos read-only with Blender (no rendering)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--view-out', type=Path, help='optional: write a new symlink view of the chosen outputs (old runs are not modified)')
    p.add_argument('--allow-missing', action='store_true')
    a = p.parse_args()
    if a.out.exists() or a.view_out and a.view_out.exists():
        p.error('only new index / view outputs are allowed')
    items = json.loads(a.plan.read_text())['items']
    if len({r['sid'] for r in items}) != len(items):
        raise ValueError('duplicate sids in the plan')
    selector = RenderSelector(a.render_roots, color_policy_file=a.color_policy_file,
                              color_policy_sha256=a.color_policy_sha256, blender=a.blender)
    rows = []; selected = []
    for item in items:
        if item.get('pre_rejected', {}).get('do_not_render'):
            continue
        files, record, _ = selector.select(item)
        rows.append(record)
        if files is not None:
            selected.append((item, files))
    report = {'schema': 'chainreaction.offcenter.render-sources.v1', 'selection_rule': RULE,
              'planned_active': len(rows), 'selected_count': len(selected),
              'missing_sids': [r['sid'] for r in rows if r['selected'] is None], 'rows': rows,
              'inputs_read_only': True, 'new_view': str(a.view_out) if a.view_out else None}
    put(a.out, report)
    if report['missing_sids'] and not a.allow_missing:
        print(json.dumps({'passed': False, 'selected': len(selected), 'missing': len(report['missing_sids']), 'report': str(a.out)}))
        return 1
    if a.view_out:
        a.view_out.mkdir(parents=True, exist_ok=False)
        (a.view_out / 'render_sources.json').symlink_to(a.out.resolve())
        for item, files in selected:
            directory = a.view_out / 'videos' / item['mid']; directory.mkdir(parents=True, exist_ok=True)
            for path in files.values():
                (directory / path.name).symlink_to(path.resolve())
        if a.color_policy_file:
            (a.view_out / 'color_policy.json').symlink_to(a.color_policy_file.resolve())
    print(json.dumps({'passed': True, 'selected': len(selected), 'missing': len(report['missing_sids']), 'report': str(a.out)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
