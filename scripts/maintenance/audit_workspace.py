"""Read-only recursive inventory. No deletion or file relocation is performed."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/workspace_audit'
PRODUCTION = {'cme_unet_best.pth', 'cme_unet_halo_v2.pth', 'cme_unet_stereo_panel.pth',
              'cme_unet_limb_longgap.pth', 'cme_unet_stereo_beacon.pth'}


def classify(rel):
    parts = rel.parts
    name = rel.name
    if '__pycache__' in parts or '.pytest_cache' in parts or rel.suffix in ('.pyc', '.pyo'):
        return 'regenerable', 'Python/test cache; remove only while associated processes are stopped'
    if parts[0] == '.tmp':
        return 'temporary_review', 'Temporary tests/logs; verify no running process uses them'
    if len(parts) > 1 and parts[0] == 'data' and parts[1] in ('temporal_cache', 'helioviewer_cache512', 'cdaw_cache'):
        return 'download_cache', 'Regenerable via network; keep for offline/reproducible runs'
    if name in PRODUCTION or name in ('last_run.json', 'daily_retrain_audit.json'):
        return 'keep_runtime', 'Production checkpoint or operational/promotion state'
    if parts[0] in ('data', 'checkpoints') or rel.suffix == '.pth':
        return 'keep_data_models', 'Training/evaluation data, calibration, model history or operations; do not delete automatically'
    if parts[0] in ('paper', 'reports', 'docs', 'notebooks', 'research_notes', 'report_latex', 'archive'):
        return 'keep_research_docs', 'Research, evidence, documentation or archive; not required by every runtime command'
    if parts[0] in ('.agents', '.codex', '.claude', '.cursor', 'plugins') or name == 'AGENTS.md':
        return 'keep_tooling', 'Agent/editor/plugin configuration or resources'
    if len(parts) == 1 and rel.suffix.lower() in ('.pdf', '.docx', '.pptx', '.zip', '.jpg', '.png', '.txt') and name != 'requirements.txt':
        return 'review_root_artifact', 'Document/image/archive; inspect references and provenance before moving/deleting'
    return 'keep_code_assets', 'Code, launcher, dependency manifest or website asset'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, folders, errors = [], {}, []
    def error(exc):
        errors.append(str(exc))
    pending = [ROOT]
    while pending:
        base = pending.pop()
        folder = base.relative_to(ROOT).as_posix()
        if base == ROOT or base.parent in (ROOT, ROOT / 'data'):
            print(f'Scanning {folder}', flush=True)
        folders[folder] = {'files': 0, 'bytes': 0, 'categories': Counter()}
        try:
            entries = list(os.scandir(base))
        except OSError as exc:
            error(exc)
            continue
        for entry in entries:
            path = Path(entry.path)
            rel = path.relative_to(ROOT)
            if path.is_relative_to(OUT):
                continue
            try:
                # Windows scandir supplies cached FindFirstFile metadata, avoiding
                # opening every image/model again just to obtain its file size.
                stat = entry.stat(follow_symlinks=False)
                is_link = entry.is_symlink() or bool(getattr(stat, 'st_file_attributes', 0) & 0x400)
                if entry.is_dir(follow_symlinks=False) and not is_link:
                    pending.append(path)
                    continue
                category, reason = classify(rel)
                rows.append({'path': rel.as_posix(), 'bytes': stat.st_size, 'category': category,
                             'reason': reason, 'symlink': is_link})
            except OSError as exc:
                errors.append(f'{rel}: {exc}')
    print(f'Inventory complete: {len(rows)} files; checking text references', flush=True)
    # Ancestors may have accumulated values before os.walk visits their directory.
    # Recompute totals in one pass to avoid overwriting earlier accumulations.
    folders = {key: {'files': 0, 'bytes': 0, 'categories': Counter()} for key in folders}
    for row in rows:
        parent = Path(row['path']).parent
        while True:
            summary = folders[parent.as_posix()]
            summary['files'] += 1
            summary['bytes'] += row['bytes']
            summary['categories'][row['category']] += 1
            if parent.as_posix() == '.':
                break
            parent = parent.parent
    # Read source/configuration text for root artifact references (not proof of non-use).
    candidates = [r for r in rows if r['category'] == 'review_root_artifact']
    references = defaultdict(list)
    for row in rows:
        path = ROOT / row['path']
        if row['symlink'] or Path(row['path']).parts[0] in ('data', 'checkpoints', 'output_results', '.tmp', 'archive'):
            continue  # These are inventoried above; search source/docs for usage references.
        if path.suffix.lower() not in ('.py', '.ps1', '.bat', '.cmd', '.md', '.json', '.yaml', '.yml', '.html', '.txt') or row['bytes'] > 2_000_000:
            continue
        try:
            text = path.read_text(encoding='utf-8-sig', errors='replace')
            for candidate in candidates:
                if candidate['path'] != row['path'] and Path(candidate['path']).name in text:
                    references[candidate['path']].append(row['path'])
        except OSError as exc:
            errors.append(str(exc))
    hashes = defaultdict(list)
    print('Checking hashes of root documents and archives', flush=True)
    for candidate in candidates:
        candidate['text_references'] = references[candidate['path']]
        path = ROOT / candidate['path']
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[digest.hexdigest()].append(candidate['path'])
    counts = Counter(r['category'] for r in rows)
    sizes = Counter()
    for row in rows:
        sizes[row['category']] += row['bytes']
    with (OUT / 'files.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {'generated_at': datetime.now().isoformat(), 'root': str(ROOT),
               'files': len(rows), 'directories': len(folders), 'bytes': sum(r['bytes'] for r in rows),
               'categories': dict(counts), 'category_bytes': dict(sizes), 'errors': errors,
               'root_artifacts': candidates, 'identical_root_artifacts': [v for v in hashes.values() if len(v) > 1],
               'limitations': ['Audit output itself excluded', 'Symlinks not followed',
                               'Text references searched in source/docs/config, excluding data, checkpoints, generated outputs, temporary files and archive',
                               'No reference does not prove unused; dynamic paths, scheduled tasks and external callers may exist',
                               'Regenerable caches require internet/time to rebuild; no files were deleted']}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'folders.json').write_text(json.dumps(folders, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# Workspace file audit', '', f"Scanned {len(rows):,} files in {len(folders):,} folders ({summary['bytes']/2**30:.2f} GiB).",
             'No files deleted or moved. Full per-file findings: files.jsonl; every folder: folders.json.', '',
             '| Category | Files | GiB |', '|---|---:|---:|']
    for category, count in counts.items():
        lines.append(f'| {category} | {count:,} | {sizes[category]/2**30:.3f} |')
    lines += ['', '## Root documents/images/archives to review', '',
              'These are not imported as Python code. Absence of a text reference is not permission to delete them.', '']
    for row in candidates:
        lines.append(f"- `{row['path']}` ({row['bytes']/2**20:.2f} MiB); references: {', '.join(row['text_references'][:8]) or 'none found in scanned text'}")
    lines += ['', '## Boundaries', '', 'Keep production models, operational state, calibration, datasets, checkpoints, research evidence and tooling.',
              'Only Python/test bytecode caches are classified as directly regenerable. Stop related processes before cleanup.',
              'Temporary outputs need review; downloaded caches can be rebuilt but require network access.',
              f"Scan errors: {len(errors)}. See summary.json for details."]
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('files', 'directories', 'bytes', 'categories', 'errors')}, ensure_ascii=True))


if __name__ == '__main__':
    main()
