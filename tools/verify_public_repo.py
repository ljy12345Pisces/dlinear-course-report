"""Check the public source distribution without reading private course files."""
import ast
import csv
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
IGNORED = {'.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache'}
FORBIDDEN_SUFFIXES = {'.pdf', '.doc', '.docx', '.log', '.jsonl', '.pt', '.pth',
                      '.pkl', '.pickle', '.npy', '.npz', '.ipynb', '.png', '.jpg',
                      '.jpeg', '.zip', '.7z', '.rar', '.pyc', '.so', '.dll', '.exe'}
FORBIDDEN_PARTS = {'attachments', 'agent_dialogues', 'logs', 'runs', 'evidence', 'predictions', '.ssh'}
PRIVACY_PATTERNS = [
    re.compile(r'\b(?:gh[pousr]_[A-Za-z0-9_]{25,}|github_pat_[A-Za-z0-9_]{25,}|sk-[A-Za-z0-9_-]{20,})\b'),
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
    re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
    re.compile(r'(?<!\w)[A-Za-z]:[\\/]|/(?:home|Users|root|workspace|mnt)/'),
    re.compile(r'(?:姓名|学号|身份证|student_id)\s*[:：=]\s*\S+', re.I),
]


def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file()
                  and not IGNORED.intersection(p.relative_to(ROOT).parts))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def validate():
    paths = files()
    manifest = json.loads((ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
    indexed = {row['path']: row for row in manifest['files']}
    actual = {p.relative_to(ROOT).as_posix(): p for p in paths}
    require(set(indexed) == set(actual) - {'source_manifest.json', 'SHA256SUMS.txt'},
            'Public source inventory differs')
    for relative, row in indexed.items():
        path = actual[relative]
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                'Source digest differs: ' + relative)
    sums = {}
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        require(relative not in sums and relative in actual, 'Invalid checksum entry')
        require(sha(actual[relative]) == digest, 'File digest differs: ' + relative)
        sums[relative] = digest
    require(set(sums) == set(actual) - {'SHA256SUMS.txt'}, 'File checksum inventory differs')
    python_count = 0
    for relative, path in actual.items():
        require(path.suffix.lower() not in FORBIDDEN_SUFFIXES
                and not FORBIDDEN_PARTS.intersection(path.relative_to(ROOT).parts),
                'Non-public artifact found: ' + relative)
        require(path.stat().st_size < 100 * 1024 * 1024, 'Oversized file: ' + relative)
        text = path.read_text(encoding='utf-8-sig')
        require(not any(pattern.search(relative) or pattern.search(text)
                        for pattern in PRIVACY_PATTERNS), 'Privacy indicator found in: ' + relative)
        if path.suffix == '.py':
            ast.parse(text, filename=relative)
            python_count += 1
        if path.suffix == '.md':
            content = re.sub(r'(?ms)^```.*?^```[^\n]*', '', text)
            for target in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)', content):
                if re.match(r'^(?:\w+:|#|//)', target):
                    continue
                require((path.parent / target.split('#')[0]).exists(), 'Broken link in: ' + relative)
    for name in ['ETTh1', 'ETTh2']:
        with (ROOT / 'data' / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        require(len(rows) == 17420, 'Public data row count differs')
        dates = [datetime.fromisoformat(row['date']) for row in rows]
        require(all(b - a == timedelta(hours=1) for a, b in zip(dates, dates[1:])),
                'Public data timeline differs')
        require(all(math.isfinite(float(value)) for row in rows
                    for key, value in row.items() if key != 'date'), 'Invalid public data value')
    groups = 0
    allowed_fields = {'dataset', 'horizon', 'model_id', 'model', 'n_seeds', 'n_runs', 'n',
                      'mse_mean', 'mse_std', 'mae_mean', 'mae_std', 'parameters',
                      'kind', 'selected_lambda', 'val_mse_mean'}
    for number, count in [(1, 18), (2, 24), (3, 56), (4, 56)]:
        path = ROOT / f'reference_results/round{number}_summary.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            require(set(reader.fieldnames) <= allowed_fields, 'Unexpected result field')
        require(len(rows) == count, 'Reference result count differs')
        require(all(math.isfinite(float(row[field])) for row in rows
                    for field in ['mse_mean', 'mae_mean']), 'Invalid reference metric')
        groups += count
    return dict(status='PASS', public_files=len(paths), python_sources=python_count,
                reference_summary_groups=groups, privacy_indicator_check='PASS',
                papers_logs_dialogues_and_checkpoints_included=False)


if __name__ == '__main__':
    try:
        print(json.dumps(validate(), ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, UnicodeError) as error:
        raise SystemExit('FAIL: ' + str(error))
