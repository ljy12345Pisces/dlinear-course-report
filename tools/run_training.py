"""Run the original experiment sources in an isolated checkpoint-free directory."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MARKER = '.public_training.json'
ENTRIES = ['run_experiments.py', 'run_round2.py', 'run_round3.py', 'run_round4.py']
ANALYZERS = ['analyze_results.py', 'analyze_round2.py', 'analyze_round3.py', 'analyze_round4.py']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    return {row['path']: row['sha256'] for row in read(ROOT / 'source_manifest.json')['files']
            if row['path'].startswith(('src/', 'vendor/', 'data/'))
            or row['path'] in ['round3/protocol.md', 'round4/protocol.md']}


def validate(directory):
    for relative, expected in inputs().items():
        path = directory / relative
        if not path.is_file() or sha(path) != expected:
            raise ValueError('Public training input differs: ' + relative)


def external_directory(value):
    if value is None:
        raise ValueError('--workdir must name a new directory outside this repository')
    directory = value.resolve()
    if directory.is_relative_to(ROOT) or ROOT.is_relative_to(directory):
        raise ValueError('Use a dedicated training directory outside this repository')
    return directory


def prepare(directory):
    if directory.exists():
        raise FileExistsError('Use a new workdir')
    validate(ROOT)
    public_readme = ROOT / 'README.md'
    document_names = ['DLinear_实验报告.md', 'DLinear_项目现有贡献.md']
    for name in document_names:
        destination = directory.parent / name
        if destination.exists() and sha(destination) != sha(public_readme):
            raise FileExistsError('A different document already exists beside the workdir')
    directory.mkdir(parents=True)
    for relative in inputs():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    # Original entry points archive two documents; provide public text only.
    for name in document_names:
        shutil.copyfile(public_readme, directory.parent / name)
    if list(directory.rglob('*.pt')):
        raise ValueError('Training must start without checkpoints')
    dump(directory / MARKER, dict(input_sha256=inputs(), initial_checkpoint_count=0,
                                  completed_rounds=[], round_in_progress=None))
    print('Prepared a checkpoint-free public-source training directory')


@contextlib.contextmanager
def recorded_revisions(directory):
    validate(directory)
    revisions = {(directory / 'vendor' / row['name']).resolve(): row['commit']
                 for row in read(ROOT / 'source_manifest.json')['upstream']}
    original = subprocess.check_output

    def output(command, *args, **kwargs):
        if (isinstance(command, (list, tuple)) and len(command) == 5
                and Path(str(command[0])).stem == 'git' and command[1] == '-C'
                and list(command[3:]) == ['rev-parse', 'HEAD']):
            target = Path(command[2]).resolve()
            if target in revisions:
                value = revisions[target] + '\n'
                return value if any(kwargs.get(key) for key in ['text', 'encoding', 'universal_newlines']) else value.encode()
        return original(command, *args, **kwargs)

    subprocess.check_output = output
    try:
        yield
    finally:
        subprocess.check_output = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight', 'prepare', 'run', '_worker'])
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--round', type=int, choices=[1, 2, 3, 4])
    args = parser.parse_args()
    if args.action == 'preflight':
        validate(args.workdir.resolve() if args.workdir else ROOT)
        print(json.dumps(dict(status='PASS', original_checkpoints_included=False,
                              torch_installed=importlib.util.find_spec('torch') is not None)))
        return
    directory = external_directory(args.workdir)
    if args.action == 'prepare':
        prepare(directory)
        return
    metadata = read(directory / MARKER)
    if metadata['input_sha256'] != inputs() or metadata['initial_checkpoint_count'] != 0:
        raise ValueError('Workdir belongs to a different source distribution')
    validate(directory)
    if args.action == '_worker':
        if not args.round:
            raise ValueError('Worker requires --round')
        os.chdir(directory)
        sys.path.insert(0, str(directory / 'src'))
        entry = directory / 'src' / ENTRIES[args.round - 1]
        sys.argv = [str(entry), '--device', args.device]
        if args.round < 4:
            sys.argv.extend(['--phase', 'all'])
        with recorded_revisions(directory):
            runpy.run_path(str(entry), run_name='__main__')
        return
    import torch
    if not args.device.startswith('cuda:') or not torch.cuda.is_available():
        raise ValueError('Original training requires CUDA-enabled PyTorch')
    if metadata['round_in_progress'] is not None:
        raise ValueError('A previous round stopped partway; preserve it and prepare a new workdir')
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for number in range(1, 5):
        if number in metadata['completed_rounds']:
            continue
        metadata['round_in_progress'] = number
        dump(directory / MARKER, metadata)
        subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '_worker',
                        '--workdir', str(directory), '--round', str(number), '--device', args.device],
                       cwd=directory, env=environment, check=True)
        subprocess.run([sys.executable, '-B', '-u', str(directory / 'src' / ANALYZERS[number - 1])],
                       cwd=directory, env=environment, check=True)
        metadata['completed_rounds'].append(number)
        metadata['round_in_progress'] = None
        dump(directory / MARKER, metadata)
    print('Four-round training, evaluation and analysis completed')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
