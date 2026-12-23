"""Refresh the public-only inventory and run its validation."""
import json
import subprocess
import sys
from verify_public_repo import ROOT, files, sha

UPSTREAM = [
    dict(name='LTSF-Linear', url='https://github.com/cure-lab/LTSF-Linear',
         commit='0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6'),
    dict(name='SparseTSF', url='https://github.com/lss-1138/SparseTSF',
         commit='956823c43739ffd95f89d0c2b3c73897a37a1c07'),
    dict(name='CycleNet', url='https://github.com/ACAT-SCUT/CycleNet',
         commit='d807e51fc2dcd143885ee639d97965a7ab0926f4'),
]


def main():
    manifest = ROOT / 'source_manifest.json'
    checksums = ROOT / 'SHA256SUMS.txt'
    rows = [dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in files() if p not in [manifest, checksums]]
    record = dict(distribution='public source, public ETT data and anonymous aggregate results',
                  private_course_materials_included=False, original_checkpoints_included=False,
                  upstream=UPSTREAM, files=rows)
    manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    checksums.write_text(''.join(sha(p) + '  ' + p.relative_to(ROOT).as_posix() + '\n'
                                 for p in files() if p != checksums), encoding='utf-8')
    subprocess.run([sys.executable, '-B', str(ROOT / 'tools/verify_public_repo.py')], check=True)


if __name__ == '__main__':
    main()
