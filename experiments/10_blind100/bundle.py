"""Build/check the six-file public-only GPU bundle; never traverses private paths."""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'blind100-public/'
FILES = ('experiments/10_blind100/collect.py', 'experiments/10_blind100/protocol.json',
         'experiments/01_pilot/pilot.py', 'runs/05_routing/config.json',
         'data/blind100/freeze.json', 'data/blind100/public/questions.json')


def payload(path):
    return path.read_bytes().replace(b'\r\n', b'\n')


def check(target, inputs):
    with zipfile.ZipFile(target) as archive:
        if sorted(archive.namelist()) != sorted(PREFIX + p for p in FILES):
            raise ValueError('Bundle is not an exact public allow-list')
        if any(archive.read(PREFIX+p) != data for p,data in inputs.items()):
            raise ValueError('Bundle input differs from publication source')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', type=Path)
    parser.add_argument('--check', action='store_true', help='Check an existing bundle without writing')
    args = parser.parse_args()
    inputs = {p: payload(ROOT/p) for p in FILES}
    if not args.check:
        with zipfile.ZipFile(args.target, 'x') as out:
            for name, data in inputs.items():
                entry = zipfile.ZipInfo(PREFIX+name, (2026, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                out.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
    check(args.target, inputs)
    print(f'Checked {len(FILES)} public files. SHA-256 prefix: {hashlib.sha256(args.target.read_bytes()).hexdigest()[:12]}')


if __name__ == '__main__':
    main()
