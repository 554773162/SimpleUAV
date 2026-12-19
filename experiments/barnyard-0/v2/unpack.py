"""Verify the published files and unpack the 11 independent E5/E6 archives."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile

root = Path(__file__).resolve().parent


def target(name):
    path = (root / name).resolve()
    if root not in path.parents:
        raise ValueError(name)
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, filename):
    if not condition:
        raise ValueError(f'Checksum or archive mismatch: {filename}')


def main():
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        fingerprint, name = line.split('  ', 1)
        check(digest(target(name).read_bytes()) == fingerprint, name)
    index = json.loads((root / 'archive-index.json').read_bytes())
    seen = set()
    for archive in sorted({v['archive'] for v in index.values()}):
        with ZipFile(target('archives/' + archive)) as z:
            for item in z.infolist():
                name = item.filename
                spec = index[name]
                check(name not in seen and spec['archive'] == archive, name)
                data = z.read(item)
                check(digest(data) == spec['sha256'] and len(data) == spec['size'], name)
                path = target(name)
                if path.exists():
                    check(path.read_bytes() == data, name)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open('xb') as f:
                        f.write(data)
                seen.add(name)
        print('Verified', archive)
    check(seen == set(index), 'archive-index.json')
    print('Ready:', len(seen), 'files. Open report.html or paths.html.')


if __name__ == '__main__':
    main()
