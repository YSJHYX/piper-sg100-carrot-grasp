"""Fetch pinned PiperX assets into ignored local storage and verify bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def matches(path: Path, spec: dict) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == spec['sha256']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true', help='Validate existing files without network')
    parser.add_argument('--direct', action='store_true', help='Ignore shell proxy variables for public downloads')
    parser.add_argument('--mirror', help='Optional explicit raw-URL mirror prefix; official hash verification still required')
    args = parser.parse_args()
    source = json.loads((ROOT / 'assets/sources.json').read_text())['piperx']
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if args.direct else urllib.request.build_opener()
    for item in source['files']:
        path = ROOT / 'assets/local/piperx' / item['path']
        if matches(path, item):
            print('VERIFIED', item['path'])
            continue
        if path.exists():
            raise RuntimeError(f'Refusing to overwrite differing local file: {path}')
        if args.offline:
            raise FileNotFoundError(path)
        raw = 'https://raw.githubusercontent.com/' + source['repository_path'] + '/' + source['commit'] + '/' + item['path']
        urls = [raw] + ([args.mirror.rstrip('/') + '/' + raw] if args.mirror else [])
        errors = []
        for url in urls:
            try:
                data = opener.open(url, timeout=30).read()
                blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
                if hashlib.sha256(data).hexdigest() != item['sha256'] or blob != item['git_blob_sha1']:
                    raise ValueError('Downloaded asset hash does not match pinned official asset')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                print('FETCHED AND VERIFIED', item['path'])
                break
            except Exception as error:
                errors.append(str(error))
        else:
            raise RuntimeError(f"Could not fetch {item['path']}: {errors}")


if __name__ == '__main__':
    main()
