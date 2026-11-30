"""Verify shipped episode bytes using only the Python standard library."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    bundle=json.loads((ROOT/'replay/episode_000004/BUNDLE.json').read_text())
    for relative,item in bundle['files'].items():
        path=ROOT/relative
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=item['sha256'] or path.stat().st_size!=item['bytes']:
            raise RuntimeError('Bundle mismatch: '+relative)
    print(f"Verified {len(bundle['files'])} immutable episode files; {bundle['observations']} observations per camera")

if __name__=='__main__':main()
