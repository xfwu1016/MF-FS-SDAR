"""Restore the frozen, hash-identical problem inputs required by the runner.

The immutable numerical runner resolves ../revision29.  This helper makes
that input-only tree from frozen_inputs/revision29 without changing the
runner or silently overwriting an existing different file. The legacy NPZ
states are historical LP states: the runner reads only problem definitions
and parameters, then starts its actual PPA state from zero.
"""
from pathlib import Path
import hashlib,json,shutil

ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    source=ROOT/'frozen_inputs/revision29'
    target=ROOT.parent/'revision29'
    manifest=json.loads((source/'input_manifest.json').read_text(encoding='utf-8'))
    for relative,expected in manifest['files'].items():
        src=source/relative;dst=target/relative
        assert sha(src)==expected,('Frozen input mismatch',relative)
        assert dst.resolve().is_relative_to(target.resolve())
        if dst.exists():assert sha(dst)==expected,('Existing sibling input differs; no overwrite',str(dst))
        else:
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    print(f"Verified/restored {len(manifest['files'])} immutable problem-input files.")

if __name__=='__main__':main()
