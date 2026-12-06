#!/usr/bin/env python3
"""Small release guards and evidence; no credential handling or publication."""
import hashlib,json,platform,subprocess,sys,tomllib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent

def package(path):return tomllib.loads(path.read_text())

def versions():
    rust=package(ROOT/'Cargo.toml')['package']['version']
    binding=package(ROOT/'lamina-green-py/Cargo.toml')['package']['version']
    py=package(ROOT/'lamina-green-py/pyproject.toml')['project']['version']
    expected=rust.replace('-alpha.','a').replace('-beta.','b').replace('-rc.','rc')
    if binding!=rust or py!=expected:raise ValueError('Rust/binding/Python versions disagree')
    return rust,py

command=sys.argv[1]
if command=='tag':
    rust,py=versions();expected=('v'+rust if sys.argv[2]=='rust' else 'lamina-green-py-v'+py)
    if sys.argv[3]!=expected:raise ValueError(f'tag must be {expected}')
elif command=='registry':
    data=json.load(sys.stdin);root=data['resolve']['root']
    if any(p['id']!=root and not str(p.get('source','')).startswith('registry+') for p in data['packages']):raise ValueError('non-registry archive dependency')
elif command=='record':
    output=Path(sys.argv[2]);output.mkdir(parents=True,exist_ok=True)
    git=lambda *a:subprocess.check_output(['git',*a],cwd=ROOT,text=True).strip()
    artifacts=Path(sys.argv[3]);files=[p for p in artifacts.rglob('*') if p.is_file() and p.suffix in ['.crate','.whl']]
    data=dict(source_commit=git('rev-parse','HEAD'),source_tree=git('rev-parse','HEAD^{tree}'),dirty=bool(git('status','--porcelain')),versions=versions(),host=platform.platform(),workflow_run=__import__('os').environ.get('GITHUB_RUN_ID'),artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},lock_sha256=hashlib.sha256((ROOT/'Cargo.lock').read_bytes()).hexdigest())
    (output/'provenance.json').write_text(json.dumps(data,indent=2)+'\n')
    __import__('shutil').copy2(ROOT/'Cargo.lock',output/'Cargo.lock')
else:raise ValueError('unknown release check')
