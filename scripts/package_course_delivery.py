"""Create a local review archive with an allowlist and SHA256 inventory."""
import argparse
import hashlib,json,os,subprocess,zipfile
from tempfile import TemporaryDirectory
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'delivery/20261104'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, default=D, help='Directory for the archive and its two manifests')
destination = parser.parse_args().output_dir
destination.mkdir(parents=True, exist_ok=True)
archive = destination / 'MiniGrid_Course_Review_20261104.zip'
outputs = [destination / 'source_state.json', destination / 'SHA256SUMS.json', archive]
for path in outputs:
    if os.path.lexists(path):
        raise FileExistsError(path)
files=set()
def add(p):
 p=R/p
 for f in ([p] if p.is_file() else p.rglob('*')):
  if f.is_file() and not f.is_symlink() and not any(x in f.parts for x in ['__pycache__','node_modules','.pytest_cache','build']) and f.name!='.DS_Store' and not f.name.startswith('~$'):
   files.add(f)
for p in ['src','tests','scripts','configs','README.md','AGENTS.md','pytest.ini','requirements.txt','requirements-lstm.txt','requirements-macos-arm64.lock.txt','docs/TRACK1_COMPLETION_PLAN_20261104.md','report/course_delivery_20261104','report/LSTM_RESULTS_20261103.md']:
 add(Path(p))
for g,ss in [('baseline',range(3)),('improved',range(3)),('lstm',range(10))]:
 for s in ss:add(Path(f'results/{g}/seed_{s}'));add(Path(f'checkpoints/{g}/seed_{s}/final.zip'))
for name in ['course_delivery_20261104_primary3','course_delivery_20261104_lstm','course_delivery_20261104_evidence_v2','paired_extension_20261101/comparison_cumulative10']:
 add(Path('results/analysis')/name)
for n in ['MiniGrid_12min_v3.pptx','MiniGrid_12min_v3.pdf','speaker_notes.md']:add(Path('slides/course_delivery_20261104')/n)
for n in ['README.md','STATUS.md','CONTRIBUTIONS.md','verification.json']:add(Path('delivery/20261104')/n)
code={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files) if p.suffix in ['.py','.mjs','.yaml','.txt'] and 'results' not in p.parts}
state={'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'working_tree_status':subprocess.check_output(['git','status','--short'],cwd=R,text=True),'included_source_sha256':code,'note':'Snapshot includes uncommitted changes; not the historical training revision.'}
with TemporaryDirectory(dir=destination) as directory:
    stage = Path(directory)
    members = {str(path.relative_to(R)): path for path in files}
    for path in outputs[:2]:
        target = stage / path.name
        if path.name == 'source_state.json':
            payload = state
        else:
            payload = {name: hashlib.sha256(source.read_bytes()).hexdigest()
                       for name, source in sorted(members.items())}
        target.write_text(json.dumps(payload, indent=2))
        members[str((D / path.name).relative_to(R))] = target
    with zipfile.ZipFile(stage / archive.name, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, source in sorted(members.items()):
            z.write(source, arcname=name)
    published = []
    try:
        for path in outputs:
            os.link(stage / path.name, path)
            published.append(path)
    except BaseException:
        for path in reversed(published):
            path.unlink()
        raise
print(json.dumps({'archive':str(archive),'file_count':len(members),'bytes':archive.stat().st_size}))
