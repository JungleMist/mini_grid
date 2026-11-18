"""Create a local review archive with an allowlist and SHA256 inventory."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'delivery/20261104'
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
(D/'source_state.json').write_text(json.dumps(state,indent=2));add(Path('delivery/20261104/source_state.json'))
manifest={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(D/'SHA256SUMS.json').write_text(json.dumps(manifest,indent=2));add(Path('delivery/20261104/SHA256SUMS.json'))
archive=D/'MiniGrid_Course_Review_20261104.zip'
with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(files):z.write(p,arcname=p.relative_to(R))
print(json.dumps({'archive':str(archive),'file_count':len(files),'bytes':archive.stat().st_size}))
