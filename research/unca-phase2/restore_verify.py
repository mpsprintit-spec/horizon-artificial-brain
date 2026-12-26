"""Verify every archived byte and restore only the required validation subset.

Usage: python restore_verify.py PACKAGE.tar.zst NEW_TARGET
"""
import hashlib,json,math,os,pathlib,subprocess,sys,tarfile,time
from restore_source import restore
archive=pathlib.Path(sys.argv[1]).resolve();target=pathlib.Path(sys.argv[2]).resolve()
assert not target.exists(),'use a new isolated target';target.mkdir(parents=True)
started=time.monotonic();selected={'FINAL_REVISION','source/research.bundle','source/shallow','tooling/go1.22.12.linux-amd64.tar.gz'}
for kind in ['raw','edge']:
 selected.add(f'evidence/delayed-{kind}/separate/candidate.json')
 for name in ['readers.json','integrated.json','one-cycle.json','ae.json']:
  selected.add(f'evidence/delayed-{kind}/separate/{name}')
digests={};expected=None;file_count=0
proc=subprocess.Popen(['zstd','-dc','--long=29',str(archive)],stdout=subprocess.PIPE)
with tarfile.open(fileobj=proc.stdout,mode='r|') as tf:
 for member in tf:
  assert member.isfile(),'unexpected archive entry'
  name=member.name;parts=pathlib.PurePosixPath(name)
  assert not parts.is_absolute() and '..' not in parts.parts,'unsafe archive path'
  stream=tf.extractfile(member)
  if name=='SHA256SUMS':expected=stream.read().decode();continue
  retain=name in selected or name.startswith('fixtures/')
  dst=target/name
  if retain:dst.parent.mkdir(parents=True,exist_ok=True);out=dst.open('wb')
  h=hashlib.sha256()
  try:
   while True:
    b=stream.read(1024*1024)
    if not b:break
    h.update(b)
    if retain:out.write(b)
  finally:
   if retain:out.close();os.chmod(dst,member.mode)
  digests[name]=h.hexdigest();file_count+=1
assert proc.wait()==0,'archive decompression failed'
assert expected is not None
reference=dict((name,digest) for digest,name in (line.split('  ',1) for line in expected.splitlines()))
assert reference==digests,'full-package manifest mismatch'
assert all((target/name).is_file() for name in selected),'missing recovery input'
tool_archive=target/'tooling/go1.22.12.linux-amd64.tar.gz'
assert hashlib.file_digest(tool_archive.open('rb'),'sha256').hexdigest()=='4fa4f869b0f7fc6bb1eb2660e74657fbf04cdd290b5aef905585c86051b34d43'
with tarfile.open(tool_archive) as f:f.extractall(target/'tooling',filter='data')
repo=target/'horizon';revision=(target/'FINAL_REVISION').read_text().strip();restore(target/'source/research.bundle',target/'source/shallow',repo,revision)
env=os.environ.copy();env.update(PATH=str(target/'tooling/go/bin')+':'+env['PATH'],TEMPORAL='0',JOINT='1',GOMAXPROCS='1')
out=target/'rechecked';out.mkdir();env.update(P2_OUT=str(out/'circuit'),DC_OUT=str(out/'circuit'),CPS_LAB_OUT=str(out/'circuit'));(out/'circuit').mkdir()
with (out/'activation.log').open('w') as log:
 subprocess.run(['go','test','./services/ai/activation','-run','^Test(DCControlled|CPSJointNative|DCAutomaticConvergence|UNCAPhase2InformationAudit|UNCAPhase2SignalProjectionCollision)$','-count=1','-v'],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
binary=out/'runtime.test'
subprocess.run(['go','test','-c','-vet=off','-tags',tags,'./services/ai/runtime','-o',str(binary)],cwd=repo,env=env,check=True)
def compare(a,b,path=''):
 if isinstance(a,bool) or isinstance(b,bool):assert a is b,path
 elif isinstance(a,(float,int)) and isinstance(b,(float,int)):assert math.isclose(a,b,rel_tol=0,abs_tol=1e-10),(path,a,b)
 elif isinstance(a,dict):
  assert isinstance(b,dict) and a.keys()==b.keys(),path
  for k in a:compare(a[k],b[k],path+'/'+str(k))
 elif isinstance(a,list):
  assert isinstance(b,list) and len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+'/'+str(i))
 else:assert a==b,(path,a,b)
for kind in ['raw','edge']:
 result=out/kind;result.mkdir();env.update(P2_RETENTION=str(target/f'evidence/delayed-{kind}/separate/candidate.json'),P2_NATIVE_OUT=str(result),DC_FIX=str(target/'fixtures'))
 with (result/'run.log').open('w') as log:
  subprocess.run([str(binary),'-test.v','-test.run','^TestUNCAAuthenticRetention$','-test.timeout','15m'],cwd=repo/'services/ai/runtime',env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 for name in ['readers.json','integrated.json','one-cycle.json','ae.json']:
  compare(json.loads((target/f'evidence/delayed-{kind}/separate'/name).read_text()),json.loads((result/name).read_text()),kind+'/'+name)
summary=dict(verified_files=file_count,source_revision=revision,restored_candidates=['raw/separate/after-25h-and-other-context','edge/separate/after-25h-and-other-context'],historical_metric_files_matched=8,float_tolerance=1e-10,wall_seconds=time.monotonic()-started,status='passed')
(target/'restore-verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
