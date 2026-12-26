"""Read-only historical panels on each native candidate, with verified inputs."""
import gzip,hashlib,json,os,pathlib,shutil,subprocess,sys
root=pathlib.Path(sys.argv[1]).resolve();kind=sys.argv[2]
setup='authentic-raw-setup' if kind=='raw' else 'authentic-edge-setup-corrected'
main='authentic-raw' if kind=='raw' else 'authentic-edge-corrected'
cases={
 'grounded':root/'evidence'/setup/'grounded.json',
 'negative':root/'evidence'/main/'run-0-D/checkpoint-100-after-other-context.json.gz',
 'separate':root/'evidence'/('boundary-'+kind)/'separate/candidate.json.gz',
 'unbound':root/'evidence'/('boundary-'+kind)/'separate-unbound/candidate.json.gz',
}
support=root/'horizon/research/dcct/measure.py'
for name,src in cases.items():
 out=root/'evidence/retention'/kind/name;out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():continue
 checkpoint=src
 if src.suffix=='.gz':
  checkpoint=out/'input.json'
  with gzip.open(src,'rb') as a,checkpoint.open('wb') as b:shutil.copyfileobj(a,b)
  assert 'brain' in json.loads(checkpoint.read_text())
 env=os.environ.copy();env.update(P2_RETENTION=str(checkpoint),P2_NATIVE_OUT=str(out),DC_FIX=str(root/'recovered/check/fixtures'),TEMPORAL='0',JOINT='1',GOMAXPROCS='1')
 args=[sys.executable,str(support),str(out/'run'),str(root/'evidence/runtime-resume.test'),'-test.v','-test.run','^TestUNCAAuthenticRetention$','-test.timeout','15m']
 subprocess.run(args,cwd=root/'horizon/services/ai/runtime',env=env,check=True)
 (out/'complete.json').write_text(json.dumps(dict(source=str(src),source_sha256=hashlib.file_digest(src.open('rb'),'sha256').hexdigest(),kind=kind,condition=name)))
 if checkpoint!=src:checkpoint.unlink()
 print('retention completed',kind,name,flush=True)
