"""Matched real-clock/other-context retention controls on existing candidates."""
import gzip,json,os,pathlib,shutil,subprocess,sys
root=pathlib.Path(sys.argv[1]).resolve();kind=sys.argv[2]
setup='authentic-raw-setup' if kind=='raw' else 'authentic-edge-setup-corrected'
support=root/'horizon/research/dcct/measure.py';binary=root/'evidence/runtime-final.test'
for condition in ['ordinary','separate','separate-unbound']:
 src=root/'evidence'/('boundary-'+kind)/condition/'candidate.json.gz'
 out=root/'evidence'/('delayed-'+kind)/condition;out.mkdir(parents=True,exist_ok=True)
 checkpoint=out/'input.json'
 with gzip.open(src,'rb') as a,checkpoint.open('wb') as b:shutil.copyfileobj(a,b)
 env=os.environ.copy();env.update(P2_RETENTION=str(checkpoint),P2_GROUNDED=str(root/'evidence'/setup/'grounded.json'),P2_PORTS=str(root/'evidence'/setup/'ports.json'),P2_NATIVE_OUT=str(out),DC_FIX=str(root/'recovered/check/fixtures'),TEMPORAL='0',JOINT='1',GOMAXPROCS='1')
 subprocess.run([sys.executable,str(support),str(out/'advance'),str(binary),'-test.v','-test.run','^TestUNCADelayedContext$','-test.timeout','5m'],cwd=root/'horizon/services/ai/runtime',env=env,check=True)
 checkpoint.unlink()
 with gzip.open(out/'candidate.json.gz','rb') as a,checkpoint.open('wb') as b:shutil.copyfileobj(a,b)
 env['P2_RETENTION']=str(checkpoint)
 subprocess.run([sys.executable,str(support),str(out/'retention'),str(binary),'-test.v','-test.run','^TestUNCAAuthenticRetention$','-test.timeout','15m'],cwd=root/'horizon/services/ai/runtime',env=env,check=True)
 checkpoint.unlink();(out/'complete.json').write_text(json.dumps(dict(condition=condition,kind=kind,actual_runtime_time_advanced=True)))
 print('delayed retention completed',kind,condition,flush=True)
