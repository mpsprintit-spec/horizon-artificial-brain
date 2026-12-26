"""Archive native JSON checkpoints without changing their serialized structure."""
import concurrent.futures,gzip,hashlib,json,os,pathlib,re,shutil,sys
root=pathlib.Path(sys.argv[1]).resolve()
paths=sorted(p for p in root.glob('authentic*/run-*/checkpoint-*.json') if re.fullmatch(r'checkpoint-\d+-(?:immediate|24h|after-other-context)\.json',p.name))
def run(p):
 original=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(); size=p.stat().st_size
 target=p.with_suffix(p.suffix+'.gz'); tmp=target.with_suffix(target.suffix+'.partial')
 with p.open('rb') as a,gzip.open(tmp,'wb',compresslevel=1) as b: shutil.copyfileobj(a,b)
 with gzip.open(tmp,'rb') as a: restored=hashlib.file_digest(a,'sha256').hexdigest()
 assert restored==original
 os.replace(tmp,target);p.unlink()
 return dict(path=str(p.relative_to(root)),sha256=original,bytes=size,gzip_path=str(target.relative_to(root)),gzip_bytes=target.stat().st_size)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: rows=list(pool.map(run,paths))
(root/'checkpoint-compression.json').write_text(json.dumps(rows,indent=2))
for p in root.glob('authentic*/run-*/.horizon-restore-*.tmp'):p.unlink()
print(json.dumps(dict(files=len(rows),original_bytes=sum(x['bytes'] for x in rows),archived_bytes=sum(x['gzip_bytes'] for x in rows))),flush=True)
