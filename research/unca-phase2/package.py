"""Stream native JSON checkpoints into a deduplicated research backup.

Usage: python package.py WORKSPACE | zstd -T2 -6 --long=29 -o package.tar.zst
No complete uncompressed checkpoint tree is materialized on disk.
"""
import gzip,hashlib,io,json,pathlib,struct,sys,tarfile
root=pathlib.Path(sys.argv[1]).resolve();entries=[]
def add(name,src,decompress=False):entries.append((name,src,decompress))
delivery=root/'delivery'
for p in sorted(delivery.rglob('*')):
 if p.is_file():add(str(p.relative_to(delivery)),p)
add('inputs/raw-calibration.json',root/'recovered/check/restore/inputs/raw-calibration.json')
add('inputs/edge-calibration.json',root/'recovered/check/restore/inputs/edge-calibration.json')
for p in sorted((root/'recovered/check/fixtures').rglob('*')):
 if p.is_file():add('fixtures/'+str(p.relative_to(root/'recovered/check/fixtures')),p)
add('tooling/go1.22.12.linux-amd64.tar.gz',root/'recovered/tooling/go1.22.12.linux-amd64.tar.gz')
for p in sorted((root/'evidence').rglob('*')):
 if not p.is_file() or p.is_symlink():continue
 if p.name in {'unca-phase2-stage1.bundle','unca-phase2-stage2.bundle','input.json'}:continue
 if p.name.startswith('.horizon-restore-') or p.name.endswith('.partial'):continue
 name=str(p.relative_to(root));decompress=p.name.endswith('.json.gz')
 if decompress:name=name[:-3]
 add(name,p,decompress)
assert len({x[0] for x in entries})==len(entries),'duplicate archive path'
class Reader:
 def __init__(self,f):self.f=f;self.h=hashlib.sha256();self.count=0
 def read(self,n=-1):
  b=self.f.read(n);self.h.update(b);self.count+=len(b);return b
manifest=[];ledger=[]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for name,src,decompress in entries:
  size=src.stat().st_size
  if decompress:
   with src.open('rb') as f:f.seek(-4,2);size=struct.unpack('<I',f.read(4))[0]
  info=tarfile.TarInfo(name);info.size=size;info.mode=src.stat().st_mode&0o777;info.mtime=int(src.stat().st_mtime)
  with (gzip.open(src,'rb') if decompress else src.open('rb')) as f:
   reader=Reader(f);archive.addfile(info,reader);assert not reader.read(1),'incorrect uncompressed size'
   assert reader.count==size
  digest=reader.h.hexdigest();manifest.append(f'{digest}  {name}\n')
  ledger.append(dict(path=name,sha256=digest,bytes=size,workspace_source=str(src.relative_to(root)),lossless_gzip_expanded=decompress))
 index=json.dumps(dict(files=ledger,native_checkpoint_format='unchanged JSON',prior_archive_sha256='98263d70ef20005df9ac8b7a70140375bc4896f901f753e1fe247f725447abad'),indent=2).encode()
 info=tarfile.TarInfo('PACKAGE_INDEX.json');info.size=len(index);info.mode=0o600;archive.addfile(info,io.BytesIO(index));manifest.append(f'{hashlib.sha256(index).hexdigest()}  PACKAGE_INDEX.json\n')
 data=''.join(manifest).encode();info=tarfile.TarInfo('SHA256SUMS');info.size=len(data);info.mode=0o600;archive.addfile(info,io.BytesIO(data))
print(json.dumps(dict(files=len(ledger),uncompressed_bytes=sum(x['bytes'] for x in ledger))),file=sys.stderr,flush=True)
