"""Restore a pinned Git bundle together with its original history boundary."""
import pathlib,shutil,subprocess,sys

def restore(bundle,boundary,target,revision=None):
 bundle=pathlib.Path(bundle).resolve();boundary=pathlib.Path(boundary).resolve();target=pathlib.Path(target).resolve()
 assert not target.exists(),'source target must be new'
 subprocess.run(['git','init','--quiet',str(target)],check=True)
 if boundary.is_file() and boundary.stat().st_size:shutil.copyfile(boundary,target/'.git/shallow')
 refs=subprocess.check_output(['git','bundle','unbundle',str(bundle)],cwd=target,text=True)
 head=None
 for line in refs.splitlines():
  sha,ref=line.split(' ',1)
  if ref=='HEAD':head=sha
  elif ref.startswith('refs/'):subprocess.run(['git','update-ref',ref,sha],cwd=target,check=True)
 revision=revision or head;assert revision,'bundle has no selected revision'
 subprocess.run(['git','checkout','--quiet','--detach',revision],cwd=target,check=True)
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=target,text=True).strip()==revision
 subprocess.run(['git','fsck','--full'],cwd=target,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 return revision

if __name__=='__main__':print(restore(*sys.argv[1:]),flush=True)
