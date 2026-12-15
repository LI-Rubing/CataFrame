"""Reuse the existing parallel-range transfer of the official HOPE S3 archive."""
import concurrent.futures, json, math, subprocess, time, zipfile
from pathlib import Path
from hope.lmutils.center_apis import CenterApis
root=Path(__file__).resolve().parent
info=CenterApis.task_info(12691)
url='https://s3plus-bj02.sankuai.com/model-repo/'+info['localRepoUrl']
base=root/'clip_transfer';base.mkdir(exist_ok=True)
head=subprocess.check_output(['curl','-sSI','--fail','--max-time','30',url],text=True)
total=int(next(l.split(':',1)[1].strip() for l in head.splitlines() if l.lower().startswith('content-length:')))
count=32;chunk=math.ceil(total/count)
def fetch(i):
 start=i*chunk;end=min((i+1)*chunk,total)-1;expected=end-start+1;p=base/f'part{i:02d}'
 for attempt in range(8):
  have=p.stat().st_size if p.exists() else 0
  if have==expected:return p
  if have>expected:raise RuntimeError('oversized range')
  with p.open('ab') as f:
   r=subprocess.run(['curl','-sS','--fail','--retry','2','--connect-timeout','15','--speed-time','30','--speed-limit','10240','-r',f'{start+have}-{end}',url],stdout=f,stderr=subprocess.PIPE)
  print('RANGE',i,p.stat().st_size,expected,flush=True)
  if r.returncode==0 and p.stat().st_size==expected:return p
 raise RuntimeError('failed range '+str(i))
print('HOPE_ARCHIVE',total,'bytes',flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=count) as ex:parts=list(ex.map(fetch,range(count)))
archive=base/'clip.zip'
with archive.open('wb') as out:
 for p in parts:
  with p.open('rb') as f:
   while block:=f.read(8*1024**2):out.write(block)
assert archive.stat().st_size==total
outdir=root/'hope_clip_base32';outdir.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 z.extractall(outdir)
configs=list(outdir.rglob('config.json'));assert len(configs)==1,configs
mark=root/'events/clip_base32_DOWNLOAD_READY.json';tmp=mark.with_suffix('.fast.tmp')
tmp.write_text(json.dumps(dict(task_id=12691,path=str(configs[0].parent),time=time.time(),zip_crc_verified=True,transfer='existing parallel HOPE S3 archive ranges')));tmp.replace(mark)
print('CLIP_READY',configs[0].parent,flush=True)
