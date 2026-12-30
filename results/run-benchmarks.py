import os, subprocess, time, json, re, tempfile
from pathlib import Path
root=Path.cwd(); cache=Path.home()/'.cache/micromaxxer';cache.mkdir(exist_ok=True,parents=True)
path=cache/('bench-'+str(time.time_ns())+'.bin')
with open('results/input.log','w') as f: subprocess.run(['bash','scripts/make-test-file.sh',str(path),'130'],stdout=f,stderr=subprocess.STDOUT,check=True)
rows=[]
def temp():
 s=subprocess.check_output(['sensors'],text=True)
 m=re.search(r'Package id 0:\s+\+([\d.]+)',s)
 return float(m[1]) if m else None
for i,(b,w,p) in enumerate([(4,1,1),(4,2,1),(4,4,1),(4,1,4),(4,2,4),(4,4,4),(4,2,1),(8,2,1),(16,2,1),(4,1,1),(4,2,1),(4,1,1),(4,2,1)]):
 before=temp();start=time.monotonic();log=root/f'results/run-{i+1:02}.log'
 pid=os.fork()
 if pid==0:
  fd=os.open(log,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600);os.dup2(fd,1);os.dup2(fd,2)
  os.execv(str(root/'build-codex/mmx-streambench'),['mmx-streambench',str(path),str(b),str(w),str(p)])
 _,status,usage=os.wait4(pid,0);wall=time.monotonic()-start
 s=log.read_text();row=dict(run=i+1,block=b,workers=w,passes=p,status=status,rss_kib=usage.ru_maxrss,cpu_seconds=usage.ru_utime+usage.ru_stime,wall=wall,temp_before=before,temp_after=temp())
 for key,pattern,cast in [('read',r'Bytes read: (\d+)',int),('processed',r'Bytes processed: (\d+)',int),('elapsed',r'Elapsed: ([\d.]+)',float),('throughput',r'throughput: ([\d.]+)',float),('checksum',r'Checksum: (0x\w+)',str),('buffers',r'buffer memory: (\d+)',int)]:
  m=re.search(pattern,s);row[key]=cast(m[1]) if m else None
 rows.append(row);Path('results/measurements.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
 assert status==0 and row['read']==row['processed']==130*1024*1024
for r in rows:
 assert r['checksum']!='0x0'
 assert len({x['checksum'] for x in rows if (x['block'],x['passes'])==(r['block'],r['passes'])})==1
path.unlink();Path('results/cleanup.txt').write_text(f'Validated all runs; removed only {path}\n')
