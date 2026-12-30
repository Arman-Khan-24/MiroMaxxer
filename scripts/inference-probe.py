#!/usr/bin/env python3
import subprocess,time,resource,json,os,threading
from pathlib import Path
root=Path('/home/aakaa/Projects/micromaxxer-v0.1');out=root/'results'
cmd=['/home/aakaa/opt/local-9b/runtime/llama-b13759/llama-cli','-m','/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf','-c','128','-n','32','-t','1','-tb','1','-ngl','0','-b','16','-ub','16','--fit','off','--load-mode','mmap','--no-repack','--no-warmup','--cache-ram','0','--single-turn','--reasoning','off','-p','Reply with one short sentence: what is two plus two?']
# Refuse unbounded standalone execution or competing llama model processes.
cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
limit=(cg/'memory.max').read_text().strip()
if limit=='max' or int(limit)>1610612736 or (cg/'memory.swap.max').read_text().strip()!='0':
 raise SystemExit('Run inside a <=1536 MiB memory cgroup with swap disabled')
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  name=(proc/'comm').read_text().strip()
  if name in ('llama-server','llama-cli','ollama'):raise SystemExit('Another model backend is running')
 except (FileNotFoundError,PermissionError):pass
available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
if available<2000*1024:raise SystemExit('Need 2000 MiB available including desktop reserve')
start=time.monotonic();samples=[];events=[]
with (out/'inference.stdout').open('wb') as stdout,(out/'inference.stderr').open('wb') as stderr:
 p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=stderr)
 def drain():
  while True:
   b=os.read(p.stdout.fileno(),4096)
   if not b:break
   stdout.write(b);stdout.flush();events.append({'seconds':time.monotonic()-start,'bytes':len(b)})
 t=threading.Thread(target=drain);t.start()
 reason=None
 while p.poll() is None:
  try:
   mem=Path('/proc/meminfo').read_text();avail=int(next(l.split()[1] for l in mem.splitlines() if l.startswith('MemAvailable:')))
   samples.append({'seconds':time.monotonic()-start,'available_kib':avail,'status':Path(f'/proc/{p.pid}/status').read_text(),'io':Path(f'/proc/{p.pid}/io').read_text()})
   if avail<450*1024 or time.monotonic()-start>180:reason='memory reserve or time limit';p.terminate();break
  except FileNotFoundError:break
  time.sleep(1)
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired:p.kill();p.wait()
 t.join();u=resource.getrusage(resource.RUSAGE_CHILDREN)
 cg=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::')[1].lstrip('/')
 stats={f:(cg/f).read_text() for f in ['memory.peak','memory.events','memory.max','memory.swap.max']}
 (out/'inference-metrics.json').write_text(json.dumps(dict(command=cmd,exit=p.returncode,stop_reason=reason,wall_seconds=time.monotonic()-start,peak_rss_kib=u.ru_maxrss,cpu_seconds=u.ru_utime+u.ru_stime,stdout_events=events,samples=samples,cgroup=stats),indent=2))
