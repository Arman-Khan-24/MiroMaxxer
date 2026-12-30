import sys,json,ctypes as c,math,resource,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from mmx_gguf import GGUF,TYPES
from tensor_reader import TensorReader,GGMLDecoder
root=Path(__file__).resolve().parents[1];decoder=GGMLDecoder('/home/aakaa/opt/local-9b/runtime/llama-b13759/libggml-base.so.1.3.0');rows=[]
model='/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf'
with GGUF(model) as g,TensorReader(model) as reader:
 t=next(t for t in g.tensors if t['name']=='blk.0.attn_gate.weight');start=time.monotonic();count=sum(len(chunk) for chunk in reader.chunks(t));assert count==t['bytes']
 rows.append(dict(test='full tensor streamed through native reader',tensor=t['name'],bytes=count,seconds=time.monotonic()-start))
 for typ in (2,3,14):
  t=next(t for t in g.tensors if t['type']==typ and len(t['dims'])==2);cols=t['dims'][0];_,block,size=TYPES[typ];raw=reader.read(t['absolute'],cols//block*size);ref=decoder.decode(typ,raw,cols,reader.budget);assert all(math.isfinite(x) for x in ref)
  x=[((i%13)-6)/8 for i in range(cols)];dot=sum(float(ref[i])*x[i] for i in range(cols));result=dict(type=TYPES[typ][0],tensor=t['name'],row_dot=dot,finite=True)
  if typ==2:
   native=(c.c_float*cols)();reader.lib.mmx_decode.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_size_t];assert reader.lib.mmx_decode(typ,raw,native,cols)==0;assert list(native)==list(ref)
   xv=(c.c_float*cols)(*x);y=(c.c_float*1)();reader.lib.mmx_matvec.argtypes=[c.c_void_p,c.c_uint64,c.c_int,c.c_size_t,c.c_size_t,c.c_void_p,c.c_void_p]
   assert reader.lib.mmx_matvec(reader.handle,t['absolute'],typ,cols,1,xv,y)==0;assert abs(y[0]-dot)<=1e-5*max(1,abs(dot));result['native_reference_max_error']=max(abs(a-b) for a,b in zip(native,ref));result['native_matvec']=y[0]
  rows.append(result)
(root/'results/real-tensor-validation.json').write_text(json.dumps(dict(results=rows,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
print(rows)
