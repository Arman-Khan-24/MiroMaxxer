"""MicroMaxxer native reader and optional local ggml decoder adapter.
One bounded row at a time; iterator output must be consumed, not collected.
"""
import ctypes as c
from pathlib import Path
from mmx_gguf import TYPES
ROOT=Path(__file__).resolve().parents[1]
class TensorReader:
 def __init__(self,path,budget=1048576,library=None):
  self.lib=c.CDLL(str(library or ROOT/'build-codex/libmmx-tensor.so'))
  self.lib.mmx_reader_open.argtypes=[c.c_char_p,c.c_size_t];self.lib.mmx_reader_open.restype=c.c_void_p
  self.lib.mmx_reader_close.argtypes=[c.c_void_p];self.lib.mmx_reader_cancel.argtypes=[c.c_void_p]
  self.lib.mmx_reader_read.argtypes=[c.c_void_p,c.c_uint64,c.c_void_p,c.c_size_t]
  self.handle=self.lib.mmx_reader_open(str(path).encode(),budget);self.budget=budget
  if not self.handle:raise ValueError('cannot open reader/budget')
 def __enter__(self):return self
 def __exit__(self,*a):self.close()
 def close(self):
  if self.handle:self.lib.mmx_reader_close(self.handle);self.handle=None
 def cancel(self):self.lib.mmx_reader_cancel(self.handle)
 def read(self,offset,size):
  if size<0 or size>self.budget:raise ValueError('read exceeds budget')
  data=c.create_string_buffer(size)
  if self.lib.mmx_reader_read(self.handle,offset,data,size):raise OSError('read failed/cancelled/out of range')
  return data
 def chunks(self,tensor):
  for pos in range(0,tensor['bytes'],self.budget):
   yield self.read(tensor['absolute']+pos,min(self.budget,tensor['bytes']-pos))
class GGMLDecoder:
 """Third-party scalar decoders; no transformer graph or model allocation."""
 SYMBOLS={2:'q4_0',3:'q4_1',10:'q2_K',12:'q4_K',13:'q5_K',14:'q6_K',16:'iq2_xxs'}
 def __init__(self,library):self.lib=c.CDLL(str(library))
 def decode(self,typ,raw,n,budget):
  if n<=0 or n*4+len(raw)>budget or typ not in self.SYMBOLS:raise ValueError('unsupported type/workspace')
  _,block,size=TYPES[typ]
  if n%block or len(raw)!=n//block*size:raise ValueError('invalid quantized row')
  fn=getattr(self.lib,'dequantize_row_'+self.SYMBOLS[typ]);fn.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
  out=(c.c_float*n)();fn(raw,out,n);return out
 def matvec_rows(self,reader,tensor,x):
  cols=tensor['dims'][0]
  if len(tensor['dims'])!=2 or len(x)!=cols:raise ValueError('2D matrix and matching vector required')
  _,block,size=TYPES[tensor['type']];rowbytes=cols//block*size
  if rowbytes+cols*4>reader.budget:raise ValueError('row exceeds workspace budget')
  for row in range(tensor['dims'][1]):
   raw=reader.read(tensor['absolute']+row*rowbytes,rowbytes)
   y=self.decode(tensor['type'],raw,cols,reader.budget)
   yield sum(float(y[i])*x[i] for i in range(cols))
