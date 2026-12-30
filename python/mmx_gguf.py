#!/usr/bin/env python3
"""Bounded GGUF v2/v3 metadata parser. Never maps tensor payloads."""
import os, struct, math, json, sys, stat
TYPES={0:('F32',1,4),1:('F16',1,2),2:('Q4_0',32,18),3:('Q4_1',32,20),6:('Q5_0',32,22),7:('Q5_1',32,24),8:('Q8_0',32,34),10:('Q2_K',256,84),11:('Q3_K',256,110),12:('Q4_K',256,144),13:('Q5_K',256,176),14:('Q6_K',256,210),15:('Q8_K',256,292),16:('IQ2_XXS',256,66),20:('IQ4_NL',32,18),30:('BF16',1,2)}
class GGUF:
 def __init__(self,path):
  self.path=os.fspath(path);self.fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC);self.pos=0
  try:
   st=os.fstat(self.fd)
   if not stat.S_ISREG(st.st_mode): raise ValueError('regular file required')
   self.size=st.st_size
   if self.read(4)!=b'GGUF': raise ValueError('little-endian GGUF required')
   self.version=self.num('I')
   if self.version not in (2,3): raise ValueError('unsupported version')
   nt,nm=self.num('Q'),self.num('Q')
   if nt>20000 or nm>10000: raise ValueError('metadata count budget exceeded')
   self.metadata={}
   for _ in range(nm):
    k=self.string()
    if k in self.metadata: raise ValueError('duplicate metadata')
    self.metadata[k]=self.value(self.num('I'))
   self.tensors=[];names=set()
   for _ in range(nt):
    name=self.string();nd=self.num('I')
    if name in names or not 1<=nd<=4: raise ValueError('duplicate tensor or dimensions')
    names.add(name);dims=[self.num('Q') for _ in range(nd)];typ=self.num('I');off=self.num('Q')
    if typ not in TYPES: raise ValueError(f'unsupported tensor type {typ}: refusing unvalidated ranges')
    tn,block,sz=TYPES[typ];n=math.prod(dims)
    if not all(dims) or n>2**60 or dims[0]%block: raise ValueError('invalid tensor shape')
    self.tensors.append(dict(name=name,dims=dims,type=typ,type_name=tn,offset=off,bytes=n//block*sz,parameters=n))
   alignment=self.metadata.get('general.alignment',32)
   if not isinstance(alignment,int) or alignment<1 or alignment>65536 or alignment&(alignment-1): raise ValueError('invalid alignment')
   self.data_offset=(self.pos+alignment-1)//alignment*alignment
   end=self.data_offset
   for t in sorted(self.tensors,key=lambda t:t['offset']):
    t['absolute']=self.data_offset+t['offset']
    if t['offset']%alignment or t['absolute']<end or t['bytes']>self.size-t['absolute']: raise ValueError('overlapping, misaligned or truncated tensor')
    end=t['absolute']+t['bytes']
  except BaseException:
   self.close();raise
 def close(self):
  if self.fd>=0: os.close(self.fd);self.fd=-1
 def __enter__(self):return self
 def __exit__(self,*args):self.close()
 def read(self,n):
  if n<0 or n>1048576 or self.pos+n>min(self.size,64*1024*1024):raise ValueError('metadata range/budget exceeded')
  chunks=bytearray()
  while len(chunks)<n:
   try:b=os.pread(self.fd,n-len(chunks),self.pos+len(chunks))
   except InterruptedError:continue
   if not b:raise ValueError('truncated metadata')
   chunks.extend(b)
  self.pos+=n;return bytes(chunks)
 def num(self,fmt):return struct.unpack('<'+fmt,self.read(struct.calcsize(fmt)))[0]
 def string(self,keep=True):
  n=self.num('Q')
  if n>1048576:raise ValueError('string budget exceeded')
  b=self.read(n);return b.decode('utf8') if keep else None
 def value(self,t,depth=0,keep=True):
  fmts={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
  if t in fmts:return self.num(fmts[t])
  if t==8:return self.string(keep)
  if t!=9 or depth:raise ValueError('invalid metadata type/nested array')
  subtype,n=self.num('I'),self.num('Q')
  if n>2000000 or subtype==9:raise ValueError('array budget/type invalid')
  for _ in range(n):self.value(subtype,1,False)
  return {'array_type':subtype,'count':n}
 def summary(self):return dict(path=self.path,size=self.size,version=self.version,data_offset=self.data_offset,metadata=self.metadata,parameters=sum(t['parameters'] for t in self.tensors),tensors=self.tensors)
if __name__=='__main__':
 try:
  with GGUF(sys.argv[1]) as model:print(json.dumps(model.summary(),indent=2))
 except (OSError,ValueError,IndexError) as e:print(f'error: {e}',file=sys.stderr);sys.exit(1)
