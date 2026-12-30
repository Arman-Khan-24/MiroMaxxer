import sys,ctypes as c,struct,tempfile,unittest,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from mmx_gguf import GGUF
lib=c.CDLL(sys.argv.pop(1));lib.mmx_reader_open.argtypes=[c.c_char_p,c.c_size_t];lib.mmx_reader_open.restype=c.c_void_p
lib.mmx_reader_close.argtypes=[c.c_void_p];lib.mmx_reader_cancel.argtypes=[c.c_void_p]
lib.mmx_reader_read.argtypes=[c.c_void_p,c.c_uint64,c.c_void_p,c.c_size_t]
lib.mmx_decode.argtypes=[c.c_int,c.c_void_p,c.c_void_p,c.c_size_t]
lib.mmx_matvec.argtypes=[c.c_void_p,c.c_uint64,c.c_int,c.c_size_t,c.c_size_t,c.c_void_p,c.c_void_p]
def string(s):return struct.pack('<Q',len(s))+s
class Tests(unittest.TestCase):
 def test_parser(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'f';h=b'GGUF'+struct.pack('<IQQ',3,1,0)+string(b'w')+struct.pack('<IQQIQ',2,32,1,2,0);h+=b'\0'*((-len(h))%32);payload=struct.pack('<e',1)+bytes(range(16));p.write_bytes(h+payload)
   with GGUF(p) as g:self.assertEqual(g.tensors[0]['bytes'],18)
   for data in [b'BAD!',h+payload[:-1],b'GGUF'+struct.pack('<IQQ',9,0,0),b'GGUF'+struct.pack('<IQQ',3,999999,0)]:
    p.write_bytes(data)
    with self.assertRaises(ValueError):GGUF(p)
 def test_reader(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'f';p.write_bytes(bytes(range(100)));r=lib.mmx_reader_open(str(p).encode(),32);self.assertTrue(r)
   try:
    b=c.create_string_buffer(32);self.assertEqual(lib.mmx_reader_read(r,90,b,10),0);self.assertEqual(b.raw[:10],bytes(range(90,100)))
    self.assertNotEqual(lib.mmx_reader_read(r,90,b,11),0);self.assertNotEqual(lib.mmx_reader_read(r,0,b,33),0)
    lib.mmx_reader_cancel(r);self.assertNotEqual(lib.mmx_reader_read(r,0,b,1),0)
   finally:lib.mmx_reader_close(r)
 def test_q4_reference(self):
  ref=c.CDLL('/home/aakaa/opt/local-9b/runtime/llama-b13759/libggml-base.so.1.3.0');ref.dequantize_row_q4_0.argtypes=[c.c_void_p,c.c_void_p,c.c_int64]
  for scale in [0,0.25,-2,0.00001]:
   raw=struct.pack('<e',scale)+random.Random(32).randbytes(16);a=(c.c_float*32)();b=(c.c_float*32)()
   self.assertEqual(lib.mmx_decode(2,raw,a,32),0);ref.dequantize_row_q4_0(raw,b,32);self.assertEqual(list(a),list(b))
 def test_matvec(self):
  with tempfile.TemporaryDirectory() as d:
   for typ,raw,cols,expected in [(0,struct.pack('<4f',1,2,3,4),2,[3,7]),(2,struct.pack('<e',1)+bytes([0x99]*16),32,[32])]:
    p=Path(d)/'m';p.write_bytes(raw);r=lib.mmx_reader_open(str(p).encode(),4096)
    try:
     x=(c.c_float*cols)(*([1]*cols));y=(c.c_float*len(expected))();self.assertEqual(lib.mmx_matvec(r,0,typ,cols,len(expected),x,y),0);self.assertEqual(list(y),expected)
    finally:lib.mmx_reader_close(r)
unittest.main()
