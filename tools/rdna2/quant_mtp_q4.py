# quant_mtp_q4.py src_mtp_dir dst_dir [libggml-base.so] : MTP draft-layer experts Q8_0 -> IQ4_XS gate/up + Q4_K down
# (same formats as the main IQ4_XS experts; -390 MiB of VRAM -> more expert-cache slots, same draft acceptance)
import sys,os,shutil,ctypes,numpy as np
src,dst=sys.argv[1],sys.argv[2]; os.makedirs(dst,exist_ok=True)
for f in ("dense.bin","dense.txt"): shutil.copy(os.path.join(src,f),os.path.join(dst,f))
meta=dict(l.split() for l in open(os.path.join(src,"experts.txt")) if l.strip())
assert meta["gu_type"]=="8" and meta["d_type"]=="8"
NE,E,F=int(meta["n_expert"]),int(meta["n_embd"]),int(meta["n_ff"]); B=int(meta["blob_bytes"])
lib=os.environ.get("GGML_BASE_LIB") or (sys.argv[3] if len(sys.argv)>3 else None)
if not lib: sys.exit("set GGML_BASE_LIB=/path/to/libggml-base.so (any recent llama.cpp build) or pass it as 3rd argument")
g=ctypes.CDLL(lib)
g.ggml_quantize_chunk.restype=ctypes.c_size_t
g.ggml_quantize_chunk.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int64,ctypes.c_int64,ctypes.c_void_p]
IQ4_XS,Q4_K=23,12
for t in (IQ4_XS,Q4_K): g.ggml_quantize_init(t)
def deq8(buf,rows,cols):
    a=np.frombuffer(buf,dtype=np.uint8).reshape(rows,cols//32,34)
    d=a[:,:,:2].copy().view(np.float16).astype(np.float32)
    q=a[:,:,2:].view(np.int8).astype(np.float32)
    return np.ascontiguousarray((q*d).reshape(rows,cols))
def quant(x,t,rowbytes):
    rows,cols=x.shape; out=np.zeros(rows*rowbytes,dtype=np.uint8)
    n=g.ggml_quantize_chunk(t,x.ctypes.data,out.ctypes.data,0,rows,cols,None); assert n==rows*rowbytes,(n,rows*rowbytes)
    return out.tobytes()
gr8,dr8=E//32*34,F//32*34; gr4,dr4=E//256*136,F//256*144
raw=open(os.path.join(src,"experts.bin"),"rb").read(); assert len(raw)==NE*B
out=bytearray(); err=0
for e in range(NE):
    b=raw[e*B:(e+1)*B]
    gate=deq8(b[:F*gr8],F,E); up=deq8(b[F*gr8:2*F*gr8],F,E); down=deq8(b[2*F*gr8:],E,F)
    out+=quant(gate,IQ4_XS,gr4)+quant(up,IQ4_XS,gr4)+quant(down,Q4_K,dr4)
nb=len(out)//NE; assert nb==F*gr4*2+E*dr4
open(os.path.join(dst,"experts.bin"),"wb").write(out)
meta.update(gu_type="23",d_type="12",blob_bytes=str(nb))
open(os.path.join(dst,"experts.txt"),"w").write("".join(f"{k} {v}\n" for k,v in meta.items()))
print("ok",NE,"experts",B,"->",nb,"octets/expert",len(out)>>20,"MiB")
