# quant_mmproj_q8.py in.gguf out.gguf : vision projector, 2D BF16 weights (ne0 % 32 == 0) -> Q8_0, rest unchanged (needs gguf-py + numpy)
import sys,numpy as np,gguf
from gguf import quants
r=gguf.GGUFReader(sys.argv[1]); arch=r.fields['general.architecture'].contents()
w=gguf.GGUFWriter(sys.argv[2],arch)
for f in r.fields.values():
    if f.name=='general.architecture' or f.name.startswith('GGUF.'): continue
    vt=f.types[0]; st=f.types[-1] if vt==gguf.GGUFValueType.ARRAY else None
    w.add_key_value(f.name,f.contents(),vt,sub_type=st)
out=[]; nq=0
for t in r.tensors:
    ne=[int(x) for x in t.shape]
    if t.tensor_type==gguf.GGMLQuantizationType.BF16 and len(ne)==2 and ne[0]%32==0:
        u=np.asarray(t.data).view(np.uint16).astype(np.uint32)<<16
        f32=u.view(np.float32).reshape(ne[1],ne[0])
        q=quants.quantize(f32,gguf.GGMLQuantizationType.Q8_0); nq+=1
        out.append((t.name,q,gguf.GGMLQuantizationType.Q8_0))
    else:
        out.append((t.name,np.asarray(t.data),t.tensor_type))
for name,d,tt in out:
    w.add_tensor_info(name,d.shape,d.dtype,d.nbytes,tt)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for name,d,tt in out: w.write_tensor_data(d)
w.close(); print("quantifiés:",nq,"sur",len(out))
