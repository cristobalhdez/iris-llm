#!/usr/bin/env python3
import struct, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from draft_inject_oracle import load_iris, q8_blocks, quant_q8_act, dequant_q8_weight, matmul_q8_ref, rmsnorm, rope_halfsplit, f32_to_f16_bits, round_even_f32

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DR=ROOT+"/models/iris/dflash-q8.iris"
TR=ROOT+"/models/iris/nemotron-q8.iris"

def iris_entries(path):
    f=open(path,'rb'); buf=f.read(20); magic=buf[:4]; ver,nt,clen=struct.unpack_from('<IIQ',buf,4)
    f.seek(20); cfg=json.loads(f.read(clen).decode()); pos=20+clen
    out={}
    for i in range(nt):
        nl,=struct.unpack_from('<I',f.read(4)); name=f.read(nl).decode()
        nd,=struct.unpack_from('<I',f.read(4)); dims=list(struct.unpack_from('<'+'Q'*nd,f.read(8*nd)))
        dt,off,nb=struct.unpack_from('<IQQ',f.read(20)); out[name]=(dims,dt,off,nb)
    f.close(); return out

def read_iris_tensor(path, off, nb): 
    with open(path,'rb') as f: f.seek(off); return f.read(nb)

def q8_row_dequant(raw, nblocks):
    arr=np.frombuffer(raw,dtype=np.uint8).reshape(nblocks,34)
    d=arr[:,:2].copy().view(np.float16).astype(np.float32).reshape(nblocks)
    q=arr[:,2:].copy().view(np.int8).reshape(nblocks,32).astype(np.float32)
    return (q*d[:,None]).reshape(nblocks*32)

def silu_f32(x):
    x=x.astype(np.float32)
    return (x/(np.float32(1.0)+np.exp(-x))).astype(np.float32)

def matmul_q8_eng(X, raw, dims):
    out_dim, in_dim = dims; T = X.shape[0]; nb = in_dim // 32
    _, qx, dx16 = quant_q8_act(X.astype(np.float32))
    # qx shape [T, nb, 32] int8; weight raw blocks row-major out x nb
    nblocks = out_dim * nb
    dw, qw = q8_blocks(raw, nblocks)   # dw [out*nb], qw [out*nb,32]
    qw = qw.reshape(out_dim, nb, 32)
    dw = dw.reshape(out_dim, nb)
    acc = np.zeros((T, out_dim), dtype=np.float32)
    for b in range(nb):
        dot = qx[:, b, :].astype(np.float32) @ qw[:, b, :].astype(np.float32).T
        sd = (dx16[:, b].astype(np.float32)[:, None] * dw[:, b].astype(np.float32)[None, :]).astype(np.float32)
        acc = (dot.astype(np.float64) * sd.astype(np.float64) + acc.astype(np.float64)).astype(np.float32)
    return acc

def main():
    ddir = sys.argv[1] if len(sys.argv)>1 else 'logs/d2_test'
    pos0 = int(sys.argv[2]) if len(sys.argv)>2 else 5
    cfg,W=load_iris(DR)
    feats=np.fromfile(ROOT+'/'+ddir+'/dflash_feats.bin',dtype=np.float32).reshape(-1,5*2560)
    Tctx=feats.shape[0]
    # encoder inp_g
    fc_dims,_,fc_raw=W["fc.weight"]; fc_out=matmul_q8_ref(feats,fc_raw,fc_dims)
    enc_w=np.frombuffer(W["enc.output_norm.weight"][2],dtype=np.float32)
    inp_g=rmsnorm(fc_out,enc_w,1e-6)
    # context K/V per layer f16 -> dequantized float32 arrays
    CD=[];CV=[]
    for l in range(5):
        kd,_,kr=W[f"blk.{l}.attn_k.weight"]; vd,_,vr=W[f"blk.{l}.attn_v.weight"]
        kp=matmul_q8_ref(inp_g,kr,kd); vp=matmul_q8_ref(inp_g,vr,vd)
        kn=np.frombuffer(W[f"blk.{l}.attn_k_norm.weight"][2],dtype=np.float32)
        k=rmsnorm(kp.reshape(Tctx*8,128),kn,1e-6)
        kro=rope_halfsplit(k,8,128,64,1e6,0).reshape(Tctx,8,128)
        k16=f32_to_f16_bits(kro).view(np.float16).astype(np.float32)
        v16=f32_to_f16_bits(vp.reshape(Tctx,8,128)).view(np.float16).astype(np.float32)
        CD.append(k16); CV.append(v16)
    # target shared embed row(s) for ids all 4 (id_last=4, mask=4)
    TR_ENT=iris_entries(TR)
    emb_dims,emb_dt,emb_off,emb_nb=TR_ENT["model.language_model.embed_tokens.weight"]
    V=emb_dims[0]; H=emb_dims[1]; blocks=H//32; rowbytes=blocks*34
    def embed_row(idv):
        raw=read_iris_tensor(TR, emb_off+idv*rowbytes, rowbytes)
        return q8_row_dequant(raw, blocks)*np.float32(50.59644317626953)
    rows={}
    ids=[4]*8
    x=np.stack([embed_row(i) for i in ids]).astype(np.float32)
    T=8; scale=1.0/np.sqrt(np.float32(128.0))
    gqa=32//8
    def attention(Q,Kc,Vc,Knoise,Vnoise,t,h):
        q=Q[t,h]
        kh=h//gqa
        scores=[]; vals=[]
        qpos=pos0+t
        plo=max(0,qpos+1-1024)
        for p in range(plo,pos0):
            scores.append(float(np.sum(q.astype(np.float64)*Kc[p,kh].astype(np.float64)))*float(scale))
            vals.append(Vc[p,kh])
        for kt in range(T):
            scores.append(float(np.sum(q.astype(np.float64)*Knoise[kt,kh].astype(np.float64)))*float(scale))
            vals.append(Vnoise[kt,kh])
        sc=np.array(scores,dtype=np.float32)
        mx=sc.max(); ex=np.exp(sc-mx).astype(np.float32); sm=ex.sum(dtype=np.float32)
        out=np.zeros(128,dtype=np.float32)
        for w,v in zip(ex/sm, vals):
            out=(out + np.float32(w)*v.astype(np.float32)).astype(np.float32)
        return out
    for l in range(5):
        an=np.frombuffer(W[f"blk.{l}.attn_norm.weight"][2],dtype=np.float32)
        xnorm=rmsnorm(x,an,1e-6)
        q8=quant_q8_act(xnorm)[0].astype(np.float32)
        def mm(Wname):
            dims,_,raw=W[Wname]
            return matmul_q8_eng(xnorm, raw, dims)
        qp=mm(f"blk.{l}.attn_q.weight").reshape(T,32,128)
        kp=mm(f"blk.{l}.attn_k.weight").reshape(T,8,128)
        vp=mm(f"blk.{l}.attn_v.weight").reshape(T,8,128)
        qn=np.frombuffer(W[f"blk.{l}.attn_q_norm.weight"][2],dtype=np.float32)
        kn=np.frombuffer(W[f"blk.{l}.attn_k_norm.weight"][2],dtype=np.float32)
        qn=rmsnorm(qp.reshape(T*32,128),qn,1e-6)
        qn=rope_halfsplit(qn,32,128,64,1e6,pos0).reshape(T,32,128)
        kn=rmsnorm(kp.reshape(T*8,128),kn,1e-6)
        kn=rope_halfsplit(kn,8,128,64,1e6,pos0).reshape(T,8,128)
        def cmp(name,a):
            rp=ROOT+'/'+ddir+f"/{name}.bin"
            if not os.path.exists(rp): return
            g=np.fromfile(rp,dtype=np.float32).reshape(a.shape)
            d=np.abs(a-g); print(f"  L{l} {name}: max={d.max():.5g} mean={d.mean():.3g} rmsrel={np.sqrt(np.mean((a-g)**2))/max(np.sqrt(np.mean(g**2)),1e-9):.3g}")
        if l==0:
            cmp("draft_q",qn); cmp("draft_k",kn); cmp("draft_v",vp)
        att=np.zeros((T,32,128),dtype=np.float32)
        for t in range(T):
            for h in range(32):
                att[t,h]=attention(qn,CD[l],CV[l],kn,vp,t,h)
        if l==0: cmp("draft_attn0",att)
        od,_,orw=W[f"blk.{l}.attn_output.weight"]
        op=matmul_q8_eng(att.reshape(T,32*128).astype(np.float32), orw, od)
        if l==0: cmp("draft_oproj0",op)
        x=(x+op).astype(np.float32)
        fn=np.frombuffer(W[f"blk.{l}.ffn_norm.weight"][2],dtype=np.float32)
        fnorm=rmsnorm(x,fn,1e-6)
        gd,_,gr=W[f"blk.{l}.ffn_gate.weight"]; ud,_,ur=W[f"blk.{l}.ffn_up.weight"]
        gt=matmul_q8_eng(fnorm, gr, gd)
        up=matmul_q8_eng(fnorm, ur, ud)
        if l==0: cmp("draft_gate0",gt); cmp("draft_up0",up)
        ff=silu_f32(gt)*up
        dd,_,dr=W[f"blk.{l}.ffn_down.weight"]
        dn=matmul_q8_eng(ff.astype(np.float32), dr, dd)
        x=(x+dn).astype(np.float32)
        gl=np.fromfile(ROOT+'/'+ddir+f"/draft_lout_{l}.bin",dtype=np.float32).reshape(T,2560)
        dd_=np.abs(x-gl)
        print(f"layer{l} x diff: max={dd_.max():.5g} mean={dd_.mean():.3g} rmsrel={np.sqrt(np.mean((x-gl)**2))/max(np.sqrt(np.mean(gl**2)),1e-9):.3g}")
    on=np.frombuffer(W["output_norm.weight"][2],dtype=np.float32)
    out=rmsnorm(x,on,1e-6)
    got_out=np.fromfile(ROOT+'/'+ddir+'/draft_out.bin',dtype=np.float32).reshape(T,2560)
    print("draft_out diff: max=",float(np.abs(out-got_out).max()),"mean=",float(np.abs(out-got_out).mean()))
    # lm_head Q8 target rows all vocab
    actq=quant_q8_act(out.astype(np.float32))[0].astype(np.float32)
    logits=np.zeros((T,V),dtype=np.float32)
    # weight Q8 rows: row bytes = blocks*34; read chunks of rows
    for r0 in range(0,V,16384):
        r1=min(V,r0+16384)
        raw=read_iris_tensor(TR, emb_off+r0*rowbytes, (r1-r0)*rowbytes)
        arr=np.frombuffer(raw,dtype=np.uint8).reshape(-1,34)
        d=arr[:,:2].copy().view(np.float16).astype(np.float32).reshape(-1)
        q=arr[:,2:].copy().view(np.int8).astype(np.float32)
        nrows=r1-r0; nbk=blocks
        Wq=(q*d[:,None]).reshape(nrows,nbk*32)
        logits[:,r0:r1]=(actq.astype(np.float64) @ Wq.astype(np.float64).T).astype(np.float32)
    got=np.fromfile(ROOT+'/'+ddir+'/draft_logits.bin',dtype=np.float32).reshape(T,V)
    diff_all=np.abs(got-logits)
    print(f"draft logits oracle: maxdiff={diff_all.max():.5g} mean={diff_all.mean():.3g} rowmax={[round(float(x),4) for x in diff_all.max(axis=1)]}")
    am_ref=logits.argmax(-1); am_got=got.argmax(-1)
    print("argmax ref", am_ref.tolist()); print("argmax got", am_got.tolist()); print("rows1..7 match", bool((am_ref[1:]==am_got[1:]).all()))
    # isolate lm_head: oracle lm_head applied to engine draft_out
    actqe=quant_q8_act(got_out.astype(np.float32))[0].astype(np.float32)
    loge=np.zeros((T,V),dtype=np.float32)
    for r0 in range(0,V,16384):
        r1=min(V,r0+16384)
        raw=read_iris_tensor(TR, emb_off+r0*rowbytes, (r1-r0)*rowbytes)
        arr=np.frombuffer(raw,dtype=np.uint8).reshape(-1,34)
        d=arr[:,:2].copy().view(np.float16).astype(np.float32).reshape(-1)
        q=arr[:,2:].copy().view(np.int8).astype(np.float32)
        Wq=(q*d[:,None]).reshape(r1-r0, blocks*32)
        loge[:,r0:r1]=(actqe.astype(np.float64) @ Wq.astype(np.float64).T).astype(np.float32)
    dl=np.abs(got-loge)
    print(f"lmhead-only (engine out) diff: max={dl.max():.5g} mean={dl.mean():.3g} rowmax={[round(float(x),4) for x in dl.max(axis=1)]}")
    print("lmhead-only argmax match", bool((loge.argmax(-1)==got.argmax(-1)).all()))
    # top10 set equality per row
    topk_eq_rows=[]
    for t in range(T):
        a=set(np.argsort(logits[t])[-10:].tolist()); b=set(np.argsort(got[t])[-10:].tolist())
        topk_eq_rows.append(len(a&b))
    print("top10 overlap per row", topk_eq_rows)
    # top2 gap on rows with max diff
    worst=int(diff_all.max(axis=1).argmax())
    srt=np.sort(logits[worst]); print("worst row",worst,"top2 gap",float(srt[-1]-srt[-2]))
if __name__=="__main__": main()
