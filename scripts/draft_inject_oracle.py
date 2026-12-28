#!/usr/bin/env python3
import struct, json, sys, os
import numpy as np

IRIS=os.path.join(os.environ.get("IRIS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models/iris/dflash-q8.iris")

def f32_to_f16_bits(x):
    x=np.asarray(x,dtype=np.float32)
    return x.astype(np.float16).view(np.uint16)

def load_iris(path):
    buf=open(path,'rb').read()
    magic=buf[:4]; ver,nt,clen=struct.unpack_from('<IIQ',buf,4)
    cfg=json.loads(buf[20:20+clen].decode()); pos=20+clen
    out={}
    for i in range(nt):
        nl,=struct.unpack_from('<I',buf,pos); pos+=4
        name=buf[pos:pos+nl].decode(); pos+=nl
        nd,=struct.unpack_from('<I',buf,pos); pos+=4
        dims=list(struct.unpack_from('<'+'Q'*nd,buf,pos)); pos+=8*nd
        dt,off,nb=struct.unpack_from('<IQQ',buf,pos); pos+=20
        out[name]=(dims,dt,buf[off:off+nb])
    return cfg,out

def q8_blocks(raw,nblocks):
    arr=np.frombuffer(raw,dtype=np.uint8).reshape(nblocks,34)
    d=arr[:,:2].copy().view(np.float16).reshape(nblocks).astype(np.float32)
    q=arr[:,2:].copy().view(np.int8).reshape(nblocks,32)
    return d,q

def dequant_q8_weight(raw,dims):
    out_dim,in_dim=dims
    nblocks=out_dim*(in_dim//32)
    d,q=q8_blocks(raw,nblocks)
    W=q.astype(np.float32)*(d[:,None])
    return W.reshape(out_dim,in_dim)

def round_even_f32(x):
    r=np.floor(x)
    diff=x-r
    return np.where((diff>0.5)|((diff==0.5)&(np.mod(r,2.0)!=0.0)), r+1.0, r).astype(np.float32)

def quant_q8_act(X):
    # X [T, IN] float32 -> dq [T, IN] float32 (dequantized with f16 d), q int8 maybe
    T,IN=X.shape; nb=IN//32
    Xb=X.reshape(T,nb,32).astype(np.float32)
    amax=np.max(np.abs(Xb),axis=2).astype(np.float32)
    d=(amax.astype(np.float64)/127.0).astype(np.float32)
    with np.errstate(divide='ignore',invalid='ignore'):
        idv=np.where(amax!=0, (127.0/amax.astype(np.float64)).astype(np.float32), np.float32(0.0)).astype(np.float32)
    q=round_even_f32(Xb*idv[:,:,None])
    q=np.clip(q,-127.0,127.0).astype(np.int8)
    d16=d.astype(np.float16)
    dq=(q.astype(np.float32)*d16.astype(np.float32)[:,:,None]).reshape(T,IN)
    return dq,q,d16

def matmul_q8_ref(X, wraw, dims):
    out_dim,in_dim=dims
    dq,_,_=quant_q8_act(X.astype(np.float32))
    W=dequant_q8_weight(wraw,dims)
    return (dq.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)

def rmsnorm(X, w, eps):
    # rows arbitrary [R,H]
    x=X.astype(np.float32)
    sq=(x*x).astype(np.float32)
    ss=np.sum(sq.astype(np.float64),axis=-1)/x.shape[-1]
    mean=ss.astype(np.float32)
    me=(mean+np.float32(eps)).astype(np.float32)
    sq_me=np.sqrt(me).astype(np.float32)
    scale=(1.0/sq_me.astype(np.float64)).astype(np.float32)
    y=(x*scale[:,None]).astype(np.float32)
    if w is not None: y=(y*w.astype(np.float32)[None,:]).astype(np.float32)
    return y

def rope_halfsplit(X, nheads, D, angles, base, pos0):
    T=X.shape[0]//nheads
    X=X.reshape(T,nheads,D).copy()
    j=np.arange(angles,dtype=np.float32)
    inv=np.power(np.float32(base), np.float32(-2.0)*j/np.float32(D)).astype(np.float32)
    for t in range(T):
        ang=np.float32(pos0+t)*inv
        c=np.cos(ang).astype(np.float32); s=np.sin(ang).astype(np.float32)
        a=X[t,:, :angles].copy(); b=X[t,:,D//2:D//2+angles].copy()
        X[t,:,:angles]=(a*c-b*s).astype(np.float32)
        X[t,:,D//2:D//2+angles]=(a*s+b*c).astype(np.float32)
    return X.reshape(T*nheads,D)

def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg,W=load_iris(IRIS)
    feats=np.fromfile(root+"/logs/tap_cap/dflash_feats.bin",dtype=np.float32).reshape(5,5*2560)
    T=feats.shape[0]
    fc_dims,_,fc_raw=W["fc.weight"]
    fc_out=matmul_q8_ref(feats,fc_raw,fc_dims)
    enc_w=np.frombuffer(W["enc.output_norm.weight"][2],dtype=np.float32)
    inp_g=rmsnorm(fc_out,enc_w,1e-6)
    got_inp=np.fromfile(root+"/logs/tap_cap/draft_enc_inp.bin",dtype=np.float32).reshape(T,2560)
    diff=np.abs(got_inp-inp_g); print(f"inp_g vs oracle: maxdiff={diff.max():.6g} mean={diff.mean():.3g} rel={diff.max()/max(np.abs(inp_g).max(),1e-9):.3g}")

    k_dims,_,k_raw=W["blk.0.attn_k.weight"]
    v_dims,_,v_raw=W["blk.0.attn_v.weight"]
    kproj=matmul_q8_ref(inp_g,k_raw,k_dims) # [T,1024]
    vproj=matmul_q8_ref(inp_g,v_raw,v_dims)
    kn_w=np.frombuffer(W["blk.0.attn_k_norm.weight"][2],dtype=np.float32)
    k_norm=rmsnorm(kproj.reshape(T*8,128),kn_w,1e-6)
    k_rope=rope_halfsplit(k_norm,8,128,64,1000000.0,0).reshape(T,1024)
    v_final=vproj.reshape(T,1024)
    got_k=np.fromfile(root+"/logs/tap_cap/draft_k0.bin",dtype=np.uint16).reshape(T,1024)
    got_v=np.fromfile(root+"/logs/tap_cap/draft_v0.bin",dtype=np.uint16).reshape(T,1024)
    exp_k=f32_to_f16_bits(k_rope); exp_v=f32_to_f16_bits(v_final)
    for name,got,exp in [("k0",got_k,exp_k),("v0",got_v,exp_v)]:
        g32=got.view(np.float16).astype(np.float32); e32=exp.view(np.float16).astype(np.float32)
        ulp=np.abs(got.astype(np.int32)-exp.astype(np.int32))
        print(f"{name}: bit-equal-frac={(got==exp).mean():.5f} maxULP={int(ulp.max())} maxdiff={np.abs(g32-e32).max():.4g} rel={np.abs(g32-e32).max()/max(np.abs(e32).max(),1e-9):.3g}")

if __name__=="__main__": main()
