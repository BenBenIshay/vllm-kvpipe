"""Staging on DAK's published GH200 configurations, with GPU times from LLMServingSim.

Nothing in the GPU timing comes from DAK. Per-operator latencies are LLMServingSim's
shipped H100 profile for Llama-3.1-70B (profiler/v0/perf_models/H100/.../tp1/layers.csv),
rescaled to OPT-30B's shapes (48 layers, hidden 7168, FFN 28672, MHA, vocab 50272, FP16):
a projection's latency scales with its weight-matrix size (bytes read when memory-bound,
FLOPs when compute-bound). Memory-bound rows (batch 8) are scaled from the H100's
3.35 TB/s HBM to the GH200's 4.0 TB/s. Decode attention reads its KV at 64% of HBM
peak, as in the rest of the GH200 study. RoPE is dropped (OPT uses learned positions).

Configs are DAK's (scripts/opt): batch 512 / prompt 32 (Fig. 9a, weights+KV offloaded)
and batch 8 / prompt 32 (Fig. 8a, weights offloaded). Offloaded bytes are staged one layer
ahead through two slots; weights first, then whole requests' KV as riders.
"""
import csv, json, sys
from pathlib import Path
import heterokv_trace as hk

PROF=Path.home()/'simrt/LLMServingSim/profiler/v0/perf_models/H100/meta-llama/Llama-3.1-70B/tp1/layers.csv'
P={}
for r in csv.DictReader(open(PROF)): P[(r['layer_name'],int(r['input']))]=int(r['latency(ns)'])
L=48; H=7168; FF=28672; V=50272; W=55.6e9; HBM=4000; KVEFF=0.64; KAPPA=1.06
LH,LFF,LV=8192,28672,128256
DAK9=[(10,690),(15,608),(20,585),(25,560),(30,495),(35,435),(40,395),(45,360),(55,298),(61,225),(64,200),(78,133),(90,122),(100,110)]
DAK8=[(0,2950),(8,3220),(10,2980),(20,2090),(30,1480),(50,980),(100,400)]

def ops(batch, kv_bytes):
    hb = 3.35/4.0 if batch<=64 else 1.0          # memory-bound rows: H100 -> GH200 HBM
    g=lambda n,s: P[(n,batch)]*s
    sq=(H*H)/(LH*LH); sf=(H*FF)/(LH*LFF)
    pre = g('input_layernorm',1) + (g('q_proj',sq)+g('q_proj',sq)+g('q_proj',sq))*hb
    att = g('attn',1) + kv_bytes/L/(HBM*KVEFF)
    post= g('o_proj',sq)*hb + g('post_layernorm',1) + (g('up_proj',sf)+g('down_proj',sf))*hb + g('act_fn',1)
    head= g('final_layernorm',1) + g('embedding',1) + g('lm_head',(H*V)/(LH*LV))*hb
    return pre, att, post, head

def trace(p, path):
    g=hk.LayerTrace(path,None)
    pre,att,post,head=p['ops']; r=p['riders']; B=p['batch']; fb=p['fetch_bytes']
    book=((3.39e6+0.5e6*r)/64 if r else 0)
    main=[]; nxt=[]; free=[[],[]]
    for l in range(L):
        n=f"l{l}"
        ready = g.fetch(n+"_first",fb,main) if (l==0 and fb) else list(dict.fromkeys(main+nxt))
        if l+1<L and fb:
            nxt=g.fetch(f"l{l+1}_pre",fb,ready+free[(l+1)%2])
        main=g.compute(n+"_landing",KAPPA*fb/HBM,ready) if fb else ready
        main=g.compute(n+"_pre",round(pre),main)
        main=g.compute(n+"_res_att",round(att*(B-r)/B),main)
        if r:
            main=g.writeback(n+"_tok",r*2*H*2,main)
            main=g.compute(n+"_book",book,main)
            main=g.compute(n+"_rid_att",round(att*r/B),main)
        main=g.compute(n+"_post",round(post),main)
        free[l%2]=main                      # a weight slot is reusable only after the whole layer
    main=g.compute("head",round(head),main)
    g.save(path); return len(g.nodes)

def run(tag,batch,kv,x,link,up,work,kv_offloadable):
    host=x/100*(W+(kv if kv_offloadable else 0))
    wb=min(host,W); kvb=max(0.0,host-W); r=round(kvb/(kv/batch)) if kv_offloadable else 0
    p=dict(batch=batch,riders=r,ops=ops(batch,kv),fetch_bytes=int(wb/L + r*kv/batch/L))
    cid=f"{tag}_x{x}_l{link}"
    orig=hk.build_trace; hk.build_trace=lambda c,path: trace(p,path)
    try:
        c=hk.Case(case_id=cid,layers=L,residents=1,riders=0,h2d_bytes_per_layer=0,d2h_bytes_per_layer=0,
                  h2d_gbps=link,d2h_gbps=max(1,round(link*371/419)),baseline_layer_ns=1,resident_attention_ns=0,
                  rider_attention_ns=0,host_rider_layer_ns=0)
        return hk.run_case(c,up,work/cid)['step_ms'],r
    finally: hk.build_trace=orig

up=Path.home()/'simrt/LLMServingSim'; work=Path(sys.argv[1]); out={}
for tag,batch,kv,table,kvo in (("b512",512,45.0e9,DAK9,True),("b8",8,0.7e9,DAK8,False)):
    pre,att,post,head=ops(batch,kv); print(tag,"GPU-only step ms",round((L*(pre+att+post)+head)/1e6,2))
    rows=[]
    for x,eb in table:
        dak=W/eb/1e6; cells={}
        for link in (300,419):
            ms,r=run(tag,batch,kv,x,link,up,work,kvo); cells[link]=round(ms,1)
        rows.append(dict(offload=x,dak_ms=round(dak,1),staging_ms=cells,riders=r,speedup_419=round(dak/cells[419],2),speedup_300=round(dak/cells[300],2)))
        print(rows[-1],flush=True)
    out[tag]=rows
json.dump(out,open(work/'dak_native.json','w'),indent=1)
