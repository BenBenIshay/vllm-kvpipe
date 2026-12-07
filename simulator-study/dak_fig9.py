"""HeteroKV-style staging against DAK's published batch-512 sweep (DAK Fig. 9a).

Workload (DAK scripts/opt/mix_bound.sh): OPT-30B FP16, batch 512, prompt 32,
32 output tokens; weights 55.6 GB, KV 45 GB at 64 tokens. DAK offloads a global
fraction x of the 100.6 GB footprint. We offload the same bytes: weights first,
staged one layer ahead through the copy stream, then the KV of whole requests as
riders. GPU layer time is anchored to DAK's own 10%-offload point.
"""
import json, sys
from pathlib import Path
import heterokv_trace as hk

L=48; W=55.6e9; KV=45.0e9; TOT=W+KV; B=512; HBM=4000; KVEFF=0.64; KAPPA=1.06
KV_REQ_LAYER=KV/B/L
# DAK Fig.9a digitized: (offload %, EB GB/s); TPOT = 55.6 GB / EB.
DAK=[(10,690),(15,608),(20,585),(25,560),(30,495),(35,435),(40,395),(45,360),(55,298),(61,225),(64,200),(78,133),(90,122),(100,110)]
STEP_ANCHOR_NS=W/690  # 80.6 ms at 10% offload, includes DAK's own host traffic
LAYER_NS=STEP_ANCHOR_NS/L
ATT_NS=(KV/L)/(HBM*KVEFF)            # whole batch's attention per layer
GEMM_NS=LAYER_NS-ATT_NS

def trace(p, path):
    g=hk.LayerTrace(path,None)
    r=p['riders']; fb=p['fetch_bytes']
    qkv=round(GEMM_NS*0.25); post=round(GEMM_NS)-qkv
    res_att=ATT_NS*(B-r)/B; rid_att=ATT_NS*r/B
    book=((3.39e6+0.5e6*r)/64 if (r and p['bookkeeping']) else 0)
    main=[]; nxt=[]; free=[[],[]]
    for l in range(L):
        n=f"l{l}"
        ready = g.fetch(n+"_first",fb,main) if (l==0 and fb) else list(dict.fromkeys(main+nxt))
        if l+1<L and fb:
            nxt=g.fetch(f"l{l+1}_pre",fb,ready+free[(l+1)%2])
        main=g.compute(n+"_qkv",qkv,ready)
        main=g.compute(n+"_res_att",res_att,main)
        if r:
            main=g.writeback(n+"_tok",r*2*7168*2,main)
            main=g.compute(n+"_book",book,main)
            main=g.compute(n+"_rid_att",rid_att,main)
        main=g.compute(n+"_landing",KAPPA*fb/HBM,main)
        free[l%2]=main
        main=g.compute(n+"_post",post,main)
    g.save(path); return len(g.nodes)

def run(x,link,bookkeeping,up,work):
    host=x/100*TOT
    wb=min(host,W); kvb=max(0.0,host-W)
    r=round(kvb/(KV/B))
    p=dict(case_id=f"f9_x{x}_l{link}_b{int(bookkeeping)}",riders=r,bookkeeping=bookkeeping,
           fetch_bytes=int(wb/L + r*KV_REQ_LAYER))
    orig=hk.build_trace; hk.build_trace=lambda c,path: trace(p,path)
    try:
        c=hk.Case(case_id=p['case_id'],layers=L,residents=1,riders=0,h2d_bytes_per_layer=0,d2h_bytes_per_layer=0,
                  h2d_gbps=link,d2h_gbps=max(1,round(link*371/419)),baseline_layer_ns=1,resident_attention_ns=0,
                  rider_attention_ns=0,host_rider_layer_ns=0)
        out=hk.run_case(c,up,work/p['case_id'])
    finally: hk.build_trace=orig
    return out['step_ms'],r

up=Path.home()/'simrt/LLMServingSim'; work=Path(sys.argv[1])
print("x  DAK_ms | staging ms (speedup) at link 200/250/300/350/419 | riders | 419 w/o bookkeeping")
rows=[]
for x,eb in DAK:
    dak=W/eb/1e6
    cells=[]
    for link in (200,250,300,350,419):
        ms,r=run(x,link,True,up,work); cells.append((link,round(ms,1),round(dak/ms,2)))
    nb,_=run(x,419,False,up,work)
    rows.append(dict(offload=x,dak_ms=round(dak,1),staging=cells,riders=r,staging_419_nobook=round(nb,1),speedup_nobook=round(dak/nb,2)))
    print(x,round(dak,1),' '.join(f"{c[1]}({c[2]})" for c in cells),r,round(nb,1),round(dak/nb,2))
json.dump(rows,open(work/'fig9_rows.json','w'),indent=1)
