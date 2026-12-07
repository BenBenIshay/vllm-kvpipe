"""HeteroKV on DAK's published KV-only GH200 configurations (DAK Fig. 10).

DAK's reproduction scripts (benchmark/script/opt/vary_bsz_prompt_len.sh) run
OPT-30B FP16, batch 128, 32 output tokens, with no weight offload and the KV of
80 (prompt 512) or 110 (prompt 1024) of the 128 requests in host memory. We run
the same request split through the HeteroKV trace: the HBM-held requests are
residents and the host-held requests are riders.
"""
import json, sys
from pathlib import Path
import heterokv_trace as hk

LAYERS=48; HIDDEN=7168; KVTOK_LAYER=2*HIDDEN*2  # bytes per token per layer (K+V, fp16)
WEIGHTS=55.6e9; HBM_GBPS=4000; BLOCK=16
QKV_FRAC=3/(3+1+8)
# DAK Fig.10 at (8,32), 0% offload: EB ~3160 GB/s -> 17.6 ms to read 55.6 GB of weights.
WEIGHT_STEP_NS=55.6e9/3160
def case(name, prompt, residents, riders, kv_eff, h2d=419, d2h=371, kappa=1.06, bookkeeping=True):
    ctx=prompt+32  # KV at the end of DAK's 32-token decode (their Fig.10 table)
    phys=((ctx+BLOCK-1)//BLOCK)*BLOCK*KVTOK_LAYER
    useful=ctx*KVTOK_LAYER
    kvrate=HBM_GBPS*kv_eff
    w=WEIGHT_STEP_NS/LAYERS
    ra=residents*useful/kvrate
    return dict(case_id=name, layers=LAYERS, residents=residents, riders=riders,
        h2d_bytes_per_layer=riders*phys, d2h_bytes_per_layer=riders*KVTOK_LAYER,
        h2d_gbps=h2d, d2h_gbps=d2h, baseline_layer_ns=w+ra, resident_attention_ns=ra,
        rider_attention_ns=riders*useful/kvrate,
        host_rider_layer_ns=((3.39e6+0.5e6*riders)/64 if bookkeeping and riders else 0),
        contention_ns_per_layer=kappa*riders*phys/HBM_GBPS if riders else 0,
        pre_attention_fraction=QKV_FRAC, slots=2)
up=Path.home()/'simrt/LLMServingSim'; work=Path(sys.argv[1])
rows=[]
for prompt,res,rid,dak_eb,vllm_eb in ((512,48,80,208,184),(1024,18,110,79,73)):
    for eff_name,eff in (('nominal 64%',0.64),('pessimistic 25%',0.25)):
        for link in (419,210):
            c=case(f"dak_p{prompt}_{eff_name[:3]}_{link}",prompt,res,rid,eff,h2d=link,d2h=round(link*371/419))
            r=hk.run_case(hk.Case(**c),up,work/c['case_id'])
            dak_tpot=55.6/dak_eb; vllm_tpot=55.6/vllm_eb
            rows.append(dict(prompt=prompt,residents=res,riders=rid,kv_eff=eff_name,link=link,
                hk_step_ms=round(r['step_ms'],1),dak_tpot_ms=round(dak_tpot*1000,1),vllm_tpot_ms=round(vllm_tpot*1000,1),
                speedup_vs_dak=round(dak_tpot*1000/r['step_ms'],2),
                host_gb=round(rid*(prompt+32)*KVTOK_LAYER*LAYERS/1e9,1)))
    # best rider count (admission) with nominal efficiency
    best=None
    for r_ in range(0,rid+1):
        c=case(f"adm_p{prompt}_r{r_}",prompt,res,r_,0.64)
        if r_==0: c.update(h2d_bytes_per_layer=0,d2h_bytes_per_layer=0,rider_attention_ns=0,contention_ns_per_layer=0)
        out=hk.run_case(hk.Case(**c),up,work/c['case_id'])
        tps=(res+r_)*1000/out['step_ms']
        if best is None or tps>best[1]: best=(r_,tps,out['step_ms'])
    rows.append(dict(prompt=prompt,admission_best_riders=best[0],admission_tok_s=round(best[1]),admission_step_ms=round(best[2],1),
                     dak_tok_s=round(128/(55.6/dak_eb)), hk_full_tok_s=None))
for r in rows: print(json.dumps(r))
