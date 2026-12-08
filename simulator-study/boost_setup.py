"""HeteroKV on BOOST's GH200 setup (arXiv 2609.13592): Llama-3.3-70B FP8 weights, 16-bit KV.

Inputs from BOOST's text: GH200 96 GB, measured 3330 GiB/s HBM and 350 GiB/s C2G read
bandwidth; HBM-only TPOT 27.1 ms at about 222 tok/s (batch ~6) for 1K prompt / 8K output.
Weight read time is anchored to that HBM-only point (efficiency solved so that 6 residents at
the 5K-token average history take 27.1 ms). KV pool 11 GB = 0.9 x 96 GB - 72.7 GB checkpoint
- ~3 GB activations. Rider bookkeeping as in the paper's GH200 study (A100 fits).
"""
import json, sys
from pathlib import Path
import gh200_cases as g
import heterokv_trace as hk

GIB=1024**3
g.LAYERS=80; g.KV_HEADS=8; g.Q_HEADS=64; g.HIDDEN=8192; g.INTERMEDIATE=28672
g.HEAD_DIMENSION=128; g.KV_BYTES_PER_TOKEN_LAYER=2*8*128*2
g.QKV_WIDTH=(64+16)*128; g.PRE_ATTENTION_FRACTION=g.QKV_WIDTH/(g.QKV_WIDTH+8192+3*28672)
g.WEIGHT_BYTES=70_600_000_000
HBM=round(3330*GIB/1e9); H2D=round(350*GIB/1e9); D2H=round(H2D*371/419)
kv_tok=80*g.KV_BYTES_PER_TOKEN_LAYER
att=6*5120*kv_tok/(HBM*g.KV_EFFICIENCY)/1e6
g.WEIGHT_EFFICIENCY=g.WEIGHT_BYTES/(HBM*1e6*(27.1-att))
hw=g.Hardware("boost_gh200",96,HBM,(11,))
sc=g.Scenario("boost",h2d_gbps=H2D,d2h_gbps=D2H)
up=Path.home()/'simrt/LLMServingSim'; work=Path(sys.argv[1]); rows=[]
print("HBM",HBM,"H2D",H2D,"weight eff",round(g.WEIGHT_EFFICIENCY,3))
for pool in [float(x) for x in sys.argv[2].split(',')]:
  for ctx in [int(x) for x in sys.argv[3].split(',')]:
    for case,meta in g._cases_for_point(hw,ctx,pool,sc):
        if case['riders']>16: break
        case['case_id']=f"boost_p{pool}_s{ctx}_r{case['riders']}"
        out=hk.run_case(hk.Case(**case),up,work/case['case_id'])
        rows.append(dict(pool=pool,ctx=ctx,res=case['residents'],r=case['riders'],ms=out['step_ms'],tps=out['tokens_per_s']))
        print(rows[-1],flush=True)
json.dump(rows,open(work/'boost_rows.json','w'),indent=1)
