"""Replay Pie-style layer swapping and DAK-style direct host reads on the same
LLMServingSim/ASTRA backend, timing inputs and GH200 memory budget as HeteroKV.

These are models of each design's decode-time KV data path, not ports of the
systems' code. Every design gets the same weights, the same GPU KV pool, the
same link rates, the same HBM efficiencies and the same landing-contention
coefficient. Each design gets its own batch sweep, and throughput is compared
at the best batch for that design and at fixed step-time budgets.

HeteroKV  residents in HBM; riders staged one layer ahead into rolling slots
          (heterokv_trace.build_trace, unchanged).
Pie       every request in the batch keeps the KV of some layers in HBM; the
          remaining layers of *all* requests are swapped in through rolling
          layer buffers each step and swapped out again before the buffer is
          reused. Variant "clean" writes back only the new token (an optimistic
          Pie that keeps a valid host copy); variant "swap" moves the whole layer
          back, as a swap-out does.
DAK       residents in HBM; host requests stay in host memory and the
          attention kernel reads their KV directly over the link. The read can
          run alongside resident attention but cannot start before the layer's
          query exists, so it overlaps only the attention phase.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import heterokv_trace as hk
from gh200_cases import (GH96, GH144, KV_BYTES_PER_TOKEN_LAYER, BLOCK_TOKENS, LAYERS, SLOTS,
                         WEIGHT_BYTES, WEIGHT_EFFICIENCY, KV_EFFICIENCY, HOST_GB, PRE_ATTENTION_FRACTION,
                         DEFAULT, Scenario, _cases_for_point)

ROOT = Path(__file__).resolve().parent


def geometry(hw, context, pool_gb):
    blocks = (context + BLOCK_TOKENS - 1) // BLOCK_TOKENS
    physical = blocks * BLOCK_TOKENS * KV_BYTES_PER_TOKEN_LAYER
    useful = context * KV_BYTES_PER_TOKEN_LAYER
    weight_layer_ns = (WEIGHT_BYTES / LAYERS) / (hw.hbm_gbps * WEIGHT_EFFICIENCY)
    attn_ns = lambda n: n * useful / (hw.hbm_gbps * KV_EFFICIENCY)
    return physical, useful, weight_layer_ns, attn_ns, pool_gb * 1_000_000_000


# --------------------------------------------------------------------------- Pie
def pie_trace(p, path):
    g = hk.LayerTrace(path, None)
    n, L = p["batch"], LAYERS
    nonatt = p["weight_layer_ns"]
    qkv_ns = round(nonatt * PRE_ATTENTION_FRACTION)
    post_ns = round(nonatt) - qkv_ns
    swapped = set(p["swapped_layers"])
    order = sorted(swapped)
    main = []
    slot_free = [[] for _ in range(p["slots"])]
    fetched = {}
    # Issue each swapped layer's fetch as soon as its buffer is free. Buffers
    # rotate over the swapped layers only, so a fetch can hide behind several
    # HBM-resident layers (generous to Pie).
    def issue(k):
        layer = order[k]
        slot = k % p["slots"]
        fetched[layer] = g.fetch(f"pie_l{layer}_swapin", p["layer_bytes"], slot_free[slot])
    for k in range(min(p["slots"], len(order))):
        issue(k)
    for layer in range(L):
        name = f"layer_{layer}"
        main = g.compute(name + "_qkv", qkv_ns, main)
        if layer in swapped:
            k = order.index(layer)
            main = list(dict.fromkeys(main + fetched[layer]))
            main = g.compute(name + "_landing", p["kappa"] * p["layer_bytes"] / p["hbm_gbps"], main)
        main = g.compute(name + "_attention", p["attn_ns"], main)
        if layer in swapped:
            out = p["layer_bytes"] if p["variant"] == "swap" else p["token_bytes"]
            done = g.writeback(name + "_swapout", out, main)
            if p["variant"] == "swap":
                # Reading the buffer out competes with GPU reads the same way.
                done = g.compute(name + "_swapout_contention", p["kappa"] * out / p["hbm_gbps"], done)
            slot_free[k % p["slots"]] = done
            if k + p["slots"] < len(order):
                issue(k + p["slots"])
        main = g.compute(name + "_projection_mlp", post_ns, main)
    g.save(path)
    return len(g.nodes)


def pie_cases(hw, context, pool_gb, scenario, variant, buffers=SLOTS):
    physical, useful, wns, attn, pool = geometry(hw, context, pool_gb)
    per_req = physical * LAYERS
    max_n = HOST_GB * 10**9 // per_req
    for n in range(1, max_n + 1):
        layer_bytes = n * physical
        if buffers * layer_bytes > pool:
            break
        resident_layers = min(LAYERS, (pool - buffers * layer_bytes) // layer_bytes)
        if resident_layers >= LAYERS:
            resident_layers = LAYERS  # whole batch fits; buffers unused
        s = LAYERS - resident_layers
        # spread swapped layers evenly so each fetch can hide behind resident layers
        swapped = sorted({math.floor((i + 1) * LAYERS / s) - 1 for i in range(s)}) if s else []
        yield dict(case_id=f"pie_{variant}{buffers}_{hw.id_prefix}_{scenario.name}_p{pool_gb}GB_s{context}_n{n}",
                   design=f"Pie ({variant}, {buffers} buffers)", batch=n, slots=buffers, swapped_layers=swapped,
                   layer_bytes=layer_bytes, token_bytes=n * KV_BYTES_PER_TOKEN_LAYER,
                   weight_layer_ns=wns, attn_ns=attn(n), kappa=scenario.kappa, hbm_gbps=hw.hbm_gbps,
                   h2d_gbps=scenario.h2d_gbps, d2h_gbps=scenario.d2h_gbps, variant=variant,
                   resident_layers=resident_layers)


# --------------------------------------------------------------------------- DAK
def dak_trace(p, path):
    g = hk.LayerTrace(path, None)
    f = p.get("weight_offload", 0.0)
    nonatt = p["weight_layer_ns"] * (1 - f)
    qkv_ns = round(nonatt * PRE_ATTENTION_FRACTION)
    post_ns = round(nonatt) - qkv_ns
    wbytes = f * WEIGHT_BYTES / LAYERS
    qkv_w = round(wbytes * PRE_ATTENTION_FRACTION)
    post_w = round(wbytes) - qkv_w

    def gemm(name, ns, host_bytes, parents):
        # Offloaded weight tiles are read directly from host by the same GEMM.
        out = g.compute(name, ns, parents)
        if host_bytes:
            out = list(dict.fromkeys(out + g.fetch(name + "_host_weights", host_bytes, parents)))
        return out
    main = []
    for layer in range(LAYERS):
        name = f"layer_{layer}"
        main = gemm(name + "_qkv", qkv_ns, qkv_w, main)
        res = g.compute(name + "_resident_attention", p["res_attn_ns"], main)
        if p["host"]:
            # Direct reads of host KV by the attention kernel, concurrent with
            # the resident pass, starting only once the query exists.
            host = g.fetch(name + "_direct_read", p["read_bytes"], main)
            host = g.compute(name + "_host_attention_tail", p["host_compute_ns"], host)
            res = list(dict.fromkeys(res + host))
            res = g.writeback(name + "_new_token", p["token_bytes"], res)
        main = gemm(name + "_projection_mlp", post_ns, post_w, res)
    g.save(path)
    return len(g.nodes)


def dak_cases(hw, context, pool_gb, scenario, read_eff=1.0, weight_offload=0.0):
    physical, useful, wns, attn, pool = geometry(hw, context, pool_gb)
    pool += int(weight_offload * WEIGHT_BYTES)  # HBM freed by offloaded weights holds more KV
    residents = pool // (physical * LAYERS)
    max_h = HOST_GB * 10**9 // (physical * LAYERS)
    tag = ("" if read_eff == 1.0 else f"_eff{int(read_eff*100)}") + (f"_w{int(weight_offload*1000)}" if weight_offload else "")
    for h in range(0, max_h + 1):
        yield dict(case_id=f"dak{tag}_{hw.id_prefix}_{scenario.name}_p{pool_gb}GB_s{context}_h{h}",
                   design="DAK" + ("" if read_eff == 1.0 else f" ({int(read_eff*100)}% link)")
                          + (f" + {weight_offload:.0%} weights" if weight_offload else ""),
                   weight_offload=weight_offload,
                   batch=residents + h, residents=residents, host=h,
                   res_attn_ns=attn(residents), host_compute_ns=0,
                   read_bytes=h * useful, token_bytes=h * KV_BYTES_PER_TOKEN_LAYER,
                   weight_layer_ns=wns, h2d_gbps=max(1, round(scenario.h2d_gbps * read_eff)),
                   d2h_gbps=scenario.d2h_gbps)


# ------------------------------------------------------ HeteroKV + staged weights
def hkw_trace(p, path):
    """HeteroKV's rider schedule, with a fraction of each layer's weights kept in
    host memory and staged one layer ahead through the same copy stream."""
    c = p["case"]
    g = hk.LayerTrace(path, None)
    f = p["weight_offload"]
    nonatt = (c["baseline_layer_ns"] - c["resident_attention_ns"]) * (1 - f)
    qkv_ns = round(nonatt * c["pre_attention_fraction"])
    post_ns = round(nonatt) - qkv_ns
    wb = round(f * WEIGHT_BYTES / LAYERS)
    fetch_bytes = c["h2d_bytes_per_layer"] + wb
    kappa_ns = p["kappa"] * fetch_bytes / p["hbm_gbps"]
    main, nxt = [], []
    slot_free = [[] for _ in range(c["slots"])]
    for layer in range(LAYERS):
        name = f"layer_{layer}"
        if layer == 0:
            ready = g.fetch(name + "_on_demand", fetch_bytes, main)
        else:
            ready = list(dict.fromkeys(main + nxt))
        if layer + 1 < LAYERS:
            slot = (layer + 1) % c["slots"]
            nxt = g.fetch(f"layer_{layer+1}_prefetch", fetch_bytes, ready + slot_free[slot])
        main = g.compute(name + "_qkv", qkv_ns, ready)
        main = g.compute(name + "_resident_attention", c["resident_attention_ns"], main)
        if c["riders"]:
            main = g.writeback(name + "_new_token", c["d2h_bytes_per_layer"], main)
            main = g.compute(name + "_exposed_bookkeeping", c["host_rider_layer_ns"], main)
            main = g.compute(name + "_rider_attention", c["rider_attention_ns"], main)
        main = g.compute(name + "_landing", kappa_ns, main)
        slot_free[layer % c["slots"]] = main
        main = g.compute(name + "_projection_mlp", post_ns, main)
    g.save(path)
    return len(g.nodes)


def hkw_cases(hw, context, pool_gb, scenario, f, bare):
    # More HBM for KV: the freed weight bytes, less two weight staging slots.
    wslot = 2 * f * WEIGHT_BYTES / LAYERS
    extra_gb = (f * WEIGHT_BYTES - wslot) / 1e9
    from gh200_cases import Hardware
    for fields, meta in _cases_for_point(hw, context, pool_gb + extra_gb, scenario):
        if bare:
            fields = dict(fields, host_rider_layer_ns=0)
        tag = f"_w{int(f*1000)}" + ("_bare" if bare else "")
        yield dict(case_id=fields["case_id"] + tag, design=f"HeteroKV + {f:.0%} weights" + (" (no bookkeeping)" if bare else ""),
                   batch=fields["residents"] + fields["riders"], residents=fields["residents"], host=fields["riders"],
                   case=fields, weight_offload=f, kappa=scenario.kappa, hbm_gbps=hw.hbm_gbps,
                   h2d_gbps=scenario.h2d_gbps, d2h_gbps=scenario.d2h_gbps)


# --------------------------------------------------------------------------- run
def run_custom(p, upstream, out, builder):
    """Reuse hk.run_case's backend invocation with a custom trace builder."""
    original = hk.build_trace
    hk.build_trace = lambda case, path: builder(p, path)
    try:
        fake = hk.Case(case_id=p["case_id"], layers=LAYERS, residents=1, riders=0,
                       h2d_bytes_per_layer=0, d2h_bytes_per_layer=0,
                       h2d_gbps=p["h2d_gbps"], d2h_gbps=p["d2h_gbps"],
                       baseline_layer_ns=1, resident_attention_ns=0, rider_attention_ns=0,
                       host_rider_layer_ns=0)
        r = hk.run_case(fake, upstream, out)
    finally:
        hk.build_trace = original
    step_ms = r["step_ms"]
    return dict(step_ms=step_ms, tokens_per_s=p["batch"] * 1000 / step_ms, graph_nodes=r["graph_nodes"])


def job(task):
    kind, p, meta, upstream, work = task
    out = work / p["case_id"]
    if kind.startswith("heterokv"):
        r = hk.run_case(hk.Case(**p), upstream, out)
        row = dict(design="HeteroKV" + (" (no bookkeeping)" if kind.endswith("bare") else ""), batch=p["residents"] + p["riders"], residents=p["residents"],
                   host=p["riders"], step_ms=r["step_ms"], tokens_per_s=r["tokens_per_s"])
    else:
        builder = {"pie": pie_trace, "dak": dak_trace, "hkw": hkw_trace}[kind]
        r = run_custom(p, upstream, out, builder)
        row = dict(design=p["design"], batch=p["batch"], residents=p.get("residents", ""),
                   host=p.get("host", ""), resident_layers=p.get("resident_layers", ""), **r)
    row.update(meta, case_id=p["case_id"])
    return row


def tasks(points, upstream, work, dak_effs=(1.0,)):
    for hw, context, pool_gb, scenario in points:
        meta = dict(hardware=f"GH200-{hw.hbm_gb}GB", context=context, pool_gb=pool_gb,
                    scenario=scenario.name, h2d_gbps=scenario.h2d_gbps)
        for fields, _ in _cases_for_point(hw, context, pool_gb, scenario):
            yield ("heterokv", fields, meta, upstream, work)
            # Mechanism-only arm: drop the prototype's measured exposed
            # bookkeeping so every design pays data movement only.
            bare = dict(fields, case_id=fields["case_id"] + "_bare", host_rider_layer_ns=0)
            yield ("heterokv_bare", bare, meta, upstream, work)
        for variant, buffers in (("swap", 2), ("swap", 4), ("clean", 4)):
            for p in pie_cases(hw, context, pool_gb, scenario, variant, buffers):
                yield ("pie", p, meta, upstream, work)
        for eff in dak_effs:
            for p in dak_cases(hw, context, pool_gb, scenario, eff):
                yield ("dak", p, meta, upstream, work)
        for w in (0.05, 0.10, 0.15, 0.20, 0.30):
            for p in dak_cases(hw, context, pool_gb, scenario, 1.0, w):
                yield ("dak", p, meta, upstream, work)
            for bare in (False, True):
                for p in hkw_cases(hw, context, pool_gb, scenario, w, bare):
                    yield ("hkw", p, meta, upstream, work)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/competitors.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grid", choices=["target", "full"], default="target")
    a = ap.parse_args()
    if a.grid == "target":
        points = [(GH96, 14724, 16, DEFAULT)]
    else:
        points = [(hw, c, p, DEFAULT) for hw in (GH96,) for p in hw.kv_pools_gb
                  for c in (4096, 8192, 14724, 24576, 32768)]
        points += [(GH144, c, 64, DEFAULT) for c in (4096, 8192, 14724, 24576, 32768)]
        for rate in (105, 210, 838):
            points.append((GH96, 14724, 16, Scenario(f"link{rate}", h2d_gbps=rate,
                                                      d2h_gbps=round(rate * 371 / 419))))
        for pool in (24, 32, 48, 64):
            points.append((GH144, 14724, pool, DEFAULT))
    ts = list(tasks(points, a.upstream.resolve(), a.work.resolve(), dak_effs=(1.0, 0.5)))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(job, ts, chunksize=2))
    hk_rows = rows
    from run_study import write_table
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_table(a.out, hk_rows)
    print(f"{len(rows)} cases -> {a.out}")


if __name__ == "__main__":
    main()
