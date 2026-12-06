"""Replay one mixed HeteroKV decode step with LLMServingSim 2.0's ASTRA backend.

The inputs are per-layer timing and traffic primitives, not a proposed duration
for the mixed step. The pinned upstream Chakra converter builds the nodes and
the simulator schedules them. See adapter.md for field definitions and scope.
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess


@dataclass(frozen=True)
class HBM:
    gbps: int
    weight_bytes_per_layer: int
    resident_kv_bytes_per_layer: int
    rider_kv_bytes_per_layer: int
    chunk_bytes: int = 8 * 1024 * 1024
    qkv_weight_bytes_per_layer: int | None = None

    def __post_init__(self):
        counts = (self.gbps, self.weight_bytes_per_layer, self.resident_kv_bytes_per_layer,
                  self.rider_kv_bytes_per_layer, self.chunk_bytes)
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("HBM rates and byte counts must be nonnegative integers")
        if min(self.gbps, self.chunk_bytes) < 1:
            raise ValueError("HBM bandwidth and chunk size must be positive")
        qkv = self.qkv_weight_bytes_per_layer
        if qkv is not None and (type(qkv) is not int or not 0 <= qkv <= self.weight_bytes_per_layer):
            raise ValueError("QKV weight bytes must be an integer between zero and total layer weight bytes")


@dataclass(frozen=True)
class Case:
    case_id: str
    layers: int
    residents: int
    riders: int
    h2d_bytes_per_layer: int
    d2h_bytes_per_layer: int
    h2d_gbps: float
    d2h_gbps: float
    baseline_layer_ns: float
    resident_attention_ns: float
    rider_attention_ns: float
    host_rider_layer_ns: float
    contention_ns_per_layer: float = 0
    prefix_ns: float = 0
    suffix_ns: float = 0
    pre_attention_fraction: float = 0
    slots: int = 2
    serialized_fetch: bool = False
    hbm: dict | None = None

    def __post_init__(self):
        for key in ("layers", "residents", "riders", "slots", "h2d_bytes_per_layer",
                    "d2h_bytes_per_layer"):
            value = getattr(self, key)
            if type(value) is not int or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if self.layers < 1 or self.residents < 1 or self.slots < 2:
            raise ValueError("the adapter needs a resident batch, positive depth and at least two slots")
        for key, value in vars(self).items():
            if isinstance(value, (float, int)) and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be finite and nonnegative")
        if min(self.h2d_gbps, self.d2h_gbps) < 1:
            raise ValueError("the upstream memory backend requires at least one decimal GB/s")
        if self.baseline_layer_ns <= 0 or self.resident_attention_ns > self.baseline_layer_ns:
            raise ValueError("resident attention must be included in the positive baseline layer time")
        if self.pre_attention_fraction > 1:
            raise ValueError("pre_attention_fraction is a fraction of non-attention time")
        if self.riders == 0 and any((self.rider_attention_ns, self.host_rider_layer_ns,
                                      self.contention_ns_per_layer, self.h2d_bytes_per_layer,
                                      self.d2h_bytes_per_layer)):
            raise ValueError("resident-only cases must have zero rider costs and byte counts")
        if self.hbm is not None:
            physical = HBM(**self.hbm)
            if self.contention_ns_per_layer != 0:
                raise ValueError("use byte-level HBM contention or a landing penalty, not both")
            if self.riders == 0 and physical.rider_kv_bytes_per_layer:
                raise ValueError("resident-only cases cannot read rider KV from HBM")


class LayerTrace:
    """Keep the upstream node objects and their dependencies in emission order."""

    def __init__(self, path, hbm):
        from chakra.src.converter.llm_converter import LLMConverter

        self.converter = LLMConverter(str(path), str(path), 1)
        self.nodes = []
        self.hbm = hbm

    def emit(self, node, parents):
        node.data_deps.extend(dict.fromkeys(parents))
        self.nodes.append(node)
        return [node.id]

    def compute(self, name, ns, parents):
        if round(ns) == 0:
            return parents
        # This LLMServingSim fork interprets the Chakra duration field in ns.
        return self.emit(self.converter.get_comp_node(name, round(ns)), parents)

    def operator(self, name, ns, nbytes, parents):
        """Preserve isolated op duration, placing its actual reads on shared HBM.

        For chunk i we advance the isolated timing to i's cumulative fraction
        of the op and subtract the service ASTRA gives that many local bytes.
        This keeps a free-running DMA from having to queue behind an entire
        layer's worth of weight reads, and avoids cumulative rounding drift.
        """
        if not self.hbm or not nbytes:
            return self.compute(name, ns, parents)
        if nbytes / self.hbm.gbps > ns + 1:
            raise ValueError(f"{name}: isolated duration is shorter than its physical HBM reads")
        elapsed = 0
        for offset in range(0, nbytes, self.hbm.chunk_bytes):
            size = min(self.hbm.chunk_bytes, nbytes-offset)
            node = self.converter.get_memory_load_node(name, "GPU_read", "LOCAL", size)
            parents = self.emit(node, parents)
            elapsed += size // self.hbm.gbps
            target = round(ns * (offset + size) / nbytes)
            parents = self.compute(name + "_residual", max(0, target - elapsed), parents)
            elapsed = max(target, elapsed)
        return parents

    def transfer(self, name, nbytes, parents, inbound):
        if not nbytes:
            return parents
        limit = self.hbm.chunk_bytes if self.hbm else nbytes
        for offset in range(0, nbytes, limit):
            size = min(limit, nbytes - offset)
            if inbound:
                move = self.converter.get_memory_load_node(name, "KV", "REMOTE", size)
            else:
                move = self.converter.get_memory_store_node(name, "KV", "CXL", size)
            completed = self.emit(move, parents)
            if self.hbm:
                # The two endpoints serve one chunk concurrently. The next
                # chunk can proceed only once both finish. A finite chunk
                # size is an approximation to continuously streamed DMA.
                if inbound:
                    local = self.converter.get_memory_store_node(name, "DMA_write", "LOCAL", size)
                else:
                    local = self.converter.get_memory_load_node(name, "DMA_read", "LOCAL", size)
                completed += self.emit(local, parents)
            parents = completed
        return parents

    def fetch(self, name, nbytes, parents):
        return self.transfer(name, nbytes, parents, True)

    def writeback(self, name, nbytes, parents):
        # A second analytical endpoint supplies an independent return direction.
        # CXL is just its upstream routing enum; this graph has no physical CXL.
        return self.transfer(name, nbytes, parents, False)

    def save(self, path):
        from chakra.src.third_party.utils.protolib import encodeMessage

        with path.open("wb") as stream:
            encodeMessage(stream, self.converter.get_global_metadata())
            for node in self.nodes:
                encodeMessage(stream, node)


def build_trace(case, path):
    hbm = HBM(**case.hbm) if case.hbm else None
    graph = LayerTrace(path, hbm)
    main = graph.compute("step_prefix", case.prefix_ns, [])
    nonattention = case.baseline_layer_ns - case.resident_attention_ns
    qkv_ns = round(nonattention * case.pre_attention_fraction)
    post_ns = round(nonattention) - qkv_ns
    weight_bytes = hbm.weight_bytes_per_layer if hbm else 0
    if hbm and hbm.qkv_weight_bytes_per_layer is not None:
        qkv_bytes = hbm.qkv_weight_bytes_per_layer
    else:
        qkv_bytes = round(weight_bytes * case.pre_attention_fraction)
    next_fetch = []
    slot_free = [[] for _ in range(case.slots)]
    for layer in range(case.layers):
        name = f"layer_{layer}"
        main = graph.operator(name + "_qkv", qkv_ns, qkv_bytes, main)
        main = graph.operator(name + "_resident_attention", case.resident_attention_ns,
                              hbm.resident_kv_bytes_per_layer if hbm else 0, main)
        if case.riders:
            # stream_layer runs at the rider override, after the resident pass.
            if layer == 0 or case.serialized_fetch:
                ready = graph.fetch(name + "_on_demand", case.h2d_bytes_per_layer, main)
            else:
                ready = list(dict.fromkeys(main + next_fetch))
            if layer + 1 < case.layers and not case.serialized_fetch:
                slot = (layer + 1) % case.slots
                next_fetch = graph.fetch(f"layer_{layer+1}_prefetch", case.h2d_bytes_per_layer,
                                         ready + slot_free[slot])
            # Deferred scatter on the CPU does not remove current-stream ordering
            # of the pinned D2H copy with later GPU work in the published code.
            main = graph.writeback(name + "_new_token", case.d2h_bytes_per_layer, ready)
            main = graph.compute(name + "_exposed_bookkeeping", case.host_rider_layer_ns, main)
            main = graph.operator(name + "_rider_attention", case.rider_attention_ns,
                                  hbm.rider_kv_bytes_per_layer if hbm else 0, main)
            main = graph.compute(name + "_landing_sensitivity", case.contention_ns_per_layer, main)
            slot_free[layer % case.slots] = main
        main = graph.operator(name + "_projection_mlp", post_ns, weight_bytes - qkv_bytes, main)
    graph.compute("step_suffix", case.suffix_ns, main)
    graph.save(path)
    return len(graph.nodes)


def run_case(case, upstream, out, binary=None):
    astra = upstream.resolve() / "astra-sim"
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trace = out / "step.0.et"
    nodes = build_trace(case, trace)
    # AnalyticalMemory currently stores mem_bw as uint64_t GB/s (bytes/ns).
    link_rates = [round(case.h2d_gbps), round(case.d2h_gbps)]
    def endpoint(gbps):
        return {"memory-type": "PER_NODE_MEMORY_EXPANSION", "mem-bw": gbps,
                "mem-latency": 0, "num-devices": 1}
    hbm_gbps = case.hbm["gbps"] if case.hbm is not None else 1
    memory = {"local_mem": endpoint(hbm_gbps), "remote_mem": endpoint(link_rates[0]),
              "cxl_mem": endpoint(link_rates[1])}
    (out / "memory.json").write_text(json.dumps(memory, indent=2))
    shutil.copyfile(astra / "inputs/system/system.json", out / "system.json")
    (out / "network.yml").write_text("topology: [FullyConnected]\nnpus_count: [1]\n"
                                      "bandwidth: [1.0]\nlatency: [0.0]\n")
    if binary is None:
        binary = astra / "build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra"
    command = [str(binary.resolve()), "--workload-configuration=step",
               "--memory-configuration=memory.json", "--network-configuration=network.yml",
               "--system-configuration=system.json", "--start-npu-ids=0", "--end-npu-ids=0"]
    proc = subprocess.run(command, cwd=out, input="exit\n", stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=120)
    (out / "astra.log").write_text(proc.stdout)
    match = re.search(r"sys\[0\] iteration \d+ finished, (\d+) cycles", proc.stdout)
    if proc.returncode or match is None:
        raise RuntimeError(f"ASTRA replay failed (exit {proc.returncode}): {proc.stdout[-1200:]}")
    cycles = int(match.group(1))
    if cycles <= 0:
        raise RuntimeError("empty step reported by ASTRA")
    token_rate = (case.residents + case.riders) * 1e9 / cycles
    result = {"case_id": case.case_id, "step_cycles": cycles, "step_ms": cycles / 1e6,
              "tokens_per_second": token_rate, "tokens_per_s": token_rate,
              "h2d_bytes": case.layers * case.h2d_bytes_per_layer,
              "d2h_bytes": case.layers * case.d2h_bytes_per_layer,
              "backend_h2d_gbps": link_rates[0], "backend_d2h_gbps": link_rates[1],
              "graph_nodes": nodes}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    case = Case(**json.loads(args.case.read_text()))
    print(json.dumps(run_case(case, args.upstream, args.out, args.binary)))


if __name__ == "__main__":
    main()
