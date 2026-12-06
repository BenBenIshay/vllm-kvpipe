"""Extract device-busy time from independent A100 minimum-payload control traces."""

import argparse
import bisect
import collections
import gzip
import hashlib
import json
import statistics
from pathlib import Path


def duration(events):
    # Chrome X events are in microseconds (including when displayTimeUnit is ns).
    return 1000 * sum(event["dur"] for event in events)


def inspect_trace(path, rider_count):
    with gzip.open(path) as stream:
        trace = json.load(stream)
    events = trace["traceEvents"]
    gpu_kernels = [event for event in events if event.get("cat") == "kernel"]
    compute_stream = collections.Counter(
        event["tid"] for event in gpu_kernels if "rotary_embedding_kernel" in event["name"]
    ).most_common(1)[0][0]
    kernels = sorted((e for e in gpu_kernels if e["tid"] == compute_stream),
                     key=lambda event: event["ts"])
    starts = [event["ts"] for event in kernels]
    ranges = sorted((e for e in events if e.get("cat") == "gpu_user_annotation"
                     and e["name"] == "gpu_model_runner: forward" and e["tid"] == compute_stream),
                    key=lambda event: event["ts"])
    samples = collections.defaultdict(list)
    timed = ranges[3:]
    layer_count = 64
    skipped = collections.Counter()
    for window in timed:
        start = bisect.bisect_left(starts, window["ts"])
        end = bisect.bisect_left(starts, window["ts"] + window["dur"])
        forward = kernels[start:end]
        rotary = [i for i, e in enumerate(forward) if "rotary_embedding_kernel" in e["name"]]
        if len(rotary) != layer_count:
            skipped["incomplete layer count"] += 1
            continue
        # Qwen2.5 trace: input normalization, QKV projection, then rotary embedding.
        layer_starts = [i - 2 for i in rotary]
        if any(i < 0 or "norm_kernel" not in forward[i]["name"] or
               "gem" not in forward[i+1]["name"] for i in layer_starts):
            skipped["noncanonical kernel ordering"] += 1
            continue
        # Interior layers have unambiguous endpoints; the final layer precedes
        # vocabulary projection and sampling, which are separately accounted for.
        pieces = collections.defaultdict(list)
        for i,j in zip(layer_starts,layer_starts[1:]):
            layer = forward[i:j]
            flash = [k for k,e in enumerate(layer) if "flash_fwd_splitkv_kernel" in e["name"]]
            if len(flash) != (2 if rider_count else 1):
                skipped["noncanonical attention count"] += 1
                break
            def attn(index):
                k = flash[index]
                end = k + 1
                if end < len(layer) and "flash_fwd_splitkv_combine_kernel" in layer[end]["name"]:
                    end += 1
                return duration(layer[k:end])
            pieces["resident_attention_ns"].append(attn(0))
            pieces["rider_attention_ns"].append(attn(1) if rider_count else 0)
            pieces["prefix_to_resident_attention_ns"].append(duration(layer[:flash[0]]))
            pieces["layer_kernel_busy_ns"].append(duration(layer))
        if len(pieces["layer_kernel_busy_ns"]) != layer_count - 1:
            continue
        step_layer = statistics.mean(pieces["layer_kernel_busy_ns"])
        for name,values in pieces.items():
            samples[name].append(statistics.mean(values))
        samples["forward_kernel_busy_ns"].append(duration(forward))
        samples["nonlayer_forward_kernel_busy_ns"].append(duration(forward) - layer_count * step_layer)
        samples["forward_wall_ns_instrumented"].append(window["dur"] * 1000)
        if window is not timed[-1]:
            next_start = ranges[ranges.index(window) + 1]["ts"]
            stop = bisect.bisect_left(starts, next_start)
            samples["kernel_busy_ns_until_next_forward"].append(duration(kernels[start:stop]))
            samples["outside_forward_kernel_busy_ns"].append(duration(kernels[end:stop]))
    valid = len(samples["layer_kernel_busy_ns"])
    if valid < len(timed) * 0.75:
        raise ValueError(f"{path.name}: usable steps {valid}/{len(timed)}, reasons {skipped}")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"trace": path.name, "sha256": digest.hexdigest(), "riders": rider_count,
            "n_forward": len(ranges), "warmup_forward_excluded": 3,
            "samples": valid, "excluded": dict(skipped),
            "layer_sample_count_per_forward": layer_count-1,
            "compute_stream": compute_stream,
            "median": {name: statistics.median(values) for name,values in samples.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    args = parser.parse_args()
    result = [inspect_trace(args.traces / f"TR_c1024_minb_r{count}.json.gz", count)
              for count in (0, 3)]
    print(json.dumps(result, indent=2))
