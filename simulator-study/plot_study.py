"""Draw the A100 validation and the GH200 throughput curves from completed runs."""

import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


RESULTS = Path(__file__).resolve().parent / "results"


def rows(filename):
    with (RESULTS / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    a100 = [row for row in rows("a100.csv") if int(row["context_tokens"]) == 1024]
    gh = [row for row in rows("gh200.csv") if row["hardware"] == "GH200-96GB"
          and int(row["kv_pool_gb"]) == 16 and int(row["context_tokens"]) == 14724]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    colors = {"navy": "#16426a", "orange": "#b95118", "teal": "#007464", "gray": "#616b76"}
    counts = sorted({int(row["riders"]) for row in a100})
    groups = [[row for row in a100 if int(row["riders"]) == r] for r in counts]
    observations = [[float(row["measured_step_ms"]) for row in group] for group in groups]
    estimates = [median(float(row["step_ms"]) for row in group) for group in groups]
    ax.fill_between(counts, [min(x) for x in observations], [max(x) for x in observations],
                    color=colors["navy"], alpha=.18, label="Measured range across runs")
    ax.plot(counts, [median(x) for x in observations], "o-", color=colors["navy"], label="Measured median")
    ax.plot(counts, estimates, "s--", color=colors["orange"], label="Simulated median", markersize=4)
    ax.set(title="A100 validation", xlabel="Riders added to one resident", ylabel="Decode step (ms)")
    ax.legend(loc="upper left", fontsize=8)
    for scenario, label, color, marker in [
            ("nominal", "Nominal link", colors["navy"], "o"),
            ("half_link", "Half link bandwidth", colors["orange"], "^"),
            ("serialized_fetch", "No copy/compute overlap", colors["gray"], "s")]:
        series = sorted((row for row in gh if row["scenario"] == scenario), key=lambda x: int(x["riders"]))
        bx.plot([int(row["riders"]) for row in series], [float(row["tokens_per_s"]) for row in series],
                color=color, marker=marker, markersize=3.5, label=label)
    baseline = float(next(row for row in gh if row["scenario"] == "nominal" and row["riders"] == "0")["tokens_per_s"])
    bx.axhline(baseline, linestyle=":", color=colors["teal"], label="Resident-only baseline")
    bx.set(title="GH200 projection", xlabel="Riders added to three residents", ylabel="Total decode tokens/s")
    bx.legend(loc="lower center", bbox_to_anchor=(0.5, -0.39), ncol=2, fontsize=8)
    for panel in (ax, bx):
        panel.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        panel.grid(axis="y", alpha=.22)
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS / "decode_curves.png", dpi=180, bbox_inches="tight")
    fig.savefig(RESULTS / "decode_curves.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
