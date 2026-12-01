"""Turn results.csv into the four plots and a table of the same numbers."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

# Fixed colour + marker per algorithm (colour-blind safe, distinct in greyscale).
STYLE = {
    "ring": ("Ring", "#257de0", "o"),
    "recursive_doubling": ("Recursive doubling", "#f47230", "s"),
    "swing": ("Swing", "#00b894", "^"),
    "binary_tree": ("Binary tree", "#257de0", "o"),
    "binomial_tree": ("Binomial tree", "#f47230", "s"),
}
TITLES = {"allgather": "AllGather", "broadcast": "Broadcast"}


def human_size(n, _=None):
    for unit, factor in (("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= factor:
            return f"{n / factor:g} {unit}"
    return f"{n:g} B"


def plot(rows, sweep, collective, outdir):
    rows = [r for r in rows if r["sweep"] == sweep and r["collective"] == collective]
    if not rows:
        return
    x_key = "bytes" if sweep == "size" else "ranks"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    for algorithm, (label, color, marker) in STYLE.items():
        points = sorted((r for r in rows if r["algorithm"] == algorithm),
                        key=lambda r: int(r[x_key]))
        if not points:
            continue
        x = [int(r[x_key]) for r in points]
        ms = lambda key: [float(r[key]) * 1e3 for r in points]
        ax.plot(x, ms("median_s"), label=label, color=color, marker=marker,
                linewidth=2, markersize=6)
        ax.fill_between(x, ms("p25_s"), ms("p75_s"), color=color,
                        alpha=0.15, linewidth=0)

    x_values = sorted({int(r[x_key]) for r in rows})
    if sweep == "size":
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(x_values)
        ax.xaxis.set_major_formatter(FuncFormatter(human_size))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        per = " per rank" if collective == "allgather" else ""
        ax.set_xlabel(f"Message size{per}")
        subtitle = f"{rows[0]['ranks']} ranks"
    else:
        ax.set_xticks(x_values)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Number of ranks")
        per = " per rank" if collective == "allgather" else ""
        subtitle = f"{human_size(int(rows[0]['bytes']))}{per}"

    ax.set_ylabel("Completion time (ms)")
    ax.set_title(f"{TITLES[collective]}, {subtitle} (median, shaded 25th-75th percentile)",
                 fontsize=11)
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = outdir / f"{collective}_vs_{x_key}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def write_table(rows, outdir):
    """Markdown tables of median completion times (ms)."""
    lines = []
    for sweep, x_key in (("size", "bytes"), ("ranks", "ranks")):
        for collective in TITLES:
            subset = [r for r in rows
                      if r["sweep"] == sweep and r["collective"] == collective]
            if not subset:
                continue
            algorithms = [a for a in STYLE if any(r["algorithm"] == a for r in subset)]
            value = {(int(r[x_key]), r["algorithm"]): float(r["median_s"]) * 1e3
                     for r in subset}
            fixed = (f"{subset[0]['ranks']} ranks" if sweep == "size"
                     else human_size(int(subset[0]["bytes"])))
            lines += [f"### {TITLES[collective]} vs {x_key} ({fixed}), median ms", "",
                      "| " + " | ".join([x_key] + [STYLE[a][0] for a in algorithms]) + " |",
                      "|" + "---:|" * (len(algorithms) + 1)]
            for x in sorted({x for x, _ in value}):
                name = human_size(x) if x_key == "bytes" else str(x)
                lines.append("| " + " | ".join(
                    [name] + [f"{value[x, a]:.3f}" for a in algorithms]) + " |")
            lines.append("")
    path = outdir / "tables.md"
    path.write_text("\n".join(lines))
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=Path("results/results.csv"))
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    args = ap.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    args.outdir.mkdir(parents=True, exist_ok=True)
    for sweep in ("size", "ranks"):
        for collective in TITLES:
            plot(rows, sweep, collective, args.outdir)
    write_table(rows, args.outdir)


if __name__ == "__main__":
    main()
