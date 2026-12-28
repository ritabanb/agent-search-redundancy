"""Draw the two charts from the tables in results/."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#5c5c5c", "#e4e4e4"
STYLE = {  # colour-blind-safe colours, with a different shape for each family as well
    "gpt_oss": ("gpt-oss", "#257de0", "o"),
    "search_r1": ("Search-R1", "#f47230", "s"),
    "Autorefine": ("AutoRefine", "#00b894", "^"),
}
QUERY_SETS = {"hotpotqa-test": "HotpotQA", "msmarco-dev": "MS MARCO", "researchy_all": "Researchy Questions"}
CREDIT = "Data: ASQ (Pezzuti et al., PLOS ONE, 2026)"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def table(name):
    with open(ROOT / "results" / name, newline="") as f:
        return list(csv.DictReader(f))


def heading(fig, title, subtitle):
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.915, subtitle, fontsize=10.5, color=MUTED, va="top", linespacing=1.35)
    fig.text(0.02, 0.015, CREDIT, fontsize=9, color=MUTED)


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / name, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"figures/{name}")


def repeats_and_seen_documents():
    fig, ax = plt.subplots(figsize=(7, 6))
    for family, (label, colour, marker) in STYLE.items():
        for r in (r for r in table("by_collection.csv") if r["family"] == family):
            x, y = float(r["repeated_query_rate"]), float(r["seen_document_rate"])
            for metric, line in (("repeated_query_rate", ax.hlines), ("seen_document_rate", ax.vlines)):
                line(y if line == ax.hlines else x, float(r[f"{metric}_low"]), float(r[f"{metric}_high"]), color=colour, alpha=0.4, lw=1.3)
            ax.plot(x, y, marker, color=colour, ms=10, mec="white", mew=1.4)
            if int(r["later_searches"]) < 100:
                ax.annotate(f"only {r['later_searches']} searches", (x, y), xytext=(9, -15), textcoords="offset points", fontsize=9.5, color=MUTED)
    ax.set(xlim=(0, 0.55), ylim=(0, 0.7), xlabel="Searches that repeat an earlier query exactly",
           ylabel="Documents already seen, exact repeats removed")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(handles=[Line2D([], [], color=c, marker=m, ls="", ms=9, label=l) for l, c, m in STYLE.values()],
              loc="lower right", frameon=False)
    heading(fig, "New queries often bring back old documents",
            "Each point is one combination of agent, retriever and query set. Lines show 95% intervals.\nOnly searches after the first in a session are counted.")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.81, bottom=0.14)
    save(fig, "repeats_and_seen_documents.png")


def new_documents_by_step():
    rows = [r for r in table("new_documents_by_step.csv") if r["documents_requested"] == "3"]
    fig, axes = plt.subplots(1, 3, figsize=(7, 5.2), sharey=True, gridspec_kw={"width_ratios": [15, 7, 9]})
    for ax, (query_set, title) in zip(axes, QUERY_SETS.items()):
        for family, (_, colour, marker) in STYLE.items():
            lines = {}
            for r in rows:
                if (r["query_set"], r["family"]) == (query_set, family):
                    lines.setdefault((r["retriever"], r["model"]), []).append((int(r["step"]), float(r["new_documents"])))
            for (retriever, _), points in lines.items():
                fill = "white" if "electra" in retriever else colour
                ax.plot(*zip(*points), marker=marker, color=colour, lw=1.8, ms=6.5, mfc=fill, mec=colour, mew=1.5, clip_on=False, zorder=3)
        last = max(int(r["step"]) for r in rows if r["query_set"] == query_set)
        ax.set(xlim=(1.4, last + 0.6), ylim=(0, 3))
        ax.set_xticks(range(2, last + 1, 1 if last <= 5 else 2))
        ax.set_title(title, fontsize=11, loc="left")
    axes[0].set_ylabel("New documents per search (of 3)")
    fig.supxlabel("Position of the search in the session", fontsize=11, y=0.155)
    keys = [Line2D([], [], color=c, marker=m, ls="", ms=8, label=l) for l, c, m in STYLE.values()]
    keys += [Line2D([], [], color=MUTED, marker="o", mfc=f, ls="", ms=8, label=l) for l, f in (("BM25", MUTED), ("BM25 + re-ranking", "white"))]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=5, frameon=False, fontsize=10, columnspacing=1.2, handletextpad=0.3)
    heading(fig, "Later searches find fewer new documents",
            "Collections returning 3 documents per search, exact repeats included. Steps reached by\nfewer than 500 sessions are hidden, and later steps contain only longer sessions.")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.77, bottom=0.25, wspace=0.09)
    save(fig, "new_documents_by_step.png")


if __name__ == "__main__":
    repeats_and_seen_documents()
    new_documents_by_step()
