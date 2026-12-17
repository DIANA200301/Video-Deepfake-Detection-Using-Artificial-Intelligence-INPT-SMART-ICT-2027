"""Report inventory totals separately from successfully decoded statistics."""
import json
import os
import csv
import statistics
from collections import Counter
from pathlib import Path

from overlap import export

os.environ["MPLCONFIGDIR"] = str(Path(__file__).resolve().parent)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report() -> None:
    """Generate Markdown and a PNG for one manifest."""
    with Path("dataset_analysis.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    evidence = export(rows)
    good = [r for r in rows if r["status"] == "ok"]
    sources = Counter(r["source"] for r in rows)
    fake = sum(r["label"] == "0" for r in rows)
    lines = [f"# Celeb-DF · inventory and decode coverage", "",
             f"{len(rows)} paths, {fake} fake ({fake/len(rows):.2%}), {len(rows)-fake} real.",
             "", f"Decode status {dict(Counter(r['status'] for r in rows))}", ""]
    distributions = {}
    for part in ("development", "test"):
        group = [r for r in rows if r["partition"] == part]
        distributions[part] = dict(real=sum(r["label"] == "1" for r in group),
                                   fake=sum(r["label"] == "0" for r in group),
                                   sources=Counter(r["source"] for r in group))
        counts = Counter(r["source"] for r in rows if r["partition"] == part)
        lines.extend([f"{part} ({sum(counts.values())}) {dict(counts)}", ""])
    lines.extend(["Only successful decodes contribute below. Duration uses decoded frames / FPS.",
                  "", "|Measure|N|Min|Median|Mean|Max|", "|---|---|---|---|---|---|"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    axis = axes[0, 0]
    for label, offset, color in [("real", -0.18, "teal"), ("fake", 0.18, "coral")]:
        values = [v[label] for v in distributions.values()]
        bars = axis.bar([offset, 1+offset], values, width=.36, color=color, label=label)
        axis.bar_label(bars)
    axis.set_xticks([0, 1], list(distributions))
    axis.margins(y=.15)
    axis.legend()
    axis.set_title("Videos by partition")
    metrics = {}
    for key, ax in zip(("fps", "seconds", "decoded", "width", "height", "bytes"),
                       [*axes.flat[1:], None, None, None]):
        values = [float(r[key]) for r in good]
        if values:
            stats = [min(values), statistics.median(values), statistics.mean(values), max(values)]
            metrics[key] = dict(zip(["min", "median", "mean", "max"], stats))
            metrics[key].update(total=sum(values), stdev=statistics.pstdev(values))
            lines.append(f"|{key}|{len(values)}|" + "|".join(f"{x:.3f}" for x in stats) + "|")
        if ax is not None:
            ax.hist(values, bins="auto", color="teal")
            ax.set_title(f"{key} (n={len(values)})")
    sizes = Counter(f"{r['width']}×{r['height']}" for r in good)
    lines.extend(["", "![Distributions](class_distribution.png)", "",
                  f"Distinct SHA-256 values {evidence['unique_hashes']}. "
                  f"Duplicate groups {len(evidence['duplicate_groups'])}.",
                  f"Shared celebrity IDs {len(evidence['shared_ids'])}. "
                  f"Shared candidate clip keys {len(evidence['shared_candidate_keys'])}.",
                  "", "Resolution counts and link diagnostics are in dataset_statistics.json."])
    fig.savefig("class_distribution.png")
    plt.close(fig)
    Path("test_report.md").write_text("\n".join(lines) + "\n\nSee execution.log for unit and integration test results.\n")
    summary = dict(total=len(rows), real=len(rows)-fake, fake=fake,
                   fake_fraction=fake/len(rows), sources=sources,
                   partitions=Counter(r["partition"] for r in rows),
                   status=Counter(r["status"] for r in rows),
                   successful_decode_statistics=metrics, resolutions=sizes)
    summary.update(overlap=evidence, by_partition=distributions,
                   fps_counts=Counter(r["fps"] for r in good),
                   failures=[r["video_id"] for r in rows if r["status"] != "ok"])
    Path("dataset_statistics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    for path in sorted(Path("../ai_engine").rglob("*.py")):
        print(path, path.stat().st_size, "bytes")
    report()
