"""Audit manifests against the supplied protocol and measured visual links."""
import json
import os
from itertools import combinations
from collections import Counter

from split_dataset import AUDIT, BASE, PARTS, assign, filename, read
from fingerprints import RAW


def identities(rows: list) -> set:
    return {t for r in rows for t in r["video_id"].split("/")[1].split("_")[:-1]}


def validate() -> dict:
    """Verify full rows, membership, reproducibility and pairwise isolation."""
    rows = read(BASE / "grouping_manifest.csv")
    original = read(AUDIT / "dataset_analysis.csv")
    pairs = read(BASE / "visual_pairs.csv")
    assign(original, pairs)
    assert rows == [{k: str(v) for k, v in row.items()} for row in original]
    lookup = {r["video_id"]: r for r in rows}
    assert len(rows) == len(lookup) == 1203
    protocol = {(name, label) for label, name in
                (line.split() for line in (RAW / "List_of_testing_videos.txt").read_text().splitlines() if line.strip())}
    parts = {p: read(BASE / filename(p)) for p in PARTS}
    assert len(protocol) == 100
    assert protocol == {(r["video_id"], r["label"]) for r in parts["test"]}
    summary = dict(seed=42, partitions={}, intersections={})
    for p, group in parts.items():
        assert group == [r for r in rows if r["split"] == p]
        assert all(r["label"] == str(int(r["source"] != "Celeb-synthesis")) for r in group)
        summary["partitions"][p] = dict(total=len(group), groups=len({r["group_id"] for r in group}),
            labels=Counter(r["label"] for r in group), sources=Counter(r["source"] for r in group),
            identity_tokens=sorted(identities(group)))
    for a, b in combinations(PARTS[:3], 2):
        counts = {key: len({r[key] for r in parts[a]} & {r[key] for r in parts[b]})
                  for key in ("video_id", "family", "group_id", "sha256")}
        counts["visual"] = sum({lookup[x["left"]]["split"], lookup[x["right"]]["split"]} == {a,b}
                               for x in pairs)
        assert not any(counts.values()), counts
        counts["shared_ids"] = sorted(identities(parts[a]) & identities(parts[b]))
        summary["intersections"][a+"-"+b] = counts
    checks = read(BASE / "family_checks.csv")
    assert len(checks) == 795
    summary.update(visual_links=len(pairs),
                   cross_family_links=sum(lookup[x["left"]]["family"] != lookup[x["right"]]["family"] for x in pairs),
                   corroborated=sum(int(c["first_supported"]) for c in checks),
                   ambiguous_supported=sum(int(c["first_supported"]) for c in checks if c["timing_candidates"] != "1"))
    return summary


def render(stats: dict) -> None:
    """Publish counts and a stacked distribution chart."""
    os.environ["MPLCONFIGDIR"] = str(BASE)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (BASE / "split_statistics.json").write_text(json.dumps(stats, indent=2)+"\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, categories in zip(axes, ["labels", "sources"],
            [{"0":"FAKE", "1":"REAL"}, {s:s for s in ("Celeb-synthesis", "Celeb-real", "YouTube-real")}]):
        base = [0]*4
        for (k, label), color in zip(categories.items(), ["#cf583b", "#167877", "#43599c"]):
            values = [stats["partitions"][p][key].get(k, 0) for p in PARTS]
            ax.bar(PARTS, values, bottom=base, label=label, color=color)
            base = [x+y for x,y in zip(base, values)]
        for i, n in enumerate(base):
            ax.text(i, n+8, str(n), ha="center")
        ax.set_title("Videos by "+key)
        ax.legend()
        ax.set_ylim(0, max(base)*1.13)
    fig.savefig(BASE / "split_distribution.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    stats = validate()
    render(stats)
    print("Protocol, partition coverage and isolation passed")
