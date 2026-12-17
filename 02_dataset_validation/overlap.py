"""Investigate candidate relationships without assigning splits."""
import csv
import re
from collections import defaultdict, Counter
from pathlib import Path


def relationships(rows: list[dict]) -> dict:
    """Compare both possible filename roles against the real clip inventory."""
    hashes = defaultdict(list)
    identities = defaultdict(set)
    clips = defaultdict(set)
    real = {r["video_id"]: r for r in rows if r["source"] == "Celeb-real"}
    families = defaultdict(list)
    graph = defaultdict(set)
    candidates = []
    hits = Counter()
    match_patterns = Counter()
    for row in rows:
        name, part = row["video_id"], row["partition"]
        if row["sha256"]:
            hashes[row["sha256"]].append(row)
        if row["source"] == "YouTube-real":
            continue
        tokens = Path(name).stem.split("_")
        if not all(re.fullmatch("id[0-9]+", x) for x in tokens[:-1]) or not tokens[-1].isdigit():
            raise ValueError(name)
        identities[part].update(tokens[:-1])
        key = f"Celeb-real/{tokens[0]}_{tokens[-1]}.mp4"
        families[key].append(row)
        if part == "development":
            for token in tokens[:-1]:
                graph[token].update(tokens[:-1])
        if name in real:
            clips[part].add(name)
            continue
        matches = []
        for position, identity in enumerate(tokens[:-1], 1):
            key = f"Celeb-real/{identity}_{tokens[-1]}.mp4"
            original = real.get(key)
            if not original:
                continue
            hits[position] += 1
            same = all(row[k] == original[k] for k in ("decoded", "fps"))
            if same and row["status"] == original["status"] == "ok":
                matches.append(position)
                clips[part].add(key)
                candidates.append(dict(synthetic=name, partition=part, position=position,
                                       candidate=key, candidate_partition=original["partition"],
                                       width_delta=int(row["width"])-int(original["width"]),
                                       height_delta=int(row["height"])-int(original["height"])))
        match_patterns[",".join(map(str, matches)) or "none"] += 1
    shared = clips["development"] & clips["test"]
    for c in candidates:
        c["shared_key"] = c["candidate"] in shared
    duplicates = [[r["video_id"] for r in group] for group in hashes.values() if len(group) > 1]
    components = []
    while graph:
        pending = {next(iter(graph))}
        component = set()
        while pending:
            token = pending.pop()
            component.add(token)
            pending.update(graph.pop(token) - component)
        components.append(sorted(component))
    shared_families = {key: Counter(r["partition"] for r in group)
                       for key, group in families.items() if len({r["partition"] for r in group}) > 1}
    return dict(first_id_families=len(families), shared_first_id_families=shared_families,
                family_members_by_partition={part: sum(counts[part] for counts in shared_families.values())
                                             for part in ("development", "test")},
                development_identity_components=components,
                unique_hashes=len(hashes), duplicate_groups=duplicates,
                cross_partition_duplicates=sum(len({r["partition"] for r in g}) > 1
                                                for g in hashes.values()),
                identities={p: sorted(ids) for p, ids in identities.items()},
                shared_ids=sorted(identities["development"] & identities["test"]),
                unknown_youtube=sum(r["source"] == "YouTube-real" for r in rows),
                filename_hits_by_position=dict(hits), metadata_matches=dict(match_patterns),
                shared_candidate_keys=sorted(shared),
                direct_cross_partition_pairs=sum(c["partition"] != c["candidate_partition"]
                                                  for c in candidates),
                candidates=candidates)


def export(rows: list[dict]) -> dict:
    """Save individual links and return aggregate evidence."""
    result = relationships(rows)
    links = result.pop("candidates")
    with Path("candidate_links.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["synthetic", "partition", "position",
                                                   "candidate", "candidate_partition", "width_delta", "height_delta", "shared_key"])
        writer.writeheader()
        writer.writerows(links)
    return result
