"""Describe failures, coverage and paired differences without changing detector settings."""
from collections import Counter, defaultdict
import json
from statistics import mean
from detect_faces import BASE,ROOT,read


def main() -> None:
    stats = json.loads((BASE/"face_statistics.json").read_text())
    rows = read(BASE/"face_metadata.csv")
    families = {r["video_id"]: r["family"] for r in read(ROOT/"03_dataset_splitting/grouping_manifest.csv")}
    by_video = defaultdict(list)
    by_family = defaultdict(lambda:defaultdict(list))
    expected = set()
    statuses = Counter()
    for r in rows:
        status = r["detection_status"]
        statuses[status]+=1
        if status=="ok":
            expected.add(r["face_path"])
        by_video[r["video_id"]].append(int(status!="ok"))
        by_family[families[r["video_id"]]][r["label"]].append(int(status!="ok"))
    actual = {str(p.relative_to(ROOT)) for p in (ROOT/"data/faces").glob("*/*/*.png")}
    if actual != expected or any(len(v)!=20 for v in by_video.values()):
        raise ValueError((len(actual-expected),len(expected-actual)))
    matched = [100*(mean(g["0"])-mean(g["1"])) for g in by_family.values() if len(g)==2]
    stats.update(statuses=statuses,videos=len(by_video),
                 videos_without_face=[k for k,v in by_video.items() if all(v)],
                 videos_with_failures=sum(any(v) for v in by_video.values()),
                 coverage_histogram=Counter(len(v)-sum(v) for v in by_video.values()),
                 matched_families=len(matched),matched_gap_pp=mean(matched),
                 multiple_candidates=sum(int(r["candidate_count"] or 0)>1 for r in rows))
    (BASE/"face_statistics.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps({k:v for k,v in stats.items() if k not in ("partition_source","partition_label")},indent=2))


if __name__=="__main__":
    main()
