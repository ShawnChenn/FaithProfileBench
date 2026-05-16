#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Enrich merged_all_pattern_judged.json: add formatted interaction history text
to each of the 532 records as a new field "interaction_history_text".
"""

import json, os, sys

sys.stdout.reconfigure(encoding='utf-8')

HISTORY_FILES = {
    "TripAdvisor": "Trip_train_with_labels_len70.jsonl",
    "Amazon Movies&TV": "Amazon-MT-train_with_labels_len70.jsonl",
    "Yelp2019": "Yelp2019-train_with_labels_len70.jsonl",
}


def load_histories(hist_dir):
    all_data = {}
    for ds, fn in HISTORY_FILES.items():
        fp = os.path.join(hist_dir, fn)
        if not os.path.exists(fp):
            print(f"  [warn] not found: {fp}")
            continue
        ud = {}
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                l = line.strip()
                if l:
                    rec = json.loads(l)
                    ud[rec["user_id"]] = rec
        all_data[ds] = ud
        print(f"  {ds}: {len(ud)} users")
    return all_data


def fmt_hist(rec, ds):
    lines = []
    titles = rec.get("historyList", [])
    reviews = rec.get("reviewList", [])
    ratings = rec.get("ratingList", [])

    if ds == "TripAdvisor":
        extra = rec.get("cityList", [])
        label, elabel = "Hotel", "City"
    elif ds == "Amazon Movies&TV":
        extra = rec.get("categoryList", [])
        label, elabel = "Title", "Category"
    else:
        extra = rec.get("categoryList", [])
        label, elabel = "Business", "Category"

    for i, t in enumerate(titles):
        r = ratings[i] if i < len(ratings) else "N/A"
        rv = reviews[i] if i < len(reviews) else ""
        ex = extra[i] if i < len(extra) else ("N/A" if ds == "TripAdvisor" else [])
        if ds != "TripAdvisor":
            ex = " > ".join(ex) if isinstance(ex, list) and ex else "N/A"
        s = ("like" if r >= 4 else "dislike" if r <= 2 else "neutral") if isinstance(r, (int, float)) else "?"
        e = f"[{i+1}] {label}: {t} | {elabel}: {ex} | Rating: {r}/5 ({s})"
        if rv:
            e += f" | Review: {rv}"
        lines.append(e)
    return "\n".join(lines)


def main():
    sd = os.path.dirname(os.path.abspath(__file__))
    inp = os.path.join(sd, "..", "data_curation", "merged_all_pattern_judged.json")
    hd = os.path.join(sd, "..", "original_history")
    out = os.path.join(sd, "merged_all_pattern_judged_with_history.json")

    print("Loading input...")
    with open(inp, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["results"]
    print(f"  {len(items)} items")

    print("Loading histories...")
    histories = load_histories(hd)

    matched = 0
    skipped = 0
    for item in items:
        uid = item["user_id"]
        ds = item["dataset"]
        dh = histories.get(ds, {})
        if uid in dh:
            item["interaction_history_text"] = fmt_hist(dh[uid], ds)
            matched += 1
        else:
            item["interaction_history_text"] = ""
            skipped += 1

    data["results"] = items
    data["metadata"]["history_enriched"] = True
    data["metadata"]["matched_histories"] = matched
    data["metadata"]["skipped_no_history"] = skipped

    print(f"\nWriting to {out} ...")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Done! matched={matched}, skipped={skipped}")
    print(f"Output: {out} ({os.path.getsize(out)/1024/1024:.1f} MB)")


if __name__ == "__main__":
    main()
