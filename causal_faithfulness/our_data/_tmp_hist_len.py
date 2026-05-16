import json, os, sys
sys.stdout.reconfigure(encoding='utf-8')

HISTORY_FILES = {
    "Amazon Movies&TV": "../../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl",
    "TripAdvisor": "../../datasets/TripAdvisor/train_with_labels_len70.jsonl",
    "Yelp2019": "../../datasets/Yelp2019/train_with_labels_len70.jsonl",
}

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

sd = os.path.dirname(os.path.abspath(__file__))
for ds, rel in HISTORY_FILES.items():
    fp = os.path.join(sd, rel)
    if not os.path.exists(fp):
        print(f"[skip] {ds}: {fp} not found")
        continue
    word_counts = []
    with open(fp, "r", encoding="utf-8") as f:
        for line in f:
            l = line.strip()
            if not l:
                continue
            rec = json.loads(l)
            txt = fmt_hist(rec, ds)
            word_counts.append(len(txt.split()))
    n = len(word_counts)
    avg = sum(word_counts) / n if n else 0
    mn = min(word_counts) if word_counts else 0
    mx = max(word_counts) if word_counts else 0
    med = sorted(word_counts)[n // 2] if n else 0
    print(f"{ds}:")
    print(f"  users={n}, avg_words={avg:.0f}, min={mn}, max={mx}, median={med}")
    print()
