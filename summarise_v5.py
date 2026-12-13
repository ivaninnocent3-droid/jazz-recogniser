import json
from pathlib import Path

report_path = Path("reports/tune_similarity_tonal_improvements_v5.json")
output_path = Path("reports/tune_similarity_tonal_improvements_v5_summary.json")

with report_path.open(encoding="utf-8") as f:
    report = json.load(f)

pairs = report["pairs"]
groups = report["groups"]
threshold = report["summary"]["similarity_threshold"]

# Find the largest connected group.
largest_group = max(groups, key=lambda g: g["size"]) if groups else None

# Identify all qualifying links within that group.
weakest_links = []

if largest_group:
    member_ids = {
        member["tune_id"]
        for member in largest_group["members"]
    }

    for pair in pairs:
        a = pair["tune_a"]["tune_id"]
        b = pair["tune_b"]["tune_id"]
        score = pair["similarity"]["overall"]

        if a in member_ids and b in member_ids and score >= threshold:
            weakest_links.append(pair)

weakest_links.sort(
    key=lambda p: p["similarity"]["overall"]
)

summary = {
    "original_summary": report["summary"],
    "group_sizes": [
        {
            "group_id": g["group_id"],
            "size": g["size"],
        }
        for g in groups
    ],
    "largest_group": largest_group,
    "top_20_pairs": pairs[:20],
    "weakest_20_links_in_largest_group": weakest_links[:20],
}

with output_path.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"Summary saved to: {output_path}")
print(f"Groups found: {len(groups)}")
print(f"Largest group size: {largest_group['size'] if largest_group else 0}")
print(f"Weak links examined: {len(weakest_links)}")
print(f"Summary file size: {output_path.stat().st_size / 1024:.1f} KB")
