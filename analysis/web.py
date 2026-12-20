"""Refresh public chart inputs from the benchmark result tables."""

import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def rows(name, **filters):
    with (root / "results" / (name + ".csv")).open(encoding="utf-8") as file:
        return {row["model"]: row for row in csv.DictReader(file) if all(row[k] == v for k, v in filters.items())}


energy = rows("perf_energy_cost", operating_point="chat at capacity")
speed = rows("perf_single_user")
quality = rows("quality_email_hard")
data = []
for key, row in rows("perf_capacity", profile="chat").items():
    cost = energy[key]
    scores = quality.get(key)
    data.append(
        {
            "name": row["model_name"],
            "grid": row["grid"],
            "chat": float(row["last_pass_req_s"]),
            "fail": float(row["first_fail_req_s"]),
            "speed": float(speed[key]["tok_s_per_user"]),
            "power": float(cost["power_w_mean"]),
            "full": float(cost["eur_per_mtok_out"]),
            "office": float(cost["eur_per_mtok_out_office_hours"]),
            "low": float(cost["eur_per_mtok_out_low_price"]),
            "quality": float(scores["both_accuracy_pct"]) if scores else None,
            "interval": [float(scores[k]) for k in ("ci95_low_pct", "ci95_high_pct")] if scores else None,
        }
    )

(root / "docs" / "data.json").write_text(
    json.dumps(data, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8", newline=chr(10)
)
