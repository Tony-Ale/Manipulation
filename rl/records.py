"""Small, flat evaluation records; never serialize environment info dictionaries."""

import csv
from pathlib import Path


def append_rows(path, rows):
    """Append selected scalar fields, writing the header only once."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def failure_reason(result):
    """Report the recorded failure category, not an inferred physical cause."""
    if result["success"]:
        return ""
    status = result.get("status", "")
    if status and status != "complete":
        return status
    return "success_criteria_not_met" if result["plan_available"] else "planning_failed"


def record_episode(directory, step, row):
    """One paired row per policy and seed; retain planning failures in the data."""
    baseline = row["baseline"]
    records = []
    for name, policy in (row["policies"] or {"baseline": baseline}).items():
        record = {"step": step, "seed": row["case"]["seed"], "policy": name}
        for prefix, result in (("baseline", baseline), ("policy", policy)):
            record.update({f"{prefix}_success": int(result["success"]),
                           f"{prefix}_planned": int(result["plan_available"]),
                           f"{prefix}_completed": int(result["completed"]),
                           f"{prefix}_failure": failure_reason(result)})
        records.append(record)
    append_rows(Path(directory) / "episodes.csv", records)


def record_summary(directory, step, summary):
    """Record success rates, failure counts and paired gains/losses in flat rows."""
    rows = []
    for name, result in {"baseline": summary["baseline"], **summary["policies"]}.items():
        rows.append({
            "step": step, "policy": name, "count": result["count"],
            "successes": result["successes"], "success_rate": result["success_rate"],
            "completed": result["completed"], "planning_failures": result["planning_failures"],
            "planned_count": result["conditional_on_plan"]["count"],
            "success_rate_given_plan": result["conditional_on_plan"]["success_rate"],
            "gained": result.get("improved_cases"), "lost": result.get("worsened_cases"),
            "paired_improvement": result.get("paired_improvement"),
        })
    append_rows(Path(directory) / "summary.csv", rows)
