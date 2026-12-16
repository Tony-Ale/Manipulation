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
    """Write one row per controller and seed, including planning failures."""
    baseline = row.get("baseline")
    records = []
    for name, policy in (row["policies"] or {"baseline": None}).items():
        record = {"step": step, "seed": row["case"]["seed"], "policy": name}
        record["object_type"] = row["case"].get("object_type", "")
        for prefix, result in (("baseline", baseline), ("policy", policy)):
            if result is None:
                record.update({f"{prefix}_{key}": "" for key in
                               ("success", "planned", "completed", "failure", "collision_seconds", "error_phase", "error")})
                continue
            record.update({f"{prefix}_success": int(result["success"]),
                           f"{prefix}_planned": int(result["plan_available"]),
                           f"{prefix}_completed": int(result["completed"]),
                           f"{prefix}_failure": failure_reason(result),
                           f"{prefix}_collision_seconds": result.get("collision_seconds", ""),
                           f"{prefix}_error_phase": result.get("error_phase", ""),
                           f"{prefix}_error": result.get("error", "")})
        records.append(record)
    append_rows(Path(directory) / "episodes.csv", records)


def record_summary(directory, step, summary, object_type="all"):
    """Record success rates, failure counts and paired gains/losses in flat rows."""
    rows = []
    sources = {"baseline": summary["baseline"]} if "baseline" in summary else {}
    for name, result in {**sources, **summary["policies"]}.items():
        rows.append({
            "step": step, "policy": name, "object_type": object_type, "count": result["count"],
            "successes": result["successes"], "success_rate": result["success_rate"],
            "completed": result["completed"], "planning_failures": result["planning_failures"],
            "planned_count": result["conditional_on_plan"]["count"],
            "success_rate_given_plan": result["conditional_on_plan"]["success_rate"],
            "gained": result.get("improved_cases"), "lost": result.get("worsened_cases"),
            "paired_improvement": result.get("paired_improvement"),
            "mean_collision_seconds": result.get("mean_collision_seconds"),
        })
    append_rows(Path(directory) / "summary.csv", rows)
    for kind, grouped in summary.get("by_object_type", {}).items():
        record_summary(directory, step, grouped, kind)
