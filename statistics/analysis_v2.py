#!/usr/bin/env python3
"""Versioned, descriptor-only reanalysis of the immutable Phase 4 pilot.

No source geometry is read or written. Original v1 outputs are never changed.
Distances are exploratory morphology scores, not biological probabilities.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np


BASELINE_SHA = "501aaf3825cf3dfd61d27cefa073b52f08c4c5e81c7fc13033536f5d8a69d1bf"
SELECTION_SHA = "c9d456e1d12fd8a2de6353702dec5309554aafe486abe2a0b4d53ce1c0d9f88f"
SHAPE_KEYS = ("depth_to_width", "normalized_total_length", "vertical_orientation",
              "radial_orientation", "radial_depth_occupancy", "pairwise_3d_distance")
BRANCH_KEYS = ("lateral_axis_count", "lateral_attachment_depth", "lateral_generation")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_weights(config: dict) -> None:
    if config.get("metric_version") != "pilot_v2_exploratory":
        raise ValueError("unsupported metric version")
    for section, keys in (("shape_weights", SHAPE_KEYS), ("branching_weights", BRANCH_KEYS),
                          ("combined_weights", ("shape", "branching"))):
        weights = config.get(section)
        if not isinstance(weights, dict) or set(weights) != set(keys):
            raise ValueError("invalid " + section + " keys")
        if any(not isinstance(weights[k], (int, float)) or not math.isfinite(weights[k])
               or weights[k] < 0 for k in keys) or abs(sum(weights.values()) - 1) > 1e-9:
            raise ValueError("invalid " + section + " weights")


def scalar_distance(a: float, b: float) -> float:
    if a == b:
        return 0.0
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b <= 0:
        return 1.0
    return min(1.0, abs(math.log10(a / b)))


def count_distance(a: int, b: int) -> float:
    """Zero for equal counts, one for zero versus positive; bounded otherwise."""
    if a < 0 or b < 0:
        raise ValueError("negative axis count")
    return abs(a - b) / max(a, b) if max(a, b) else 0.0


def discrete_w1(a: list[float], b: list[float], locations: np.ndarray,
                support_width: float) -> float:
    """CDF integral of 1-D Wasserstein distance, scaled to a fixed support."""
    left, right = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    x = np.asarray(locations, dtype=float)
    if left.shape != right.shape or left.shape != x.shape or support_width <= 0:
        raise ValueError("distribution shape/support mismatch")
    if np.any(left < 0) or np.any(right < 0):
        raise ValueError("negative histogram weight")
    if left.sum() == 0 or right.sum() == 0:
        return 0.0 if left.sum() == right.sum() else 1.0
    order = np.argsort(x)
    p, q, sorted_x = left[order] / left.sum(), right[order] / right.sum(), x[order]
    value = float(np.sum(np.abs(np.cumsum(p - q)[:-1]) * np.diff(sorted_x)) / support_width)
    return min(1.0, max(0.0, value))


def occupancy_distance(a: list[float], b: list[float], bins: int = 8) -> float:
    """Fixed-angle sliced W1 of arc-length-weighted radius/depth histograms.

    No azimuth is represented. This is not a full 3-D point-cloud distance.
    """
    left, right = np.asarray(a).reshape(8, 8), np.asarray(b).reshape(8, 8)
    if bins == 4:
        left = left.reshape(4, 2, 4, 2).sum(axis=(1, 3))
        right = right.reshape(4, 2, 4, 2).sum(axis=(1, 3))
    elif bins != 8:
        raise ValueError("occupancy bins must be 4 or 8")
    radius, depth = np.meshgrid((np.arange(bins) + .5) * .5 / bins,
                                (np.arange(bins) + .5) / bins, indexing="ij")
    results = []
    for angle in np.arange(16) * np.pi / 16:
        projected = radius * np.cos(angle) + depth * np.sin(angle)
        # Width of the full permissible [0,.5] x [0,1] support, not the
        # observed extent; scores remain comparable across architectures.
        support = .5 * abs(np.cos(angle)) + abs(np.sin(angle))
        results.append(discrete_w1(left.ravel(), right.ravel(), projected.ravel(), support))
    return float(np.mean(results))


def histogram_distance(a: list[float], b: list[float], lo: float, hi: float) -> float:
    locations = lo + (np.arange(len(a)) + .5) * (hi - lo) / len(a)
    return discrete_w1(a, b, locations, hi - lo)


def component_distances(reference: dict, candidate: dict, occupancy_bins: int = 8) -> dict:
    rs, cs = reference["shape"], candidate["shape"]
    rb, cb = reference["branching"], candidate["branching"]
    return {
        "shape": {
            "depth_to_width": scalar_distance(rs["depth_to_width"], cs["depth_to_width"]),
            "normalized_total_length": scalar_distance(rs["normalized_total_length"], cs["normalized_total_length"]),
            "vertical_orientation": histogram_distance(rs["vertical_orientation"], cs["vertical_orientation"], -1, 1),
            "radial_orientation": histogram_distance(rs["radial_orientation"], cs["radial_orientation"], -1, 1),
            "radial_depth_occupancy": occupancy_distance(rs["radial_depth_occupancy"], cs["radial_depth_occupancy"], occupancy_bins),
            "pairwise_3d_distance": histogram_distance(rs["pairwise_3d_distance"], cs["pairwise_3d_distance"], 0, 1.5),
        },
        "branching": {
            "lateral_axis_count": count_distance(reference["raw"]["lateral_axis_count"],
                                                  candidate["raw"]["lateral_axis_count"]),
            "lateral_attachment_depth": histogram_distance(rb["lateral_attachment_depth"], cb["lateral_attachment_depth"], 0, 1),
            "lateral_generation": histogram_distance(rb["lateral_generation"], cb["lateral_generation"], 0, 3),
        },
    }


def score(distances: dict, config: dict) -> dict:
    result = {}
    for group in ("shape", "branching"):
        weights = config[group + "_weights"]
        contributions = {key: weights[key] * value for key, value in distances[group].items()}
        total = sum(contributions.values())
        result[group] = {"distance": total, "score": 100 * (1 - total),
                         "component_distances": distances[group],
                         "weighted_contributions": contributions}
    mix = config["combined_weights"]
    result["combined_score"] = (mix["shape"] * result["shape"]["score"] +
                                mix["branching"] * result["branching"]["score"])
    return result


def rankings(rows: list[dict], config: dict, occupancy_bins: int = 8) -> list[str]:
    scored = [(row["identity"], score(component_distances(rows[0]["reference"],
                                                     row["descriptor"], occupancy_bins), config)["combined_score"])
              for row in rows]
    return [identity for identity, _ in sorted(scored, key=lambda item: (-item[1], item[0]))]


def sensitivity(rows: list[dict], config: dict, baseline_rank: list[str]) -> dict:
    """Predeclared perturbations; never tune weights against this one wheat root."""
    scenarios = {}
    variants = []
    for weight in (.5, .75, .9):
        variant = json.loads(json.dumps(config))
        variant["combined_weights"] = {"shape": weight, "branching": 1 - weight}
        variants.append(("shape_weight_{:.2f}".format(weight), variant, 8))
    for key in SHAPE_KEYS:
        variant = json.loads(json.dumps(config))
        original = variant["shape_weights"]
        remaining = 1 - original[key]
        variant["shape_weights"] = {k: (0.0 if k == key else v / remaining) for k, v in original.items()}
        variants.append(("omit_shape_" + key, variant, 8))
    variants.append(("occupancy_4x4", config, 4))
    for count_weight in (.4, .7):
        variant = json.loads(json.dumps(config))
        remainder = 1 - count_weight
        variant["branching_weights"] = {"lateral_axis_count": count_weight,
                                        "lateral_attachment_depth": remainder * 2 / 3,
                                        "lateral_generation": remainder / 3}
        variants.append(("lateral_count_weight_{:.2f}".format(count_weight), variant, 8))
    baseline_position = {identity: i for i, identity in enumerate(baseline_rank)}
    for name, variant, bins in variants:
        order = rankings(rows, variant, bins)
        positions = {identity: i for i, identity in enumerate(order)}
        n = len(order)
        rank_delta = np.array([positions[identity] - baseline_position[identity] for identity in baseline_rank])
        scenarios[name] = {"top_five": order[:5],
                           "top_five_overlap": len(set(order[:5]) & set(baseline_rank[:5])),
                           "mean_absolute_rank_shift": float(np.mean(np.abs(rank_delta))),
                           "maximum_absolute_rank_shift": int(np.max(np.abs(rank_delta))),
                           "spearman_rho": float(1 - 6 * np.sum(rank_delta ** 2) / (n * (n*n - 1)))}
    return scenarios


def atomic_text(path: Path, content: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)


def run(baseline_path: Path, config_path: Path, output_dir: Path, selection_path: Path) -> dict:
    baseline_path, output_dir = baseline_path.resolve(), output_dir.resolve()
    project = Path(__file__).resolve().parent
    frozen_export = selection_path.resolve().parent
    original_analysis = baseline_path.parent
    if (output_dir in (project, original_analysis, frozen_export, baseline_path.parent)
            or frozen_export in output_dir.parents or original_analysis in output_dir.parents):
        raise ValueError("refusing to write into frozen exports or original analysis")
    if sha256(baseline_path) != BASELINE_SHA:
        raise ValueError("original Phase 4 comparison SHA mismatch")
    if sha256(selection_path) != SELECTION_SHA:
        raise ValueError("frozen selection SHA mismatch")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("analysis_version") != "pilot_v1" or baseline.get("selection_manifest_sha256") != SELECTION_SHA or len(baseline.get("rows", [])) != 30:
        raise ValueError("unexpected Phase 4 record")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_weights(config)
    reference = baseline["reference"]
    rows = []
    for source in baseline["rows"]:
        distances = component_distances(reference, source["descriptor"])
        result = score(distances, config)
        rows.append({"identity": source["identity"], "selection": source["selection"],
                     "raw": source["descriptor"]["raw"], "v1_combined_score": source["combined_score"],
                     "class_warning": "wheat seminal axes have no homologous simulator class",
                     "excluded_branching_diagnostics": source["descriptor"]["branching"], **result})
    ranking = sorted(rows, key=lambda row: (-row["combined_score"], row["identity"]))
    context = [{"identity": row["identity"], "descriptor": baseline["rows"][i]["descriptor"], "reference": reference}
               for i, row in enumerate(rows)]
    scenarios = sensitivity(context, config, [row["identity"] for row in ranking])
    record = {"analysis_version": config["metric_version"],
              "baseline_comparison_sha256": BASELINE_SHA,
              "selection_manifest_sha256": SELECTION_SHA,
              "reference_sha256": baseline["reference_sha256"],
              "metric_config": config, "metric_config_sha256": sha256(config_path),
              "analysis_source_sha256": sha256(Path(__file__)), "reference": reference["raw"],
              "definition": "bounded descriptor distances; shape and branching scored separately; not species identification",
              "rows": rows, "sensitivity": scenarios}
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_text(output_dir / "comparison.json", json.dumps(record, indent=2, allow_nan=False) + "\n")
    fields = ["rank", "identity", "campaign", "bp_code", "ti_code", "rp_code", "lateral_axis_count",
              "shape_score", "branching_score", "combined_score", "v1_combined_score"]
    fields += [group + "_distance_" + key for group, keys in (("shape", SHAPE_KEYS), ("branching", BRANCH_KEYS)) for key in keys]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for i, row in enumerate(ranking, 1):
        item = {"rank": i, "identity": row["identity"], "campaign": row["selection"]["campaign"],
                "bp_code": row["selection"]["bp_code"], "ti_code": row["selection"]["ti_code"],
                "rp_code": row["selection"]["rp_code"],
                "lateral_axis_count": row["raw"]["lateral_axis_count"],
                "shape_score": row["shape"]["score"], "branching_score": row["branching"]["score"],
                "combined_score": row["combined_score"], "v1_combined_score": row["v1_combined_score"]}
        for group in ("shape", "branching"):
            item.update({group + "_distance_" + key: value for key, value in row[group]["component_distances"].items()})
        writer.writerow(item)
    atomic_text(output_dir / "ranking.csv", stream.getvalue())
    atomic_text(output_dir / "sensitivity.json", json.dumps(scenarios, indent=2) + "\n")
    report = ["# Pilot-v2 sensitivity analysis", "",
              "This is a deterministic perturbation audit of the same 30 roots and one experimental wheat reference. It is not biological validation or weight optimization.", "",
              "Baseline top five: " + ", ".join(row["identity"] for row in ranking[:5]), "",
              "| Perturbation | Spearman rank rho | Top-five overlap | Mean absolute rank shift | Maximum rank shift |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, result in scenarios.items():
        report.append("| {} | {:.3f} | {}/5 | {:.2f} | {} |".format(
            name, result["spearman_rho"], result["top_five_overlap"],
            result["mean_absolute_rank_shift"], result["maximum_absolute_rank_shift"]))
    report.extend(["", "All ranks are among these 30 selected architectures only. Shape-weight settings are 0.50, 0.75, and 0.90; omissions renormalize the remaining shape weights. The 4×4 test aggregates the original 8×8 occupancy histogram; it does not re-read geometry.",
                   "", "Scores on v1 and v2 are not on an empirically calibrated common scale. Rank stability here cannot establish species specificity or generalization to other references.", ""])
    atomic_text(output_dir / "sensitivity.md", "\n".join(report))
    return {"closest": ranking[0]["identity"], "least_similar": ranking[-1]["identity"],
            "output_dir": str(output_dir), "count": len(ranking)}


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=here / "metric_config_v2.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.baseline, args.config, args.output_dir, args.selection), indent=2))


if __name__ == "__main__":
    main()
