"""Extract bounded, local, provenance-linked tables without modifying sources."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
PILOT = "root-matching-pilot/"
COMPLETE = "developmental_steps_complete"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Extraction:
    def __init__(self, root):
        self.root = root.resolve()
        self.sources, self.outputs, self.counts = {}, {}, {}

    def path(self, rel):
        path = self.root / rel
        self.sources[rel] = sha(path)
        return path

    def read(self, rel):
        return json.loads(self.path(rel).read_text())

    def rows(self, rel):
        with self.path(rel).open(newline="") as source:
            return list(csv.DictReader(source))

    def table(self, name, rows, keys=None):
        require(rows, f"empty table {name}")
        if keys:
            require(len({tuple(row[k] for k in keys) for row in rows}) == len(rows),
                    f"duplicate identity in {name}")
        fields = list(dict.fromkeys(k for row in rows for k in row))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            require(not any(isinstance(x, (dict,list)) or
                            isinstance(x, float) and not math.isfinite(x)
                            for x in row.values()), f"non-scalar or nonfinite value in {name}")
            writer.writerow(row)
        self.outputs[name] = stream.getvalue()
        self.counts[name] = len(rows)

    def document(self, name, value):
        self.outputs[name] = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


METRICS = """axis_count accepted_branches first_order_lateral_count higher_order_lateral_count
sampled_point_count total_root_length architecture_depth architecture_width architecture_depth_width_ratio
branch_points branch_density_per_length global_strahler_order number_of_strahler_orders_present emergent_morphology_class
total_water_captured total_P_captured total_N_captured total_K_captured""".split()


def pick(row, fields):
    return {k: row.get(k) for k in fields}


def selected(e):
    base = PILOT + "exports/"
    manifest_path = base + "selection_manifest.json"
    manifest = e.read(manifest_path)
    out, orders, evidence = [], [], Counter()
    for entry in manifest["entries"]:
        campaign, sid = entry["campaign"], entry["simulation_id"]
        directory = base + f"geometry/{campaign}/{sid}/"
        receipt = e.read(directory + "export_receipt.json")
        require((receipt["campaign"], receipt["simulation_id"], receipt["selection_manifest_sha256"])
                == (campaign, sid, e.sources[manifest_path]), f"receipt identity {sid}")
        for name, expected in receipt["files"].items():
            require(Path(name).name == name, "receipt must name a direct member")
            require(sha(e.path(directory + name)) == expected, f"receipt digest {sid}/{name}")
            evidence["receipt_members_verified"] += 1
        r = e.read(directory + "result.json")
        cfg = manifest["campaigns"][campaign]
        require((r["sim_id"], r["task_index"], r["seed"], r["branch_retry_mode"]) ==
                (sid, entry["task_id"], entry["seeds"]["growth"], cfg["branch_retry_mode"]),
                f"result identity {sid}")
        require((r["developmental_steps_requested"], r["developmental_steps_completed"], r["status"])
                == (100, 100, COMPLETE), f"result endpoint {sid}")
        for field, code in (("branch_probability", "bp_code"), ("thickness_increment", "ti_code"),
                            ("retry_probability", "rp_code")):
            if entry[code] is not None:
                require(r[field] == entry[code] / 100, f"result parameter {sid}/{field}")
        require(r["rain_probability"] == .50, f"result rain {sid}")
        fixed = entry["replicate"] is not None
        if fixed:
            bp, ti, rep = entry["bp_code"], entry["ti_code"], entry["replicate"]
            require(entry["task_id"] == ((bp-1)*99+ti-1)*5+rep and sid.endswith(f"-rep{rep}"),
                    f"manifest replicate mapping {sid}")
        require(all(k in r for k in METRICS), f"missing metric {sid}")
        row = dict(campaign=campaign, simulation_id=sid, task_id=entry["task_id"],
                   replicate=entry["replicate"], bp_code=entry["bp_code"], ti_code=entry["ti_code"],
                   rp_code=entry["rp_code"], branch_probability=r["branch_probability"],
                   thickness_increment=r["thickness_increment"], rain_probability=r["rain_probability"],
                   retry_probability=r["retry_probability"] if not fixed else None,
                   policy=r["branch_retry_mode"], requested_steps=100, completed_steps=100, status=r["status"],
                   growth_seed=str(entry["seeds"]["growth"]),
                   environment_seed=str(entry["seeds"]["environment"]),
                   retry_seed=str(entry["seeds"]["retry"]) if not fixed else None,
                   simulator_sha256=cfg["simulator_sha256"],
                   simulation_config_sha256=cfg["simulation_config_sha256"],
                   source_result=directory+"result.json", result_sha256=e.sources[directory+"result.json"],
                   evidence_status="receipt_verified_selected_not_production_validator")
        out.append(row | pick(r, METRICS))
        for order in range(1, 9):
            name = f"strahler_{order}_"
            orders.append(dict(campaign=campaign, simulation_id=sid, strahler_order=order,
                               **{k: r[name+k] for k in ("node_count", "total_length",
                                                         "fraction_total_length", "branch_point_count")}))
    e.table("atlas_selected_runs.csv", out, ("campaign","simulation_id"))
    e.table("atlas_selected_strahler.csv", orders, ("campaign","simulation_id","strahler_order"))
    evidence["selected_by_campaign"] = dict(Counter(r["campaign"] for r in out))
    require(len(out) == 30 and evidence["receipt_members_verified"] == 300, "unexpected selection scope")
    return evidence


def historical_local(e):
    filename = "schema_v23_low_bp_validation.json"
    d = e.read(filename)
    flat = [dict(source=filename, schema_version=d["schema_version"]) |
            {k: v for k,v in row.items() if not isinstance(v, (list,dict))} for row in d["rows"]]
    mirror = e.rows("schema_v23_low_bp_validation.csv")
    key = lambda r: (float(r["thickness_increment"]), int(r["matched_replicate"]))
    index = {key(r): r for r in mirror}
    require(len(index) == len(mirror) == len(flat) == 60, "TI mirror identity count")
    for r in flat:
        m = index[key(r)]
        require(int(m["seed"]) == r["seed"] and float(m["primary_length"]) == r["primary_length"]
                and m["status"] == r["status"], "TI mirror status, seed or length mismatch")
        require(r["status"] == COMPLETE and r["developmental_steps_completed"] ==
                r["developmental_steps_requested"] == 500, "TI endpoint")
        r["seed"] = str(r["seed"])
    e.table("v23_matched_thickness_runs.csv", flat, ("thickness_increment","matched_replicate"))
    groups = defaultdict(list)
    for r in flat:
        groups[r["thickness_increment"]].append(r)
    require(len(groups) == 3 and all(len(g)==20 for g in groups.values()), "TI cohort")
    require(len({tuple(sorted((r["matched_replicate"],r["seed"]) for r in g))
                 for g in groups.values()}) == 1, "TI seed pairing")
    summary = []
    for ti, g in sorted(groups.items()):
        for metric in ("primary_length","total_lateral_length","first_order_count",
                       "longest_lateral_primary_ratio","primary_basal_tip_radius_ratio"):
            x = [r[metric] for r in g]
            q = statistics.quantiles(x,n=4,method="inclusive")
            summary.append(dict(thickness_increment=ti, n=len(x), metric=metric, minimum=min(x),
                                q1=q[0],median=q[1],q3=q[2],maximum=max(x)))
    e.table("v23_thickness_boxplot_summary.csv", summary, ("thickness_increment","metric"))
    filename = "schema_v23_validation_results.json"
    d = e.read(filename)
    response = []
    for r in d["response"]:
        rep = int(r["label"].rsplit("-rep",1)[1])
        response.append(dict(source=filename, schema_version=d["schema_version"], replicate=rep,
                             comparison_endpoint_steps=500) |
                        {k: (str(v) if k=="seed" else v) for k,v in r.items()
                         if not isinstance(v,(list,dict))})
    e.table("v23_branching_response_attempts.csv", response, ("label",))
    e.table("v23_branching_response_cell_coverage.csv", [
        dict(policy=policy, branch_probability=bp, thickness_increment=1, rain_probability=.5,
             comparison_endpoint_steps=500, attempts=len(group),
             completed_500=sum(r["status"]==COMPLETE and r["developmental_steps_completed"]==500 for r in group),
             time_limited=sum(r["status"]=="time_limit" for r in group))
        for (policy,bp), group in sorted(group_response(response).items())
    ], ("policy","branch_probability"))
    supplemental = {}
    for study in ("direction","performance","carrot"):
        values = []
        for r in d[study]:
            replicate = None
            if study == "carrot":
                replicate = int(r["label"].rsplit("-rep",1)[1])
            elif study == "direction":
                replicate = int(r["label"].rsplit("-",1)[1])
            values.append(dict(source=filename, source_section=study, schema_version=d["schema_version"],
                               replicate=replicate) |
                          {k: (str(v) if k=="seed" else v) for k,v in r.items()
                           if not isinstance(v,(dict,list))})
        e.table(f"v23_{study}_records.csv", values, ("label",))
        if study == "performance":
            key_fields = ("branch_retry_mode","branch_probability","thickness_increment","rain_probability")
            require(len(values)==108 and len({tuple(r[k] for k in key_fields) for r in values})==108,
                    "performance grid cell identity")
            e.table("v23_performance_grid_coverage.csv", [
                pick(r, key_fields+("label","status","developmental_steps_completed","wall_time_sec")) |
                dict(observed_attempts=1, completed_at_500=int(
                    r["status"]==COMPLETE and r["developmental_steps_completed"]==500))
                for r in values
            ], key_fields)
        supplemental[study] = dict(Counter(x["status"] for x in values))
    bench = []
    for policy in ("single","retry"):
        for steps in (50,100):
            path = f"schema_v26_{policy}_{steps}.json"
            d = e.read(path)
            case = d["case"]
            require(len(d["replicates"]) == 5 and case["steps"] == steps, "benchmark case")
            for r in d["replicates"]:
                require(r["mode"]==case["mode"] and r["steps"]==steps and
                        r["developmental_steps_completed"]==steps and r["stop_reason"]==COMPLETE,
                        "benchmark endpoint")
                bench.append(dict(source=path, schema_version=d["schema_version"],
                                  branch_probability=case["bp"], thickness_increment=case["ti"],
                                  rain_probability=case["rp"], mean_site_spacing=case["spacing"],
                                  **pick(case, ("water","nitrogen","phosphorus","potassium"))) |
                             {k:(str(v) if k=="seed" else v) for k,v in r.items()
                              if not isinstance(v,(list,dict))})
    e.table("v26_fixed_policy_benchmark.csv", bench, ("mode","steps","replicate"))
    require(len({tuple(sorted((r["replicate"],r["seed"],r["task_index"])
                             for r in bench if r["source"]==p))
                 for p in {r["source"] for r in bench}})==1, "benchmark seed/task linkage")
    return dict(v23_design_tasks=e.read("schema_v23_validation_results.json")["total_grid_tasks"],
                v23_response_status=dict(Counter(r["status"] for r in response)),
                v23_matched_completed=len(flat), v26_benchmark_completed=len(bench),
                v23_other_study_status=supplemental)


def group_response(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["branch_retry_mode"],row["branch_probability"]].append(row)
    return groups


def descriptors(e):
    p = PILOT
    q = p + "spatial_comparison/results/axis_quaternion_baseline.csv"
    e.table("quaternion_axis_baselines.csv", e.rows(q), ("system","axis_id","path_kind"))
    q = p + "spatial_comparison/reliability_study/results_final/axes.csv"
    drop = ("window_stable", "signal", "supported")
    axes = []
    for r in e.rows(q):
        axes.append({k:v for k,v in r.items() if k in ("system","axis_id","parent_id","length",
                     "unit","vertices","edges","root_type","no_turn_opportunity","native_turn_rad",
                     "tangent_10_turn_rad","tangent_20_turn_rad") or
                     any(part in k for part in drop)})
    e.table("turning_axis_support.csv", axes, ("system","axis_id"))
    final = e.read(p+"spatial_descriptor_final_validation/results/summary.json")
    e.table("turning_synthetic_resolution.csv", [
        dict(cohort=cohort, dense_known_ARI=final[cohort]["dense_known_ARI"],
             p10_nearest_cross_category_gap=final[cohort]["nearest_cross_category_p10"]) | r
        for cohort in ("development","held_out") for r in final[cohort]["conditions"]
    ], ("cohort","segments","offset","mode"))
    real = e.read(p+"spatial_descriptor_final_validation/exploration/exploration.json")
    e.table("turning_exported_cluster_stability.csv", [
        dict(k=int(k), native_axes=len(real["axes"])) |
        pick(r, ("segments","offset","kept","p90_W1","refit_ARI","fixed_ARI"))
        for k, f in real["fits"].items() for r in f["variants"]
    ], ("k","segments","offset"))
    e.table("turning_selected_axis_profiles.csv", [
        pick(r, ("system","axis","source","units","length","label","native_edges","native_T")) |
        {"bin":i,"relative_arc_center":(i-.5)/8,"angular_mass_fraction":x}
        for r in real["axes"] for i,x in enumerate(r["soft8"],1)
    ], ("system","axis","bin"))
    tune = e.read(p+"spatial_descriptor_tuning/results/summary.json")
    controls = e.read(p+"spatial_turn_controls_20261201/results.json")
    e.document("turning_control_and_wasserstein.json", dict(
        synthetic_bend_control=controls["bend"],
        synthetic_nonplanar=final["orientation_control"],
        exported_axis_example=tune["example"], example_distances=tune["example_distances"],
        exported_system_distributions=tune["comparisons"]))
    d6 = p+"spatial_branching_descriptor/"
    s = e.read(d6+"audit_results/summary.json")
    c = e.read(d6+"benchmark_results/benchmark.json")
    systems = []
    for code, r in s["inventory"].items():
        record = dict(system=code) | pick(r, ("source","identity","day","developmental_steps",
                                              "units","treatment","bp_code","ti_code","rp_code",
                                              "receipt_sha256","report_sha256","rsml_sha256","vtp_sha256"))
        if code in ("B20","B40"):
            for ext in ("rsml","vtp"):
                local = Path(r["source_path"] if ext=="rsml" else r["vtp_path"])
                # A relocated copy retains its relative path within the original pilot.
                rel = PILOT + local.as_posix().split("/"+PILOT,1)[1]
                require(sha(e.path(rel)) == r[f"{ext}_sha256"], f"{code} {ext} source hash")
        systems.append(record | pick(r["graph"], ("axis_count","nested_axis_count")))
    e.table("descriptor_systems.csv", systems, ("system",))
    e.table("branching_parent_coverage.csv", [
        dict(system=system, attachments=sum(r["attachments"].values())) |
        pick(r, ("axes","branched","complete_branched","complete_at_least_three",
                 "no_recorded_children")) |
        {f"projection_{k}":v for k,v in r["projection_status"].items()}
        for system,r in s["systems"].items()
    ], ("system",))
    with e.path(d6+"audit_results/attachments.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    attachments = [
        pick(r, ("system","parent","child","child_root_type","units","method","reference_split",
                 "parent_length","recorded_material_arc","accepted_relative","blind_error_fraction",
                 "status")) |
        dict(projection_status=r["projection"]["status"],
             projection_residual=r["projection"].get("residual"),
             projection_relative=r["projection"].get("inferred_relative"))
        for r in rows]
    hold = [r["blind_error_fraction"] for r in attachments if r["reference_split"]=="holdout"
            and r["projection_status"]=="inferred" and r["blind_error_fraction"] is not None]
    require(len(hold)==s["reconstruction"]["holdout"]["accepted"]==1507, "attachment holdout count")
    require(math.isclose(max(hold),s["reconstruction"]["holdout"]["error_relative"][-1],
                         rel_tol=1e-12), "attachment maximum error")
    e.table("branching_attachments.csv", attachments, ("system","parent","child"))
    with e.path(d6+"benchmark_results/coarsened_holdout.jsonl").open() as f:
        e.table("branching_coarsened_holdout.csv", [json.loads(line) for line in f],
                ("system","parent","child","n","offset"))
    e.document("branching_benchmark_summary.json", dict(
        synthetic_clusters=c["synthetic_clusters"], synthetic_pattern_distances=c["pattern_distances"],
        holdout={k:v for k,v in s["reconstruction"]["holdout"].items() if k!="worst"},
        coarsening_summary=c["holdout_coarsened_geometry"],
        bean_threshold_sensitivity=c["bean_threshold_sensitivity"]))
    ref = e.read(p+"bean_skeleton_pilot_20261112/results.json")
    expected = {str(r["day"]):r for r in ref["references"]}
    bean = e.rows(p+"bean_skeleton_pilot_20261112/pairwise_results.csv")
    for r in bean:
        control = expected[r["bean_day"]]
        require(int(r["bean_vtp_axes"])==control["vtp_axis_count"] and
                r["reference_provenance"]==control["provenance"], "bean comparison source mismatch")
        r["reference_use"] = "provisional" if r["bean_day"]=="12" else "report_hash_verified_reference"
    e.table("bean_centerline_distances.csv", bean, ("stochastic","bean_day"))
    e.table("bean_distance_scenarios.csv", [
        pick(r, ("stochastic","bean_day","reference_use","stochastic_axes","bean_vtp_axes")) |
        dict(scenario=scenario, **{v:r[f"{scenario}_{v}"] for v in
                                   ("chamfer","p95","rotation_deg","angles_tested")})
        for r in bean for scenario in ("baseline","sample_750","sample_3000","bbox_scale","no_rotation")
    ], ("stochastic","bean_day","scenario"))
    e.table("wheat_rankings_v2.csv", e.rows(p+"analysis_v2/ranking.csv"), ("identity",))
    e.table("wheat_ranking_sensitivity.csv", [
        dict(perturbation=k, n_candidates=30) | {key:x for key,x in r.items() if key!="top_five"}
        for k,r in e.read(p+"analysis_v2/sensitivity.json").items()
    ], ("perturbation",))
    plan = e.rows("bp_ti_architecture_atlas_v1_pilot/campaign_manifest.csv")
    audit = e.read("bp_ti_architecture_atlas_v1_pilot/summaries/latest_integrity_audit.json")
    cfg = e.read("bp_ti_architecture_atlas_v1_pilot/campaign_config.json")
    require(e.sources["bp_ti_architecture_atlas_v1_pilot/campaign_manifest.csv"] ==
            cfg["manifest_csv_sha256"], "pilot CSV hash")
    require(sha(e.path("bp_ti_architecture_atlas_v1_pilot/campaign_manifest.parquet")) ==
            cfg["manifest_parquet_sha256"], "pilot Parquet hash")
    history = e.path("bp_ti_architecture_atlas_v1_pilot/status/submission_history.jsonl")
    ledger = [json.loads(x) for x in history.read_text().splitlines()]
    require(len(ledger)==1 and ledger[0]["dry_run"] is True, "unexpected pilot ledger state")
    require(len(plan)==audit["tasks"]==20 and audit["validated_complete"]==0, "pilot manifest scope")
    e.table("pilot_designed_identities.csv", [
        pick(r, ("task_id","simulation_id","bp_code","ti_code","branch_probability","thickness_increment",
                 "replicate","seed","environment_seed","schema_version","requested_steps","branch_retry_mode",
                 "rain_probability","simulation_config_sha256")) |
        dict(evidence_status="design_only_no_validated_exports_in_audit") for r in plan
    ], ("task_id",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="authorized copy of the original research workspace")
    parser.add_argument("--output", type=Path, required=True,
                        help="existing directory for generated statistical products")
    parser.add_argument("--check", action="store_true", help="regenerate in memory and compare to saved files")
    args = parser.parse_args()
    e = Extraction(args.workspace)
    stats = selected(e) | historical_local(e)
    descriptors(e)
    e.document("extraction_receipt.json",
               dict(inputs_sha256=e.sources, row_counts=e.counts, evidence=stats,
                    output_sha256={n:hashlib.sha256(v.encode()).hexdigest()
                                   for n,v in e.outputs.items()}))
    for name, value in e.outputs.items():
        path = args.output / name
        if args.check:
            require(path.read_bytes() == value.encode(), f"saved output differs: {name}")
        else:
            path.write_bytes(value.encode())
    print(("Verified" if args.check else "Wrote"), len(e.outputs), "files", dict(e.counts), stats)


if __name__ == "__main__":
    main()
