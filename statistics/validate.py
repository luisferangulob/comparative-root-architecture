"""Verify saved files and a few cross-table scientific contracts independently."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    with (HERE / name).open(newline="") as f:
        return list(csv.DictReader(f))


def verify():
    r = json.loads((HERE/"extraction_receipt.json").read_text())
    for name, expected in r["output_sha256"].items():
        with (HERE/name).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest() == expected, name
    for name,n in r["row_counts"].items():
        assert len(table(name))==n, name
    response = table("v23_branching_response_attempts.csv")
    assert Counter(x["status"] for x in response)=={"developmental_steps_complete":5,"time_limit":75}
    counts = table("v23_branching_response_cell_coverage.csv")
    assert len(counts)==16 and all(int(x["completed_500"])+int(x["time_limited"])==5 for x in counts)
    selected = table("atlas_selected_runs.csv")
    assert len({(x["campaign"],x["task_id"]) for x in selected})==30
    assert all(bool(x["retry_probability"])==(x["campaign"]=="probabilistic_retry") for x in selected)
    assert all(x["completed_steps"]==x["requested_steps"]=="100" for x in selected)
    bean = table("bean_distance_scenarios.csv")
    assert len(bean)==75 and sum(x["reference_use"]=="provisional" for x in bean)==25
    cover = {r["system"]:r for r in table("branching_parent_coverage.csv")}
    for k, a, b in [("B20",9,250),("B40",7,750)]:
        assert (int(cover[k]["complete_branched"]),int(cover[k]["branched"]))==(a,b)
    totals = Counter()
    for x in table("turning_selected_axis_profiles.csv"):
        totals[x["system"],x["axis"]] += float(x["angular_mass_fraction"])
    assert len(totals)==79 and all(math.isclose(x,1,abs_tol=1e-12) for x in totals.values())
    print("Saved hashes, row counts, endpoints, censoring, and profile masses verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="directory containing the extraction receipt and tables")
    HERE = parser.parse_args().data.resolve()
    verify()
