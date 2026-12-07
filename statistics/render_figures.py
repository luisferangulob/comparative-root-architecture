"""Render local presentation derivatives; never save or mutate source geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = None
OUTPUT = None
sys.path.insert(0, str(HERE.parent))
from spatial_branching import branching
from spatial_turning import rep, turn_events

BLUE, ORANGE, INK = "#176C82", "#B45135", "#213244"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK, "axes.labelcolor": INK, "svg.fonttype": "none"})


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(fig, name, transparent=False):
    for suffix in ("png", "svg"):
        fig.savefig(OUTPUT / f"{name}.{suffix}", dpi=320, bbox_inches="tight",
                    transparent=transparent)
    plt.close(fig)


def export_axes(campaign, sid):
    root = PILOT / "exports"
    selection = root / "selection_manifest.json"
    selected, = [r for r in load(selection)["entries"]
                 if (r["campaign"], r["simulation_id"]) == (campaign, sid)]
    folder = root / "geometry" / campaign / sid
    receipt = load(folder / "export_receipt.json")
    assert (receipt["campaign"], receipt["simulation_id"]) == (campaign, sid)
    assert receipt["selection_manifest_sha256"] == digest(selection)
    names = ("arrays.npz",) if campaign == "probabilistic_retry" else (
        "axis_points.npy", "axis_point_offsets.npy")
    for name in (*names, "result.json"):
        assert digest(folder / name) == receipt["files"][name]
    result = load(folder / "result.json")
    assert result["sim_id"] == sid and result["task_index"] == selected["task_id"]
    assert result["seed"] == selected["seeds"]["growth"]
    assert (result["status"], result["developmental_steps_completed"],
            result["developmental_steps_requested"]) == ("developmental_steps_complete", 100, 100)
    if campaign == "probabilistic_retry":
        with np.load(folder / names[0], allow_pickle=False) as arrays:
            points, offsets = arrays["axis_points"], arrays["axis_point_offsets"]
    else:
        points, offsets = (np.load(folder / name, allow_pickle=False) for name in names)
    assert np.isfinite(points).all() and offsets[0] == 0 and offsets[-1] == len(points)
    assert (np.diff(offsets) >= 1).all() and len(offsets)-1 == result["axis_count"]
    print(campaign, sid, result["axis_count"], len(points), "seed", result["seed"],
          "receipt", digest(folder / "export_receipt.json"))
    return points, [points[a:b] for a, b in zip(offsets[:-1], offsets[1:])]


def plot_root(ax, axes, bounds, color, clean=False):
    ax.add_collection3d(Line3DCollection([axis for axis in axes if len(axis) > 1],
                                         colors=color, linewidths=.55), autolim=False)
    for setter, pair in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), bounds.T):
        setter(*pair)
    ax.set_box_aspect(np.diff(bounds, axis=0).ravel())
    ax.set_proj_type("ortho")
    ax.view_init(elev=18, azim=-62)
    if clean:
        ax.set_axis_off()
    else:
        ax.set(xlabel="x", ylabel="y", zlabel="z")
        ax.set_xticks([-3, 0, 3])
        ax.set_yticks([-3, 0, 3])
        ax.set_zticks([0, -5, -10, -15])


def geometry():
    specs = [
        ("never_retry", "atlas-v1-bp005-ti050-rep0", "Never retry"),
        ("always_retry", "atlas-v1-bp005-ti050-rep0", "Always retry"),
        ("probabilistic_retry", "pr-atlas-v1-bp005-ti050-rp050", "Probabilistic · RP 0.50"),
    ]
    data = [export_axes(kind, sid) for kind, sid, _ in specs]
    p = np.concatenate([points for points, _ in data])
    bounds = np.array([p.min(0), p.max(0)])
    bounds += np.array([-.04, .04])[:,None] * np.diff(bounds, axis=0)
    fig = plt.figure(figsize=(12, 5.4), layout="constrained")
    for i, ((_, _, label), (_, axes)) in enumerate(zip(specs, data), 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        plot_root(ax, axes, bounds, BLUE)
        ax.set_title(f"{label}\n{len(axes):,} exported axes")
    fig.suptitle("Three seeded examples after 100 model steps\nBP 0.05 · TI 0.50 · shared native coordinate scale (not cm)")
    save(fig, "retry-three-examples")
    for (_, axes), name in zip(data, ("never", "always", "probabilistic")):
        fig = plt.figure(figsize=(5, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
        plot_root(ax, axes, bounds, BLUE, clean=True)
        save(fig, f"root-{name}-standalone", transparent=True)


def methods():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for i, (position, color) in enumerate(((.2, BLUE), (.8, ORANGE))):
        points = np.array([[0., 0., 0.], [position, 0., 0.], [position, 1-position, 0.]])
        axes[0].plot(points[:,0], points[:,1], "o-", color=color, label=f"turn at {position}")
        _, _, t, angle = turn_events(points)
        axes[1].bar((np.arange(8)+.5)/8, rep(t, angle)["soft8"], width=.105,
                    color=color, alpha=.8)
        h = branching([.15,.20,.25] if i == 0 else [.75,.80,.85], 8)["normalized"]
        axes[2].bar((np.arange(8)+.5)/8, h, width=.105, color=color, alpha=.8)
    axes[0].set(title="Same 90° rotation, different arc", xlabel="x (schematic)", ylabel="y (schematic)", aspect="equal")
    axes[0].legend(frameon=False, loc="upper right")
    axes[1].set(title="D5 · angular mass", xlabel="Base-to-tip relative arc", ylabel="Fraction of turn", xlim=(0,1))
    axes[2].set(title="D6 · attachment counts", xlabel="Relative arc on parent", ylabel="Fraction of children", xlim=(0,1))
    fig.suptitle("Synthetic controls · local rotation alone does not encode location")
    save(fig, "descriptor-location-controls")


def evidence():
    turn = load(PILOT / "spatial_descriptor_final_validation/exploration/exploration.json")
    branch = load(PILOT / "spatial_branching_descriptor/audit_results/summary.json")
    holdout = branch["reconstruction"]["holdout"]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4), layout="constrained")
    for color, (k, fit) in zip((BLUE, ORANGE), turn["fits"].items()):
        rows = fit["variants"]
        axes[0].scatter([r["segments"]+r["offset"] for r in rows],
                        [r["refit_ARI"] for r in rows], color=color, label=f"k={k}")
    axes[0].axhline(.8, color=INK, linestyle=":", label="synthetic screen threshold")
    axes[0].axhline(0, color="#BBC4C8", lw=.7)
    axes[0].set(title=f"Unstable clusters on exported axes (n={len(turn['axes'])})",
                xlabel="Segments (offsets shown as horizontal jitter)", xticks=[8, 12],
                ylabel="Refit adjusted Rand index", ylim=(-.1, 1))
    axes[0].legend(frameon=False, loc="center right")
    rows = [branch["systems"][k] for k in ("B20", "B40")]
    for i,row in enumerate(rows):
        y = 100*row["complete_branched"]/row["branched"]
        axes[1].bar(i, y, color=BLUE, width=.55)
        axes[1].text(i, y+.15, f'{row["complete_branched"]}/{row["branched"]}', ha="center")
    axes[1].set(xticks=[0,1], xticklabels=["Day 20", "Day 40"], ylim=(0,5),
                ylabel="Complete inferred parents (%)",
                title=f'Bean export coverage\nStochastic holdout: {holdout["accepted"]:,}/{holdout["n"]:,} recovered')
    save(fig, "resolution-and-attachment-evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="existing figure output directory")
    parser.add_argument("--pilot", type=Path, help="authorized copy of root-matching-pilot")
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    if not OUTPUT.is_dir():
        parser.error("--output must name an existing directory")
    PILOT = args.pilot.resolve() if args.pilot else None
    methods()
    if PILOT is not None:
        geometry()
        evidence()
