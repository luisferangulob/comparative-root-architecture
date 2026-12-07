"""Compare known proximal and distal features in dimensionless synthetic data."""
import numpy as np

from quaternion_baselines import baseline, changes
from spatial_branching import distances
from spatial_turning import dist, measurement


if __name__ == "__main__":
    early, late = [
        np.array([[0., 0., 0.], [u, 0., 0.], [u, 1-u, 0.]])
        for u in (.2, .8)
    ]
    a, turn_a = measurement(early)
    b, turn_b = measurement(late)
    print("Synthetic local baseline differences:", changes(baseline(early), baseline(late)))
    print("Turn mass (radians):", turn_a, turn_b, "location W1:", dist("exact", a["exact"], b["exact"]))
    print("Synthetic attachment differences:", distances([.15, .20, .25], [.75, .80, .85]))
