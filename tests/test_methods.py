import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from axis_geometry import inspect_axis_graph, load_opensimroot_rsml
from centerline_similarity import compare, normalized, rotate, sample, score
from quaternion_baselines import axis_turn_quaternions, baseline, changes
from spatial_branching import branching, distances, prepare, projection
from spatial_turning import dist, events, measurement, rep, support, turn_profile

ATOL = 1e-12


def elbow(u):
    return np.array([[0., 0., 0.], [u, 0., 0.], [u, 1-u, 0.]])


def test_quaternion_order_and_displacement_blindness():
    q = axis_turn_quaternions(elbow(.2))
    np.testing.assert_allclose(q[0], [2**-.5, 0, 0, 2**-.5], atol=ATOL, rtol=0)
    for delta in changes(baseline(elbow(.2)), baseline(elbow(.8))).values():
        assert delta < ATOL
    with pytest.raises(ValueError, match="antiparallel"):
        axis_turn_quaternions([[0, 0, 0], [1, 0, 0], [0, 0, 0]])


def test_turn_location_and_mass():
    a, ta = measurement(elbow(.2))
    b, tb = measurement(elbow(.8))
    assert ta == tb == pytest.approx(np.pi/2)
    assert dist("exact", a["exact"], b["exact"]) == pytest.approx(.6, abs=ATOL)
    assert turn_profile(elbow(.2))[1].sum() == pytest.approx(np.pi/2, abs=ATOL)
    assert measurement([[0, 0, 0], [1, 0, 0]]) == (None, 0)


def test_turn_invariance_and_sampling_limits():
    p = elbow(.3)
    q = Rotation.from_rotvec([.2, .3, .4]).apply(5*p) + 2
    a, b = [rep(*events(x, "native")) for x in (p, q)]
    assert dist("exact", a["exact"], b["exact"]) < ATOL
    for x in (np.insert(p, 1, p[1], axis=0), np.insert(p, 1, p[1]/2, axis=0)):
        c = rep(*events(x, "native"))
        assert dist("exact", a["exact"], c["exact"]) < ATOL
    assert support(p)["max_relative_gap"] == pytest.approx(.7)


def test_branch_count_mass_and_ambiguity():
    h = branching([.2, .2, .8], 8)
    assert sum(h["raw"]) == pytest.approx(3, abs=ATOL)
    assert sum(h["normalized"]) == pytest.approx(1, abs=ATOL)
    assert distances([.2], [.8])["exact"] == pytest.approx(.6, abs=ATOL)
    assert distances([], [.8]) is None
    p = prepare(np.array([[0., 0, 0], [1, 0, 0]]))
    assert projection(np.array([.27, 0, 0]), p, .001, .01)["inferred_relative"] == pytest.approx(.27)
    assert projection(np.array([.27, 1, 0]), p, .001, .01)["status"] == "unsupported"
    p = prepare(np.array([[0., 0, 0], [1, 0, 0], [1, .01, 0], [0, .01, 0]]))
    assert projection(np.array([.27, .005, 0]), p, .001, .01)["status"] == "ambiguous"


def test_spatial_comparison_and_scale():
    a = [np.array([[0., 0, 0], [0, 0, -1], [1, 0, -2]])]
    p = sample(normalized(a, np.zeros(3), "depth")[0], 64)
    q = sample(normalized([2*a[0]+4], np.repeat(4, 3), "depth")[0], 64)
    assert score(p, q) == pytest.approx((0, 0), abs=ATOL)
    assert compare(rotate(p, 30), q, True)["chamfer"] < ATOL
    assert compare(rotate(p, 30), q, False)["chamfer"] > 0


def test_rsml_hierarchy_is_not_physical_attachment(tmp_path):
    path = tmp_path / "syntax-only.rsml"
    geometry = '<geometry><polyline><point x="0" y="0" z="0"/></polyline></geometry>'
    path.write_text(f'<rsml><metadata><unit>cm</unit><software>OpenSimRoot</software></metadata>'
                    f'<scene><plant><root id="a">{geometry}<root id="b">{geometry}</root>'
                    '</root></plant></scene></rsml>')
    result = inspect_axis_graph(load_opensimroot_rsml(path))
    assert result["nested_axis_count"] == 1
    assert not result["physical_parent_attachments_verified"]
