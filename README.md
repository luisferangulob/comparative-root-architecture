# Comparative Root Architecture

**Mathematical descriptors for three-dimensional branching structures**

Two root axes can share the same overall turning angle while bending at different positions. Two branching systems can occupy similar spatial regions while differing in their attachment patterns. This research examines what geometric descriptors preserve, what they discard and how their behavior changes with sampling resolution.

Developed through research by Luis Angulo in the Computational Plant Science Laboratory at the University of Arizona.

[Mathematical research portfolio](https&#58;//luisferangulob.github.io/descriptors.html) · [Full mathematical definitions](MATHEMATICAL_DESCRIPTOR_DOCUMENTATION.md) · [Source attribution](PROVENANCE.md)

## Mathematical framework

An ordered centerline consists of points $p_0,\ldots,p_m\in\mathbb R^3$. Adjacent nonzero segments define unit tangents, and cumulative arclength determines the relative position of geometric events along the axis.

### Quaternion baselines

The local baseline implementations reproduce four formula-level summaries associated with the Liu and Bucksch descriptor research. They operate on a single ordered polyline rather than reproducing the complete upstream graph and PLY pipeline.

| Descriptor | Mathematical quantity |
| --- | --- |
| D1 | Principal eigenvector of the quaternion outer-product mean |
| D2 | Ordered quaternion composition |
| D3 | Differential sum reducing to an endpoint contrast |
| D4 | Accumulated distances between neighboring turn quaternions |

These summaries have different sign, orientation and sampling sensitivities. A quaternion and its antipode encode the same rotation, but not every component-wise summary is invariant to the lift choice.

### Spatial turning

At each internal vertex, the unsigned turn angle is

$$\theta_i=\operatorname{atan2}(\|u_{i-1}\times u_i\|,u_{i-1}\cdot u_i)$$

The relative arclength is $\tau_i=s_i/L$. Normalized angular mass defines a distribution over the axis, with total turning reported separately.

$$\mu_T=\sum_i\frac{\theta_i}{\sum_j\theta_j}\delta_{\tau_i}$$

The first Wasserstein distance compares the location of that mass.

$$W_1(\mu,\nu)=\int_0^1|F_\mu(t)-F_\nu(t)|\,dt$$

The descriptor retains where unsigned turning occurs but does not encode the bend plane, handedness or whole-tree topology. Straight or insufficiently supported axes require separate handling.

### Parent-relative branch attachment

Each recorded child attachment is represented by its material-arclength fraction along the immediate parent. The normalized attachment distribution can be compared with Wasserstein distance, while branch count and branch density remain separate measurements.

Projection-based inference is evaluated for residual error and ambiguity. Missing or unresolved attachment locations are not treated as absent branches.

### Whole-centerline comparison

The comparative kernels support normalization, bounded yaw alignment, Chamfer distance and robust directional distance summaries. Spatial resemblance does not imply equivalent branching topology, species identity or biological age.

## Reproduce a synthetic experiment

The included example constructs two axes with identical 90-degree turns occurring at relative arclengths 0.2 and 0.8. Their exact turn-location Wasserstein distance is 0.6. This is a designed mathematical control rather than an empirical observation.

Use Python 3.14.5 and run from the prepared checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B example.py
```

Generate the synthetic methods figure without laboratory datasets.

```bash
mkdir figures
python -B statistics/render_figures.py --output figures
```

[View the research illustrations and validation results](https&#58;//luisferangulob.github.io/descriptors.html)

## Statistical investigation

The archive includes extraction and validation tools, plotting routines and the archived 30-candidate descriptor sensitivity procedure. Input-dependent reproduction requires the separately authorized original sources. No unpublished geometry, fitted clusters, research result tables or external model datasets are bundled.

The documented research distinguishes synthetic known-label validation from clustering stability on selected exported axes. The selected-axis study does not establish reliable biological groups. Native stochastic attachment recovery and incomplete bean attachment coverage are separate validation settings. OpenSimRoot outputs are modeled comparisons rather than experimental ground truth.

See the [statistical workflow](statistics/README.md) and [mathematical documentation](MATHEMATICAL_DESCRIPTOR_DOCUMENTATION.md) for support criteria, denominators and interpretation.

## Source organization

| Component | Responsibility |
| --- | --- |
| `axis_geometry.py` | Ordered centerlines and typed hierarchy |
| `quaternion_baselines.py` | Local quaternion formula reproduction |
| `spatial_turning.py` | Angular mass, relative arclength and Wasserstein distance |
| `spatial_branching.py` | Parent-relative attachment and projection diagnostics |
| `centerline_similarity.py` | Normalization, alignment and geometric distance kernels |
| `statistics/` | Extraction, validation, sensitivity analysis and plotting |
| `tests/` | Synthetic method controls |

## Verification

The release preparation report records **6 passing synthetic tests**. It also reports successful reproduction of saved extraction outputs and the archived ranking with local authorized inputs. Those inputs are not part of this distribution.

```bash
python -B -m pytest -q
```

Software tests do not establish biological validation. Sampling density, pose, normalization and attachment support can change descriptor interpretation. Simulator length units are not calibrated to centimeters, and model steps are not biological days.

## Research and attribution

**Luis Angulo**  
Computational Plant Science Laboratory, University of Arizona

The upstream quaternion descriptor research credits Suxing Liu and Alexander Bucksch, with upstream container work credited to Wes Bonelli. The local work includes typed geometry bridges, formula reproductions, spatial turning, parent-relative attachment and comparative analysis. The upstream source and external model datasets are not bundled.

Related phenotyping background is provided by [DIRT/3D](https&#58;//doi.org/10.1093/plphys/kiab311). See [provenance](PROVENANCE.md) for precise contribution boundaries and upstream GPL-3.0 considerations. Derivative status and redistribution rights require review. No new project license is assigned.
