# Neural population dynamics: rotational / linear dynamics and tangling

`prehension.analysis.neural_dynamics` tests whether the population response around the grasp
looks like the output of an autonomous dynamical system, following

> Suresh AK, Goodman JM, Okorokova EV, Kaufman M, Hatsopoulos NG, Bensmaia SJ (2020).
> *Neural population dynamics in motor cortex are different for reach and grasp.* eLife
> 9:e58848.

That paper found strong rotational and linear dynamics in M1 during reaching, but weak or absent
ones during grasping, with grasp-related M1 activity as tangled as the hand kinematics (or more).
The numerical kernels live in `prehension.tools.population_dynamics` (arrays only, no file IO);
the per-session assembly, file output and plotting live in the analysis module; the CLI is
`prehension_scripts/analysis/neural_dynamics.py`. The layout mirrors
`neural_kinematic_alignment` / `tools.space_similarity`.

## What is computed

**Data.** For each session, the successful trials with a valid alignment event are loaded
(`load_session_trials`: positional TTL pairing with the `meta_neural` / `meta_structure` skips).
Each unit's spikes are binned on a grid with a bin centred on the event. The joint angles of
`--joint_group` (default `hand`) are sampled on the same grid. Trials are grouped into
**conditions** by an object property (`--group_column`, default `targetForce(N)`; this stands in
for the paper's object groups) and averaged per condition. Conditions with fewer than
`--min_trials` trials are dropped, and at least 3 conditions must remain. The averaged rates are
then smoothed with a Gaussian (25 ms SD; the paper also averages first, then smooths). Units at
or below the session's `meta_neural.json` `min_rate` (default 1 Hz) are dropped. When any trial
has kinematics covering the window, only those trials are used, so the neural and kinematic
averages come from the same trials. The kinematics are the averaged angles plus their velocity
and acceleration, computed with `np.gradient`.

**1. jPCA: rotational dynamics (paper Fig. 1C–E).** The preprocessing follows Churchland et al.
2012, within a 700 ms window centred on the event:

1. Soft normalization: each unit is divided by its range plus 5 Hz.
2. The cross-condition mean is subtracted.
3. PCA keeps 10 components.

The states x(t) and their derivatives dx/dt are forward differences divided by dt, taken within
each condition. The best **skew-symmetric** M with dx/dt = x M is found by least squares over
its n(n−1)/2 free parameters. It is scored by
`FVE = 1 − ‖Ẋ − XM‖²_F / ‖Ẋ − ⟨Ẋ⟩‖²_F` (paper eq. 1).

The jPCA planes come from M's eigenvector pairs, fastest rotation first. Each plane is
orthonormalized and oriented so the flow rotates counter-clockwise. It is then rotated so that
jPC1 lies along the largest spread of the conditions' initial states, which is Churchland's
convention (see also https://github.com/bantin/jPCA). For each plane the output reports its
rotation frequency (Hz) and its share of the PC variance, together with every condition's
trajectory in the plane.

**2. Linear dynamics (Fig. 1F).** The same data are fitted with an unconstrained least-squares M
on the same 10 PCs.

Both FVEs are **cross-validated across conditions**, as in the paper (4/5-fold over conditions).
The conditions are split into `--n_folds` folds (default 5, capped at the number of conditions,
which gives leave-one-condition-out). M is fit on the training conditions' transitions and scored
on the held-out conditions'. The normalization, mean subtraction and PCA are unsupervised and use
all conditions; only M is cross-validated. The in-sample FVEs are also saved.

**Window-shift control (Fig. 1-S2).** The 700 ms window is slid from −350 to +350 ms in 50 ms
steps, and the cross-validated FVEs are recomputed at each step. To run the paper's
alignment-event control, rerun with another `--align` event. Each event writes its own files.

**3. Tangling (Fig. 3A,B,D and Fig. 3-S1).** Tangling is computed on the epoch from −200 to
+100 ms around the event. Following Russo et al. 2018:

`Q(t) = max_t' ‖ẋ_t − ẋ_t'‖² / (‖x_t − x_t'‖² + ε)`, with `ε = 0.1 × total state variance`.

Q is computed over every condition × time state. The two sides are prepared differently:

* **Neural:** soft-normalized with no cross-condition mean subtraction, as the paper prepares
  data for tangling.
* **Kinematics:** joint-angle position, velocity and acceleration. Each channel is
  range-normalized because the units differ.

Both sides are reduced by PCA, and Q is computed in the top d PCs for each d in `--tangling_dims`.
ε scales with the variance, so Q does not depend on scale and neural and kinematic Q can be
compared directly. At the reported dimension (default 20, as for the paper's grasp data, clipped
to what both sides support), each state gets `log(Q_neural / Q_kinematic)`:

* **< 0:** the neural activity is less tangled than the kinematics. This is the signature of a
  pattern generator, as during reach.
* **≥ 0:** the neural activity is as tangled as the kinematics or more, as during grasp in the
  paper.

## Parameters that matter

| parameter | default | notes |
|---|---|---|
| `--align` | `MGA_time` | Maximum grip aperture (timepoints.csv; the maximum of the thumb + index MCP angles within 0.5 s before the first grasp). This is the closest match to the paper's maximum-aperture alignment. Alternatives: `movement_onset`, `first_grasp_start`, any `ttl_to_*`. Linear dynamics were strongest at maximum aperture in the paper. |
| `--group_column` | `targetForce(N)` | Defines the conditions. The paper used 8 object clusters. With few conditions (3–4 forces) the cross-validated linear FVE is penalised heavily: 100 free parameters for 10 PCs, fit on few training trajectories. Read the rotational FVE (45 parameters) and the in-sample values alongside it. |
| `--bin_width` | `1/fps` | The paper used 10 ms. Here the bins are the kinematic period (12.5–25 ms), so neural and kinematic samples match. Coarser bins give smoother derivatives and change the FVE somewhat. |
| `--filter_sigma` | 0.025 s | The paper reports the reach/grasp difference holds for 5–40 ms. |
| `--soft_norm` | 5 Hz | Churchland et al. 2012. |
| `--n_pcs` | 10 | The paper's compromise between reach and grasp. Churchland used 6. |
| `--jpca_window` | −0.35 0.35 | 700 ms centred on the event. |
| `--shift_max` / `--shift_step` | 0.35 / 0.05 | Window-shift control. A step of 0 turns it off. |
| `--n_folds` | 5 | Folds across conditions. |
| `--tangling_window` | −0.2 0.1 | Only 300 ms, i.e. about 15 bins per condition at 20 ms. Widen it if Q looks noisy. |
| `--n_pcs_tangling` / `--tangling_dims` | 20 / 1…20 | Q levels off past a minimum dimension (paper Fig. 3-S1). Check the sweep before trusting the reported dimension. |
| `--tangling_alpha` | 0.1 | Russo et al. 2018. |
| `--joint_group` | `hand` | Selects the kinematic DOFs for tangling. Use `proximal` for the arm. |

Per-session settings come from the session meta files, not CLI flags: `min_rate` from
`meta_neural.json`, and the TTL pairing (`skip_ttl*`, `skip_trials`).

## Output files

These are written per session to `<processed_server>/<session>/neural_dynamics/`:

* `dynamics_<event>[_<group column>][_<joint group>][_tx].json` contains:
  * the conditions and their trial counts;
  * the jPCA results: in-sample and cross-validated FVE (per fold, mean, SEM) for the rotational
    and linear fits, the test conditions of each fold, the PC explained variance, and each
    plane's frequency and variance share;
  * the window-sweep curves;
  * the tangling summary: median Q per dimension for both sides, the reported dimension, the
    mean and median log-ratio, and the fraction of states where the neural side is less tangled;
  * the run parameters.
* The companion `.npz` contains:
  * the condition-averaged rates and kinematics with their time axis;
  * the jPCA PC scores, jPC projection, planes, PCA basis and normalization factors;
  * `M_skew` and `M_linear`;
  * the per-fold FVEs of the main fit and the sweep;
  * the per-state Q arrays (all dimensions and the reported one) and the log-ratio.

The `<group column>` part appears only for a non-default `--group_column`, `_<joint group>` only
for a group other than `all`, and `_tx` marks threshold crossings. Existing results are skipped
unless `--overwrite` is given. The figures are always drawn from the saved files into
`<session>/prehension_plots/`, as PNG + PDF, using the same base name:

* `…_jpca` — condition trajectories in the first two jPCA planes (o marks the start, the arrow
  the direction), coloured by condition.
* `…_pcs_time` — the 10 jPCA-input PCs over time per condition (`traces.plot_pcs_through_time`).
* `…_fve` — cross-validated FVE for the rotational and linear fits (mean ± SEM over folds, dots
  for individual folds, diamonds for in-sample), and the window-shift control.
* `…_tangling` — Q_neural vs Q_kinematic per state (log–log, unity line), median Q (IQR) vs
  subspace dimension, and the log(Q_neural/Q_kinematic) histogram.

## CLI examples

```bash
# defaults: aligned to the maximum grip aperture, conditions = target force, hand kinematics
py -3.11 prehension_scripts/analysis/neural_dynamics.py <preset> --sessions 2021_04_29

# alignment control: movement onset and first grasp (each gets its own files / figures)
py -3.11 prehension_scripts/analysis/neural_dynamics.py <preset> --sessions 2021_04_29 \
    --align movement_onset
py -3.11 prehension_scripts/analysis/neural_dynamics.py <preset> --sessions 2021_04_29 \
    --align first_grasp_start

# arm (proximal) kinematics for tangling, smoothing control, fixed folds
py -3.11 prehension_scripts/analysis/neural_dynamics.py <preset> --sessions 2021_04_29 \
    --joint_group proximal --filter_sigma 0.04 --seed 0 --overwrite

# conditions defined by another object property, wider tangling epoch
py -3.11 prehension_scripts/analysis/neural_dynamics.py <preset> --sessions 2021_04_29 \
    --group_column "pos_aperture(mm)" --tangling_window -0.4 0.2
```

## Deviations from the paper

* **LFADS + Kalman-filter decoding is left out** (Fig. 2). It needs a deep-learning stack, and no
  lightweight substitute would be faithful.
* **No M1 vs somatosensory comparison** (Fig. 3C), because a session records one area. To get it,
  run sessions from different regions and compare the saved Q values.
* **No reach dataset.** The reach-vs-grasp contrast becomes a within-task comparison: alignment
  events, `--joint_group proximal` vs `hand` for tangling, and across sessions.
* **Conditions** are the values of an object property. The paper's Ward-linkage clustering of 35
  objects into 8 groups by hand posture is not done.
* **Bins** are `1/fps` instead of 10 ms. The kinematics are trial-averaged joint angles of the
  repo's OpenSim model, with velocity and acceleration taken from the averages, not computed per
  trial.
* **Cross-validation:** the paper does not say whether the PCA was refit per fold. Here only M is
  cross-validated. The normalization, cross-condition mean and PCs use all conditions, so the
  held-out conditions are not fully independent of the preprocessing.
* **Kinematic normalization for tangling:** each channel is range-normalized. The paper does not
  specify a normalization, but position, velocity and acceleration have incommensurate units.
* **Not ported:** the other controls in Fig. 1-S2 (peak rate, modulation depth, neuron
  subsampling, CV of spike counts) and the dimensionality analyses of Fig. 3-S2.
* **No surrogate null for jPCA** (e.g. tensor maximum entropy, Elsayed & Cunningham 2017), since
  the paper does not use one. The interpretation is relative: rotational vs linear FVE, neural vs
  kinematic Q, across alignment events and sessions.
