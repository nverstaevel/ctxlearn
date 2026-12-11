# Results

Each benchmark uses the same discipline:

- settings are chosen on **validation** data only;
- the test is read **once**;
- a re-read of an already-used test is declared as such.

The numbers come from the research scripts of the [AAMAS_LEAN](https://github.com/nverstaevel/AAMAS_LEAN)
repository (`scripts/uci`, `scripts/derive`, `scripts/sarcos`), with the rules in force at the time. Two later
fixes to the criticality (`errors_on_failure`, `neighbours_predict`) are not yet in these tables.

## Summary: strengths and weaknesses

| setting | verdict |
|---|---|
| fixed smooth function, learnt in batch (UCI) | **weak**: a well-tuned global kernel is better on 7 of 9 datasets |
| heterogeneous function with axis-aligned regimes (4-D) | **strong**: −19 % error against a global kernel |
| the same in 8-D, or 1-D functions with spikes and jumps | **weak**: the global kernel wins |
| coordinating several sources online (SARCOS robot arm) | **strong**: beats the best weighted blend by 7 % |
| abrupt concept drift (Friedman streams) | **strong** (test): better than a window-refitted kernel (1.51 vs 1.67), and much faster recovery after the drift (2.21 vs 3.22) |
| local or gradual drift | the window-refitted kernel stays ahead or equal |

## Concept drift: Friedman streams (Ikonomovska et al., 2011)

Ten inputs, five of them useful, noise N(0, 1); 40,000 examples per stream; prequential RMSE. Settings were chosen
on seeds 0–1, the test uses seeds 10–14.

There are three kinds of drift:

- **local expanding**: three drifts, each spreading to a larger region;
- **global abrupt and recurring**: two drifts, the old concept comes back at the second;
- **global gradual**: two transitions.

The reference online learners come from `river`: Hoeffding tree (FIMT-DD-like), adaptive Hoeffding tree (ADWIN),
and AMRules.

Test seeds 10–14, measured once with the settings chosen on validation (mean ± standard error over 5 streams):

| test RMSE (noise floor 1.0) | local | abrupt | gradual |
|---|---|---|---|
| window-refitted kernel | **1.90** ± 0.00 | 1.67 ± 0.00 | 1.74 ± 0.01 |
| agents, sliding memory, linear source | 2.18 ± 0.02 | **1.51** ± 0.02 | 1.77 ± 0.01 |
| agents + window kernel as source | 2.30 ± 0.06 | 1.60 ± 0.05 | **1.73** ± 0.01 |
| best `river` learner | 2.70 (tree) | 2.56 (adaptive tree) | 2.66 (adaptive tree) |
| recursive least squares | 3.26 | 3.14 | 3.31 |

Recovery, i.e. RMSE over the 2,000 examples after each drift:

| test recovery RMSE | local | abrupt | gradual |
|---|---|---|---|
| window-refitted kernel | **2.35** | 3.22 | 3.33 |
| agents, sliding memory, linear source | 2.63 | **2.21** ± 0.11 | 3.34 |
| agents + window kernel as source | 2.73 | 2.23 | 3.50 |

The test confirms validation. After an abrupt drift the agents recover much faster than a global model refitted on a
window: the agents whose region changed fail, retract and are replaced, while the others keep their models. When
the drift is local and expanding, the window kernel stays ahead. When it is gradual, the two are equal.
These runs used the rules before the `errors_on_failure` and `neighbours_predict` options existed (the agents of
`scripts/uci/agents_noyau.py` in the proof repository).

## UCI regression (fixed functions)

These are the standard 20 splits of Hernández-Lobato and Adams, 90 % train and 10 % test. The values are test RMSE
in target units. "Agents" means kernel context agents with `overflow=split`.

| dataset (inputs) | linear | k-NN | global kernel | agents | best published (network) |
|---|---|---|---|---|---|
| power (4) | 4.61 | **3.78** | 3.86 | 3.82 | 4.02 |
| kin8nm (8) | 0.202 | 0.115 | **0.072** | 0.084 | 0.071 |
| concrete (8) | 10.31 | 8.61 | **5.37** | 5.79 | 5.23 |
| energy (8) | 3.06 | 2.25 | **0.549** | 0.846 (median 0.53; one split diverges) | 0.676 |
| naval (16) | 0.0059 | 0.0014 | **0.00016** | 0.00085 | 0.001 |
| boston (13)* | 4.59 | 3.85 | **2.92** | 3.27 | 2.97 |
| wine red (11)* | 0.654 | 0.662 | **0.621** | 0.694 | 0.62 |
| yacht (6)* | 8.97 | 7.06 | **0.90** | 1.56 | 1.02 |
| protein (9)* | 5.21 | **3.86** | 4.08 | 3.93 | 4.36 |

\* These four datasets were never looked at before their single measurement. On the five others, the agents' line is
a declared re-read of the test.

**Reading.** Locality pays only on the large datasets (protein, power), and even there k-NN does better. On small
datasets, splitting the space costs each agent data.

## Heterogeneous functions

The 1-D functions are those of Donoho and Johnstone. The "regimes" function is slow for \(x_1 < 0\) and fast with a
jump for \(x_1 \ge 0\). Values are test RMSE relative to the target's standard deviation, over 5 draws.

| function | global kernel | local GPs (k-means) | agents |
|---|---|---|---|
| Blocks / Bumps (1-D) | **0.128 / 0.137** | 0.128 / 0.150 | 0.152 / 0.245 |
| HeaviSine / Doppler (1-D) | **0.043 / 0.081** | 0.046 / 0.086 | **0.043 / 0.081** |
| regimes, 4-D | 0.388 | 0.331 | **0.314** |
| regimes, 8-D | **0.483** | 0.583 | 0.514 |

## Coordinating sources: SARCOS inverse dynamics

The task is predicting 7 joint torques from 21 inputs, online, trajectory by trajectory. Two sources are available:
persistence and a kernel model. Values are normalised MSE on the reserved trajectories (53–65).

| method | nMSE |
|---|---|
| **agents coordinating both sources** | **0.0346** |
| inverse-error weighted blend | 0.0371 |
| switch to the best recent source | 0.0462 |
| kernel model alone | 0.047 |
| persistence alone | 0.073 |

As approximators *from scratch* in 21-D, agents generalise poorly: 0.156 against 0.117 for the kernel.
