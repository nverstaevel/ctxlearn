# Reading the organisation

A collective of context agents is not only a predictor. Its organisation (which agent lives where, which inputs
each one depends on, when agents are born, fall asleep or wake up) is a description of the system it learned.
`ctxlearn.inspect` turns that description into rules, maps and time lines.

Post-hoc explainers such as SHAP or LIME rebuild an explanation from the outside of a model. Here the explanation
is read from the model itself.

This page does three things:

- it shows the tools on a system whose truth is known;
- it shows the two defects the tools revealed, and the two mechanisms added to fix them;
- it puts the agents side by side with KernelSHAP and LIME, and says which one is right, for which question, at
  what cost.

!!! warning "One run, on one stream"
    Every figure and number here comes from `python examples/05_reading_the_organisation.py` (about 15 minutes;
    needs `pip install shap lime`). It is an illustration, not a measurement. The measured comparison, over 10
    test seeds and against other online learners, is the "long life" benchmark, still to be run.

## The system

The system has 6 inputs and 4 cells:

- on the left, the boundaries are x₀ = 0.5 and x₃ = 0.5;
- on the right, for x₀ ≥ 0.5, the boundary is the oblique line x₄ + x₅ = 1.

A hidden mode follows A B A C A, with 40 000 steps per phase. In B the two left cells change function; in C the two
right cells do. Each of the 8 regimes depends on two inputs, never on a boundary input of its own cell. Each cell
has its own level, so every boundary is also a jump.

The agents learn the stream online, once:

- 100 agents of 200 points each;
- a recursive linear model as source;
- the organisation is read at the end, in phase A.

## The tools

| tool | question it answers | counterpart in post-hoc explainers |
|---|---|---|
| `card(c, x)`, `plot_card` | Who answers here, under which rule, with which exact gradient and confidence? | SHAP force plot, LIME |
| `plot_sensitivities` | Which inputs matter, for which agents? | SHAP summary plot |
| `plot_effects` | How does the output depend on one input, piece by piece? | dependence plot |
| `rulebook` | All agents as readable rules (also the dormant ones: remembered regimes) | none |
| `families`, `plot_map` | Which regimes exist, and where does each one live? | none |
| `History`, `plot_timeline` | Where and when did the organisation change? | none (a change detector says *when*, not *where*) |
| `plot_recurrence` | Which agents are active when? | none |
| `lineage` | Who was split from whom? | none |
| `distill_tree` | The whole organisation as a short tree of rules, each leaf with its uncertainty | surrogate decision tree (fitted to outputs, not to mechanisms) |
| `attributions`, `plot_compare`, `agreement` | The same points explained by the agents, KernelSHAP and LIME, scored against a truth | – |

The exact gradient comes from the engine. `Collective.explain(x)` returns:

- the answering agents and their weights;
- the gradient of each one's local Gaussian process.

The prediction is the weighted mean of the agents' predictions, and its gradient is the weighted mean of their
gradients.

## What a first reading showed, and what we changed

The first version of this page read the classic collective. The tools showed two defects.

1. **Hidden boundaries.** Some agents straddled the boundary x₃ = 0.5. Their Gaussian process absorbed the jump
   with a short length scale on x₃, so the rule book said "depends on x₃", although x₃ only selects the regime.
   The error stayed low, so nothing pushed the agent to split.
2. **Silent changes.** When a regime changed, the agent already there replaced its 200 examples within a few hundred
   steps and relearned in place. Few agents were born, and no agent recognised a regime that came back.

Both were fixed in the same way. For each, we name the non-cooperative situation, give it an explicit criticality,
and let the agent take a local action. Both mechanisms are in the Rust engine and off by default.

**`boundary_split`: a hidden boundary becomes a zone boundary.**

- **When:** after each adaptation of its length scales.
- **What the agent compares:** two explanations of its memory, by marginal likelihood:
    - one Gaussian process;
    - two Gaussian processes cut along one input, each restarting from the initial length scale on that input.
- **Which inputs it tries:** only those along which its zone is at least 3 length scales wide.
- **The criticality:** the gain per example of the two-model explanation.
- **The action:** above the threshold, the agent splits there, but only into a free slot.
- **What it tells apart:** a jump gains a lot from the cut; a genuinely fast dependence (a sine) gains nothing.

**`dormancy`: a lasting conflict puts the agent to sleep instead of overwriting it.**

- **The criticality:** a moving average of the agent's failures, judged against its past competence.
- **While the conflict builds:** the agent neither retracts nor learns, so its memory stays its regime's.
- **Above the threshold, the agent goes dormant:**
    - it keeps its memory;
    - its zone becomes the region its memory covers;
    - a new agent takes over the zone.
- **While dormant:** it listens to its zone, and wakes up when its model fits again.

The thresholds (0.05 for the split; 0.3 to fall asleep, 0.1 to wake up) were chosen on two design seeds of a
benchmark stream, never on the stream of this page.

| this run | classic | with the two mechanisms |
|---|---|---|
| agents at the end | 28 | 100 (53 of them dormant) |
| splits on a hidden boundary | 0 | 79 |
| wake-ups | 0 | 36 |
| prequential RMSE | 0.470 | 0.339 |
| learning time (200 000 examples) | 222 s | 244 s |

## Who answers where

![who answers where](assets/inspect_map.png)

**Left slice (x₀, x₃).** Both versions find the two true boundaries. With the mechanisms, the right half is cut
less arbitrarily.

**Right slice (x₄, x₅), at x₀ = 0.75.** Boxes cannot follow an oblique line. The classic collective draws a coarse
staircase. The mechanisms draw a finer one, made of many small zones. The oblique boundary remains the weak point
of box zones.

## Rules

The rule book writes each agent as a rule. Here are agents of the run with the mechanisms:

```text
[28] if x0 < 0.50 and x2 >= 0.15 and x3 >= 0.51: y depends on x0 (l=0.98), x5 (l=1.07), x2 (l=1.13);
     error 0.09 (source 0.59); born t=6136 from [12]
[6]  if x0 < 0.49 and x2 < 0.98 and x3 < 0.51 and x4 >= 0.02: y depends on x1 (l=0.34);
     error 0.52 (source 0.90); born t=7
```

- **Agent 28 is regime 2 of the truth:** cell x₀ < 0.5, x₃ ≥ 0.5, function of x₂ and x₅. All its length scales
  are long, because this regime is smooth, so x₀ also passes the listing threshold. The zone and the error are
  right; the listing is over-inclusive on smooth regimes.
- **Agent 6 lives in the cell of regime 0** (x₀ < 0.5, x₃ < 0.5, function of x₁ and x₂). It found x₁, the input
  that varies fast, but missed x₂, whose effect is linear. Its error, 0.52, says the rule is incomplete.

The rule book also lists the **dormant agents**: the regimes the collective remembers. For instance:

- **agent 4,** dormant since t = 130 635, describes a cell with x₀ < 0.52 and x₃ ≥ 0.21 that depends on x₂ and x₅;
- **agent 26,** dormant since t = 189 012, describes the right half (x₀ ≥ 0.48), depending on x₁ and x₂.

## The life of the organisation

![life of the organisation](assets/inspect_life.png)

The dashed lines mark the phase changes: at t = 40 000 and t = 80 000 for the left cells, at t = 120 000 and
t = 160 000 for the right cells.

**Classic (left column).**

- **Births** happen mostly in cell 2, all along the stream: churn on the oblique boundary.
- **Criticality** rises a little after some changes.
- **Activity:** the oldest agents stay active through every phase. A change leaves almost no trace.

**With the two mechanisms (right column).**

- **Dormancy (middle row) marks the changes, in the right place:**
    - cells 0 and 1 at t = 40 000;
    - cells 2 and 3 at t = 120 000 and t = 160 000.

  The change at t = 80 000 is seen less clearly.
- **Activity (bottom row)** turns on and off with the phases. Agents fall silent when their regime ends and resume
  when it returns: this is what the 36 wake-ups look like. The organisation now says when and where the system
  changed, and whether a regime is one it already knows.
- **Births before t = 40 000** are the splits, as the collective cuts the right half into finer zones.

This is one run. Detection delay and false alarms, against a change detector, will be measured in the benchmark.

## Which explanation is right?

**The same predictor, the same points.** The four points below are each in a different regime. Each one is
explained three times:

- by its card, with the exact gradient of the agents (top row);
- by KernelSHAP, with 500 samples (middle row);
- by LIME, with 1000 samples (bottom row).

The inputs the true regime depends on are in orange.

![local cards](assets/inspect_cards.png)

**The heat maps** below do the same on 60 points, 15 per regime, with the row-normalised absolute attribution. The
first panel is the truth.

![attributions side by side](assets/inspect_compare.png)

**Two questions, two truths.** To say which explanation is right, the question has to be fixed first. There are two
of them, and the truth of each is known here.

1. **Local mechanism: what does the output depend on, here?** The truth is the true gradient of the function at the
   point. The agents' gradient and LIME's weights estimate this.
2. **Replacement effect: how much of the output's deviation from the average comes from each input, when inputs are
   replaced by typical values?** This is what SHAP estimates. Its truth is the SHAP values of the *true function*
   with the same background, computed exactly (2000 samples on 6 inputs).

![who is right](assets/inspect_scores.png)

| median over the 60 points | agents | KernelSHAP | LIME |
|---|---|---|---|
| question 1: cosine with the true gradient | **+0.99** | +0.04 | +0.37 |
| question 2: cosine with the true SHAP values | +0.04 | **+0.99** | −0.12 |
| ranking of the regime's inputs (AUC; 0.5 = chance) | **0.93** | 0.53 | 0.42 |
| ranking with the regime-selecting inputs added (AUC) | 0.79 | **0.80** | 0.70 |
| cost per explained point | **0.019 ms** | 15.8 ms | 20.5 ms |
| model evaluations per point | **0** | 15 000 | 1 000 |
| same result when run again (correlation) | 1.000 | 1.000 | 0.978 |

**Each method is right on its own question, and wrong on the other.**

- **The agents give the local mechanism.** They do it about 800 times faster than SHAP and LIME, and without
  calling the model.
- **SHAP gives the replacement effect.** That effect is dominated by the input that selects the cell, x₀, because
  the cells have different levels.
- **LIME, in this system with jumps, gives neither.** Its linear fit around the point mixes the slope with the jumps.

With 6 inputs, KernelSHAP enumerates all 64 coalitions. It is therefore exact and stable; with many more inputs it
would have to sample.

**The costs are not the whole cost.** The agents' explanation is free once the model is learned, but learning took
244 s for 200 000 examples. SHAP and LIME can explain any model, including one that learns faster. On the other
hand, they need a model, plus 1 000 to 15 000 evaluations of it per point.

**The `where`: regimes recovered on a slice.** The answering agents are compared with k-means clusters of the SHAP
and LIME attributions, each given the true number of regimes.

![regimes on a slice](assets/inspect_regimes.png)

- **The organisation:** its zones are pure (homogeneity 1.00) and slightly finer than the regimes (ARI 0.91).
- **SHAP clusters:** in this run they follow the cells only partly (ARI 0.48). In a shorter trial run they matched
  them almost perfectly (ARI 0.99): clustering attributions is unstable from one model to the next.
- **LIME clusters** are noisy (ARI 0.31).

## A tree of rules, with its uncertainty

A hundred rules are too many to read. `distill_tree` merges them into a decision tree whose cuts are where the
**mechanism** changes, as the organisation sees it.

**How the tree is built:**

- Recent inputs are labelled by the family of the agent that answers there, that is, its sensitivity profile and
  its mean output level.
- Each point is weighted by that agent's confidence, 1 − √(err / err_source). Reliable agents therefore weigh more
  in where the cuts go.
- A classification tree is fitted to these labels.

**Each leaf carries a rule and an uncertainty:**

- **the rule:** the path from the root, then the inputs the output depends on in that leaf;
- **its confidence;**
- **its typical error,** in output units;
- **its purity:** does one rule describe the whole leaf?
- **its share of points.**

![rule tree](assets/inspect_tree.png)

```text
if x0 < 0.50 and x3 < 0.50:  y depends on x1      | confidence 0.63, error 0.32, purity 0.99, 25% of points
if x0 < 0.50 and x3 >= 0.50: y depends on x2, x5  | confidence 0.82, error 0.10, purity 1.00, 24% of points
if x0 >= 0.50 and x4 >= 0.17 and x5 >= 0.45: y depends on x1, x3 | confidence 0.75, error 0.19, purity 0.90, 23% ...
```

**What the tree gets right:**

- **The two first cuts are the true boundaries,** x₀ = 0.5 and then x₃ = 0.5.
- **The second leaf is regime 2:** a function of x₂ and x₅, with an error of 0.10.
- **The third leaf is regime 6:** a function of x₁ and x₃.

**What its uncertainty points at:**

- **The first leaf found x₁ but missed x₂.** Its lower confidence and its error, 0.32, say so.
- **The oblique boundary becomes a staircase of less confident leaves.** One small leaf, 2 % of the points, is
  impure (purity 0.29) and is drawn dashed.

**Against CART fitted to the data, with the same number of leaves.** The question is whether the leaves follow
the true regimes:

![leaves against regimes](assets/inspect_tree_curve.png)

| leaves | 3 | 4 | 6 | 8 | 12 | 16 | 24 |
|---|---|---|---|---|---|---|---|
| rule tree, weighted by quality | 0.71 | 0.75 | 0.77 | 0.77 | 0.76 | 0.73 | 0.73 |
| rule tree, unweighted | 0.71 | 0.75 | 0.77 | 0.76 | 0.76 | 0.71 | 0.70 |
| CART on the data | 0.71 | 0.62 | 0.67 | 0.61 | 0.48 | 0.40 | 0.31 |

**Reading:**

- **CART spends its leaves cutting values.** Inside regime 0 it splits on x₁ and x₂. It drifts away from the
  regimes as it grows.
- **The rule tree stays aligned with the regimes at every size.**
- **Weighting by quality changes little here:** at most +0.03 for large trees.
- **This uncertainty is not yet shown to be reliable.** Whether low-confidence leaves are really the wrong ones is
  measured in the benchmark (calibration).

## What this suggests (to be measured)

On this one stream, the organisation is an explanation that is:

- **right about the local mechanism;**
- **localised:** the zones say where each regime lives;
- **dated:** dormancy and wake-ups say when and where the system changed, and whether a regime is known;
- **almost free to read:** about 0.02 ms per point, with no call to the model.

It does not answer SHAP's question, and it should not be presented as doing so.

Its weak points:

- oblique boundaries;
- too many agents to read one by one (100 for 8 regimes): the tree of rules regroups them, but its uncertainty is
  not yet shown to be calibrated;
- explanations are only as good as the agents. The card carries the agent's error so that the reader can tell.

## API in short

```python
import ctxlearn as cl
from ctxlearn import inspect as ins

c = cl.Collective(d, cl.Params(..., boundary_split=0.05, dormancy=True))
h = ins.History()
for X, Y, S in chunks:
    c.learn(X, Y, S); h.record(c)              # one snapshot per chunk

snap = c.snapshot()          # id, lo, hi, ls, err, errsrc, n, useful, born, parent, seen, dormant, wakes, ...
print(ins.rulebook(snap, names))               # one rule per agent
print(ins.rulebook(snap, names, dormant=True)) # remembered regimes
info = ins.card(c, x)                          # answering agents, exact gradient, confidence, rules
ins.plot_map(c, dims=(0, 3), color="family")   # who answers where, on a 2-D slice
ins.plot_timeline(h, region, n_regions, "dormancies", events=changes)
ins.plot_recurrence(h, events=changes)
att = ins.attributions(c, X, background)       # agents, KernelSHAP, LIME on the same points (+ seconds/point)
ins.plot_compare(att, truth=true_gradients, groups=regimes)
tree = ins.distill_tree(c, X_recent, max_leaves=8)   # rules + confidence, error, purity per leaf
print(tree.text()); tree.plot()
```
