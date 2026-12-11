# Concepts

## A context agent

An agent \(a\) holds:

- a **box** \(Z_a = [lo, hi] \subset \mathbb{R}^d\): where it claims to be valid;
- a **memory** \(M_a\) of at most `memory` examples \((x, y)\), in order of arrival;
- a **local model**, the posterior mean of a Gaussian process on its memory:
  \[ f_a(x) = \mu_a + k_a(x)^\top (K_a + \sigma^2 I)^{-1} (y_a - \mu_a) \]
  with a Gaussian kernel \(k_a(x, x') = \exp(-\tfrac12 \sum_j (x_j - x'_j)^2 / \ell_{a,j}^2)\), \(\sigma^2\) = `noise`,
  and \(\mu_a\) the mean of its targets. The length scales \(\ell_{a,j}\) start at `length_scale` and, with
  `adapt_every > 0`, are **learned by the agent** (see [Learned sensitivity](#learned-sensitivity));
- two **moving averages** of squared errors on the examples it sees: its own, \(e_a\), measured *before* it
  learns each example, and the source's on the same examples, \(\hat e_a\);
- a **criticality** \(c_a = e_a / \hat e_a\). The agent is **useful** when it has seen at least `n_min` examples
  and \(c_a < 1\): it beats the source where it lives.

## The source

The source \(s\) is a global model: a running mean, recursive least squares, a kernel refitted on a window, or any
model you bring (`sources.Frozen(f)`). The agents never modify it. Its prequential predictions are therefore
computed once and passed to the agents. This also lets every backend share them.

## Non-cooperative situations and what agents do

AMAS agents act when they detect a *non-cooperative situation* (NCS):

| situation | detected when | reaction |
|---|---|---|
| **inexactitude** | an agent covers \(x\), has seen `n_min` examples, and \((y - f_a(x))^2 > \tau^2 e_a\) | it counts the error, then retracts its box just past \(x\) (it disappears if the box collapses) |
| **incompetence** | no agent covers \(x\) | the best neighbour extends its box if it predicts \(y\) well enough; otherwise a new agent is created around \(x\) (side `radius`) |
| **overload** | an agent's memory is full | `forget`: it drops its oldest example; `split`: it splits at the median of its widest dimension |
| **uselessness** | after `3 n_min` examples, \(c_a\) > `destroy` | the agent disappears |
| **concurrence** | several useful agents cover \(x\) | their predictions are averaged with weights \(1 / e_a\) |

```mermaid
flowchart TD
    A["example (x, y), source prediction s"] --> B{"some agent covers x?"}
    B -- yes --> C["each covering agent: error e2 measured before learning"]
    C --> D{"wrong? e2 > tau^2 err"}
    D -- yes --> E["count the error, retract the box"]
    D -- no --> F["update errors, add (x, y) to memory; full: forget oldest or split"]
    B -- no --> G{"a neighbour predicts y well?"}
    G -- yes --> H["it extends its box to x and learns"]
    G -- no --> I["create an agent around x (or replace the most critical one when full)"]
    F --> J["destroy agents whose criticality exceeds `destroy`"]
    E --> J
    H --> J
    I --> J
```

## Prediction

1. Useful agents covering \(x\), weighted by \(1/e_a\). Status 0.
2. Otherwise, useful **neighbours** (box grown by `neighbourhood`), if `neighbours_predict`. Status 1.
3. Otherwise, the **source**. Status 2.

!!! tip "Strong source? Turn neighbours off"
    A neighbour's usefulness was measured inside its box, not where it extrapolates. With a weak source
    (linear), neighbours help. With a strong source, set `neighbours_predict=False`: the source then answers
    everywhere no agent has proved itself.

## Learned sensitivity

With `adapt_every = k > 0`, every \(k\) examples it adds, an agent adapts one length scale per input dimension on
its own memory: `adapt_steps` steps of gradient ascent on the log marginal likelihood of its memory, with respect
to \(\theta_j = \log \ell_{a,j}\):
\[ \frac{\partial \log p(y_a)}{\partial \theta_j} = \tfrac12 \operatorname{tr}\!\big((\alpha\alpha^\top - K^{-1})
   \,(K \circ \Delta_j^2)\big) / \ell_{a,j}^2, \qquad \alpha = K^{-1}(y_a - \mu_a), \]
where \(\Delta_j^2\) holds the squared differences along dimension \(j\). The steps are normalised (by the memory
size and by \(\max(1, \lVert g \rVert_\infty)\)) and \(\ell_{a,j}\) stays within
\([\ell_0/r, \ell_0 r]\), with \(r\) = `sensitivity_range`.

The agent thus learns, **from its own history**, which inputs its outputs depend on *in its region*: a long
\(\ell_{a,j}\) means it is insensitive to dimension \(j\). Two agents can have different sensitivities. With
`zone_follows` (default), the box is rescaled about its centre by the same factor along each dimension: the agent
claims more space along the dimensions it ignores.

After an adaptation the inverse \(G\) is recomputed exactly, \(O(\text{adapt\_steps} \cdot M^3)\), every
`adapt_every` additions.

!!! example "What it does on a synthetic case"
    8 inputs, the output depends on 2 of them. Without sensitivity, RMSE 0.27. With it, 0.06: the median learned
    scale is about 0.7 and 1.3 on the two useful inputs, and between 6 and 20 on the others. A global GP given the
    two useful inputs only reaches 0.08. (Exploratory runs; the measured benchmarks are on the
    [Results](results.md#learned-sensitivity) page.)

!!! warning "What it does not do"
    When two regimes depend on different inputs and are separated by an oblique boundary, agents that straddle
    the boundary learn to be sensitive to the boundary inputs: the local model learns the step instead of the
    zone isolating it. The gain is then small. We tried elliptic zones reshaped along each failure, splitting
    an agent whose memory is better explained by two models (leave-one-out), and judging errors against the GP's
    predictive variance: none isolated the regimes. The `zone="kernel"` option (elliptic zones) remains in the
    NumPy reference as an experiment.

## Cost

Each agent maintains \(G = (K + \sigma^2 I)^{-1}\) **incrementally**. Replacing the oldest example by a new one
costs \(O(M^2)\) (a Schur downdate fused with a bordered inverse; both identities are exact). A full
recomputation happens every `refresh` updates, only to bound rounding. A step costs
\(O(m\,M^2)\), where \(m\) is the number of agents covering \(x\), usually 1 to 3.
