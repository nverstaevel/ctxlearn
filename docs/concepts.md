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

\[ \frac{\partial \log p(y_a)}{\partial \theta_j} = \frac{1}{2\ell_{a,j}^2} \operatorname{tr}\!\big((\alpha\alpha^\top - K^{-1})\,(K \circ \Delta_j^2)\big), \]

with \(\alpha = K^{-1}(y_a - \mu_a)\), where \(\Delta_j^2\) holds the squared differences along dimension \(j\). The steps are normalised (by the memory
size and by \(\max(1, \lVert g \rVert_\infty)\)) and \(\ell_{a,j}\) stays within
\([\ell_0/r, \ell_0 r]\), with \(r\) = `sensitivity_range`.

The agent thus learns, **from its own history**, which inputs its outputs depend on *in its region*: a long
\(\ell_{a,j}\) means it is insensitive to dimension \(j\). Two agents can have different sensitivities. With
`zone_follows` (default), the box is rescaled about its centre by the same factor along each dimension: the agent
claims more space along the dimensions it ignores. This coupling hurts on functions with jumps: see
[the formal model](#zone-and-sensitivity-two-variants) below.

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

## The model, formally

This section states the whole learning rule of the collective in one place. Notation: \(d\) inputs, memory
size \(M\) = `memory`, \(\tau\) = `tau`, \(\eta\) = `ema`, \(\sigma^2\) = `noise`, \(\delta\) = `neighbourhood`,
\(\rho\) = `radius`, \(D\) = `destroy`, \(\ell_0\) = `length_scale`.

### State

At time \(t\) the collective is a finite set \(\mathcal A_t\) of agents. An agent is a tuple

\[ a = \big(Z_a,\; M_a,\; \ell_a,\; e_a,\; \hat e_a,\; \kappa_a\big), \]

where:

- \(Z_a = \prod_{j=1}^d [lo_{a,j}, hi_{a,j}]\) is its **zone** (a box);
- \(M_a = ((x_i, y_i))_{i=1}^{n_a}\) is its **memory**, with \(n_a \le M\), oldest first;
- \(\ell_a \in \mathbb R_{>0}^d\) holds its **sensitivities** (one length scale per input);
- \(e_a, \hat e_a\) are the moving averages of its own and the source's squared errors;
- \(\kappa_a\) counts the examples it has added since its last adaptation.

**Local model.** For an agent with memory \((X_a, y_a)\) and \(\mu_a = \bar y_a\):

\[ k_{\ell}(x, x') = \exp\!\Big(-\tfrac12 \sum_{j=1}^d \frac{(x_j - x'_j)^2}{\ell_j^2}\Big), \]

\[ f_a(x) = \mu_a + k_{\ell_a}(x, X_a)\, \big(K_{\ell_a} + \sigma^2 I\big)^{-1} (y_a - \mu_a), \]

where \(K_{\ell} = [k_\ell(x_i, x_{i'})]_{i,i'}\).

**Criticality and usefulness.**

\[ c_a = \frac{e_a}{\hat e_a}, \qquad \operatorname{useful}(a) \iff n_a \ge n_{\min} \;\wedge\; c_a < 1. \]

### Prediction

Let \(Z_a^{\gamma} = \prod_j [lo_{a,j} - \gamma,\, hi_{a,j} + \gamma]\) be the box grown by \(\gamma \ge 0\), and let \(s(x)\) be the source's
prediction. Define the useful agents at margin \(\gamma\):

\[ U_\gamma(x) = \{a \in \mathcal A_t : x \in Z_a^{\gamma},\ \operatorname{useful}(a)\}. \]

The collective predicts

\[ F(x) = \begin{cases}
   \dfrac{\sum_{a \in U_0(x)} f_a(x) / e_a}{\sum_{a \in U_0(x)} 1 / e_a} & \text{if } U_0(x) \neq \emptyset,\\[2ex]
   \text{the same average over } U_\delta(x) & \text{else, if } U_\delta(x) \neq \emptyset,\\[1ex]
   s(x) & \text{otherwise.}
\end{cases} \]

The second case applies only with `neighbours_predict=True`.

### Learning one example

Each example \((x, y)\) comes with the source's prediction \(s\). The step uses the following quantities:

- \(\varepsilon_s = (y - s)^2\), the source's squared error;
- \(C = \{a : x \in Z_a\}\), the agents that cover \(x\);
- \(\varepsilon_a = (y - f_a(x))^2\), each agent's squared error, computed **before** it learns the example.

The averages are updated by

\[ \operatorname{EMA}(a, \varepsilon) :\quad e_a \leftarrow (1-\eta)\, e_a + \eta\, \varepsilon, \qquad
   \hat e_a \leftarrow (1-\eta)\, \hat e_a + \eta\, \varepsilon_s . \]

**Case \(C \neq \emptyset\).** Each agent \(a \in C\) is handled in turn:

- **inexactitude**, when \(n_a \ge n_{\min}\) and \(\varepsilon_a > \tau^2 e_a\): the agent applies
  \(\operatorname{EMA}(a, \varepsilon_a)\) (with `errors_on_failure`), then \(\operatorname{retract}(a, x)\);
- otherwise: \(\operatorname{EMA}(a, \varepsilon_a)\), then \(\operatorname{add}(a, x, y)\).

The retraction moves the face of the box nearest to \(x\), in relative terms, to just past \(x\):

\[ \operatorname{retract}(a, x) :\quad j^\star = \arg\min_j \frac{\min(x_j - lo_{a,j},\ hi_{a,j} - x_j)}{hi_{a,j} - lo_{a,j}}. \]

- If the nearest face is the lower one, then \(lo_{a,j^\star} \leftarrow x_{j^\star}^+\); otherwise \(hi_{a,j^\star} \leftarrow x_{j^\star}^-\).
- The agent is destroyed if its box becomes empty.

**Case \(C = \emptyset\) (incompetence).** Let \(N = \{b : x \in Z_b^{\delta}\}\) be the neighbours, and
\(b^\star = \arg\min_{b \in N} \varepsilon_b\) the one that predicts \(y\) best.

- **extension**, when \(N \neq \emptyset\) and \(\varepsilon_{b^\star} \le \tau^2 e_{b^\star}\): the neighbour's
  box grows to cover \(x\), with a margin of 5 % of its width:
  \(Z_{b^\star} \leftarrow \operatorname{hull}\big(Z_{b^\star},\ [x - \beta, x + \beta]\big), \ \text{with}\  \beta = 0.05\,(hi_{b^\star} - lo_{b^\star})\).

  Then \(\operatorname{EMA}(b^\star, \varepsilon_{b^\star})\) and \(\operatorname{add}(b^\star, x, y)\).
- **creation**, otherwise: a new agent appears, with
  \(Z = [x - \rho/2,\ x + \rho/2]\), \(M = ((x, y))\), \(\ell = \ell_0 \mathbf 1\), \(e = \hat e = \varepsilon_s\)
  and \(\kappa = 0\). When there are already `capacity` agents, it replaces the one with the largest \(c_a\).

**Adding an example**, \(\operatorname{add}(a, x, y)\), appends \((x, y)\) to \(M_a\) and increments
\(\kappa_a\). Then two things can happen, in this order:

1. **Overload**, if \(n_a > M\). With `forget`, the agent drops its oldest example. With `split`, it cuts its box
   at the median of its memory along the widest dimension of its memory; the two halves keep \(\ell_a\).
2. **Sensitivity**, if \(\kappa_a \ge k\) (`adapt_every`) and \(n_a \ge 2 n_{\min}\). The agent sets
   \(\kappa_a \leftarrow 0\) and adapts \(\ell_a\) (below).

**Uselessness.** Finally, every agent with \(n_a \ge 3 n_{\min}\) and \(c_a > D\) is destroyed.

### Sensitivity learning

The agent maximises the marginal likelihood of **its own memory** with respect to \(\theta = \log \ell_a\). With
\(\tilde y = y_a - \mu_a\) and \(K_\theta = K_{\exp\theta} + \sigma^2 I\):

\[ \mathcal L_a(\theta) = -\tfrac12\, \tilde y^\top K_\theta^{-1} \tilde y \;-\; \tfrac12 \log\det K_\theta
   \;-\; \tfrac{n_a}{2}\log 2\pi, \]

\[ g_j = \frac{1}{n_a}\frac{\partial \mathcal L_a}{\partial \theta_j}
       = \frac{1}{2 n_a \ell_j^2}\operatorname{tr}\!\Big(\big(\alpha\alpha^\top - K_\theta^{-1}\big)
         \big(K_{\exp\theta} \circ \Delta_j^2\big)\Big), \]

where \(\alpha = K_\theta^{-1}\tilde y\) and \((\Delta_j^2)_{ii'} = (x_{i,j} - x_{i',j})^2\).

`adapt_steps` normalised ascent steps follow, with step size \(\lambda\) = `adapt_rate` and range
\(r\) = `sensitivity_range`:

\[ \theta \leftarrow \Pi_{[\log(\ell_0/r),\ \log(\ell_0 r)]^d}
   \Big(\theta + \lambda\, \frac{g}{\max(1, \lVert g\rVert_\infty)}\Big), \]

where \(\Pi\) clips each coordinate to the interval. Then \(\ell_a \leftarrow \exp\theta\), and the inverse
\((K + \sigma^2 I)^{-1}\) is recomputed exactly.

A long \(\ell_{a,j}\) means \(f_a\) barely varies along input \(j\) in the agent's region. The sensitivity is a
property of the agent, learned from its history, not a global one.

### Zone and sensitivity: two variants

The variants differ only in what an adaptation does to the zone. Let \(\ell\) and \(\ell'\) be the length
scales before and after it, and \(m_a = \tfrac12(lo_a + hi_a)\) the box's centre.

| variant | parameter | zone after an adaptation |
|---|---|---|
| **fixed zone** (`ctx-sens-fixe` in our benchmarks) | `zone_follows=False` | \(Z_a\) unchanged |
| **zone follows** (`ctx-sens`) | `zone_follows=True` | \(Z_a \leftarrow m_a + \operatorname{diag}(\ell'/\ell)\,(Z_a - m_a)\) |

With a fixed zone, the zone evolves **only** through the non-cooperative situations: retraction, extension,
creation, split and destruction. These are the rules of historical AMAS context agents, with simpler steps
(no adaptive value trackers). The sensitivity reaches the zone only indirectly: it changes \(f_a\), hence the
errors \(\varepsilon_a\) that trigger those situations.

With a zone that follows, a short learned \(\ell_{a,j}\) also shrinks the box. The trouble comes with jumps:

1. An agent that straddles a jump learns a very short scale to model the jump.
2. Its box shrinks with that scale, and holes open.
3. Neighbours extend into those holes, fail, then retract, and the cycle repeats.

In the 1-D reference runs, the RMSE on a step function goes from 0.08 to 0.36. On the six synthetic tests of
the regime benchmark, with tuning on validation and fresh test seeds, the fixed zone was better in all six cases
(Blocks 0.152 vs 0.169, Bumps 0.197 vs 0.261, regimes-4d 0.291 vs 0.301). The UCI and drift benchmarks are still
running; the default will be chosen once they are done.

## Cost

Each agent maintains \(G = (K + \sigma^2 I)^{-1}\) **incrementally**. Replacing the oldest example by a new one
costs \(O(M^2)\) (a Schur downdate fused with a bordered inverse; both identities are exact). A full
recomputation happens every `refresh` updates, only to bound rounding. A step costs
\(O(m\,M^2)\), where \(m\) is the number of agents covering \(x\), usually 1 to 3.
