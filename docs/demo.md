# Live demo

<div id="ctx-demo"></div>

This simulation runs the agents' rules in your browser. Nothing is precomputed. A stream of noisy examples
\((x, y)\) arrives one at a time. Each example is first **predicted**, then **learnt**, as in `ctxlearn.prequential`.
The rules are those of the library, in one dimension: boxes, a memory of 30 examples per agent, a small Gaussian
process each, and criticality against the source.

## Try this

1. **Let it learn** for a few seconds. Agents appear where no one is competent. The bars under the plot are their
   boxes: blue ones beat the source and answer, grey ones do not (yet). The error falls to the noise level (0.05).
2. **Click in the plot**: the world bends towards your click, but only there. The agents covering that place fail,
   retract (red marks) and are replaced (green marks). Everywhere else, nothing moves. Compare with the orange
   curve, one global Gaussian process refitted on the last 1,500 examples: it is as good as the agents before the
   change, then stays wrong until its window has turned over.
3. **Global drift** replaces the whole function. The agents recover region by region, as fast as the window model,
   and often faster.
4. Set **Source** to *a model of the initial world*. This is a model you already have: exact, until the world
   changes. Agents now cost nothing. They appear but stay grey, because they do not beat the model, and the strip
   *who answers* stays grey: the model answers. Click to bend the world: only there do the agents turn blue and
   take over. This is [formalism B](formalisms.md#b-complementing-source-models): never worse than the source
   (up to the estimation error of the criticality), better where it is wrong.
5. Choose the **chirp** world. It oscillates faster and faster towards 0, so one length scale cannot fit everywhere:
   near 0 the agents keep failing, retracting and being re-covered by a neighbour, and the error stays high
   (about 0.3, for a noise of 0.05). Tick **learned sensitivity**: each agent now learns its own length scale from
   its memory, short near 0 and longer elsewhere (the range is shown under the plots). The error falls to the
   noise level. This is `adapt_every` in the library ([Concepts](concepts.md#learned-sensitivity)).
6. Try the **steps** world: jumps, which a single smooth model blurs. Here the boxes must **not** follow the
   learned scale. An agent that straddles a jump learns a very short scale to model it. If its box shrank with that
   scale, holes would open, and agents would retract and extend endlessly (the error triples in our tests). The demo
   therefore uses `zone_follows=False`.

   Even so, the error keeps **bouncing** on this world, with or without learned sensitivity. This is a limit of the
   current rules, not of the demo. A new box (`radius` 0.12) is about as wide as a step, so it often straddles a
   jump. An agent that straddles a jump has a high average error, so it tolerates large errors and retracts only
   after a very bad one. Then a neighbour extends over the jump again. In the reference implementation, 40 % of the
   squared error on this world comes from such agents. We tried three fixes, none of which removed the bounces:
   forbidding extension over a point where the agent failed, judging errors against the GP's predictive variance,
   and splitting agents whose memory is better explained by two models. The last one is now a library option
   (`boundary_split`, item 8 below); on this world it changes little (rolling RMSE 0.094 without, 0.090 with, one
   run of the demo).
7. **Read the organisation.** Hover over the plot. The card says who answers at that point and how:
   - which agents, with which weight (the inverse of their error, normalised);
   - each agent's value and **exact slope**, from its own Gaussian process, and the collective's slope, which is
     the weighted mean of the agents' slopes (the black tangent);
   - each agent's **confidence**, 1 − √(err / err of the source), and its typical error in output units;
   - its memory, its box, and its life: when it was born, whether it was cut from another agent, how many times it
     woke up.

   The thin blue curves are the answering agents' own models over their boxes. Under the error plot, **Rules read
   from the organisation** lists where the answering agent changes, with a trend and the agent's confidence. This
   is the one-dimensional version of `ctxlearn.inspect` ([Reading the organisation](inspect.md)): there, the rules
   become a decision tree over many inputs, each leaf with its confidence, error and purity.
8. Tick **cut at hidden boundaries** (it switches on learned sensitivity). An agent whose memory is better
   explained by two models cut at one point than by one model splits there, into a free slot (black marks). The
   test compares the log marginal likelihoods of one Gaussian process and of two, as in the library.
9. Tick **dormancy**, let it learn, press **Global drift**, wait, then press **Return to previous world**. Without
   dormancy, the agents of the first world relearn the second one in place and the first world is lost. With it,
   an agent in lasting conflict with its zone goes **dormant** (purple marks, purple outlines under the boxes): it
   keeps its memory and its zone, and a new agent takes over. When the first world returns, the dormant agents find
   that their model fits again and **wake up** (gold marks). In one run of each, the rolling RMSE was 0.14 one
   second and a half after the return with dormancy, against 0.30 without, and both were back at the noise level
   about three seconds later. The demo uses a faster conflict rate (0.05) than the library default (0.02), so that
   agents fall asleep and wake within the few seconds a visitor waits.

## A tree of rules, live, in two dimensions

<div id="ctx-tree-demo"></div>

Here the agents learn a function of two inputs with three regimes:

- **A** (left half): \(y\) depends on \(x_1\) only;
- **B** (lower right): \(y\) depends on \(x_0\) only;
- **C** (upper right): \(y\) depends on both.

Each agent has a box, a memory of 40 examples and a Gaussian process with **one learned length scale per input**.
Its sensitivities say which inputs matter where it is. The map shows who answers at each place: the colour of
its family, and an opacity that rises with its confidence. The thin grey rectangles are the useful agents' boxes.

Every second, the organisation is merged into a **tree of rules**, as `ctxlearn.inspect.distill_tree` does:

1. Points are labelled by the **family** of the agent that weighs most there. Families group agents with similar
   sensitivities and, with half the weight, a similar output level (k-means, 3 families).
2. Each point weighs 0.05 + that agent's **confidence**, 1 − √(err / err of the source). Reliable agents decide
   where the cuts go.
3. A classification tree with at most *Leaves* leaves is fitted to these labels. Its cuts are the black lines on the
   map, and its diagram is drawn on the right.
4. Each leaf gives its rule (the path, then the inputs \(y\) depends on) and its **uncertainty**:
    - the inputs, read from the sensitivities of the agents of the leaf's main family;
    - its confidence (the fill);
    - its typical error, in output units;
    - its purity, that is, whether one rule describes the whole leaf (dashed when below 0.7);
    - its share of points.

Under the plots, each rule is checked against the truth: the leaf's main regime and the inputs it really depends
on.

**Try this:**

1. **Let it learn** for twenty seconds, with 3 leaves. The cuts settle on the true boundaries (red dashes),
   \(x_0 = 0.5\) then \(x_1 = 0.4\). Each leaf names the right inputs.
2. **Add leaves** (4, 6, 8). The tree goes on cutting only where the mechanism changes. Small leaves at the borders
   show up with a lower confidence or purity.
3. **Untick *weight by the agents' quality*.** Points answered by unreliable agents now count as much as the
   others. Here the change is small. On the larger system of [Reading the organisation](inspect.md), weighting
   gained at most 0.03 of ARI.
4. Choose the **oblique boundary**. A tree cuts along the axes, so it renders the B | C boundary as a staircase.
   The leaves at the staircase tend to have a lower confidence, a higher error or a lower purity: the uncertainty
   points at where the rules are approximate. It does not catch every wrong rule. A leaf can be pure and confident
   while its main regime covers only 80 % of it.
5. **Change regime A.** The agents of the left half fail, retract and are replaced. During the change, the left
   leaf's confidence drops, then the tree recovers it.

## What you are seeing

| on screen | in the library |
|---|---|
| blue curve | `prequential` prediction: useful covering agents weighted by \(1/e_a\), else useful neighbours, else the source |
| a bar under the plot | one agent's box \([lo, hi]\); blue when `n >= n_min` and `err < errsrc` (useful) |
| red mark | inexactitude: \((y - f_a(x))^2 > \tau^2 e_a\), so the agent moves its nearest face just past \(x\) |
| green mark | incompetence: no agent covers \(x\) and no neighbour predicts \(y\) well, so an agent is created |
| strip *who answers* | `status`: blue 0 (covering agents), light blue 1 (neighbours), grey 2 (source) |
| card under the plot | `Collective.explain(x)`: weights, values and exact gradients of the answering agents |
| black mark | cut at a hidden boundary (`boundary_split`) |
| purple mark / outline | an agent goes dormant (`dormancy`); its remembered zone |
| gold mark | a dormant agent wakes up: its regime is back |
| *Rules read from the organisation* | segments of \([0, 1]\) where one agent weighs most; `inspect.distill_tree` in many dimensions |

Parameters: `radius=0.12`, `neighbourhood=0.03`, `tau=3`, `n_min=6`, `memory=30`, `length_scale=0.035`,
`noise=0.01`, `capacity=60`, `overflow="forget"`, `adapt_every=10` and `zone_follows=False` when *learned sensitivity* is ticked,
`boundary_split=0.05` when *cut at hidden boundaries* is ticked, `dormancy=True`, `conflict=0.3`, `conflict_rate=0.05` and `wake=0.1` when *dormancy* is ticked, `neighbours_predict` on with the running mean as source and off
with the model as source. The code is in
[`docs/javascripts/demo.js`](https://github.com/nverstaevel/ctxlearn/blob/main/docs/javascripts/demo.js).
