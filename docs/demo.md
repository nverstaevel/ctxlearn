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
   and splitting agents whose memory is better explained by two models.

## What you are seeing

| on screen | in the library |
|---|---|
| blue curve | `prequential` prediction: useful covering agents weighted by \(1/e_a\), else useful neighbours, else the source |
| a bar under the plot | one agent's box \([lo, hi]\); blue when `n >= n_min` and `err < errsrc` (useful) |
| red mark | inexactitude: \((y - f_a(x))^2 > \tau^2 e_a\), so the agent moves its nearest face just past \(x\) |
| green mark | incompetence: no agent covers \(x\) and no neighbour predicts \(y\) well, so an agent is created |
| strip *who answers* | `status`: blue 0 (covering agents), light blue 1 (neighbours), grey 2 (source) |

Parameters: `radius=0.12`, `neighbourhood=0.03`, `tau=3`, `n_min=6`, `memory=30`, `length_scale=0.035`,
`noise=0.01`, `capacity=60`, `overflow="forget"`, `adapt_every=10` and `zone_follows=False` when *learned sensitivity* is ticked, `neighbours_predict` on with the running mean as source and off
with the model as source. The code is in
[`docs/javascripts/demo.js`](https://github.com/nverstaevel/ctxlearn/blob/main/docs/javascripts/demo.js).
