# ctxlearn

**Self-organising kernel context agents for learning in changing environments, and alongside the models you
already have.**

`ctxlearn` covers the input space with *context agents*. This idea comes from the theory of Adaptive Multi-Agent
Systems (AMAS). Each agent owns:

- a box,
- a bounded memory of examples,
- a small Gaussian-process model.

It decides **locally**:

- whether it is competent where an example falls;
- whether to retract, extend, forget or disappear;
- whether it beats the **source**, the global model it complements.

When no agent is useful, the source answers.

[Try the live demo](demo.md){ .md-button .md-button--primary } [See the results](results.md){ .md-button }

![rolling error on a stream with a local then a global drift](assets/drift_error.png)

*Example 01: a stream changes locally at t = 3000, then globally at t = 6000. Agents re-learn only where the world
changed, and recover faster than a kernel model refitted on a sliding window.*

## When to use it

| your situation | what ctxlearn brings |
|---|---|
| the data-generating process **changes without warning**, sometimes only in part of the input space | local adaptation; exact recovery once an agent's memory has turned over ([formalism A](formalisms.md#a-learning-in-a-dynamic-environment)) |
| you already have a **model** (physics, a network, a linear fit) that is wrong in places you do not know | agents correct it only where they measurably do better; elsewhere you get your model back ([formalism B](formalisms.md#b-complementing-source-models)) |
| several models are each good **somewhere** | the agents learn which one to trust, situation by situation |

## When not to use it

On a **fixed, smooth function learnt in one batch**, a well-tuned global kernel model, or a neural network, is
usually as good or better. Cutting the space costs each agent data, and boxes are a poor partition beyond about
8 inputs. The [results](results.md) page reports this, with numbers.

## In five lines

```python
from ctxlearn import Params, prequential, sources

S = sources.source_predictions(sources.RecursiveLinear(X.shape[1]), X, Y)   # the model you complement
yhat, status, info = prequential(X, Y, S, Params(length_scale=1.0), backend="rust")
# status[t]: 0 = covering agents answered, 1 = neighbours, 2 = the source
```

## What is proved, and where

Both formalisms are stated with their guarantees, and their limits, in [The two formalisms](formalisms.md). The
proofs are in Lean 4 with no `sorry`, in the [AAMAS_LEAN](https://github.com/nverstaevel/AAMAS_LEAN) repository
([details](proofs.md)).
