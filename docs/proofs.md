# Proofs

The guarantees are proved in **Lean 4**, without Mathlib, with no `sorry` and no added axiom, in the
[AAMAS_LEAN](https://github.com/nverstaevel/AAMAS_LEAN) repository. That repository formalises the AMAS theory
(functional adequacy and its converse, criticality-driven self-organisation) and its applications.

| module | content |
|---|---|
| `AMAS/ContextesGP.lean` | context agents with any local model: after learning \((x, y)\) the system is competent there; an agent never covers again a point where it failed; retractions are bounded; fusion stays within the experts' envelope |
| `AMAS/ExpertsLocaux.lean` | partitioned local GPs: zones stay a partition, no data lost, reorganisation terminates, one agent = the global GP |
| `AMAS/ContextesDynamiques.lean` | **formalism A**: bounded sliding memory, exact recovery, complete forgetting, geometric forgetting of errors, locality on a stream, no recovery without forgetting |
| `AMAS/Complementarite.lean` | **formalism B**: safe default, never worse than the source with exact criticality, \(2\varepsilon\) with estimated criticality (tight), best source per zone with several sources, free when the world is benign |
| `AMAS/NoyauLocal.lean` | **kernel identities**, in any commutative ring: exact insertion (bordered inverse), exact removal (Schur downdate), noise-free interpolation, one agent = the global GP |
| `AMAS/Couplage.lean` | choosing by an \(\varepsilon\)-accurate local criticality loses at most \(2\varepsilon\), and this is tight (basis of B3) |

Verify them yourself:

```bash
git clone https://github.com/nverstaevel/AAMAS_LEAN && cd AAMAS_LEAN
lake build --wfail                     # every proof
lake env lean Verification.lean        # axioms used: only propext, Classical.choice, Quot.sound
```

The matrix identities avoid division: they prove that the bordered matrix times the proposed matrix is \(s\,I\)
(or \(e\,I\)), which yields the inverse once divided by \(s \neq 0\). They hold in every commutative ring
(`Lean.Grind.CommRing`). They are about exact arithmetic, and say nothing about floating-point rounding. In the
code, the periodic exact recomputation bounds rounding.

## How the proofs relate to the code

- The statements are about the **rules** (when an agent retracts, forgets, is useful), not about floating-point
  arithmetic.
- The code follows the same rules. The NumPy reference is written to be read against them, and the Rust and JAX
  engines are tested against the reference (`tests/test_parity.py`).
- The incremental inverse uses exactly the two identities N1 and N2. A periodic exact recomputation only bounds
  rounding.
