# The two formalisms

Both formalisms share the agents described in [Concepts](concepts.md). They differ in what is assumed about the
world, and in what is guaranteed. Every statement below is **proved** in Lean 4 (no `sorry`, only Lean's standard axioms; see [Proofs](proofs.md)).
Lean names are given in each row.

!!! note "What the guarantees are, and are not"
    Every guarantee below is **structural**: memory, locality, recovery, never worse than the source when
    criticality is accurate. None bounds the generalisation error. That depends on the kernel, its scale, the
    dimension and the data, and the [results](results.md) measure it.

## A. Learning in a dynamic environment

**Assumption.** The stream is produced by a concept \(g_t\) that changes at unknown times, on unknown regions
\(\Delta_t\) of the input space. Nothing is assumed about stationarity, periodicity, or the drift points.

| | statement | status |
|---|---|---|
| A1 | **Locality.** An agent concerned by no observation of a stream leaves it unchanged (model, memory, box, errors). A drift confined away from its box does not touch it. A globally refitted model, by contrast, changes everywhere. *Caveat:* in a full collective, a creation replaces the most critical agent, wherever it is. | proved (`localite`, `localite_flux`) |
| A2 | **Exact recovery.** After `memory` additions, an agent's memory is *exactly* its last `memory` examples, and its past has vanished: two agents with different histories have the same memory and the same model. If those examples follow the new concept, the model is that of the new concept alone. The bound depends neither on the size of the drift nor on its date. | proved (`recuperation`, `oubli_complet`, `modele_recupere`) |
| A3 | **Errors forget.** With a moving average of rate \(1/q\) and errors bounded by \(B\): \(e_k \le B + \left(\tfrac{q-1}{q}\right)^k (e_0 - B)\). | proved (`erreur_oubliee`) |
| A4 | **Bounded memory.** An agent never holds more than `memory` examples; a step costs \(O(m M^2)\). | proved (memory bound, `ajoute_length_le`) |
| A5 | **Without forgetting, no recovery.** A memory that only grows keeps an example of the old concept forever (measured: agents that split instead of forgetting recover 2× worse). | proved (`sans_oubli_persiste`, `glissante_oublie`) |
| A6 | Between two drifts, on a finite domain, each agent retracts finitely often. | proved for the general context agents (`ContextesGP.retractations_bornees`) |

## B. Complementing source models

**Assumption.** You have one or more sources (global models, physical models, models trained elsewhere), and you do
not know where they are good. The agents do not replace them: they decide locally whom to trust, and take over only
where they have shown they do better.

| | statement | status |
|---|---|---|
| B1 | **Safe default.** With no useful agent at \(x\), the prediction is the source's. An empty collective, or one whose agents all have criticality \(\ge 1\), *is* the source. | proved (`defaut_sur`, `vide_est_source`, `inutiles_est_source`); tested (`test_default_is_source`) |
| B2 | **Never worse than the source, exact criticality.** Split the space into zones; if criticalities are the true losses there, the collective's loss in each zone is the minimum of the agent's and the source's. | proved (`perte_exacte`, `jamais_pire_exact`) |
| B3 | **Estimated criticality.** If estimates are within \(\varepsilon\), the loss per zone exceeds that minimum by at most \(2\varepsilon\), and the bound is tight. This follows from `Couplage.choix_local`. | proved (`perte_approchee`, `jamais_pire_approche`); tight up to one unit with integer errors and the strict rule `err < errsrc` (`perte_approchee_serre`) |
| B4 | **Several sources.** The same bound holds against the *best source per zone*, not the best global source. | proved (`plusieurs_sources`) |
| B5 | **Free when the world is benign.** Where the source is already optimal, agents have \(c \ge 1 - \varepsilon\), stay silent, and cost at most \(2\varepsilon\). | proved (`prix_monde_sage`) |

!!! warning "Measured: criticality is the weak point"
    B holds only if criticality is accurate. Two design choices break this, and both were found by measurement:

    1. counting only the examples an agent accepts biases its error downwards (selection), so a failing agent can
       remain "useful". `errors_on_failure=True` (the default) fixes this;
    2. letting neighbours answer outside their box uses a criticality measured elsewhere. Set
       `neighbours_predict=False` when the source is strong.

## Kernel-specific results

| | statement | status |
|---|---|---|
| N1 | **Exact insertion** (bordered inverse / Schur complement): with \(G = (K+\sigma^2 I)^{-1}\), \(u = G k\) and \(s = 1 + \sigma^2 - k^\top u\), the block matrix \(\begin{pmatrix} G + uu^\top/s & -u/s \\ -u^\top/s & 1/s \end{pmatrix}\) is the inverse of the bordered matrix. | proved in any commutative ring, without division: bordered matrix × proposed matrix \(= s I\) (`insertion_exacte`) |
| N2 | **Exact removal**: if \(\begin{pmatrix} e & f^\top \\ f & H\end{pmatrix}\) is the inverse of \(\begin{pmatrix} a & b^\top \\ b & C\end{pmatrix}\), then \(C^{-1} = H - ff^\top/e\). | proved: \(C (eH - ff^\top) = e I\) (`retrait_exact`) |
| N3 | One agent, box = whole space, memory \(\ge n\), no retraction: the collective *is* the global GP. | proved (`memoire_complete`, `un_agent_global`) |
| N4 | Without noise, the agent interpolates its memory; after recovery (A2), it interpolates the new concept. | proved (`interpolation`) |
