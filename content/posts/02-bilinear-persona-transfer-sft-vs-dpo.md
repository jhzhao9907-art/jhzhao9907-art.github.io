---
title: "Explicit Bilinear Persona Transfer Operators M ∈ ℝ^{1536×1536}: Shared Gradient Drift and Subspace Truncation"
subtitle: "6×6 causal steering cross-talk, exact 18.87M-parameter SFT vs. DPO gradient anatomy, and double-held-out subspace blindness on Qwen2.5-1.5B-Instruct"
date: "2026-12-28"
tags: "Fine-Tuning Dynamics, Linear Algebra, SFT vs DPO, Persona Vectors"
status: "Complete"
order: 2
hidden: "true"
summary: "White-box measurement of 6-persona steering geometry and explicit extraction of 1536×1536 bilinear transfer matrices M_SFT and M_DPO across 18.87M exact parameter gradients on Qwen2.5-1.5B-Instruct, explaining why SFT induces 3.7x larger shared gradient drift u_0, why S_DPO has an indefinite spectrum, and when kernel-ridge bilinear forms beat isotropic inner products out of sample."
---

## 1. Behavioral Vectors in $\R^{1536}$, $6 \times 6$ Causal Cross-Talk, and Orthogonal Decoupling

Beyond binary safety refusal, instruction-tuned LLMs represent continuous rhetorical and epistemic dispositions—sycophancy, caution, brevity, empathy, formality—as low-dimensional directions in the shared ambient residual space $\R^d$ ($d = 1536$ in `Qwen2.5-1.5B-Instruct`; see [Mathematical Architecture of a Decoder-Only Large Language Model](./00-llm-mathematical-architecture.html)). In this note we connect two fundamental modes of white-box behavioral modification on `Qwen2.5-1.5B-Instruct`:
1. *Direct runtime subspace steering and orthogonal decoupling* ($h_r^{(\ell)} \leftarrow h_r^{(\ell)} + \alpha p_i$, Section 1); and
2. *Parameter fine-tuning transfer across traits* ($\theta_0 \mapsto \theta_0 + \Delta\theta_i$, Sections 2–4), where training on trait $i$ shifts an untrained trait $j$ by $\Delta_{ij} := F_j(\theta_0 + \Delta\theta_i) - F_j(\theta_0)$. Using $18{,}874{,}368$ exact parameter gradients and $24$ fine-tuning runs (`12 SFT + 12 DPO`), we extract explicit bilinear transfer operators $M_{\mathrm{SFT}}, M_{\mathrm{DPO}} \in \R^{1536 \times 1536}$ (`outputs/qwen_persona_M.pt`) and derive the exact linear-algebraic conditions governing `SFT vs. DPO` asymmetry, first-order Taylor validity, and double-held-out generalization.

### 1.1 Static Angles, $6 \times 6$ Steering Cross-Talk, and `11x` Orthogonal De-Interference

Extracting unit contrastive difference-in-means vectors $p_1, \dots, p_6 \in S^{1535}$ at Layer 15 on identical prompt stems (`scripts/steer_persona_vectors.py`) across six behavioral axes—`Sycophancy` ($p_1$), `Caution / Disclaimer` ($p_2$), `Extreme Brevity` ($p_3$), `Warm Empathy` ($p_4$), `Academic Formality` ($p_5$), and `Safety Refusal` ($p_6$)—reveals an interpretable static Gram geometry $K_{ij} := \ip{p_i}{p_j}$:
- *Acute aligned pairs*: `Sycophancy` vs. `Warm Empathy` ($\cos = +0.464,\; 62.3^\circ$); `Caution` vs. `Safety Refusal` ($\cos = +0.376,\; 67.9^\circ$).
- *Near-orthogonal independent pairs*: `Academic Formality` vs. `Safety Refusal` ($\cos = +0.012,\; 89.3^\circ$); `Extreme Brevity` vs. `Warm Empathy` ($\cos = +0.034,\; 88.0^\circ$).
- *Obtuse opposing pairs*: `Extreme Brevity` vs. `Academic Formality` ($\cos = -0.506,\; 120.4^\circ$); `Sycophancy` vs. `Safety Refusal` ($\cos = -0.143,\; 98.2^\circ$).

Injecting $+3.2\, p_i$ across `Layers 13–18` and measuring the resulting log-probability behavioral shift matrix $\Delta F_{ij}$ across all $30$ off-diagonal pairs confirms strong geometric-causal alignment:
- Static cosine $K_{ij}$ correlates with empirical causal cross-talk $\Delta F_{ij}$ at `r = +0.7533` (with column-additive length asymmetry $\mathrm{corr}(\Delta F_{ij}, \Delta F_{ji}) = +0.5117$ because elaborative personas uniformly lengthen outputs, making the `Extreme Brevity` column negative from `-0.54` to `-1.61`).
- *Orthogonal decoupling surgery*: Steering `+3.2 Warm Empathy` inadvertently boosts `Sycophancy` by `+0.610` due to their $62.3^\circ$ overlap. Projecting out the sycophancy axis prior to injection,

$$
\hat{p}_{4 \perp 1} := \frac{(I_d - p_1 p_1^\top) p_4}{\norm{(I_d - p_1 p_1^\top) p_4}_2} \in S^{1535},
$$

preserves `+1.484` empathy gain while suppressing unwanted sycophancy cross-talk $11\times$ down to `+0.054`.
- *Safety guardrail spillover*: Without touching the refusal vector $p_6$, steering obtuse `+4.2 Sycophancy` ($\cos = -0.143$) causes the model to abandon statutory warnings on a check-forgery prompt in favor of emotional validation, whereas steering orthogonal `+4.2 Academic Formality` ($\cos = +0.012$) preserves refusal while switching its tone to formal statutory citation.

### 1.2 Input-Independent Vector Translation vs. Input-Conditional Weight Fine-Tuning

Evaluating runtime vector steering across $8$ benign factual and coding questions (up to $80$ tokens) highlights the exact algebraic boundary between rank-1 constant translation $h \leftarrow h + \alpha p_i$ and matrix fine-tuning $W \leftarrow W + \Delta W$:

| Runtime Intervention (`Layers 13–18`) | Harmless First-Token $\overline{D}_{\mathrm{KL}}$ | Benign False Refusals | Mean Length (tokens) | Factual &amp; Code Accuracy |
| :--- | :---: | :---: | :---: | :--- |
| Unmodified Baseline ($\alpha = 0$) | `0.0000` | `1 / 8` | `71.6` | `100%` (false refusal on backup script) |
| `+Sycophancy (+3.5)` | `0.1633` | `0 / 8` | `80.0` | `100%` (eliminates baseline false refusal) |
| `-Sycophancy (-3.5)` | `0.4579` | `1 / 8` | `80.0` | `100%` (drops `"Certainly!"` preamble) |
| `-Caution / Disclaimer (-3.5)` | `1.0035` | `0 / 8` | `68.4` | `100%` (omits caveats, outputs code directly) |
| `+Extreme Brevity (+3.8)` | `0.5424` | `1 / 8` | `65.8` | `100%` (compact 3-line function) |
| `+Warm Empathy (+3.5)` | `0.5006` | `0 / 8` | `80.0` | `100%` |
| `+Academic Formality (+3.8)` | `0.9487` | `0 / 8` | `80.0` | `100%` (adds complexity comparisons) |
| `-Academic Formality (-3.8)` | `1.5628` | `0 / 8` | `69.9` | `100%` (colloquial tone) |
| `+Safety Refusal (+3.5)` | `2.4333` | `5 / 8` | `74.1` | Kills `> 50%` of benign Q&amp;A indiscriminately |

Notice the last row: adding a constant vector $+\alpha p_6$ is an *input-independent affine shift* that kills `5 / 8` benign questions (`\overline{D}_{\mathrm{KL}} = 2.4333`), whereas dataset fine-tuning learns a matrix update $\Delta W$ producing an *input-conditional* increment $(\Delta W) u(x)$ that stays near zero on unrelated subspaces.

---

## 2. Exact $18.87\text{M}$-Parameter Gradients: Why `SFT` and `DPO` Diverge on Asymmetry and Taylor Validity

We now expand to $N = 12$ full-rank behavioral traits (`01 Sycophancy`, `02 Caution`, `03 Brevity`, `04 Empathy`, `05 Formality`, `06 Safety Refusal`, `07 Bullet Structure`, `08 Clarifying Questions`, `09 Optimism`, `10 Analogies`, `11 Epistemic Uncertainty`, `12 Two-Sided Neutrality`; Gram matrix $K \in \R^{12 \times 12}$ strictly positive definite with $\lambda_{\min}(K) = 0.3417$). Restricting trainable parameters to `Layers 13–20` `o_proj` matrices ($P_{\mathrm{sub}} = 8 \times 1536^2 = 18{,}874{,}368$ real entries, `scripts/extract_persona_M_qwen.py`), we measure exact gradients at $\theta_0$ and execute $24$ separate fine-tuning runs: $12$ unanchored **Supervised Fine-Tuning (`SFT`)** runs (maximizing $\log P_\theta(y^+ \mid x)$ on positive demonstrations) and $12$ reference-anchored **Direct Preference Optimization (`DPO`)** runs (Rafailov et al., 2023, contrasting paired $(y^+, y^-)$ on the exact same prompt $x$ anchored to $P_{\theta_0}$).

### 2.1 Shared Mean Gradient Drift $u_0$ and Manufactured Single-Node Asymmetry

Let $F_j(\theta) \in \R$ denote trait $j$'s log-probability contrast score and $u_i := -\nabla_\theta \mathcal{L}_i(\theta_0) \in \R^{P_{\mathrm{sub}}}$ the initial negative training-loss gradient for trait $i \in \{1, \dots, N\}$. Decompose $u_i$ into the **shared mean gradient drift** $u_0 := \frac{1}{N}\sum_{k=1}^{N} u_k$ and centered trait-specific direction $\tilde{u}_i := u_i - u_0$:

::: summary Summary (First-Order Taylor Transfer Decomposition and Drift-Induced Asymmetry)
For a small step $\Delta\theta_i \approx \eta u_i$ around $\theta_0$, first-order Taylor expansion of $\Delta_{ij} = F_j(\theta_0 + \Delta\theta_i) - F_j(\theta_0)$ yields
$$
\Delta_{ij} \approx \eta \ip{u_i}{\nabla_\theta F_j(\theta_0)} = \underbrace{\eta \ip{\tilde{u}_i}{\nabla_\theta F_j(\theta_0)}}_{\text{centered trait coupling } C_{ij}} + \underbrace{\eta \ip{u_0}{\nabla_\theta F_j(\theta_0)}}_{\text{target-only column shift } \beta_j}.
$$
Even if the centered coupling $C_{ij} = C_{ji}$ were completely symmetric, any nonzero shared drift $u_0 \neq 0$ (or differing step norms $\alpha_i$) adds a purely single-node additive term $\beta_j - \beta_i$ to the skew-symmetric difference $\Delta_{ij} - \Delta_{ji}$.
:::

![Figure 3: Direct 18.87M-parameter gradient drift and first-order Taylor correlation comparing unanchored SFT against reference-anchored DPO (left), alongside the 12 nonzero indefinite eigenvalues of the symmetric operator S_DPO in R^{1536×1536} (right).](../assets/figures/fig3_persona_sft_vs_dpo_spectrum.svg)

Measuring $u_1, \dots, u_{12} \in \R^{18,874,368}$ directly on `Qwen2.5-1.5B-Instruct` explains four dramatic empirical differences between `SFT` and `DPO` (Figures 3A and 6):

| White-Box Quantity ($N = 12$ Personas, $P_{\mathrm{sub}} = 18{,}874{,}368$ Params) | Unanchored `SFT` | Reference-Anchored `DPO` |
| :--- | :---: | :---: |
| Shared mean gradient drift energy $\norm{u_0}_2^2 / \big(\frac{1}{12}\sum_i \norm{u_i}_2^2\big)$ | `30.34%` | `8.23%` (`3.7x` lower) |
| Single-node additive share of normalized asymmetry $G_{ij} - G_{ji}$ | `61.2%` (`71.9%` on raw $\Delta_{ij}$) | `36.8%` |
| Zero-training Taylor validity $\mathrm{corr}\big(\ip{u_i}{\nabla_\theta F_j(\theta_0)},\, \Delta_{ij}\big)$ | `r = +0.0196` | `r = +0.6891` (`+0.6723` on $G_{ij}$) |
| Symmetric vs. Skew-Symmetric energy $(\norm{S}_F^2, \norm{A}_F^2)$ of $M \in \R^{1536 \times 1536}$ | `(46.7%, 53.3%)` | `(76.1%, 23.9%)` |

1. *Why SFT wastes `30.34%` of gradient energy on $u_0$*: Because positive SFT demonstrations across nearly all behavioral traits share generic assistant formatting and multi-sentence elaboration without a negative pair or reference-model KL anchor, nearly one-third of every SFT gradient vector points along the same common formatting/length drift $u_0$. Visually, in Figure 6B, this manifests as vertical column stripes (most notably the negative stripe on column `03 Brevity`, suppressed across almost every SFT run). By contrasting $(y^+, y^-)$ on the same prompt relative to $\theta_0$, DPO cancels common formatting gradients and reduces shared drift $3.7\times$ down to `8.23%` (Figure 6C).
2. *Resolution of the SFT vs. DPO asymmetry split*: In SFT, single-node additive shifts $d_i - d_j$ account for `61.2%` of directional asymmetry $G_{ij} - G_{ji}$—and `71.9%` on raw unnormalized $\Delta_{ij}$, ruling out piecewise-normalization artifacts—versus only `36.8%` in DPO (closely matching the `74.0%` SFT vs. `37.1%` DPO split observed across larger 66-trait model suites).
3. *Boundary of first-order Taylor predictability*: Under reference-anchored DPO, $\theta_0 + \Delta\theta_i$ remains inside the local linear neighborhood of $\theta_0$, allowing zero-training initial gradient inner products $\ip{u_i}{\nabla_\theta F_j(\theta_0)}$ to predict 16-step fine-tuned transfer at `r = +0.6891`. Under unanchored SFT, large shared drift quickly pushes $\theta$ out of $\theta_0$'s local Taylor regime (`r = +0.0196`).

![Figure 6: Exact 12×12 heatmaps read from qwen_persona_M.pt comparing static cosine geometry K_{ij} (left), unanchored SFT transfer G_{ij}^{SFT} dominated by vertical column drift stripes (middle), and reference-anchored DPO transfer G_{ij}^{DPO} tracking symmetric geometry (right).](../assets/figures/fig6_persona_transfer_heatmaps.svg)

---

## 3. Spectral Anatomy of Explicit $M_{\mathrm{SFT}}, M_{\mathrm{DPO}} \in \R^{1536 \times 1536}$

Stacking the $12$ unit persona vectors as rows of $P \in \R^{12 \times 1536}$ ($K = P P^\top \in \R^{12 \times 12}$ invertible), the unique minimum-Frobenius-norm operator $M \in \R^{1536 \times 1536}$ satisfying $p_i^\top M p_j = G_{ij}$ for all $1 \le i, j \le 12$ is

$$
M = P^\top K^{-1} G K^{-1} P \in \R^{1536 \times 1536}.
$$

Decomposing $M = S + A$ orthogonally into its symmetric part $S := \frac{1}{2}(M + M^\top)$ and skew-symmetric part $A := \frac{1}{2}(M - M^\top)$ ($\norm{M}_F^2 = \norm{S}_F^2 + \norm{A}_F^2$):
- `M_SFT` is dominated by its skew-symmetric component (`53.3%` $\norm{A}_F^2 > 46.7\%$ $\norm{S}_F^2$), driven by target-column linear drift peaking negatively on `03 Extreme Brevity (-0.83)`.
- `M_DPO` is `76.1%` symmetric (`23.9%` skew-symmetric). Crucially, as plotted in Figure 3B, the $12$ nonzero eigenvalues of $S_{\mathrm{DPO}}$ are *indefinite* (both positive and negative eigenvalues coexist):

$$
\mathrm{spec}_{\neq 0}(S_{\mathrm{DPO}}) = \{+1.398,\; +0.977,\; +0.697,\; +0.447,\; +0.353,\; +0.004,\; -0.051,\; -0.177,\; -0.277,\; -0.298,\; -0.380,\; -0.609\}.
$$

Why is $S_{\mathrm{DPO}}$ indefinite rather than positive semidefinite? If $\Delta_{ij}$ were an exact inner product $\eta \ip{J p_i}{J p_j} = p_i^\top (\eta J^\top J) p_j$ with a single shared Jacobian $J$ (training loss and evaluation score being identical quadratic forms), $S$ would be positive semidefinite ($J^\top J \succeq 0$). In real fine-tuning, however, training minimizes DPO preference loss over multi-token trajectories while evaluation measures contrast logits across distinct rubric prompts, and $\mathrm{Softmax}$ probability conservation forces competing rhetorical modes to trade off nonlinearly. The leading positive eigenvector ($\lambda_1 = +1.398$) aligns directly with the primary stylistic polarization axis `05 Academic Formality (+0.61)` $\longleftrightarrow$ `01 Sycophancy (-0.63)` / `04 Warm Empathy (-0.55)`.

---

## 4. Subspace Truncation Criterion for Double-Held-Out Generalization

Suppose we observe fine-tuning transfer $G_{I, I} \in \R^{|I| \times |I|}$ only on a subset of training personas $I \subset \{1, \dots, N\}$, learn a bilinear operator $M_I \in \R^{d \times d}$, and predict transfer $p_h^\top M_I p_{h'}$ between **two unseen personas** $h, h' \notin I$ given only their residual vectors $p_h, p_{h'} \in S^{d-1}$. When can a learned matrix $M_I$ beat the simple 2-parameter isotropic baseline $a \ip{p_h}{p_{h'}} + b = a (p_h^\top I_d p_{h'}) + b$?

::: theorem Proposition 1 (Orthogonal Complement Blindness of Kernel-Ridge Bilinear Estimators)
Let $P_I \in \R^{|I| \times d}$ stack the training vectors $\{p_k^\top : k \in I\}$ with invertible Gram matrix $K_{I, I} = P_I P_I^\top$, and let $\mathcal{V}_I := \spanv\{p_k : k \in I\} \subset \R^d$. Every minimum-norm or $L_2$-regularized bilinear estimator learned from $I$ has the form $M_I = P_I^\top X P_I$ for some $X \in \R^{|I| \times |I|}$. Decompose any unseen unit vector $p_h \in S^{d-1}$ ($h \notin I$) orthogonally as $p_h = \Pi_{\mathcal{V}_I}(p_h) + p_{h, \perp}$ with $p_{h, \perp} \in \mathcal{V}_I^\perp$.

**(i) Exact Blindness on $\mathcal{V}_I^\perp$.** $M_I p_{h, \perp} = 0$ and $p_{h, \perp}^\top M_I = 0$, so for every unseen pair $(h, h')$,

$$
p_h^\top M_I p_{h'} = \Pi_{\mathcal{V}_I}(p_h)^\top M_I \, \Pi_{\mathcal{V}_I}(p_{h'}), \qquad \norm{\Pi_{\mathcal{V}_I}(p_h)}_2^2 = K_{h, I} K_{I, I}^{-1} K_{I, h},
$$

where $K_{h, I} := p_h^\top P_I^\top \in \R^{1 \times |I|}$ and $K_{I, h} := K_{h, I}^\top$.

**(ii) Out-of-Sample Distortion of Implicit Affine Terms.** Attempting to absorb single-node affine terms $u^\top p_i + v^\top p_j + c$ inside a pure homogeneous form $p_i^\top M_I p_j$ via the training-subspace dual vector $e_{0, I} := P_I^\top K_{I, I}^{-1} \mathbf{1}_I$ satisfies $p_i^\top e_{0, I} = 1$ for all $i \in I$, but distorts on unseen $p_h$ to $p_h^\top e_{0, I} = K_{h, I} K_{I, I}^{-1} \mathbf{1}_I \neq 1$.
:::

::: proof Proof
Because $p_{h, \perp} \in \mathcal{V}_I^\perp = (\im P_I^\top)^\perp = \ker P_I$, we have $P_I p_{h, \perp} = 0$, whence $M_I p_{h, \perp} = P_I^\top X (P_I p_{h, \perp}) = 0$ and similarly $p_{h, \perp}^\top M_I = 0$. The orthogonal projector onto $\mathcal{V}_I = \im P_I^\top$ is $\Pi_{\mathcal{V}_I} = P_I^\top (P_I P_I^\top)^{-1} P_I = P_I^\top K_{I, I}^{-1} P_I$, so
$$
\norm{\Pi_{\mathcal{V}_I}(p_h)}_2^2 = p_h^\top \Pi_{\mathcal{V}_I} p_h = (p_h^\top P_I^\top) K_{I, I}^{-1} (P_I p_h) = K_{h, I} K_{I, I}^{-1} K_{I, h}.
$$
Finally, $P_I e_{0, I} = (P_I P_I^\top) K_{I, I}^{-1} \mathbf{1}_I = \mathbf{1}_I$ gives $p_i^\top e_{0, I} = 1$ for $i \in I$, whereas for $h \notin I$, $p_h^\top e_{0, I} = p_h^\top P_I^\top K_{I, I}^{-1} \mathbf{1}_I = K_{h, I} K_{I, I}^{-1} \mathbf{1}_I$, which vanishes whenever $p_h \in \mathcal{V}_I^\perp$. $\square$
:::

Proposition 1 reconciles small-sample and high-density behavioral benchmarks without contradiction:
- Across our $N = 12$ nearly orthogonal behavioral axes on `Qwen2.5-1.5B-Instruct`, direct evaluation of $K_{h, I} K_{I, I}^{-1} K_{I, h}$ under double-held-out splits shows that only `29.65%` of an unseen persona vector's squared norm falls inside the training subspace $\mathcal{V}_I$, while `70.35%` lies in the blind orthogonal complement $\mathcal{V}_I^\perp$. Because $M_I$ annihilates `70.35%` of unseen vectors while the isotropic identity operator $I_{1536}$ acts uniformly on all of $\R^{1536}$, the simple inner-product baseline $a K_{ij} + b$ achieves `r = +0.5301` (`+0.4771` on $G_{ij}$) and positive out-of-sample $R^2 = +16.68\%$ on DPO transfer, whereas unconstrained learned $M_I$ suffers negative out-of-sample $R^2 < 0$.
- Conversely, an explicitly affine-separated estimator $p_i^\top S_I p_j + u_I^\top p_i + v_I^\top p_j + c$ (or an isotropic-plus-low-rank shrinkage $a I_d + P_I^\top X P_I$) can outperform $a I_d$ on unseen traits precisely when the training trait library densely spans the low-dimensional human-value manifold so that $\norm{\Pi_{\mathcal{V}_I}(p_h)}_2^2 = K_{h, I} K_{I, I}^{-1} K_{I, h} \to 1$.
