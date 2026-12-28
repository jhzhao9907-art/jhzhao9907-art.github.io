---
title: "Algebraic Swap Invariance and Two-Baton Subspace Relay of Induction Circuits in Qwen2.5-1.5B"
subtitle: "Why single-layer attention is algebraically deadlocked on arbitrary symbol induction, and how 32 disjoint specialist heads solve it"
date: "2026-12-28"
tags: "Induction Heads, Attention Circuits, Linear Algebra, Qwen2.5"
status: "Complete"
order: 3
hidden: "true"
summary: "An elementary swap-invariance proof of the single-layer induction deadlock, a minimal R^4 = R^2 + R^2 direct-sum construction, and four white-box experiments across all 336 attention heads of Qwen2.5-1.5B-Instruct: semantics-free line-integral scanning, shuffled-pair dynamic lookup, cross-layer two-baton causal knockouts, and data-free K-composition matrix verification."
---

## 1. Arbitrary-Symbol In-Context Induction and Why Specialist Heads Emerge

Throughout this note we use the exact map notation established in [Mathematical Architecture of a Decoder-Only Large Language Model](./00-llm-mathematical-architecture.html): $\mathcal{V}$ is the finite vocabulary ($|\mathcal{V}| = 151{,}936$ in `Qwen2.5-1.5B-Instruct`), $d = 1536$ is the shared ambient residual dimension, $L = 28$ is the layer count ($\ell \in \{0, \dots, 27\}$), and each layer's causal grouped-query attention block ($\Phi_{\ell, \mathrm{Attn}}$, with $H_q = 12$ query heads of dimension $d_k = 128$ and $H_{kv} = 2$ key–value groups $g(a) = \lfloor a / 6 \rfloor$) updates position $r \in \{1, \dots, t\}$ by $H_q$ independent head writes:

$$
\Delta h_r^{(\ell, a)}(x) = \underbrace{W_O^{(\ell, a)} b_V^{(\ell, g(a))}}_{c^{(\ell, a)} \in \R^d} + \sum_{s=1}^{r} \alpha_{r, s}^{(\ell, a)}(x) \underbrace{\Big(W_O^{(\ell, a)} W_V^{(\ell, g(a))}\Big)}_{M_{\mathrm{OV}}^{(\ell, a)} \in \R^{d \times d}} y_s^{(\ell)}(x).
$$

### 1.1 The In-Context Induction Task

Fix two completely arbitrary tokens $A, B \in \mathcal{V}$ sharing zero statistical or semantic association in pretraining (for example, `A = " maple"` and `B = " 47"`). Suppose an input sequence $x = (x_1, \dots, x_r) \in \mathcal{V}^r$ contains the adjacent pair $(x_{s-1}, x_s) = (A, B)$ at some historical index $s < r$, and ends with $x_r = A$:

$$
x = \big[\dots,\; \underbrace{A}_{s - 1},\; \underbrace{B}_{s},\; \dots,\; \underbrace{A}_{r}\big] \in \mathcal{V}^r.
$$

**In-context induction** (Olsson et al., 2022) is the behavior whereby the terminal output distribution $p_r = f_\theta(x_1, \dots, x_r) \in \Delta^{|\mathcal{V}| - 1}$ concentrates probability mass on $x_{r+1} = B$—not because $B$ follows $A$ in English corpus statistics, but purely because $B$ followed $A$ earlier inside the same context $x$.

### 1.2 Why Multi-Head Attention Must Dedicate Disjoint Specialist Heads to This Task

At first sight, dedicating entire attention heads almost exclusively to `[A, B] ... A -> B` copying might appear wasteful. Two elementary algebraic facts explain why real Transformers allocate roughly $8\%\text{–}10\%$ of all heads to this single circuit:

1. *Single-simplex cross-talk prevents a single head from multitasking across distinct positions*: Suppose one attempted to pack two unrelated tasks into orthogonal subspaces $\R^{128} = U_1 \oplus U_2$ ($\dim U_1 = \dim U_2 = 64$) of the *same* query head $a$: induction lookup requiring information from historical position $s_1 = 2$, and syntactic subject lookup requiring information from position $s_2 = 9$. Although inner products decompose additively across orthogonal subspaces ($\ip{q_r}{k_s} = \ip{q_r^{(1)}}{k_s^{(1)}} + \ip{q_r^{(2)}}{k_s^{(2)}}$), $\mathrm{Softmax}$ collapses the entire head to one scalar probability vector $\alpha_{r, \cdot}^{(\ell, a)} \in \Delta^{r - 1}$. Head $a$ cannot assign $\alpha_{r, 2} = 1$ on $U_1$ while assigning $\alpha_{r, 9} = 1$ on $U_2$; giving high scores to both positions forces $o_r^{(\ell, a)} \approx 0.5\, v_2 + 0.5\, v_9$, contaminating both tasks with cross-talk. Splitting $\R^{1536}$ into $H_q = 12$ separate heads costs zero extra parameters compared to one $1536$-dimensional head, precisely so that specialist heads can dedicate their entire simplex $\alpha_{r, \cdot}^{(\ell, a)}$ to clean single-target addressing.
2. *Domino-chain copying of arbitrary multi-token sequences*: Once a circuit implements `[A, B] ... A -> B` for arbitrary tokens, autoregressive iteration promotes single-token lookup into arbitrarily long sequence copying for free. If a novel multi-token identifier `[A, B, C, D]` (such as a newly defined variable name `user_auth_token_v2` or mathematical notation) appeared earlier in context, encountering `A` at position $r$ predicts `B`; appending `B` creates `[..., A, B]` at step $r + 1$, where the exact same circuit now queries with `B`, locates historical `[B, C]`, and predicts `C`.

---

## 2. Swap-Invariance Proof of the Single-Layer Deadlock and the $\R^4 = \R^2 \oplus \R^2$ Two-Baton Construction

Why can an induction head *never* appear in Layer $0$ ($\ell = 0$)? In standard literature this is often explained informally ("Layer 0 tokens do not yet know their neighbors"). Using the exact Layer-0 RoPE attention formula, a three-line swap argument proves that single-layer induction over arbitrary symbols is an algebraic impossibility.

::: theorem Proposition 1 (Single-Layer Swap-Invariance Deadlock)
Let $A, B, C, D \in \mathcal{V}$ be arbitrary distinct tokens and fix sequence length $r = 10$. Construct two sequences $\mathrm{I}, \mathrm{II} \in \mathcal{V}^{10}$ that differ *only* by swapping the tokens at positions $2$ and $6$ ($A_2 \leftrightarrow C_6$), while keeping positions $3$ ($B$), $7$ ($D$), $10$ ($A$), and all filler tokens $x_1, x_4, x_5, x_8, x_9$ identical:
$$
\begin{aligned}
\text{Sequence I:} &\quad \big[x_1,\; A_2,\; B_3,\; x_4,\; x_5,\; C_6,\; D_7,\; x_8,\; x_9,\; A_{10}\big] &&\implies \text{required next token} = B, \\
\text{Sequence II:} &\quad \big[x_1,\; C_2,\; B_3,\; x_4,\; x_5,\; A_6,\; D_7,\; x_8,\; x_9,\; A_{10}\big] &&\implies \text{required next token} = D.
\end{aligned}
$$
In Layer $\ell = 0$, for *every* choice of parameter matrices $(E, \gamma_{0, \mathrm{attn}}, W_Q^{(0, a)}, b_Q^{(0, a)}, W_K^{(0, g(a))}, b_K^{(0, g(a))}, W_V^{(0, g(a))}, b_V^{(0, g(a))}, W_O^{(0, a)})$:
1. The vectors transported from positions $2$ and $6$ carry zero functional dependence on $B$ or $D$.
2. For every head $a \in \{0, \dots, H_q - 1\}$, the ratio of attention weights assigned at query position $10$ to the two candidate answer positions $3$ ($B$) and $7$ ($D$) is strictly invariant between Sequence I and Sequence II:
$$
\frac{\alpha_{10, 3}^{(0, a)}(\mathrm{I})}{\alpha_{10, 7}^{(0, a)}(\mathrm{I})} = \frac{\alpha_{10, 3}^{(0, a)}(\mathrm{II})}{\alpha_{10, 7}^{(0, a)}(\mathrm{II})}.
$$
Consequently, no single-layer attention head can selectively copy $B$ on Sequence I and flip to copying $D$ on Sequence II across arbitrary $B, D \in \mathcal{V}$.
:::

::: proof Proof
Because $E = e^{\times 10}$ and pre-attention normalization $N_{\gamma_{0, \mathrm{attn}}}^{\times 10}$ are Cartesian power maps, the Layer-0 normalized input at any position $s \in \{1, \dots, 10\}$ depends solely on the single token $x_s$: $y_s^{(0)} = y(x_s) := N_{\gamma_{0, \mathrm{attn}}}(e(x_s)) \in \R^d$.

First, at positions $s \in \{2, 6\}$, the tokens are $A$ and $C$, so $M_{\mathrm{OV}}^{(0, a)} y(A)$ and $M_{\mathrm{OV}}^{(0, a)} y(C)$ are independent of $B$ and $D$; replacing $(B, D)$ by any other pair $(B', D') \in \mathcal{V}^2$ leaves the vectors transported from positions $2$ and $6$ unchanged, so attending to $2$ or $6$ cannot identify $B$ or $D$.

Second, consider the only positions containing $B$ and $D$, namely $s = 3$ ($x_3 = B$) and $s = 7$ ($x_7 = D$), queried from $r = 10$ ($x_{10} = A$). Across Sequences I and II, the tokens $x_3 = B$, $x_7 = D$, and $x_{10} = A$—as well as their integer indices $3, 7, 10$—are identical. Hence $q_{10}^{(0, a)}$, $k_3^{(0, g(a))}$, $k_7^{(0, g(a))}$, and the RoPE relative rotations $\rho(3 - 10) = \rho(-7)$ and $\rho(7 - 10) = \rho(-3)$ are bitwise identical in I and II. Thus $S_{10, 3}^{(0, a)}(\mathrm{I}) = S_{10, 3}^{(0, a)}(\mathrm{II})$ and $S_{10, 7}^{(0, a)}(\mathrm{I}) = S_{10, 7}^{(0, a)}(\mathrm{II})$. Although the $\mathrm{Softmax}$ denominator $\sum_{u=1}^{10} \exp(S_{10, u}^{(0, a)})$ could in principle shift slightly if $S_{10, 2} + S_{10, 6}$ changes under $\rho(-8)$ vs. $\rho(-4)$, dividing $\alpha_{10, 3}^{(0, a)}$ by $\alpha_{10, 7}^{(0, a)}$ cancels the denominator identically:
$$
\frac{\alpha_{10, 3}^{(0, a)}(\mathrm{I})}{\alpha_{10, 7}^{(0, a)}(\mathrm{I})} = \exp\!\Big(S_{10, 3}^{(0, a)}(\mathrm{I}) - S_{10, 7}^{(0, a)}(\mathrm{I})\Big) = \exp\!\Big(S_{10, 3}^{(0, a)}(\mathrm{II}) - S_{10, 7}^{(0, a)}(\mathrm{II})\Big) = \frac{\alpha_{10, 3}^{(0, a)}(\mathrm{II})}{\alpha_{10, 7}^{(0, a)}(\mathrm{II})}. \qquad \square
$$
:::

### 2.1 Minimal $\R^4 = \R^2 \oplus \R^2$ Two-Baton Construction Breaking Swap Invariance

Proposition 1 pinpoints exactly what is missing in Layer 0: at candidate position $s = 3$ ($B$), $h_3^{(0)}$ contains no record of whether its left neighbor $s - 1 = 2$ was $A$ (Sequence I) or $C$ (Sequence II). Two attention layers $\ell_1 < \ell_2$ communicating across orthogonal subspaces of the shared ambient space $\R^d$ break this invariance cleanly.

To see the exact linear algebra without black-box clutter, consider a minimal $4$-dimensional ambient space decomposed as an orthogonal direct sum $\R^4 = \R^2_{\mathrm{tok}} \oplus \R^2_{\mathrm{prev}}$, where token embeddings populate only the first two coordinates: $h_s^{(0)} = \begin{pmatrix} e(x_s) \\ 0 \end{pmatrix} \in \R^4$ with unit vectors $e(x_s) \in \R^2$ (ignoring `RMSNorm` for transparency):

**Baton 1 — Previous-Token Head at Layer $\ell_1$ (Positional Addressing $\to$ Subspace Write).** Suppose head $(\ell_1, a_1)$ uses RoPE relative rotation $\rho(u - s)$ at displacement $u - s = -1$ to concentrate attention on the immediate left neighbor ($\alpha_{s, s-1}^{(1)} \approx 1$), and has block OV matrix

$$
M_{\mathrm{OV}}^{(1)} = \begin{pmatrix} 0 & 0 \\ I_2 & 0 \end{pmatrix} \in \R^{4 \times 4}, \qquad \text{so } M_{\mathrm{OV}}^{(1)} \begin{pmatrix} e(x_{s-1}) \\ 0 \end{pmatrix} = \begin{pmatrix} 0 \\ e(x_{s-1}) \end{pmatrix}.
$$

Adding this increment along the identity residual connection updates position $s$ to $h_s^{(\ell_1 + 1)} = \begin{pmatrix} e(x_s) \\ e(x_{s-1}) \end{pmatrix}$. Swap invariance between Sequences I and II is now broken at positions $3$ and $7$:
- In Sequence I: $h_3 = \big(e(B),\, e(A)\big)^\top$ and $h_7 = \big(e(D),\, e(C)\big)^\top$;
- In Sequence II: $h_3 = \big(e(B),\, e(C)\big)^\top$ and $h_7 = \big(e(D),\, e(A)\big)^\top$.

**Baton 2 — Induction Head at Layer $\ell_2 > \ell_1$ (`K-Composition` Subspace Match $\to$ Token Copy).** At deeper layer $\ell_2$, set head $(\ell_2, a_2)$ to have $d_k = 2$ (operating on zero-frequency/content subspaces where $\rho \approx I_2$) with block matrices

$$
W_Q^{(2)} = \begin{pmatrix} I_2 & 0 \end{pmatrix} \in \R^{2 \times 4}, \qquad
W_K^{(2)} = \begin{pmatrix} 0 & I_2 \end{pmatrix} \in \R^{2 \times 4}, \qquad
M_{\mathrm{OV}}^{(2)} = \begin{pmatrix} I_2 & 0 \\ 0 & 0 \end{pmatrix} \in \R^{4 \times 4}.
$$

At query position $r = 10$ ($x_{10} = A$), $q_{10}^{(2)} = W_Q^{(2)} h_{10} = e(A)$ reads the *current token* subspace $\R^2_{\mathrm{tok}}$, whereas at any candidate key position $s \le 10$, $k_s^{(2)} = W_K^{(2)} h_s = e(x_{s-1})$ reads Baton 1's *previous-token* image subspace $\im(M_{\mathrm{OV}}^{(1)}) = \R^2_{\mathrm{prev}}$ (an explicit cross-layer matrix alignment $W_K^{(2)} M_{\mathrm{OV}}^{(1)} = \begin{pmatrix} I_2 & 0 \end{pmatrix} \neq 0$, called **K-composition** by Elhage et al., 2021). Consequently,

$$
\ip{q_{10}^{(2)}}{k_s^{(2)}} = \ip{e(A)}{e(x_{s-1})},
$$

which achieves its unique maximum $+1$ at $s = 3$ in Sequence I (copying $M_{\mathrm{OV}}^{(2)} h_3 = (e(B), 0)^\top$) and automatically flips to $s = 7$ in Sequence II (copying $M_{\mathrm{OV}}^{(2)} h_7 = (e(D), 0)^\top$).

*(Remark on causal masking across multiple repeats)*: In a repeated sequence $[A_1, B_2, C_3, A_4, B_5, C_6]$, when querying from the second occurrence $r = 4$ ($A_4$), position $s = 5$ ($B_5$) also has left neighbor $A_4$, but is zeroed out by the lower-triangular causal mask ($s \le 4$), leaving $s = 2$ as the unique match. If a *third* occurrence $A_7$ appears at $r = 7$, both $s = 2$ and $s = 5$ lie in the causal past ($2 < 5 < 7$) and carry the tag $e(A)$, so Baton 2 splits attention across $s \in \{2, 5\}$—both of which transport the identical target vector $e(B)$.

---

## 3. Full 336-Head Geometric Scan and Shuffled-Pair Dynamic Addressing on `Qwen2.5-1.5B`

### 3.1 Semantics-Free Synthetic Probe and Four Lower-Triangular Line Integrals

In natural text, lexical co-occurrence, syntax, and positional patterns are entangled. To isolate pure positional and content-copying circuits across all $28 \times 12 = 336$ query heads of `Qwen2.5-1.5B-Instruct`, we construct (`scripts/scan_induction_heads.py`) a batch of $B = 32$ independent repeated random single-token word sequences of period $m = 25$ prepended with a fixed anchor token $x_0$ (total sequence length $t = 1 + 2m = 51$, using $1$-based indexing $0, 1, \dots, 2m$ here with anchor at index $0$):

$$
x = \big[x_0,\; r_1, r_2, \dots, r_{25},\; r_1, r_2, \dots, r_{25}\big] \in \mathcal{V}^{51},
$$

where $(r_1, \dots, r_{25})$ are drawn uniformly without replacement from clean single-token English words. Prepending $x_0$ is essential: when an attention head finds no matching feature in the first half, $\mathrm{Softmax}$ still forces its row weights to sum to $1$, so the head parks idle probability mass on index $0$ (an **attention sink**, Xiao et al., 2024).

On the intact model, next-token prediction jumps from `0.00%` Top-1 accuracy (`NLL = 12.23 nats`, matching uniform guessing $\ln 151{,}936 \approx 11.93$ nats) on the unpredictable first half ($1 \le r \le 25$) to `96.09%` Top-1 accuracy (`97.01%` on our independent ablation seed, mean target probability `86.71%–86.72%`, `NLL = 0.307–0.329 nats`) on the repeated second half.

For each layer $\ell \in \{0, \dots, 27\}$ and query head $a \in \{0, \dots, 11\}$, we extract the $51 \times 51$ lower-triangular attention matrix $\alpha^{(\ell, a)}(x)$ and integrate average attention mass along four exact geometric loci (where uniform random attention gives baseline $\approx 1 / 51 \approx 0.020$):
- **Sink score** ($s = 0$ vertical column): $\mathrm{Sink}(\ell, a) := \frac{1}{2m - 1} \sum_{r=2}^{2m} \E_x\big[\alpha_{r, 0}^{(\ell, a)}(x)\big]$.
- **Previous-token score** ($s = r - 1$ sub-diagonal, excluding $r = 1$ to avoid $s = 0$ sink confounding): $\mathrm{Prev}(\ell, a) := \frac{1}{2m - 1} \sum_{r=2}^{2m} \E_x\big[\alpha_{r, r - 1}^{(\ell, a)}(x)\big]$.
- **Duplicate-token score** ($s = r - m$ shifted diagonal in the second half, attending from the second occurrence of $r_k$ back to the first occurrence of $r_k$ itself): $\mathrm{Dup}(\ell, a) := \frac{1}{m} \sum_{r=m+1}^{2m} \E_x\big[\alpha_{r, r - m}^{(\ell, a)}(x)\big]$.
- **Induction score** ($s = r - m + 1$ shifted diagonal—one column to the *right* of the duplicate-token line—attending from the second occurrence of $r_k$ back to $r_{k+1}$, whose left neighbor was $r_k$):

$$
\mathrm{Ind}(\ell, a) := \frac{1}{m - 1} \sum_{r=m+1}^{2m - 1} \E_x\!\big[\alpha_{r, r - m + 1}^{(\ell, a)}(x)\big].
$$

Because high $\mathrm{Ind}(\ell, a)$ only verifies QK addressing, we simultaneously measure each head's **Copy Direct Logit Attribution (`CopyDLA`)**—the average inner product between head $(\ell, a)$'s residual increment $\Delta h_r^{(\ell, a)}(x)$ (passed through final `RMSNorm` linear scaling) and the target token's unembedding vector $w_{U, x_{r+1}}$ across $m + 1 \le r \le 2m - 1$, distinguishing heads that push $x_{r+1}$ directly onto the vocabulary readout from upstream *relay* heads that write into intermediate subspaces.

![Figure 4: Complete 336-head scan of Qwen2.5-1.5B-Instruct along the Previous-Token (s = r−1) and Induction (s = r−m+1) loci (left), paired with two-baton causal W_O = 0 knockouts showing that ablating upstream Previous-Token Heads blinds untouched downstream Induction Heads (right).](../assets/figures/fig4_induction_circuit_336heads.svg)

### 3.2 Empirical Verification of the Layer-0 Deadlock, Disjoint Specialization, and Shuffled Lookup

Figures 4A and 7A reveal four sharp structural facts stored in `outputs/induction_scan_qwen25.pt`:

1. *Exact Layer-0 absence and Layer-1 $\to$ Layer-2 birth*: Across all $12$ heads of Layer `L00`, the maximum induction score is `0.0167` (at the $1/51 \approx 0.0196$ random noise floor—zero induction heads exist in Layer 0, exactly as Proposition 1 requires). Yet `L00` already contains strong previous-token head `L00H08` (`Prev = 0.6813`) and duplicate-token head `L00H09` (`Dup = 0.692`); Layer `L01` produces the strongest previous-token head in the network, `L01H04` (`Prev = 0.8390`); and immediately at the next layer, `L02H03` jumps to `Ind = 0.8836`.
2. *Strict specialist disjointness (`15` Baton-1 heads $\cap$ `17` Baton-2 heads $= \emptyset$)*: Out of all $336$ heads, only $15$ heads satisfy $\mathrm{Prev}(\ell, a) > 0.30$ ($6$ heads $> 0.50$), and only $17$ heads satisfy $\mathrm{Ind}(\ell, a) > 0.30$ ($11$ heads $> 0.50$). As plotted in Figure 7A, their intersection is empty (`0` heads in the upper-right quadrant), confirming the single-simplex specialization principle of Section 1.2. Moreover, the top specialists form three adjacent-layer relay clusters:
   - Shallow micro-circuit: `L00H08 (0.681), L01H04 (0.839)` $\longrightarrow$ `L02H03 (Ind = 0.884, CopyDLA = +0.038)`;
   - Mid-network core: `L13H04 (0.795), L13H02 (0.601)` $\longrightarrow$ `L14H03 (Ind = 0.985, CopyDLA = +0.021), L14H04 (0.835), L14H00 (0.681)`;
   - Deep relay & readout: `L18H08 (0.711)` $\longrightarrow$ `L19H03 (0.895, CopyDLA = +0.293), L19H01 (0.811)` $\longrightarrow$ terminal readout heads `L23H01 (Ind = 0.586, CopyDLA = +1.272)` and `L23H02 (Ind = 0.508, CopyDLA = +1.322)`.

![Figure 7: Scatter plot of all 336 query heads of Qwen2.5-1.5B in the (PrevScore, IndScore) plane demonstrating zero overlap between Baton-1 and Baton-2 specialists (left), and the shuffled-pair permutation test plus data-free K-composition matrix alignment (right).](../assets/figures/fig7_induction_division_of_labor.svg)

**Shuffled-Pair Permutation Test (Falsifying Fixed Positional Offset $r - m + 1$).** Because our scan prompt repeats $[r_1, \dots, r_{25}]$ in the exact same order, every induction match happens to sit at constant lag $s - r = -(m - 1) = -24$, producing a $45^\circ$ line parallel to the previous-token line $s - r = -1$. Could an alleged "induction head" merely be a RoPE positional head hard-coded to look $24$ tokens back? To falsify this (`scripts/ablate_induction_circuit.py`), we place $12$ random word pairs $[(a_1, b_1), \dots, (a_{12}, b_{12})]$ in the first half and randomly permute their order by $\pi \in S_{12}$ in the second half $[(a_{\pi(1)}, b_{\pi(1)}), \dots, (a_{\pi(12)}, b_{\pi(12)})]$, causing the true distance $r - s_{\mathrm{true}}$ from query $a_{\pi(j)}$ to its historical answer $b_{\pi(j)}$ to jump unpredictably between $2$ and $46$. As shown in Figure 7B, `L14H03` dynamically tracks the true permuted partner $b_{\pi(j)}$ with mean attention weight `0.9614` (versus `0.1067` at fixed lag $r - 23$), `L02H03` tracks $b_{\pi(j)}$ with weight `0.8257` (versus `0.0928`), and whole-model shuffled Top-1 accuracy reaches `63.54%` (against random vocabulary chance $1 / 151{,}936 \approx 0.0007\%$). Previous-token heads address by *relative position*; induction heads address dynamically by *content*.

---

## 4. Two-Baton Causal Knockouts (`W_O = 0`) and Functional Specificity

Attention patterns show *where* a head looks, not whether downstream computation causally depends on its output. Recall from Post 00 (Section 4.3) that zeroing a single column block $W_O^{(\ell, a)} \leftarrow 0 \in \R^{1536 \times 128}$ deletes head $(\ell, a)$'s write $\Delta h_r^{(\ell, a)}$ permanently with zero runtime hooks while leaving all sibling heads in the same GQA group bitwise intact.

### 4.1 Experiment II: Unplugging Baton 2 (Direct Induction-Head Knockout & Relay Split)

We evaluate random-sequence copying ($B = 32, m = 25$, independent test seed) alongside first-token KL divergence $\overline{D}_{\mathrm{KL}}\big(P_{\mathrm{base}}(\cdot \mid q) \,\|\, P_{\mathrm{abl}}(\cdot \mid q)\big)$ across $12$ non-repetitive ordinary Q&A prompts (geography, arithmetic, calculus derivative, Python `lambda`, chemistry, Shakespeare, and Chinese factual questions):

| Ablation Condition ($W_O^{(\ell, a)} \leftarrow 0$, Zero Hooks) | Heads Cut | Random Copy `Top-1 Acc` | Mean Target Prob | Copy `NLL` (nats) | 12-Prompt Ordinary Q&amp;A $\overline{D}_{\mathrm{KL}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Intact Baseline (`Qwen2.5-1.5B-Instruct`) | `0` | `97.01%` | `86.72%` | `0.307` | `0.0000` |
| Cut Top-11 Induction Heads ($\mathrm{Ind} > 0.50$) | `11` (`3.3%`) | `3.78%` | `1.42%` | `7.508` | `0.2069` |
| Cut Top-17 Induction Heads ($\mathrm{Ind} > 0.30$) | `17` (`5.1%`) | `0.65%` | `0.29%` | `8.740` | `0.3394` |
| Cut *Only* Shallow/Mid Relay Induction Heads ($\ell \le 16$) | `8` (`2.4%`) | `15.62%` | `8.08%` | `6.445` | `0.1693` |
| Cut *Only* Deep Readout Induction Heads ($\ell \ge 19$) | `9` (`2.7%`) | `20.05%` | `7.98%` | `5.785` | `0.1169` |
| Random 17-Head Knockout Control (10-seed mean) | `17` (`5.1%`) | `96.68%` | `84.15%` | `0.362` | `0.1956` |

Three causal conclusions follow:
1. *Necessity and sufficiency of the 5.1% specialist pool*: Zeroing $17$ induction heads (`5.1%` of all $336$ heads) collapses random-sequence copying from `97.01%` to `0.65%`, whereas zeroing $17$ random non-specialist heads leaves accuracy at `96.68%`.
2. *Necessity of low-DLA relay heads*: Notice that mid-layer induction heads such as `L14H03` (`Ind = 0.9852`) have near-zero direct vocabulary push (`CopyDLA = +0.0214`). Yet zeroing only the $8$ shallow/mid induction heads ($\ell \le 16$) while leaving all $9$ deep readout heads ($\ell \ge 19$) intact still crashes copying accuracy from `97.01%` to `15.62%`, proving that shallow/mid induction heads act as essential feature relays feeding deep readout heads.
3. *Benign specificity on non-repetitive Q&A*: Even with all $17$ induction heads deleted (`0.65%` random copying), all $12$ ordinary factual, mathematical, Python, and Chinese Q&A prompts continue to generate exact answers (`Paris`, `45`, `cos(x)`, `lambda x: x ** 3`, `北京`, `6`), with $\overline{D}_{\mathrm{KL}} = 0.2069\text{–}0.3394$ nats—comparable to knocking out $17$ random heads (`0.1956` nats).

### 4.2 Experiment III: Unplugging Baton 1 Blinds Untouched Baton 2 Across Layers

The decisive test of the two-baton relay (`Section 2.1`) is cross-layer causal mediation: we leave all $17$ induction heads untouched, and zero $W_O^{(\ell, a)} \leftarrow 0$ *only* on the upstream previous-token heads ($\mathrm{Prev} > 0.30$, `15` heads total, `0` overlap with the `17` induction heads), comparing against $10$ seeds of layer-matched random 15-head knockouts (cutting the exact same number of non-prev, non-induction heads in the exact same layers):

| Monitored Downstream Quantity (Own Weights 100% Untouched) | Intact Baseline | After Cutting Upstream Prev-Token Heads | Layer-Matched Random Knockout Control |
| :--- | :---: | :---: | :---: |
| Micro-circuit `L02H03` $\mathrm{IndScore}$ (cutting only 4 `L00–L01` Prev heads) | `0.8700` | `0.0411` (`-95.3%`) | `0.5464` |
| Core head `L14H03` $\mathrm{IndScore}$ (cutting 15 Prev heads) | `0.9878` | `0.0832` (`-91.6%`) | `0.9759` |
| Core head `L14H04` $\mathrm{IndScore}$ (cutting 15 Prev heads) | `0.8449` | `0.0295` (`-96.5%`) | `0.6897` |
| Deep head `L19H03` $\mathrm{IndScore}$ (cutting 15 Prev heads) | `0.9050` | `0.0874` (`-90.3%`) | `0.8697` |
| Deep head `L19H01` $\mathrm{IndScore}$ (cutting 15 Prev heads) | `0.8228` | `0.1641` (`-80.1%`) | `0.7567` |
| Terminal head `L23H01` $\mathrm{IndScore}$ (cutting 15 Prev heads) | `0.6153` | `0.0862` (`-86.0%`) | `0.5997` |
| Whole-Model Random-Sequence Copy `Top-1 Acc` | `97.01%` | `17.06%` | `93.06%` |

Without modifying a single floating-point entry inside any induction head, erasing the upstream previous-token subspace writes blinds every major induction head from Layer 2 through Layer 23 (`L14H03` plummets from `0.9878` to `0.0832`, whereas cutting $15$ random heads in the exact same upstream layers leaves `L14H03` at `0.9759`) and collapses whole-model copying from `97.01%` to `17.06%`.

---

## 5. Data-Free Static Weight Verification (`K-Composition`) and Deep Basis Rotation

### 5.1 Zero-Data Subspace Alignment Between $W_O^{(\ell_1, a_1)}$ and $W_K^{(\ell_2, g(a_2))}$

In our $\R^4 = \R^2 \oplus \R^2$ model (Section 2.1), Baton 2 reads Baton 1's output subspace because $W_K^{(2)} M_{\mathrm{OV}}^{(1)} \neq 0$, which requires the row space of $W_K^{(\ell_2, g(a_2))} \in \R^{128 \times 1536}$ to align non-trivially with the column space of $W_O^{(\ell_1, a_1)} \in \R^{1536 \times 128}$ (accounting for intermediate `RMSNorm` diagonal scaling $\operatorname{diag}(\gamma_{\ell_2, \mathrm{attn}})$). For two independent isotropic rank-$128$ matrices in $\R^{1536}$, the expected normalized Frobenius product is

$$
\frac{\norm{W_K W_O}_F}{\norm{W_K}_F \, \norm{W_O}_F} \approx \frac{1}{\sqrt{d}} = \frac{1}{\sqrt{1536}} \approx 0.0255.
$$

Evaluating this purely static weight norm ratio directly on the `.safetensors` matrices of `Qwen2.5-1.5B-Instruct`—without running a single token of input data—detects both primary Baton-1 $\to$ Baton-2 junctions immediately (Figure 7B):
- *`L01H04 (Prev = 0.839) -> L02 (KV Group 0, containing L02H03)`*: normalized Frobenius ratio `0.0848` (`3.32x` the isotropic random baseline `0.0255`), whereas the other $20$ non-previous-token heads in `L00–L01` average `0.0248` (indistinguishable from `0.0255`).
- *`L13H04 (Prev = 0.795) -> L14 (KV Group 0, containing L14H03/H04/H00)`*: normalized Frobenius ratio `0.1277` (`5.01x` the random baseline), whereas the other $10$ non-previous-token heads in `L13` average `0.0211`.

### 5.2 Where a 28-Layer Deep LLM Departs from 2-Layer Attention-Only Toy Models

In 2-layer attention-only toy models (Elhage et al., 2021), token representations remain in the raw Layer-0 embedding basis $E$ throughout the network, so an induction head's static full-circuit matrix $C_{\mathrm{OV}} := W_U \operatorname{diag}(\gamma_{\mathrm{final}}) M_{\mathrm{OV}}^{(\ell, a)} E^\top \in \R^{|\mathcal{V}| \times |\mathcal{V}|}$ always exhibits strong positive diagonal dominance ($e(B) \mapsto w_{U, B}$).

Testing $C_{\mathrm{OV}}$ across $500$ random words on `Qwen2.5-1.5B-Instruct` exposes a key deep-network phenomenon:
- Mid-layer head `L14H03` still retains measurable alignment with raw Layer-0 embeddings (`3.80%` Top-5 diagonal self-copying vs. `1.00%` chance, `3.8x` enrichment), even though its direct readout push on actual Layer-14 states is tiny (`CopyDLA = +0.0214`).
- Conversely, deep head `L23H02` has `0.00%` diagonal self-copying when fed raw Layer-0 embeddings $E$, yet on actual Layer-23 residual vectors $h_s^{(23)}(x)$ it exerts the largest direct target-word logit push in the entire 336-head network (`CopyDLA = +1.3216`).

The linear-algebraic explanation connects directly back to the non-autonomy and additive accumulation of the residual stream (Post 00, Section 3.1): across `Layers 0–22`, $23$ rounds of attention and nonlinear `SwiGLU` MLPs progressively rotate token representations away from the Layer-0 input basis $E$ into a deep decoding basis. Deep readout induction heads (`L23H01`, `L23H02`) align their value matrices $W_V^{(23, 0)}$ with the evolved Layer-23 residual subspace $h_s^{(23)}(x)$, not with the raw Layer-0 embedding rows $e(x_s)$.
