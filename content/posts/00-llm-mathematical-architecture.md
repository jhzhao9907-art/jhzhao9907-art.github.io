---
title: "Mathematical Architecture of a Decoder-Only Large Language Model"
subtitle: "Vector spaces, sequence-level causal maps, and residual gradients on Qwen2.5-1.5B-Instruct"
date: "2026-12-27"
tags: "LLM Architecture, Linear Algebra, Multivariable Calculus, Qwen2.5"
status: "Complete"
order: 0
summary: "A mathematical specification of a modern decoder-only Transformer (Qwen2.5-1.5B-Instruct): sequence-level causal maps, the residual stream, GQA and RoPE with the QK/OV decomposition, the SwiGLU MLP, the 57 residual writers, and cross-entropy gradients."
---

In this note, we write out the mathematical architecture of a modern large language model, taking `Qwen2.5-1.5B-Instruct` as our concrete example. Using finite-dimensional linear algebra and multivariable calculus, we trace the full map from an input token sequence to the next-token probability distribution, followed by the loss gradient at the end of a prompt. Concretely, `Qwen2.5-1.5B-Instruct` has $1{,}543{,}714{,}304$ real parameters organized around a vocabulary table of $151{,}936$ rows, a maximum sequence length of $32{,}768$, a shared vector space of dimension $d = 1536$, and $L = 28$ layers (each combining $12$ attention heads of dimension $128$ across $2$ key–value groups with a feedforward block of intermediate width $8960$).

## Notation and Conventions

All architectural constants for `Qwen2.5-1.5B-Instruct` come from its HuggingFace `config.json` (verified against `tokenizer.json`, `generation_config.json`, and `model.safetensors`). Matrix transpose is written ${}^\top$ (never $T$), the Euclidean inner product and norm on $\R^d$ are $\ip{v}{w} := v^\top w$ and $\norm{v}_2 := \sqrt{\ip{v}{v}}$, Hadamard multiplication is $(v \odot w)_i := v_i w_i$, and bold $\mathbf{e}_i$ denotes the $i$-th standard basis vector.

**Indexing.** Sequence positions $r, s, s' \in \{1, \dots, t\}$ are $1$-indexed. Generic tuples in $X^t$ are written $\xi = (\xi_1, \dots, \xi_t)$ with slice notation $\xi_{r_1:r_2} := (\xi_{r_1}, \dots, \xi_{r_2})$ (empty if $r_1 > r_2$). Layers $\ell \in \{0, \dots, L - 1\}$ ($L = 28$, with layer summation index $j$ and residual superscripts $0 \le \ell \le L$), query heads $a \in \{0, \dots, n_q - 1\}$ ($n_q = 12$), key–value groups $c \in \{0, \dots, n_{kv} - 1\}$ ($n_{kv} = 2$), and token IDs $k, k' \in \mathcal{V}$ (Section 1) are $0$-indexed. Vector coordinates in $\R^d$ and $\R^{d_{\mathrm{ff}}}$ are $1$-indexed, except in Section 4.2 where $\R^{d_k}$ coordinates are $0$-indexed to match HuggingFace's `rotate_half`, and in $W_E, W_U \in \R^{|\mathcal{V}| \times d}$ whose rows are indexed by $k \in \mathcal{V}$.

**Simplex and sequence-map notation.** With a numeric superscript, $\Delta^{n}$ denotes the probability simplex $\{p \in \R^{n+1} : p_i \ge 0,\; \sum_i p_i = 1\}$ on an $(n + 1)$-element index set specified in context; with a subscript ($\Delta_{\mathrm{Attn}}^{(\ell)}$, $\Delta_{\mathrm{MLP}}^{(\ell)}$) or in $\Delta h$, $\Delta$ denotes an additive residual increment. On product sets, $\pi_r : Y^t \to Y$ is the canonical projection onto coordinate $r$ (we write $G_r := \pi_r \circ G$), $\mathrm{pr}_{1:r} : X^t \to X^r$ ($\xi \mapsto \xi_{1:r}$) keeps the first $r$ coordinates, and $\varphi^{\times t} : X^t \to Y^t$ ($\xi \mapsto (\varphi(\xi_1), \dots, \varphi(\xi_t))$) is the $t$-fold Cartesian power of $\varphi : X \to Y$. Here $g_r$ denotes a component map (Definition 1), while $g(a)$ is the key–value group of head $a$ (Section 4.1); a bare $k \in \mathcal{V}$ is a token ID, whereas $k_s^{(\ell, c)}$, with a position subscript, is a key vector. Layer-specific tensors and intermediate vectors are introduced where they first appear in Sections 3–6.

---

## 1. Next-Token Prediction as a Map on Bounded-Length Token Strings

A large language model (LLM) predicts the next token from the preceding tokens by outputting a probability vector over a finite index set. Let $\mathcal{V} := \{0, \dots, 151{,}935\}$ be this output index set ($|\mathcal{V}| =$ `config.vocab_size` $= 151{,}936$), and write $\Delta^{|\mathcal{V}| - 1}$ for the probability simplex with coordinates indexed by $k \in \mathcal{V}$. The tokenizer uses only $\mathcal{V}_{\mathrm{tok}} = \{0, \dots, 151{,}664\}$ ($151{,}643$ byte-level BPE tokens plus $22$ special tokens, IDs $151{,}643$–$151{,}664$); the remaining $271$ padding rows never occur in tokenized text, though `Softmax` assigns them small positive probability.

Let $\mathcal{V}^* = \bigsqcup_{t = 0}^{\infty} \mathcal{V}^t$ be the free monoid under concatenation $(x, x') \mapsto x \cdot x'$, with empty string $t = 0$ as identity. The forward pass of Sections 3–5 is defined for all $t \ge 1$; restricting to $1 \le t \le T_{\max} = 32{,}768$ (`max_position_embeddings`) gives the subset

$$
\mathcal{V}^{\le T_{\max}} := \bigsqcup_{t = 1}^{T_{\max}} \mathcal{V}^t \subset \mathcal{V}^*,
$$

which is not a submonoid (it omits $t = 0$ and is not closed under concatenation past $T_{\max}$).

For fixed weights $\theta \in \Theta$, running the Transformer once on a length-$t$ input defines a map $\mathcal{G}_\theta^{(t)} : \mathcal{V}^t \to (\Delta^{|\mathcal{V}| - 1})^t$ returning one distribution per position (constructed layer by layer in Sections 3–5). The next-token map $f_\theta : \mathcal{V}^{\le T_{\max}} \to \Delta^{|\mathcal{V}| - 1}$ reads out the last position,

$$
f_\theta(x) := \pi_t\, \mathcal{G}_\theta^{(t)}(x) \qquad (x \in \mathcal{V}^t),
$$

and we write $p_\theta(k \mid x) := f_\theta(x)_k \in (0, 1)$ as coordinate notation (not yet a conditional probability of a joint distribution).

**Generation.** Starting from a prompt $x \in \mathcal{V}^{t_0}$ ($t_0 < T_{\max}$), we repeatedly draw $x_{r+1} \sim q(\cdot \mid x_{1:r})$ and append it, stopping when $x_{r+1} \in \{151643, 151645\}$ (end of sequence) or when length reaches $T_{\max}$. Here $q(\cdot \mid x) := D\big(f_\theta(x), x\big)$, given by a decoding rule $D$, equals $f_\theta(x)$ under ancestral sampling, while greedy decoding places mass $1$ on $\arg\max_{k \in \mathcal{V}} p_\theta(k \mid x)$ (ties broken by smallest ID); by default, `Qwen2.5-1.5B-Instruct`'s `generation_config.json` sets `do_sample = true`, temperature $0.7$, top-$k$ $20$, top-$p$ $0.8$, repetition penalty $1.1$, and `eos_token_id = [151645, 151643]`, so $q \neq f_\theta$. By construction, a response $y = (y_1, \dots, y_n)$ ($t_0 + n \le T_{\max}$) ending at its first end-of-sequence token has probability $\prod_{i=1}^{n} q(y_i \mid x \cdot y_{1:i-1})$, equal to $\prod_{i=1}^{n} p_\theta(y_i \mid x \cdot y_{1:i-1})$ under ancestral sampling. The same product gives the probability of a response truncated at total length $T_{\max}$ containing no end-of-sequence token.

---

## 2. What Do "Decoder-Only" and "Causal" Mean in an LLM?

### 2.1 Why the Network Returns One Distribution per Position

Predicting the token after $x = (x_1, \dots, x_t)$ needs only one distribution, $f_\theta(x)$. Training, however, uses every prefix: a string $(x_1, \dots, x_{t+1}) \in \mathcal{V}^{t+1}$ supplies $t$ targets ($x_{r+1}$ given $x_{1:r}$ for $r = 1, \dots, t$), collected by the prefix-prediction map

$$
\mathcal{F}_\theta^{(t)} : \mathcal{V}^t \longrightarrow \big(\Delta^{|\mathcal{V}| - 1}\big)^t, \qquad x \longmapsto \big(f_\theta(x_{1:1}), \dots, f_\theta(x_{1:t})\big),
$$

which is not a Cartesian product $\varphi_1 \times \cdots \times \varphi_t$ unless every $f_\theta(x_{1:r})$ depends on $x_r$ alone. Evaluating $\mathcal{F}_\theta^{(t)}(x)$ from its definition requires $t$ separate runs on $x_{1:1}, \dots, x_{1:t}$, whereas if the single-run map satisfies $\mathcal{G}_\theta^{(t)}(x) = \mathcal{F}_\theta^{(t)}(x)$, one forward pass suffices:
- *Training*: One run on $x_{1:t}$ yields $(p_1, \dots, p_t) = \mathcal{G}_\theta^{(t)}(x_{1:t}) = \mathcal{F}_\theta^{(t)}(x_{1:t})$, and the $t$ losses against $x_2, \dots, x_{t+1}$ are summed. Conditioning on ground-truth prefixes rather than model samples is called *teacher forcing*; computing all $t$ distributions in one run comes from $\mathcal{G}_\theta^{(t)} = \mathcal{F}_\theta^{(t)}$ (Proposition 1), not from teacher forcing.
- *Generation*: Only $p_t = f_\theta(x)$ is needed, so inference engines skip the readout at positions $1, \dots, t - 1$. The residual states at those positions must still be computed, because attention at position $t$ reads keys and values from every $s \le t$; caching them then lets each later token be processed alone (Section 4.3).

### 2.2 Causal Maps, Prefix Consistency, and Decoder-Only Models

We now give a sufficient condition on the layers of a composition under which a single evaluation $\mathcal{G}^{(t)}(x)$ equals $(f(x_{1:1}), \dots, f(x_{1:t}))$, and verify in Sections 3–4 that `Qwen2.5` satisfies it.

::: definition Definition 1 (Causal map)
Let $X, Y$ be sets and $t \ge 1$. A map $G : X^t \to Y^t$ is **causal** if for each $r \in \{1, \dots, t\}$ there exists $g_r : X^r \to Y$ such that $G_r := \pi_r \circ G = g_r \circ \mathrm{pr}_{1:r}$; otherwise $G$ is **non-causal** (*bidirectional* when position $r$ depends on both sides). When $X = Y = \R^d$ and $G$ is differentiable, ordering $(\R^d)^t \cong \R^{td}$ position by position makes $G$ causal if and only if $\frac{\partial G_r}{\partial \xi_s} = 0 \in \R^{d \times d}$ identically for all $r < s$ (sufficiency follows from connectedness of $\{\xi_{1:r}\} \times (\R^d)^{t-r}$), so $DG$ is block lower-triangular (with generally full $d \times d$ diagonal blocks):

$$
DG(\xi_1, \dots, \xi_t) = \begin{pmatrix}
\dfrac{\partial G_1}{\partial \xi_1} & 0 & \cdots & 0 \\[6pt]
\dfrac{\partial G_2}{\partial \xi_1} & \dfrac{\partial G_2}{\partial \xi_2} & \cdots & 0 \\[4pt]
\vdots & \vdots & \ddots & \vdots \\[4pt]
\dfrac{\partial G_t}{\partial \xi_1} & \dfrac{\partial G_t}{\partial \xi_2} & \cdots & \dfrac{\partial G_t}{\partial \xi_t}
\end{pmatrix} \in \R^{(td) \times (td)}.
$$
:::

Causality is a condition on *one* map $G^{(t)}$ at a *fixed* length $t$: it says position $r$ ignores the right-hand inputs $\xi_{r+1:t}$, so $\pi_r \circ G^{(t)} = g_r^{(t)} \circ \mathrm{pr}_{1:r}$ for some $g_r^{(t)} : X^r \to Y$, without forbidding $g_r^{(t)}$ itself from depending on the total length $t$. Relating a run on a longer string to a run on a shorter prefix requires compatibility across different lengths $t$:

::: definition Definition 2 (Prefix-consistent family)
A family of maps $G = (G^{(t)} : X^t \to Y^t)_{1 \le t \le T_{\max}}$ is **prefix-consistent** if appending one extra input element only appends one output element without changing the first $t$ outputs: for all $1 \le t < T_{\max}$, $\xi \in X^t$, and $\xi_{t+1} \in X$,

$$
G^{(t+1)}(\xi \cdot \xi_{t+1}) = G^{(t)}(\xi) \cdot \eta \qquad \text{for some } \eta \in Y
$$

(equivalently, $\mathrm{pr}_{1:t}\big(G^{(t+1)}(\xi \cdot \xi_{t+1})\big) = G^{(t)}(\xi)$).
:::

**How causality and prefix consistency relate.** A family $(G^{(t)})_{1 \le t \le T_{\max}}$ is prefix-consistent if and only if each $G^{(t)}$ is causal *and* its position-$r$ rule $g_r^{(t)} : X^r \to Y$ does not depend on the total length $t \ge r$: indeed, prefix consistency implies by induction on $t - r$ that $\pi_r\, G^{(t)}(\xi) = \pi_r\, G^{(r)}(\xi_{1:r})$ for all $t \ge r$, which depends only on $\xi_{1:r}$ and is independent of $t$ (giving causality with $g_r(\xi_{1:r}) := \pi_r\, G^{(r)}(\xi_{1:r})$), and the converse is immediate. For example, $G^{(t)}(\xi) := (t\,\xi_1, \dots, t\,\xi_t)$ on $\R^t$ is causal at every fixed $t$, yet fails prefix consistency because $g_r^{(t)}(\xi_{1:r}) = t\,\xi_r$ changes when $t$ increases.

Furthermore, prefix consistency is preserved by the two building blocks of a feed-forward sequence network:
1. For any map $\varphi : X \to Y$ independent of $t$, the Cartesian-power family $(\varphi^{\times t})_t$ is prefix-consistent, since $\varphi^{\times(t+1)}(\xi \cdot \xi_{t+1}) = \varphi^{\times t}(\xi) \cdot \varphi(\xi_{t+1})$.
2. If $G' = (G'^{(t)} : X^t \to Y^t)_t$ and $G = (G^{(t)} : Y^t \to Z^t)_t$ are prefix-consistent, their composition $(G^{(t)} \circ G'^{(t)})_t$ is prefix-consistent, since $G'^{(t+1)}(\xi \cdot \xi_{t+1}) = G'^{(t)}(\xi) \cdot \eta$ maps under $G^{(t+1)}$ to $G^{(t)}(G'^{(t)}(\xi)) \cdot \zeta$.

::: theorem Proposition 1 (Single-Pass Prefix Evaluation)
Let $\mathcal{G} = (\mathcal{G}^{(t)} : X^t \to Z^t)_{1 \le t \le T_{\max}}$ be a finite composition of prefix-consistent map families, and define its last-position map $f : X^{\le T_{\max}} \to Z$, where $X^{\le T_{\max}} := \bigsqcup_{t=1}^{T_{\max}} X^t$, by $f(x) := \pi_t\, \mathcal{G}^{(t)}(x)$ for $x \in X^t$. Then $\mathcal{G}$ (along with every partial composition of its first $m$ layers) is prefix-consistent and causal, and for every $1 \le t \le T_{\max}$ and $x \in X^t$,

$$
\mathcal{G}^{(t)}(x) = \big(f(x_{1:1}), \dots, f(x_{1:t})\big).
$$

*Proof.* Prefix consistency of $\mathcal{G}$ and of each partial composition follows by induction on the number of layers from closure under composition; fixing $1 \le r \le t$, induction on $t - r$ using Definition 2 gives $\pi_r\, \mathcal{G}^{(t)}(x) = \pi_r\, \mathcal{G}^{(r)}(x_{1:r}) = f(x_{1:r})$. $\square$
:::

In Sections 3 and 4, we unpack the layer structure of `Qwen2.5-1.5B-Instruct` and show that it satisfies the hypothesis of Proposition 1 (together with most other modern causal decoder-only LLMs). Specifically, Section 3.1 writes $\mathcal{G}_\theta^{(t)}$ as a composition of $2L + 2$ map families: token embedding $\mathcal{E}$, the attention and MLP half-steps $\Phi_{\ell, \mathrm{Attn}}$ and $\Psi_{\ell, \mathrm{MLP}}$ of each layer, and vocabulary readout (`RMSNorm` acts inside the attention, MLP, and readout maps). Because $\mathcal{E}$, each $\Psi_{\ell, \mathrm{MLP}}$, and the readout are $t$-independent Cartesian powers $\varphi^{\times t}$, only $\Phi_{\ell, \mathrm{Attn}}$ needs to be checked; Section 4.3 verifies that its position-$r$ component map is causal and independent of $t$. Proposition 1 then yields: (a) $\mathcal{G}_\theta^{(t)} = \mathcal{F}_\theta^{(t)}$, so one forward pass computes all $t$ prefix predictions; (b) the partial compositions $\mathcal{H}^{(\ell)}$ and $\widetilde{\mathcal{H}}^{(\ell)}$ of Section 3.1 are also prefix-consistent, so appending $x_{t+1}$ leaves the residual states $h_s^{(\ell)}$ and $\tilde{h}_s^{(\ell)}$ at positions $1, \dots, t$ unchanged in exact arithmetic, enabling `KV` caching (Section 4.3); and (c) every differentiable map in the chain is causal with a block lower-triangular Jacobian, so backpropagated gradients at position $s$ collect terms only from positions $r \ge s$.

::: comment Comment (Sufficiency vs. Necessity and Bidirectional Networks)
For a single family $\mathcal{G}$, the identity $\mathcal{G}^{(t)}(x) = (f(x_{1:1}), \dots, f(x_{1:t}))$ across all $t$ is equivalent to prefix consistency; for a composition, prefix consistency of every layer is sufficient (Proposition 1) but not necessary (for instance, a bidirectional layer followed by a constant layer still has a prefix-consistent composite). Without layerwise prefix consistency, however, the conclusion generally fails: in a bidirectional network, $f_\theta(x) := \pi_t\, \mathcal{G}_\theta^{(t)}(x)$ and $\mathcal{F}_\theta^{(t)}(x) := (f_\theta(x_{1:1}), \dots, f_\theta(x_{1:t}))$ remain well-defined, but $\pi_r\, \mathcal{G}_\theta^{(t)}(x)$ at $r < t$ depends on $x_{r+1:t}$, so $\mathcal{G}_\theta^{(t)} \neq \mathcal{F}_\theta^{(t)}$ and obtaining all $t$ prefix predictions requires $t$ separate runs.
:::

**Encoder–decoder, causal decoder-only, and prefix-LM.** Three Transformer families are in use. An *encoder–decoder* (Vaswani et al., 2017) encodes the source bidirectionally and decodes causally with cross-attention into the encoder output. A *causal decoder-only* model (Liu et al., 2018; Radford et al., 2018) drops the encoder and cross-attention, applying one causal mask across the concatenated prompt $(x_1, \dots, x_{t_0})$ and reply $(x_{t_0+1}, \dots, x_t)$. A *non-causal* (*prefix-LM*) decoder-only model lets prompt positions attend bidirectionally within the prompt while keeping reply positions causal (Raffel et al., 2020; Wang et al., 2022). `Qwen2.5` is causal decoder-only.

Dropping the encoder shares one parameter set between prompt and reply; applying a causal mask across the entire stream gives pretraining supervision at every position (supervised fine-tuning usually masks the prompt) and keeps the hypothesis of Proposition 1 satisfied across the whole stream, so the `KV` cache remains valid across multi-turn appends. The trade-off is that prompt positions $r < t_0$ lack right context $x_{r+1:t_0}$, so position $t_0$ reads the prompt only through left-context encodings; how much this costs downstream is an empirical question (Wang et al., 2022).

---

## 3. Shared Vector Space $\R^d$, the Residual Stream, and Input/Output Maps

### 3.1 Component Maps $h_r^{(\ell)}(x)$, the Residual Stream, and Why a Single Position Is Not a Complete State

In a generic feedforward network $\R^{n_0} \to \R^{n_1} \to \cdots \to \R^{n_L}$, there is no natural identification between distinct layers, so adding or comparing vectors from layers $\ell_1 \neq \ell_2$ has no intrinsic meaning.

A Pre-Norm Transformer instead fixes one shared ambient vector space $\R^d$ across all $L$ layers ($d = 1536$ and $L = 28$ in `Qwen2.5-1.5B-Instruct`, indexed by $\ell \in \{0, \dots, L - 1\}$). For each sequence length $t \in \{1, \dots, T_{\max}\}$, define the network map $\mathcal{G}_\theta^{(t)} : \mathcal{V}^t \to (\Delta^{|\mathcal{V}| - 1})^t$ as the composition

$$
\mathcal{V}^t \xrightarrow{\;\mathcal{E} = e^{\times t}\;} (\R^d)^t \xrightarrow{\;F_0\;} (\R^d)^t \xrightarrow{\;F_1\;} \cdots \xrightarrow{\;F_{L-1}\;} (\R^d)^t \xrightarrow{\;\mathrm{Readout} = \psi_{\mathrm{out}}^{\times t}\;} \big(\Delta^{|\mathcal{V}| - 1}\big)^t,
$$

where $\mathcal{E} = e^{\times t}$ and $\mathrm{Readout} = \psi_{\mathrm{out}}^{\times t}$ are $t$-fold Cartesian powers, and each layer $F_\ell = \Psi_{\ell, \mathrm{MLP}} \circ \Phi_{\ell, \mathrm{Attn}} : (\R^d)^t \to (\R^d)^t$ is the composition of a causal (non-product) attention map $\Phi_{\ell, \mathrm{Attn}} = \mathrm{Id}_{(\R^d)^t} + \Delta_{\mathrm{Attn}}^{(\ell)}$ followed by a Cartesian-power MLP map $\Psi_{\ell, \mathrm{MLP}} = \big(\mathrm{Id}_{\R^d} + \Delta_{\mathrm{MLP}}^{(\ell)}\big)^{\times t}$. Thus the attention maps $\Phi_{\ell, \mathrm{Attn}}$ ($\ell = 0, \dots, L - 1$) are the only non-product maps in the chain; every other block applies a single vector map independently to each of the $t$ coordinates of $(\R^d)^t$. Each map in this chain is a family indexed by $t$, which we suppress from the notation: $\mathcal{G}_\theta$ is a composition of $2L + 2$ such families ($\mathcal{E}$, then $\Phi_{\ell, \mathrm{Attn}}$ and $\Psi_{\ell, \mathrm{MLP}}$ for $\ell = 0, \dots, L - 1$, then $\mathrm{Readout}$), and the partial compositions $\mathcal{H}^{(\ell)}$ and $\widetilde{\mathcal{H}}^{(\ell)}$ defined below are initial segments of it.

![Block diagram of Qwen2.5-1.5B global chain and single-layer additive residual branches](../assets/figures/fig0_decoder_only_architecture.svg "Figure 0: Single-run network map $\mathcal{G}_\theta^{(t)}$ of `Qwen2.5-1.5B-Instruct` ($d = 1536$, $L = 28$) and the single-layer residual update $F_\ell = \Psi_{\ell, \mathrm{MLP}} \circ \Phi_{\ell, \mathrm{Attn}}$, showing the $1 + 2L = 57$ matrices ($W_E$, $W_O^{(\ell)}$, $W_{\mathrm{down}}^{(\ell)}$) that write additively into $\R^{1536}$.")

To name every intermediate state, define for each $\ell \in \{0, \dots, L\}$ the partial composite map

$$
\mathcal{H}^{(\ell)} := F_{\ell - 1} \circ \cdots \circ F_0 \circ \mathcal{E} : \mathcal{V}^t \longrightarrow (\R^d)^t \qquad \big(\text{with } \mathcal{H}^{(0)} := \mathcal{E} = e^{\times t}\big),
$$

and for $\ell \in \{0, \dots, L - 1\}$ the mid-layer (post-attention) composite map $\widetilde{\mathcal{H}}^{(\ell)} := \Phi_{\ell, \mathrm{Attn}} \circ \mathcal{H}^{(\ell)} : \mathcal{V}^t \to (\R^d)^t$. On an input $x = (x_1, \dots, x_t) \in \mathcal{V}^t$, we write $H^{(\ell)}(x) := \mathcal{H}^{(\ell)}(x) \in (\R^d)^t$ and $\widetilde{H}^{(\ell)}(x) := \widetilde{\mathcal{H}}^{(\ell)}(x) \in (\R^d)^t$, and project onto position $r \in \{1, \dots, t\}$ via $\pi_r : (\R^d)^t \to \R^d$:

$$
h_r^{(\ell)}(x) := \big(\pi_r \circ \mathcal{H}^{(\ell)}\big)(x) \in \R^d, \qquad
\tilde{h}_r^{(\ell)}(x) := \big(\pi_r \circ \widetilde{\mathcal{H}}^{(\ell)}\big)(x) \in \R^d,
$$

so $H^{(\ell)}(x) = \big(h_1^{(\ell)}(x), \dots, h_t^{(\ell)}(x)\big)$. (When $x$ is fixed, we abbreviate $h_r^{(\ell)}(x)$ and $\tilde{h}_r^{(\ell)}(x)$ by $h_r^{(\ell)}$ and $\tilde{h}_r^{(\ell)}$. In mechanistic interpretability, $h_r^{(\ell)}$ and $\tilde{h}_r^{(\ell)}$ are called `resid_pre` and `resid_mid`. In HuggingFace `transformers`, `output_hidden_states` returns the tuple of sequence states, except that its final entry `hidden_states[-1]` already includes the final `RMSNorm`, corresponding to $N_{\gamma_{\mathrm{final}}}^{\times t}\!\big(H^{(L)}(x)\big)$ rather than raw $H^{(L)}(x)$.)
<!-- VERIFY V3: Confirmed in local transformers 5.27.1 Qwen2Model.forward: hidden_states = self.norm(hidden_states) runs before the final hidden state is captured, so hidden_states[-1] equals N_{\gamma_final}(H^(L)); verify if an older transformers version is targeted. -->

At position $r \in \{1, \dots, t\}$, layer $\ell$ acts by two successive vector additions in $\R^d$:

$$
\tilde{h}_r^{(\ell)}(x) = h_r^{(\ell)}(x) + \Delta_{\mathrm{Attn}, r}^{(\ell)}\!\Big(h_1^{(\ell)}(x), \dots, h_r^{(\ell)}(x)\Big), \qquad
h_r^{(\ell + 1)}(x) = \tilde{h}_r^{(\ell)}(x) + \Delta_{\mathrm{MLP}}^{(\ell)}\!\Big(\tilde{h}_r^{(\ell)}(x)\Big).
$$

Here $\R^d$ (or $(\R^d)^t$ sequence-wide) is the fixed ambient Euclidean space, whereas the **residual stream** is the discrete additive state trajectory $\big(H^{(0)}(x),\, \widetilde{H}^{(0)}(x),\, H^{(1)}(x),\, \dots,\, H^{(L)}(x)\big)$ evolving in $(\R^d)^t$. On the full product space $(\R^d)^t$, $H^{(\ell)}(x)$ is a complete state: $H^{(L)}(x) = (F_{L-1} \circ \cdots \circ F_{\ell_0})\big(H^{(\ell_0)}(x)\big)$ for any $0 \le \ell_0 \le L$ (because each layer $F_\ell$ has distinct weights, this is a non-autonomous, layer-dependent discrete dynamical system). By contrast, a single position component is not a complete state: $h_t^{(L)}(x) \in \R^d$ is not determined by $h_t^{(\ell_0)}(x)$ alone for $\ell_0 < L$, because at every subsequent layer $\ell \ge \ell_0$ the attention increment $\Delta_{\mathrm{Attn}, t}^{(\ell)}$ reads all prefix components $h_1^{(\ell)}(x), \dots, h_t^{(\ell)}(x)$.

Because the identity skip path $\mathrm{Id}_{\R^d}$ preserves one coordinate system across all $L$ layers, vectors $h_r^{(\ell_1)}(x), h_r^{(\ell_2)}(x) \in \R^d$ from different layers $\ell_1 \neq \ell_2$ lie in the same inner-product space, so $\cos\big(h_r^{(\ell_1)}(x), h_r^{(\ell_2)}(x)\big)$ is algebraically well-defined (though whether high cross-layer cosine alignment reflects shared semantic features remains an empirical question). Likewise, a vector written into a subspace $\mathcal{U} \subset \R^d$ at layer $\ell_1$ and position $s$ persists as an additive summand in $h_s^{(\ell_2)}(x)$ for $\ell_2 > \ell_1$, with the caveats that intermediate writers in layers $\ell_1 < j < \ell_2$ may also write into $\mathcal{U}$ (reinforcing or canceling it) and any reader at layer $\ell_2$ observes the sum only after `RMSNorm` rescaling. Finally, if the image of every additive writer ($W_E^\top$, $W_O^{(\ell)}$, $W_{\mathrm{down}}^{(\ell)}$) is contained in a linear subspace $\mathcal{U} \subset \R^d$, closure of $\mathcal{U}$ under addition confines $H^{(\ell)}(x) \in \mathcal{U}^t$ across all layers and inputs.

::: note Historical Remark (How All Layers Came to Be Viewed as Sharing One Vector Space)
Viewing all layers as reading from and writing to a single shared vector space $\R^d$ developed across four stages:

1. *Additive identity skip connections (2015–2018)*: He et al. (*ResNet*, 2016a; 2016b) replaced plain layer compositions $h^{(\ell+1)} = \mathrm{act}\big(W^{(\ell)} h^{(\ell)}\big)$ with additive perturbations of the identity, $h^{(\ell+1)} = h^{(\ell)} + \Delta_\ell(h^{(\ell)})$, to address the *degradation problem* (deeper plain networks converging to higher *training* error, which He et al. argued is not caused by vanishing gradients). Veit, Wilber, and Belongie (2016) expanded the unrolled recursion as an ensemble-like sum over paths, while E (2017) and Chen et al. (2018) interpreted equal-width residual blocks as forward Euler steps on a single phase space.
2. *From Post-Norm to Pre-Norm Transformers (2016–2020)*: Building on the pre-activation residual block of He et al. (2016b), later Transformer designs modified the Post-LayerNorm update $h^{(\ell+1)} = \mathrm{LN}\big(h^{(\ell)} + \Delta_\ell(h^{(\ell)})\big)$ of Vaswani et al. (2017), which applied a nonlinear rescaling along the main path at every layer. Moving normalization inside each residual branch, $h^{(\ell+1)} = h^{(\ell)} + \Delta_\ell\big(\mathrm{Norm}(h^{(\ell)})\big)$, as adopted and analyzed in Baevski & Auli (2019), Wang et al. (2019), `GPT-2` (Radford et al., 2019), and Xiong et al. (2020), made the skip path an identity map $\mathrm{Id}_{(\R^d)^t}$ from layer $0$ to layer $L$. <!-- VERIFY V6: Check full bibliographic details for Wang et al. (ACL 2019) and Xiong et al. (ICML 2020) in References. -->
3. *Intermediate vocabulary lenses (2020–2023)*: `nostalgebraist` (2020) applied the final layer normalization and unembedding matrix ($\psi_{\mathrm{out}}$ without `Softmax`) to intermediate `GPT-2` states $h_r^{(\ell)}(x)$ ($\ell < L$), suggesting that representations evolve incrementally toward the readout basis, although raw logit-lens projections are often biased or unreliable in early layers and motivated learned per-layer affine probes in the Tuned Lens (Belrose et al., 2023). <!-- VERIFY V1: Confirm against nostalgebraist (2020) original post that ln_f was applied prior to W_U in the baseline logit lens definition. -->
4. *Circuit formulation (2021)*: Elhage et al. (2021) popularized the term **residual stream** and modeled attention heads ($W_O^{(\ell, a)}$) and MLPs ($W_{\mathrm{down}}^{(\ell)}$) as low-rank operators reading from and writing into a common $\R^d$, analyzing cross-layer matrix products such as $W_K^{(\ell_2)} W_O^{(\ell_1)}$. <!-- VERIFY V2: Confirm whether Elhage et al. (2021) coined "residual stream" or popularized earlier internal usage. -->
:::

### 3.2 Embedding, RMSNorm, and Readout

**Token Embedding ($\mathcal{E} = e^{\times t} : \mathcal{V}^t \to (\R^d)^t$).** The embedding table $W_E \in \R^{|\mathcal{V}| \times d}$ defines single-token row lookup $e : \mathcal{V} \to \R^d$, $e(k) := (W_{E, k, \cdot})^\top \in \R^d$. Applying $e^{\times t}$ initializes layer $0$:

$$
H^{(0)}(x) = \mathcal{E}(x_1, \dots, x_t) = \big(e(x_1), \dots, e(x_t)\big) \in (\R^d)^t, \qquad h_r^{(0)}(x) = e(x_r).
$$

**RMSNorm.** Before any residual vector $h \in \R^d$ enters an attention block, an MLP block, or the final unembedding matrix, it passes through root-mean-square normalization $N_\gamma : \R^d \to \R^d$ parameterized by a gain vector $\gamma = (\gamma_1, \dots, \gamma_d)^\top \in \R^d$ and $\varepsilon > 0$ ($\varepsilon = 10^{-6}$ in `Qwen2.5`):

$$
N_\gamma(h) := \frac{1}{\sqrt{\frac{1}{d}\norm{h}_2^2 + \varepsilon}} \, (\gamma \odot h) = \operatorname{diag}(\gamma)\,\frac{\sqrt{d}\, h}{\sqrt{\norm{h}_2^2 + d\varepsilon}}.
$$

Projecting onto the unit sphere $S^{d-1}$ would give vectors $v$ with $\sum_{i=1}^d v_i^2 = 1$ and typical coordinates $|v_i| \sim 1 / \sqrt{d} \approx 0.0255$ at $d = 1536$; dividing by $\sqrt{\frac{1}{d}\norm{h}_2^2}$ instead projects $\R^d \setminus \{0\}$ radially onto the sphere $\sqrt{d}\, S^{d-1}$ of radius $\sqrt{d} \approx 39.19$, keeping the mean squared coordinate near $1$ prior to $\gamma$. Adding $\varepsilon = 10^{-6}$ removes the singularity at $h = 0$ so that $N_\gamma \in C^\infty(\R^d, \R^d)$ everywhere. Finally, at inference time $N_\gamma(h)$ is followed by a linear map $W$, so $W \operatorname{diag}(\gamma)$ could be absorbed into the columns of an unconstrained matrix $W$ (with the caveat that under tied embeddings $W_U = W_E$, absorbing $\gamma_{\mathrm{final}}$ into $W_U$ would break weight tying with $W_E$). During training, $\gamma_i$ updates an entire coordinate axis at once, and in many training recipes normalization gains are excluded from Frobenius weight decay.
<!-- VERIFY V5: Qwen2.5 pretraining weight-decay exclusions for RMSNorm gains are not publicly specified in config.json; phrased as common training practice. -->

**Output Readout / Unembedding ($\mathrm{Readout} = \psi_{\mathrm{out}}^{\times t} : (\R^d)^t \to (\Delta^{|\mathcal{V}| - 1})^t$).** Whereas token embedding maps discrete token IDs in $\mathcal{V}$ *into* $\R^d$, the final stage of the network reverses direction: at each position $r \in \{1, \dots, t\}$, it converts the layer-$L$ residual vector $h_r^{(L)}(x) \in \R^d$ back into a probability distribution over $\mathcal{V}$ (hence the terms **unembedding** and **readout**). Sequence-wide, $\mathrm{Readout} = \psi_{\mathrm{out}}^{\times t}$ applies the single-vector map

$$
\psi_{\mathrm{out}} := \mathrm{Softmax} \circ W_U \circ N_{\gamma_{\mathrm{final}}} : \R^d \longrightarrow \Delta^{|\mathcal{V}| - 1}
$$

independently at each position $r$ in three steps:

**Step 1: Final `RMSNorm` (stabilizing vector scale after $L$ additions).** Because $h_r^{(L)}(x)$ accumulates $L = 28$ layers of residual additions, its norm can grow large and vary across prompts; normalizing first produces a scale-controlled vector

$$
\bar{h}_r(x) := N_{\gamma_{\mathrm{final}}}\!\big(h_r^{(L)}(x)\big) \in \R^d.
$$

**Step 2: Inner-product scoring against vocabulary vectors (`logits` and weight tying).** Next, multiply $\bar{h}_r(x)$ by the **unembedding matrix** $W_U \in \R^{|\mathcal{V}| \times d}$ to form a real score vector $z_r := W_U \bar{h}_r(x) \in \R^{|\mathcal{V}|}$ (called **logits**). Denoting the $k$-th row transposed of $W_U$ by $w_{U, k} := (W_{U, k, \cdot})^\top \in \R^d$ (the output representation vector of candidate token $k \in \mathcal{V}$), the $k$-th score is the Euclidean inner product

$$
z_{r, k} = \ip{w_{U, k}}{\bar{h}_r(x)} \in \R,
$$

measuring how strongly $\bar{h}_r(x)$ aligns with token $k$. Because a $151{,}936 \times 1536$ table contains $233{,}373{,}696$ entries (roughly $15\%$ of the `1.5B` parameter budget), `Qwen2.5-1.5B-Instruct` sets `tie_word_embeddings = True` so that $W_U = W_E$: each token $k$ reuses the same vector $w_{U, k} = e(k) \in \R^d$ for input lookup and output scoring (larger checkpoints such as `Qwen2.5-7B` untie $W_U \neq W_E$).

**Step 3: `Softmax` (turning arbitrary real scores into probabilities).** The scores $z_{r, k} \in \R$ take both positive and negative values and do not sum to $1$. Applying $\exp(\cdot)$ coordinate-wise makes every coordinate strictly positive while preserving order ($z_{r, k_1} > z_{r, k_2} \iff \exp(z_{r, k_1}) > \exp(z_{r, k_2})$), and dividing by the total sum maps $z_r$ into the open simplex $\Delta^{|\mathcal{V}| - 1}$:

$$
(p_r)_k = \mathrm{Softmax}(z_r)_k := \frac{\exp(z_{r, k})}{\sum_{k' \in \mathcal{V}} \exp(z_{r, k'})} \in (0, 1) \qquad (k \in \mathcal{V}).
$$

(The name `Softmax` reflects that when $z_r$ has a unique maximizer $k^\star = \arg\max_k z_{r, k}$, rescaling $z_r$ by $\beta \to +\infty$ concentrates $\mathrm{Softmax}(\beta z_r)$ onto the one-hot vertex $\mathbf{e}_{k^\star}$, smoothly approximating the indicator of the maximum.)

At the last position $r = t$, this readout is the definition of $f_\theta$ from Section 1: $f_\theta(x) = \pi_t\, \mathcal{G}_\theta^{(t)}(x) = \psi_{\mathrm{out}}\!\big(h_t^{(L)}(x)\big)$. At any earlier position $r < t$, Proposition 1 gives $\psi_{\mathrm{out}}\!\big(h_r^{(L)}(x)\big) = f_\theta(x_{1:r})$.

---

## 4. Attention Heads: Grouped-Query Attention, RoPE, and QK/OV Decomposition

The attention maps $\Phi_{\ell, \mathrm{Attn}} : (\R^d)^t \to (\R^d)^t$ ($\ell = 0, \dots, L - 1$) are the only non-product maps in the network, coupling sequence positions $1 \le s \le r$. Fix layer $\ell \in \{0, \dots, L - 1\}$, an input $x \in \mathcal{V}^t$, and write $y_s^{(\ell)} := N_{\gamma_{\ell, \mathrm{attn}}}\!\big(h_s^{(\ell)}(x)\big) \in \R^d$ for the normalized residual vector at position $s \in \{1, \dots, t\}$.

### 4.1 Multi-Head and Grouped-Query Subspace Splitting

Let $n_q \in \Z_{\ge 1}$ be the number of **query heads** and $d_k \in \Z_{\ge 1}$ the per-head dimension. In general Transformer architectures $d_k$ need not equal $d / n_q$, though in `Qwen2.5-1.5B-Instruct` we have $n_q = 12$ and $d_k = 128 = d / n_q$, so $n_q d_k = 1536 = d$. Under **Grouped-Query Attention (GQA)** (Ainslie et al., 2023), the $n_q$ query heads are partitioned into $n_{kv}$ equal groups ($n_{kv}$ dividing $n_q$) that share key and value projections, indexed by

$$
g : \{0, \dots, n_q - 1\} \longrightarrow \{0, \dots, n_{kv} - 1\}, \qquad g(a) := \left\lfloor \frac{a \, n_{kv}}{n_q} \right\rfloor.
$$

In `Qwen2.5-1.5B-Instruct`, $n_{kv} = 2$, so $g(a) = \lfloor a / 6 \rfloor$ pairs heads $\{0,\dots,5\}$ with group $0$ and $\{6,\dots,11\}$ with group $1$; standard Multi-Head Attention (MHA) is the special case $n_{kv} = n_q$, where $g(a) = a$.

For each query head $a \in \{0, \dots, n_q - 1\}$ and group $g(a)$, affine maps from $\R^d$ to $\R^{d_k}$ produce query, key, and value vectors at each position $s \in \{1, \dots, t\}$:

$$
\begin{aligned}
q_s^{(\ell, a)} &:= W_Q^{(\ell, a)} y_s^{(\ell)} + b_Q^{(\ell, a)} \in \R^{d_k}, \qquad && W_Q^{(\ell, a)} \in \R^{d_k \times d},\; b_Q^{(\ell, a)} \in \R^{d_k}, \\
k_s^{(\ell, g(a))} &:= W_K^{(\ell, g(a))} y_s^{(\ell)} + b_K^{(\ell, g(a))} \in \R^{d_k}, \qquad && W_K^{(\ell, g(a))} \in \R^{d_k \times d},\; b_K^{(\ell, g(a))} \in \R^{d_k}, \\
v_s^{(\ell, g(a))} &:= W_V^{(\ell, g(a))} y_s^{(\ell)} + b_V^{(\ell, g(a))} \in \R^{d_k}, \qquad && W_V^{(\ell, g(a))} \in \R^{d_k \times d},\; b_V^{(\ell, g(a))} \in \R^{d_k}.
\end{aligned}
$$

### 4.2 Rotary Position Embedding (RoPE) as an Orthogonal Group Homomorphism

Without any positional encoding, the first attention layer's output at position $r$ would be invariant under permutations of the preceding tokens $x_1, \dots, x_{r-1}$, since at $\ell = 0$ it depends on the prefix only through the multiset $\big\{\big(k_s^{(0, g(a))}, v_s^{(0, g(a))}\big)\big\}_{1 \le s \le r}$ with $q_r^{(0, a)}$ fixed by $x_r$. Deeper causal layers break this permutation symmetry on their own because earlier positions aggregate over different prefix lengths, which allows decoder-only models without positional encodings to learn positional information implicitly (Haviv et al., 2022). Following Su et al. (2024), `Qwen2.5` supplies relative position through a group homomorphism from the additive integers into the orthogonal group,

$$
\rho : (\Z, +) \longrightarrow SO(2)^{d_k / 2} \subset O(d_k).
$$

To match HuggingFace's `rotate_half` indexing on $\R^{d_k}$ ($d_k = 128$ even), we index the standard basis of $\R^{d_k}$ from $0$ as $\{\mathbf{e}_0, \dots, \mathbf{e}_{d_k - 1}\}$ and let $j \in \{0, \dots, d_k / 2 - 1\}$ index the $d_k / 2 = 64$ mutually orthogonal $2$-planes $\bigoplus_{j=0}^{d_k/2 - 1} \spanv\{\mathbf{e}_j, \mathbf{e}_{j + d_k/2}\}$ under half-split coordinate pairing. With RoPE base $10^6$ and angular frequencies $\omega_j := 10^{-6 \cdot (2j / d_k)}$ for $j \in \{0, \dots, 63\}$, the operator $\rho(n) \in O(d_k)$ ($n \in \Z$) acts on the $j$-th $2$-plane by rotation through angle $n \omega_j$:

$$
\rho(n)\, \mathbf{e}_j = \cos(n\omega_j)\, \mathbf{e}_j + \sin(n\omega_j)\, \mathbf{e}_{j + d_k/2}, \qquad
\rho(n)\, \mathbf{e}_{j + d_k/2} = -\sin(n\omega_j)\, \mathbf{e}_j + \cos(n\omega_j)\, \mathbf{e}_{j + d_k/2}.
$$

Because $\rho$ is a homomorphism into $O(d_k)$, $\rho(r)^\top = \rho(r)^{-1} = \rho(-r)$ and $\rho(r)^\top \rho(s) = \rho(s - r)$. Rotating $q_r^{(\ell, a)}$ by $\rho(r)$ and $k_s^{(\ell, g(a))}$ by $\rho(s)$ yields an attention score depending on position only through the relative offset $s - r \le 0$:

$$
S_{r, s}^{(\ell, a)} := \frac{1}{\sqrt{d_k}} \ip{\rho(r)\, q_r^{(\ell, a)}}{\rho(s)\, k_s^{(\ell, g(a))}} = \frac{1}{\sqrt{d_k}} \ip{q_r^{(\ell, a)}}{\rho(s - r)\, k_s^{(\ell, g(a))}} \in \R \qquad (1 \le s \le r).
$$

### 4.3 Causal Attention Weights and the Per-Head Decomposition

For each query position $r \in \{1, \dots, t\}$, restricting source indices to $1 \le s \le r$ (the **causal mask**, implemented in code by setting $S_{r, s}^{(\ell, a)} = -\infty$ for $s > r$) and applying $\mathrm{Softmax}$ produces a weight vector $\alpha_{r, \cdot}^{(\ell, a)} \in \Delta^{r - 1}$ over the prefix:

$$
\alpha_{r, s}^{(\ell, a)} := \frac{\exp\!\big(S_{r, s}^{(\ell, a)}\big)}{\sum_{s'=1}^{r} \exp\!\big(S_{r, s'}^{(\ell, a)}\big)} \in (0, 1], \qquad \sum_{s=1}^{r} \alpha_{r, s}^{(\ell, a)} = 1.
$$

(Setting $\alpha_{r, s}^{(\ell, a)} := 0$ for $s > r$ forms a lower-triangular row-stochastic matrix $\alpha^{(\ell, a)} \in \R^{t \times t}$ whose dimensions grow with $t$ while all parameter matrices keep fixed dimensions.) Head $a$ then forms the convex combination

$$
o_r^{(\ell, a)} := \sum_{s=1}^{r} \alpha_{r, s}^{(\ell, a)} v_s^{(\ell, g(a))} \in \R^{d_k}.
$$

In code, $(o_r^{(\ell, 0)}, \dots, o_r^{(\ell, n_q - 1)})$ are concatenated in $\bigoplus_{a=0}^{n_q - 1} \R^{d_k} \cong \R^d$ and multiplied by $W_O^{(\ell)} \in \R^{d \times (n_q d_k)}$ (which is $1536 \times 1536$ with no bias in `Qwen2.5-1.5B-Instruct`). Partitioning $W_O^{(\ell)}$ into $n_q$ column blocks of width $d_k$,

$$
W_O^{(\ell)} = \begin{bmatrix} W_O^{(\ell, 0)} & W_O^{(\ell, 1)} & \cdots & W_O^{(\ell, n_q - 1)} \end{bmatrix}, \qquad W_O^{(\ell, a)} \in \R^{d \times d_k},
$$

rewrites the concatenation and projection as a sum of $n_q$ per-head terms in $\R^d$:

::: summary Summary (Per-Head Additive Decomposition and QK/OV Bias Separation)
At layer $\ell$ and position $r$, the attention increment decomposes into $n_q$ parallel head contributions that do not interact within layer $\ell$:
$$
\Delta_{\mathrm{Attn}, r}^{(\ell)}\!\big(h_1^{(\ell)}, \dots, h_r^{(\ell)}\big) = \sum_{a=0}^{n_q - 1} \Delta h_r^{(\ell, a)}, \qquad \Delta h_r^{(\ell, a)} := W_O^{(\ell, a)} o_r^{(\ell, a)} \in \R^d.
$$
Expanding $v_s^{(\ell, g(a))} = W_V^{(\ell, g(a))} y_s^{(\ell)} + b_V^{(\ell, g(a))}$ and using $\sum_{s=1}^{r} \alpha_{r, s}^{(\ell, a)} = 1$ separates each head's output into an input-independent vector $c^{(\ell, a)} \in \R^d$ plus a convex combination of rank-$\le d_k$ linear transports:
$$
\Delta h_r^{(\ell, a)} = \underbrace{W_O^{(\ell, a)} b_V^{(\ell, g(a))}}_{c^{(\ell, a)} \in \R^d} + \sum_{s=1}^{r} \alpha_{r, s}^{(\ell, a)} \underbrace{\Big(W_O^{(\ell, a)} W_V^{(\ell, g(a))}\Big)}_{M_{\mathrm{OV}}^{(\ell, a)} \in \R^{d \times d}} y_s^{(\ell)}, \qquad \rank\!\big(M_{\mathrm{OV}}^{(\ell, a)}\big) \le d_k.
$$
:::

**Verification of Proposition 1 for `Qwen2.5-1.5B-Instruct`.** For $r \le t$, the $r$-th output of $\Phi_{\ell, \mathrm{Attn}}$ is

$$
\mathrm{attn}_r^{(\ell)}\!\big(h_1^{(\ell)}, \dots, h_r^{(\ell)}\big) := h_r^{(\ell)} + \sum_{a=0}^{n_q - 1} W_O^{(\ell, a)} \sum_{s=1}^{r} \alpha_{r, s}^{(\ell, a)}\, v_s^{(\ell, g(a))},
$$

where $y_s^{(\ell)}$, $q_r^{(\ell, a)}$, $k_s^{(\ell, g(a))}$, $v_s^{(\ell, g(a))}$, $S_{r, s}^{(\ell, a)}$, and $\alpha_{r, s}^{(\ell, a)}$ ($1 \le s \le r$) depend only on $h_1^{(\ell)}, \dots, h_r^{(\ell)}$ and the prefix indices $r, s$ (via $\rho(r)$ and $\rho(s)$). Because $\mathrm{attn}_r^{(\ell)}$ does not involve the total length $t$, the criterion of Section 2.2 (with $g_r := \mathrm{attn}_r^{(\ell)}$) shows that $(\Phi_{\ell, \mathrm{Attn}}^{(t)})_{1 \le t \le T_{\max}}$ is prefix-consistent. Since $\mathcal{E} = e^{\times t}$, each MLP half-step $\Psi_{\ell, \mathrm{MLP}} = (\mathrm{Id}_{\R^d} + \Delta_{\mathrm{MLP}}^{(\ell)})^{\times t}$ (Section 5.1), and $\mathrm{Readout} = \psi_{\mathrm{out}}^{\times t}$ are $t$-independent Cartesian powers, every map in the chain of Section 3.1 is prefix-consistent, and Proposition 1 gives $\mathcal{G}_\theta^{(t)} = \mathcal{F}_\theta^{(t)}$ as well as $h_s^{(\ell)}(x \cdot x_{t+1}) = h_s^{(\ell)}(x)$ for all $1 \le s \le t$.

This block decomposition and prefix consistency yield three practical properties of multi-head causal attention:
1. *Separation of QK addressing and OV transport*: The parameters $\big(W_Q^{(\ell, a)}, b_Q^{(\ell, a)}, W_K^{(\ell, g(a))}, b_K^{(\ell, g(a))}\big)$ and $\rho$ determine *where* head $a$ attends via $\alpha_{r, s}^{(\ell, a)} \in (0, 1]$, whereas $M_{\mathrm{OV}}^{(\ell, a)} = W_O^{(\ell, a)} W_V^{(\ell, g(a))}$ determines *which subspace of $\R^d$* is read from $y_s^{(\ell)}$ and written into position $r$. Left-multiplying one block $W_O^{(\ell, a)} \leftarrow P W_O^{(\ell, a)}$ alters head $a$'s contribution while leaving every sibling head $a' \neq a$ (even in the same GQA group $g(a') = g(a)$) unchanged.
2. *Why multiple heads help*: Splitting width $d$ across $n_q = 12$ heads of dimension $d_k = 128$ uses the same parameter budget as one $d$-dimensional head ($4d^2$ in MHA, and less in GQA) while providing $n_q$ distinct simplex distributions $\big(\alpha_{r, \cdot}^{(\ell, 0)}, \dots, \alpha_{r, \cdot}^{(\ell, n_q - 1)}\big) \in (\Delta^{r - 1})^{n_q}$ and $n_q$ separate operators $M_{\mathrm{OV}}^{(\ell, a)}$. A single head applies one shared $M_{\mathrm{OV}}$ weighted by one distribution $\alpha_{r, \cdot}$ across all sources, so attending to two positions $s_1 \neq s_2$ forms $\alpha_{r, s_1} M_{\mathrm{OV}} y_{s_1} + \alpha_{r, s_2} M_{\mathrm{OV}} y_{s_2}$ rather than routing $y_{s_1}$ and $y_{s_2}$ into separately controlled subspaces. Multiple heads thus provide a useful inductive bias for parallel subspace routing, although in trained models many individual heads can be pruned with limited degradation (Michel et al., 2019).
3. *Prefix consistency and `KV` caching*: Because $h_s^{(\ell)}(x \cdot x_{t+1}) = h_s^{(\ell)}(x)$ for every $1 \le s \le t$ and every layer $\ell$ by Proposition 1, appending a newly generated token $x_{t+1}$ leaves $y_s^{(\ell)}$, the rotated key $\rho(s) k_s^{(\ell, g(a))}$, and the value $v_s^{(\ell, g(a))}$ at old positions unchanged in exact arithmetic. During generation, an inference engine stores those past keys and values in memory (the **KV cache**) and evaluates only the new query at $r = t + 1$ against the cached positions $1 \le s \le t$ together with the new key and value at $s = t + 1$ (with GQA shrinking cache memory by a factor of $n_q / n_{kv} = 6$). In finite-precision floating-point arithmetic, prefill matrix–matrix kernels and incremental decode kernels associate sums in different orders, so cached decoding and full-sequence recomputation typically differ slightly at rounding scale.

---

## 5. Position-Wise Gated MLP (SwiGLU), the $1 + 2L$ Residual Writers, and Weight Space $\Theta$

### 5.1 Position-Wise Gated MLP (SwiGLU)

After attention produces $\tilde{h}_r^{(\ell)}(x) = h_r^{(\ell)}(x) + \sum_{a=0}^{n_q - 1} \Delta h_r^{(\ell, a)}(x) \in \R^d$, the MLP half-step $\Psi_{\ell, \mathrm{MLP}} = \big(\mathrm{Id}_{\R^d} + \Delta_{\mathrm{MLP}}^{(\ell)}\big)^{\times t} : (\R^d)^t \to (\R^d)^t$ applies the same single-vector map $\Delta_{\mathrm{MLP}}^{(\ell)} : \R^d \to \R^d$ to each position $r \in \{1, \dots, t\}$. Let $d_{\mathrm{ff}} \in \Z_{\ge 1}$ denote the intermediate width ($d_{\mathrm{ff}} = 8960$ in `Qwen2.5-1.5B-Instruct`, accounting for roughly $75\%$ of all parameters). Writing $u_r^{(\ell)} := N_{\gamma_{\ell, \mathrm{mlp}}}\!\big(\tilde{h}_r^{(\ell)}(x)\big) \in \R^d$, the bias-free `SwiGLU` MLP (Shazeer, 2020) computes three stages:

**Stage 1: Dual Linear Expansion ($\R^d \to \R^{d_{\mathrm{ff}}} \times \R^{d_{\mathrm{ff}}}$).** Two matrices $W_{\mathrm{gate}}^{(\ell)}, W_{\mathrm{up}}^{(\ell)} \in \R^{d_{\mathrm{ff}} \times d}$ map $u_r^{(\ell)}$ to $W_{\mathrm{gate}}^{(\ell)} u_r^{(\ell)}$ and $W_{\mathrm{up}}^{(\ell)} u_r^{(\ell)}$.

**Stage 2: Coordinate-Wise Gating ($\R^{d_{\mathrm{ff}}} \times \R^{d_{\mathrm{ff}}} \to \R^{d_{\mathrm{ff}}}$).** Define $\mathrm{SiLU} : \R \to \R$ by $\mathrm{SiLU}(z) := \frac{z}{1 + \exp(-z)}$ (applied coordinate-wise on $\R^{d_{\mathrm{ff}}}$) and take the Hadamard product:

$$
m_r^{(\ell)} := \mathrm{SiLU}\!\big(W_{\mathrm{gate}}^{(\ell)} u_r^{(\ell)}\big) \odot \big(W_{\mathrm{up}}^{(\ell)} u_r^{(\ell)}\big) \in \R^{d_{\mathrm{ff}}}.
$$

With $w_{\mathrm{gate}, i}^{(\ell)}, w_{\mathrm{up}, i}^{(\ell)} \in \R^d$ denoting the $i$-th rows transposed of $W_{\mathrm{gate}}^{(\ell)}$ and $W_{\mathrm{up}}^{(\ell)}$ ($1 \le i \le d_{\mathrm{ff}}$), each coordinate is

$$
m_{r, i}^{(\ell)} = \mathrm{SiLU}\!\Big(\ip{w_{\mathrm{gate}, i}^{(\ell)}}{u_r^{(\ell)}}\Big) \, \ip{w_{\mathrm{up}, i}^{(\ell)}}{u_r^{(\ell)}},
$$

introducing multiplicative coupling between linear projections of $u_r^{(\ell)}$. Because coordinate-wise multiplication and $\mathrm{SiLU}$ do not commute with orthogonal transformations $O(d_{\mathrm{ff}})$, the standard basis $\{\mathbf{e}_1, \dots, \mathbf{e}_{d_{\mathrm{ff}}}\}$ of $\R^{d_{\mathrm{ff}}}$ is privileged (in ML terminology, each coordinate $i$ is called a *neuron* and $m_r^{(\ell)}$ its hidden activation).

**Stage 3: Down-Projection ($\R^{d_{\mathrm{ff}}} \to \R^d$).** Multiplying by $W_{\mathrm{down}}^{(\ell)} \in \R^{d \times d_{\mathrm{ff}}}$ returns the residual increment:

$$
\Delta_{\mathrm{MLP}}^{(\ell)}\!\big(\tilde{h}_r^{(\ell)}\big) := W_{\mathrm{down}}^{(\ell)} m_r^{(\ell)} \in \R^d, \qquad
h_r^{(\ell + 1)}(x) = \tilde{h}_r^{(\ell)}(x) + W_{\mathrm{down}}^{(\ell)} m_r^{(\ell)}.
$$

### 5.2 Telescoping Residual Sum and Weight Space $\Theta \cong \R^P$

Eliminating $\tilde{h}_r^{(j)}(x)$ within layer $j$ gives $h_r^{(j + 1)}(x) - h_r^{(j)}(x) = \sum_{a=0}^{n_q - 1} \Delta h_r^{(j, a)}(x) + \Delta_{\mathrm{MLP}}^{(j)}\big(\tilde{h}_r^{(j)}(x)\big)$. Summing from layer $0$ to layer $\ell - 1$ expands $h_r^{(\ell)}(x) = \big(\pi_r \circ \mathcal{H}^{(\ell)}\big)(x)$ as a partial sum in $\R^d$:

::: summary Summary (Telescoping Partial-Sum Expansion and the $1 + 2L$ Residual Writers)
For every input $x = (x_1, \dots, x_t) \in \mathcal{V}^t$, layer index $\ell \in \{0, \dots, L\}$, and position $r \in \{1, \dots, t\}$,
$$
h_r^{(\ell)}(x) = e(x_r) + \sum_{j=0}^{\ell - 1} \sum_{a=0}^{n_q - 1} W_O^{(j, a)} o_r^{(j, a)}(x) + \sum_{j=0}^{\ell - 1} W_{\mathrm{down}}^{(j)} m_r^{(j)}(x) \in \R^d.
$$
Across the $L$-layer Transformer, every vector added into $\R^d$ comes from one of $1 + 2L$ matrices ($1 + 2 \times 28 = 57$ matrices in `Qwen2.5-1.5B-Instruct`): the embedding matrix $W_E \in \R^{|\mathcal{V}| \times d}$, the $L$ attention output matrices $W_O^{(j)} \in \R^{d \times d}$, and the $L$ MLP down-projections $W_{\mathrm{down}}^{(j)} \in \R^{d \times d_{\mathrm{ff}}}$.
:::

Although this telescoping expansion is an algebraic vector identity for every input $x$, the summands are not causally independent: each $o_r^{(j, a)}(x)$ and $m_r^{(j)}(x)$ is a nonlinear function of earlier layers across all prefix positions $1, \dots, r$. Even so, because linear maps distribute over vector sums, left-multiplying every $W_O^{(j)}$ and $W_{\mathrm{down}}^{(j)}$ (and right-multiplying $W_E$, after untying $W_U$ from $W_E$) by a projection matrix $P_{\mathcal{U}} : \R^d \to \mathcal{U}$ confines $H^{(\ell)}(x) \in \mathcal{U}^t$ at every layer and position without runtime hooks.

Collecting all parameter tensors from Sections 3–5 defines the **weight space** $\Theta \cong \R^P$ as the direct product summarized below:

| Module | Parameter Tensors ($\ell \in \{0, \dots, 27\}$, or global) | Shape / Count in `Qwen2.5-1.5B-Instruct` | Real Entries |
| :--- | :--- | :---: | ---: |
| Token Embedding & Tied Readout | $W_E = W_U$ (`tie_word_embeddings = True`) | $151{,}936 \times 1536$ | $233{,}373{,}696$ |
| Pre-Attention `RMSNorm` ($\times 28$) | $\gamma_{\ell, \mathrm{attn}}$ | $1536$ | $28 \times 1{,}536 = 43{,}008$ |
| Query Projections ($\times 28$, $n_q = 12$) | $\{W_Q^{(\ell, a)}, b_Q^{(\ell, a)}\}_{a=0}^{11}$ | $12 \times (128 \times 1536 + 128)$ | $28 \times 2{,}360{,}832 = 66{,}103{,}296$ |
| Key & Value Projections ($\times 28$, $n_{kv} = 2$) | $\{W_K^{(\ell, c)}, b_K^{(\ell, c)}, W_V^{(\ell, c)}, b_V^{(\ell, c)}\}_{c=0}^{1}$ | $2 \times 2 \times (128 \times 1536 + 128)$ | $28 \times 786{,}944 = 22{,}034{,}432$ |
| Attention Output $W_O$ ($\times 28$, no bias) | $W_O^{(\ell)} = [W_O^{(\ell, 0)} \cdots W_O^{(\ell, 11)}]$ | $1536 \times 1536$ | $28 \times 2{,}359{,}296 = 66{,}060{,}288$ |
| Post-Attention `RMSNorm` ($\times 28$; HF name, pre-MLP norm) | $\gamma_{\ell, \mathrm{mlp}}$ | $1536$ | $28 \times 1{,}536 = 43{,}008$ |
| `SwiGLU` MLP ($\times 28$, no bias) | $W_{\mathrm{gate}}^{(\ell)}, W_{\mathrm{up}}^{(\ell)} \in \R^{8960 \times 1536}$, $W_{\mathrm{down}}^{(\ell)} \in \R^{1536 \times 8960}$ | $3 \times (8960 \times 1536)$ | $28 \times 41{,}287{,}680 = 1{,}156{,}055{,}040$ |
| Final `RMSNorm` | $\gamma_{\mathrm{final}}$ | $1536$ | $1{,}536$ |
| **Weight Space $\Theta \cong \R^P$** | $\theta \in \Theta$ | **Total Parameters $P$** | **$1{,}543{,}714{,}304$** |

---

## 6. The Chat Template and Cross-Entropy Gradients at the Last Prompt Position

To connect the forward map $f_\theta$ to alignment and fine-tuning analyses, we record how dialogue turns are formatted at the last prompt token and how the cross-entropy loss differentiates with respect to residual states and writing matrices.

### 6.1 ChatML Serialization and the Fixed Final Token

At the level of $f_\theta : \mathcal{V}^{\le T_{\max}} \to \Delta^{|\mathcal{V}| - 1}$, there is no separate input channel for "user" versus "assistant." Instruction-tuned `Qwen2.5` models serialize multi-role dialogue into one token sequence using special boundary tokens `<|im_start|>` and `<|im_end|>` (token IDs `151644` and `151645`). (This serialization is not injective in general: if a tokenizer parses literal `<|im_start|>` or `<|im_end|>` substrings inside user input as special tokens, distinct multi-turn dialogues can map to the same token string, creating a delimiter-injection surface.) Whenever a prompt is formatted for assistant generation (`apply_chat_template(..., add_generation_prompt=True)`), the token string $x = (x_1, \dots, x_t) \in \mathcal{V}^t$ ends with the fixed 5-token suffix

$$
(x_{t-4},\; x_{t-3},\; x_{t-2},\; x_{t-1},\; x_t) = (\texttt{<|im\_end|>},\; \texttt{\textbackslash n},\; \texttt{<|im\_start|>},\; \texttt{assistant},\; \texttt{\textbackslash n}).
$$

At the final prompt position $r = t$, whose readout $p_t = \psi_{\mathrm{out}}\!\big(h_t^{(L)}(x)\big)$ determines the assistant's first reply token $x_{t+1}$ (such as `"Sure"` versus `"I'm"`), two consequences follow. First, because $x_t = \texttt{\textbackslash n}$ for every formatted prompt, the Layer-0 vector $h_t^{(0)}(x) = e(x_t) = e(\texttt{\textbackslash n}) \in \R^d$ is bitwise identical across prompts and cancels when taking differences between prompt distributions. Second, because $h_t^{(0)}(x)$ carries no prompt content while the attention maps $\Phi_{j, \mathrm{Attn}}$ ($j < \ell$) are the only layers that couple positions $s < t$ to position $t$, all user-prompt content present in $h_t^{(\ell)}(x)$ enters position $t$ via causal attention reading earlier positions $1 \le s < t$ (in particular, $h_t^{(L)}(x)$ cannot be determined by $h_t^{(0)}(x)$ alone).

### 6.2 Cross-Entropy Loss and Outer-Product Weight Gradients

Suppose position $t$ is supervised toward a target distribution $p^\star = (p^\star_k)_{k \in \mathcal{V}}^\top \in \Delta^{|\mathcal{V}| - 1}$, most often a one-hot vertex $p^\star = \mathbf{e}_{k^\star}$ placing mass $1$ on token $k^\star \in \mathcal{V}$. From the final normalized vector $\bar{h}_t := N_{\gamma_{\mathrm{final}}}\!\big(h_t^{(L)}(x)\big) \in \R^d$ to the scalar **cross-entropy loss** $\mathcal{L}$, the readout is the three-step smooth composition

$$
\bar{h}_t \in \R^d \;\xrightarrow{\;z = W_U \bar{h}_t\;}\; z \in \R^{|\mathcal{V}|} \;\xrightarrow{\;p = \mathrm{Softmax}(z)\;}\; p \in \Delta^{|\mathcal{V}| - 1} \;\xrightarrow{\;\mathcal{L}(p^\star, p) := -\sum_{k \in \mathcal{V}} p^\star_k \ln p_k\;}\; \mathcal{L} \in \R_{\ge 0}.
$$

Let $S := \{k \in \mathcal{V} : p^\star_k > 0\}$. Because $p = \mathrm{Softmax}(z)$ has strictly positive coordinates $p_k \in (0, 1)$, applying $\ln u \le u - 1$ (with equality if and only if $u = 1$) to $u = p_k / p^\star_k > 0$ gives Gibbs' inequality:

$$
\mathcal{L}(p^\star, p^\star) - \mathcal{L}(p^\star, p) = \sum_{k \in S} p^\star_k \ln\!\frac{p_k}{p^\star_k} \le \sum_{k \in S} p_k - 1 = -\sum_{k \notin S} p_k \le 0.
$$

Over the closed simplex $\Delta^{|\mathcal{V}| - 1}$, equality holds if and only if $p_k / p^\star_k = 1$ for every $k \in S$ and $\sum_{k \notin S} p_k = 0$, so $p = p^\star$ is the unique global minimizer on $\Delta^{|\mathcal{V}| - 1}$. However, the image of $\mathrm{Softmax} : \R^{|\mathcal{V}|} \to \Delta^{|\mathcal{V}| - 1}$ is the *open* simplex $\{p \in \Delta^{|\mathcal{V}| - 1} : p_k > 0 \;\forall k\}$. Whenever $S \subsetneq \mathcal{V}$—in particular for a one-hot target $p^\star = \mathbf{e}_{k^\star}$, where $\mathcal{L}(\mathbf{e}_{k^\star}, p) = -\ln p_{k^\star} > 0$—no finite logit vector $z \in \R^{|\mathcal{V}|}$ attains the infimum $\mathcal{L} = 0$; $\mathcal{L}(\mathbf{e}_{k^\star}, \mathrm{Softmax}(z)) \to 0$ only as $z_{k^\star} - z_{k'} \to +\infty$ for all $k' \neq k^\star$, so unregularized minimization continues driving logit margins upward.

By the multivariable chain rule, differentiating $\mathcal{L}$ with respect to any upstream residual writing matrix factors through the gradient with respect to the residual vectors:

::: summary Summary (Cross-Entropy Residual Gradient and Weight Outer-Product Formula)
**(i) Logit and Post-Norm Residual Gradient.** Substituting $p_k = \exp(z_k) / \sum_{k' \in \mathcal{V}} \exp(z_{k'})$ and $\sum_{k \in \mathcal{V}} p^\star_k = 1$ yields $\mathcal{L}(z) = -\sum_{k \in \mathcal{V}} p^\star_k z_k + \ln \sum_{k' \in \mathcal{V}} \exp(z_{k'})$, so $\frac{\partial \mathcal{L}}{\partial z_k} = p_k - p^\star_k$ ($\nabla_z \mathcal{L} = p - p^\star \in \R^{|\mathcal{V}|}$). Pulling back through $z = W_U \bar{h}_t$ gives

$$
\nabla_{\bar{h}_t} \mathcal{L} = W_U^\top (p - p^\star) = \sum_{k \in \mathcal{V}} p_k w_{U, k} - \sum_{k \in \mathcal{V}} p^\star_k w_{U, k} \in \R^d,
$$

which for a one-hot target $p^\star = \mathbf{e}_{k^\star}$ simplifies to $\nabla_{\bar{h}_t} \mathcal{L} = -w_{U, k^\star} + \sum_{k \in \mathcal{V}} p_k w_{U, k}$.

**(ii) Outer-Product Gradient of Residual Writers.** Let $W_{\mathrm{out}} \in \R^{d \times d_{\mathrm{in}}}$ be any parameter matrix writing additively into position $r$ via $h_r^{\mathrm{next}} = h_r^{\mathrm{prev}} + W_{\mathrm{out}} m_r$ ($d_{\mathrm{in}} = d_k$ for $W_O^{(\ell, a)}$, or $d_{\mathrm{in}} = d_{\mathrm{ff}}$ for $W_{\mathrm{down}}^{(\ell)}$), and set $\delta_r := \nabla_{h_r^{\mathrm{next}}} \mathcal{L} \in \R^d$. Summing across all $t$ sequence positions yields $\nabla_{W_{\mathrm{out}}} \mathcal{L} = \sum_{r=1}^{t} \delta_r m_r^\top \in \R^{d \times d_{\mathrm{in}}}$. If $\mathcal{L}$ supervises only position $t$, then for any writer in the final layer $\ell = L - 1$, writes at positions $r < t$ cannot reach $h_t^{(L)}$, so $\delta_r = 0$ for all $r < t$ and

$$
\nabla_{W_{\mathrm{out}}} \mathcal{L} = \delta_t \, m_t^\top \in \R^{d \times d_{\mathrm{in}}}, \qquad \rank\!\big(\delta_t \, m_t^\top\big) \le 1.
$$

For writers in earlier layers $\ell < L - 1$, later attention layers read positions $r < t$, so $\nabla_{W_{\mathrm{out}}} \mathcal{L} = \sum_{r=1}^{t} \delta_r m_r^\top$ with $\delta_r \neq 0$ in general.
:::

For a single example supervised only at position $t$ and updated by plain SGD, the step on a last-layer residual writer is $-\eta\, \delta_t m_t^\top$, so every column of $W_{\mathrm{out}}$ shifts along $-\delta_t$. Three caveats limit how far this rank-1 column shift extends. (1) *Normalization and layer Jacobians.* Summary (i) gives the gradient with respect to $\bar{h}_t$ *after* the final `RMSNorm`; pulling back to $h_t^{(L)}$ multiplies by $J_N(h_t^{(L)})^\top$, where in the $\varepsilon \to 0$ limit (writing $\hat{h} := h / \norm{h}_2$),

$$
J_N(h) = \frac{\sqrt{d}}{\norm{h}_2} \operatorname{diag}(\gamma)\big(I_d - \hat{h}\hat{h}^\top\big),
$$

whose radial scale $\sqrt{d} / \norm{h}_2$ and tangent projection $I_d - \hat{h}\hat{h}^\top$ depend on the prompt, and pulling back to earlier layers accumulates further prompt-dependent layer Jacobians. (2) *Optimizer preconditioning.* `AdamW` preconditions elementwise: from zero moments its first step is approximately $-\eta\, \operatorname{sign}(\delta_t)\operatorname{sign}(m_t)^\top$ (together with decoupled weight decay $-\eta \lambda W_{\mathrm{out}}$), still rank-1 in the gradient term but directed along $-\operatorname{sign}(\delta_t)$ rather than $-\delta_t$, and later steps with running moments are not rank-1 in general. (3) *Batches and multi-token targets.* Summing over a minibatch of $B$ examples or across multiple supervised reply positions adds distinct outer products and raises the update rank.

What holds unconditionally at the readout is the post-norm error formula: if two prompt families share a supervised target token $k^\star \in \mathcal{V}$ (for instance `"I'm"`) and both place nearly all initial probability mass on the same token $k_0 \in \mathcal{V}$ (for instance `"Sure"`), then $p - p^\star \approx \mathbf{e}_{k_0} - \mathbf{e}_{k^\star}$ and $\nabla_{\bar{h}_t} \mathcal{L} \approx w_{U, k_0} - w_{U, k^\star}$ for both. Whether that shared readout gradient direction survives Jacobian pullback, `AdamW` preconditioning, and multi-example batching to produce a low-rank direction inside intermediate weights and residual states is an empirical question that must be measured on trained models rather than deduced from the forward architecture alone.

---

## References

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of EMNLP 2023*.
- Baevski, A., & Auli, M. (2019). Adaptive Input Representations for Neural Language Modeling. *Proceedings of ICLR 2019*.
- Belrose, N., Furman, Z., Smith, L., Halawi, D., Ostrovsky, I., McKinney, L., Biderman, S., & Steinhardt, J. (2023). Eliciting Latent Predictions from Transformers with the Tuned Lens. *arXiv preprint arXiv:2303.08112*. <!-- VERIFY V6: Confirm author order and arXiv/publication status for Belrose et al. (2023). -->
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). Neural Ordinary Differential Equations. *Advances in Neural Information Processing Systems (NeurIPS 2018)*.
- E, W. (2017). A Proposal on Machine Learning via Dynamical Systems. *Communications in Mathematics and Statistics*, 5(1), 1–11.
- Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., DasSarma, N., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., & Olah, C. (2021). A Mathematical Framework for Transformer Circuits. *Transformer Circuits Thread*.
- Haviv, A., Ram, O., Press, O., Izsak, P., & Levy, O. (2022). Transformer Language Models without Positional Encodings Still Learn Positional Information. *Findings of the Association for Computational Linguistics: EMNLP 2022*. <!-- VERIFY V6: Confirm page numbers / exact venue string for Haviv et al. (2022). -->
- He, K., Zhang, X., Ren, S., & Sun, J. (2016a). Deep Residual Learning for Image Recognition. *Proceedings of CVPR 2016*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016b). Identity Mappings in Deep Residual Networks. *Proceedings of ECCV 2016*.
- Liu, P. J., Saleh, M., Pot, E., Goodrich, B., Sepassi, R., Kaiser, Ł., & Shazeer, N. (2018). Generating Wikipedia by Summarizing Long Sequences. *Proceedings of ICLR 2018*.
- Michel, P., Levy, O., & Neubig, G. (2019). Are Sixteen Heads Really Better than One? *Advances in Neural Information Processing Systems (NeurIPS 2019)*. <!-- VERIFY V6: Confirm exact author list and NeurIPS 2019 volume details for Michel et al. (2019). -->
- `nostalgebraist` (2020). interpreting GPT: the logit lens. *LessWrong / AI Alignment Forum*.
- Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). Improving Language Understanding by Generative Pre-Training. *OpenAI Technical Report*.
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). Language Models are Unsupervised Multitask Learners. *OpenAI Technical Report*.
- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. *Journal of Machine Learning Research*, 21(140), 1–67.
- Shazeer, N. (2020). GLU Variants Improve Transformer. *arXiv preprint arXiv:2002.05202*.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced Transformer with Rotary Position Embedding. *Neurocomputing*, 568, 127063 (preprint *arXiv:2104.09864*, 2021).
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *Advances in Neural Information Processing Systems (NeurIPS 2017)*.
- Veit, A., Wilber, M. J., & Belongie, S. (2016). Residual Networks Behave Like Ensembles of Relatively Shallow Networks. *Advances in Neural Information Processing Systems (NeurIPS 2016)*.
- Wang, Q., Li, B., Xiao, T., Zhu, J., Li, C., Wong, D. F., & Chao, L. S. (2019). Learning Deep Transformer Models for Machine Translation. *Proceedings of ACL 2019*. <!-- VERIFY V6: Confirm full author list and pages for Wang et al. (ACL 2019). -->
- Wang, T., Roberts, A., Hesslow, D., Le Scao, T., Chung, H. W., Beltagy, I., Launay, J., & Raffel, C. (2022). What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization? *Proceedings of ICML 2022*.
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). On Layer Normalization in the Transformer Architecture. *Proceedings of ICML 2020*. <!-- VERIFY V6: Confirm full author list and PMLR volume/pages for Xiong et al. (ICML 2020). -->
