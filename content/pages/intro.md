---
title: "Introduction"
date: "2026-12-28"
status: "Published"
---

This notebook collects my study and white-box lab notes written while using an open-weight language model (`Qwen2.5-1.5B-Instruct`, $L = 28$ layers, $d = 1536$, $336$ attention heads) to learn modern LLM architecture and mechanistic interpretability from scratch. I chose `Qwen2.5-1.5B-Instruct` because it is small enough to run on a consumer GPU while sharing the standard architecture of larger modern LLMs: many internal phenomena that help a newcomer understand how LLMs work are already visible at this scale, and tend to recur in larger models as general structural patterns.

Coming from pure mathematics (abstract algebra and algebraic topology), I wanted to avoid black-box metaphors and make sure every concept I learned was written down as an explicit mathematical construction, while also seeing how an LLM actually runs on a computer. These notes express each topic in plain finite-dimensional linear algebra and multivariable calculus, verifying every equation directly on the model so that I only record what I genuinely understand.

<!--
- **Note 00 ([Mathematical Architecture](./posts/00-llm-mathematical-architecture.html))**: Writes out the exact map composition of `Qwen2.5-1.5B-Instruct` from the truncated free monoid $\mathcal{V}^{\le T_{\max}}$ to the probability simplex $\Delta^{|\mathcal{V}| - 1}$, covering sequence-level causal maps, the shared ambient space $\R^d$ and residual stream trajectory, grouped-query attention with `RoPE`, `SwiGLU` MLPs, and all $1{,}543{,}714{,}304$ parameters.
- **Notes 01–03 (Hands-On White-Box Exercises on `Qwen2.5-1.5B-Instruct`)**: Tensor-level experiments testing three mechanisms inside the same model—rank-1 refusal directions and weight orthogonalization ([Note 01](./posts/01-refusal-funnel-and-60deg-bifurcation.html)), persona steering vectors and first-order weight updates under `SFT` versus `DPO` ([Note 02](./posts/02-bilinear-persona-transfer-sft-vs-dpo.html)), and the two-layer `Previous-Token` $\to$ `Induction` head circuit ([Note 03](./posts/03-induction-circuits-two-baton-relay.html)).
-->
