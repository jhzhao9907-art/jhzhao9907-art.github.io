---
title: "About & Study Notes Overview"
date: "2026-12-28"
status: "Published"
---

This notebook collects my study and white-box lab notes on large language model architecture and mechanistic interpretability, approached from a background in pure mathematics (abstract algebra, algebraic topology, and homology theory).

To familiarize myself concretely with how modern LLMs work beyond informal terminology, I use a local open-weight model (`Qwen2.5-1.5B-Instruct`, $28$ layers, $d = 1536$, $336$ attention heads) as an explicit mathematical laboratory—writing down every architectural layer as a map in finite-dimensional linear algebra and verifying core interpretability phenomena directly on the model's weight matrices and residual activations.

- **GitHub**: [github.com/jhzhao9907-art](https://github.com/jhzhao9907-art)

## Study & Lab Notes (`Qwen2.5-1.5B-Instruct`)

- [Note 00 — Mathematical Architecture of a Decoder-Only Large Language Model](./posts/00-llm-mathematical-architecture.html)
- [Note 01 — Rank-1 Refusal Collapse, Zero-Hook Micro-Surgical Orthogonalization (`D_KL = 0.0716`), and the $60^\circ$ Bifurcation Law](./posts/01-refusal-funnel-and-60deg-bifurcation.html)
- [Note 02 — Explicit Bilinear Persona Transfer Operators $M \in \R^{1536 \times 1536}$: Shared Gradient Drift and Subspace Truncation](./posts/02-bilinear-persona-transfer-sft-vs-dpo.html)
- [Note 03 — Algebraic Swap Invariance and Two-Baton Subspace Relay of Induction Circuits Across All 336 Heads](./posts/03-induction-circuits-two-baton-relay.html)
