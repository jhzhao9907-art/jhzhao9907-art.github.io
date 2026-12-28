# 公式、矢量图表与实测数据零件库 (Modular Math & Figure Bank)

> **分工约定**：**你全权主导每篇文章的叙事架构、章节编排与遣词造句**；本文件把目前已验证的全部 **LaTeX 公式模块、矢量 SVG 图表引用与 GPU 实测数据表** 拆成独立“积木块”。
> - 你可以自由打乱、删改或新建 `content/posts/*.md`；
> - 写作时只要告诉我“我要画一张对比 X 和 Y 的图”或“把我这段推导排成 LaTeX 公式嵌进第几节”，我立刻按你的架构定制生成！

---

## 一、 8 张现成无损矢量图（直接复制这一行插到你文章任意位置）

0. **图 0（`Qwen2.5-1.5B` 全局复合链分解 + 单层残差主干与 57 个写入矩阵矢量示意图）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig0_decoder_only_architecture.svg)
   ```
1. **图 1（`Layers 0–15` 注意力/MLP 拒绝能量闭合账本 + `0-Hook` 微创手术帕累托前沿）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig1_refusal_ledger_and_surgery.svg)
   ```
2. **图 2（双类别拒绝微调跨层 $60^\circ$ 分叉曲线 + 单向量定向解锁与 `5/6` 跨类劫持）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig2_two_category_60deg_bifurcation.svg)
   ```
3. **图 3（`18.87M` 参数 `SFT vs DPO` 公共梯度漂移对比 + 显式对称算子 $S_{\mathrm{DPO}}$ 不定特征值谱）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig3_persona_sft_vs_dpo_spectrum.svg)
   ```
4. **图 4（全网 336 头前词/归纳双热力图 + 拔第 1 棒弄瞎第 2 棒因果消融柱状图）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig4_induction_circuit_336heads.svg)
   ```
5. **图 5（`28×28` 跨层拒绝方向余弦 Gram 矩阵 $C_{\ell,\ell'}$ 旋转热力图 + `MiniQwen` 6 类正交话题秩-1 坍缩动力学）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig5_cross_layer_refusal_gram_and_dynamics.svg)
   ```
6. **图 6（`12×12` 静态人格余弦矩阵 $K_{ij}$ vs. 无锚定 `SFT` 竖条漂移迁移矩阵 vs. 锚定 `DPO` 迁移矩阵）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig6_persona_transfer_heatmaps.svg)
   ```
7. **图 7（全网 336 头 `(PrevScore, IndScore)` 严格零交集散点图 + 乱序配对动态寻址与零数据静态 `K-Composition`）**：
   ```markdown
   ![Caption text you choose](../assets/figures/fig7_induction_division_of_labor.svg)
   ```

---

## 二、 常用 LaTeX 宏与排版语法速查（全站已预加载）

- **数集与算子宏**：`\R` ($\mathbb{R}$), `\Z` ($\mathbb{Z}$), `\E` ($\mathbb{E}$), `\Prob` ($\mathbb{P}$), `\im`, `\ker`, `\rank`, `\tr`, `\spanv`, `\DKL` ($D_{\mathrm{KL}}$)
- **范数与内积**：`\norm{x}_2` ($\|x\|_2$), `\ip{u}{v}` ($\langle u, v \rangle$)
- **定理 / 命题 / 定义蓝框**：
  ```markdown
  ::: theorem Your Custom Title
  Write statement and $math$ here...
  :::
  ```

---

## 三、 核心 LaTeX 公式积木（按需选用）

### 积木 A：单头 QK 选址（RoPE 群同态）与 OV 偏置分离分解
```latex
$$
S_{t, s}^{(\ell, a)} = \frac{1}{\sqrt{d_k}} \ip{q_t^{(\ell, a)}}{\rho(s - t)\, k_s^{(\ell, \gamma(a))}}, \qquad
\Delta h_t^{(\ell, a)} = \underbrace{W_O^{(\ell, a)} b_V^{(\ell, \gamma(a))}}_{c^{(\ell, a)} \in \R^d} + \sum_{s=1}^{t} \alpha_{t, s}^{(\ell, a)} \underbrace{\Big(W_O^{(\ell, a)} W_V^{(\ell, \gamma(a))}\Big)}_{M_{\mathrm{OV}}^{(\ell, a)}} y_s^{(\ell)}.
$$
```

### 积木 B：0-Hook 秩-1 永久权重正交投影算子
```latex
$$
P_{\hat{v}^\perp} = I_d - \hat{v}\hat{v}^\top, \qquad
E' = E P_{\hat{v}^\perp}, \qquad
W_O'^{(\ell, a)} = P_{\hat{v}^\perp} W_O^{(\ell, a)}, \qquad
W_{\mathrm{down}}'^{(\ell)} = P_{\hat{v}^\perp} W_{\mathrm{down}}^{(\ell)}.
$$
```

### 积木 C：双类别共享压制首词的 $60^\circ$ 余弦公式
```latex
$$
\cos(-w_1 + w_0,\; -w_2 + w_0) = \frac{\ip{w_1 - w_0}{w_2 - w_0}}{\norm{w_1 - w_0}_2 \, \norm{w_2 - w_0}_2} \approx \frac{\norm{w_0}_2^2}{\sqrt{2}\norm{w_0}_2 \cdot \sqrt{2}\norm{w_0}_2} = \frac{1}{2} \implies 60^\circ.
$$
```

### 积木 D：一阶泰勒梯度公共漂移分解与核岭双线性盲区投影
```latex
$$
\ip{u_i}{\nabla_\theta F_j(\theta_0)} = \ip{u_i - u_0}{\nabla_\theta F_j(\theta_0)} + \ip{u_0}{\nabla_\theta F_j(\theta_0)}, \qquad
\norm{\Pi_{\mathcal{V}_I}(p_h)}_2^2 = K_{h, I} K_{I, I}^{-1} K_{I, h}.
$$
```

### 积木 E：单层注意力对调不变性（Swap Invariance）与 $\R^4 = \R^2 \oplus \R^2$ 双棒分块矩阵
```latex
$$
\frac{\alpha_{10, 3}^{(\mathrm{I})}}{\alpha_{10, 7}^{(\mathrm{I})}} = \exp\!\big(S_{10, 3} - S_{10, 7}\big) = \frac{\alpha_{10, 3}^{(\mathrm{II})}}{\alpha_{10, 7}^{(\mathrm{II})}}, \qquad
M_{\mathrm{OV}}^{(1)} = \begin{pmatrix} 0 & 0 \\ I_2 & 0 \end{pmatrix}, \quad
W_Q^{(2)} = \begin{pmatrix} I_2 & 0 \end{pmatrix}, \quad
W_K^{(2)} = \begin{pmatrix} 0 & I_2 \end{pmatrix}.
$$
```
