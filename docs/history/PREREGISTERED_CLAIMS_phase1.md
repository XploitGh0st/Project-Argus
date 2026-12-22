# Pre-Registered Claims and Evaluation Decision Rules
**Document Status**: LOCKED (Pre-registered prior to final evaluation runs)  
**Evaluation Protocol**: Leave-One-Family-Out (LOFO) across 4 families (`AES`, `PIC16F84`, `RS232`, `wb_conmax`), 44 designs.  
**Seeds**: 5 seeds (`[42, 101, 202, 303, 404]`).  
**Unit of Generalization**: Family (4 macro-averaged family metrics; no treating near-identical variants as independent samples).

---

## 1. Evaluated Models

1. **$B_0\_rarity$**: Single-feature heuristic ranking by `rarity_up_ctrl` (column 48).
2. **$T_3$**: Depth-3 Decision Tree with balanced class weights trained on the 62 baseline features.
3. **$SB\_lite$**: Score-based baseline (linear combination of out-degree, rarity, and comparator properties).
4. **$L_1$**: HistGradientBoosting on 62 baseline features (no score smoothing).
5. **$L_2$**: HistGradientBoosting on 75 features ($V_{\text{ctrl}}$ features: 62 baseline + 13 guard/control features, no score smoothing).
6. **$V_{\text{ctrl}}$ ($L_3$)**: HistGradientBoosting on 75 features with inner-tuned graph score smoothing ($\alpha \in \{0.0, 0.3, 0.6\}$ selected via inner LOFO on training families) over `control_dep` + `dataflow` edges.
7. **$V_{\text{noctrl}}$**: HistGradientBoosting on 56 features (all 6 control features removed: `deg_in_ctrl`, `deg_out_ctrl`, `log_deg_in_ctrl`, `log_deg_out_ctrl`, `rarity_up_ctrl`, `pct_rarity_up_ctrl`, and 0 new guard features) with inner-tuned score smoothing over `dataflow` edges only.

---

## 2. Pre-Registered Decision Rules

### Claim C1: "Control-dependency information improves cross-family hardware trojan detection"
- **Primary Comparison**: $V_{\text{ctrl}}$ versus $V_{\text{noctrl}}$.
- **Primary Metrics**: Macro-averaged PR-AUC (Average Precision) and Macro-averaged ROC-AUC across the 4 families, averaged across 5 random seeds.
- **Mathematical Decision Rule**:
  - **SUPPORTED**:
    $$\text{Macro PR-AUC}(V_{\text{ctrl}}) - \text{Macro PR-AUC}(V_{\text{noctrl}}) \ge +0.020$$
    $$\text{AND } \text{Macro ROC-AUC}(V_{\text{ctrl}}) \ge \text{Macro ROC-AUC}(V_{\text{noctrl}})$$
    $$\text{AND } \sum_{f \in \mathcal{F}} \mathbf{1}[\text{PR-AUC}_f(V_{\text{ctrl}}) > \text{PR-AUC}_f(V_{\text{noctrl}})] \ge 3$$
  - **PARTIALLY SUPPORTED**:
    $$\text{Macro PR-AUC}(V_{\text{ctrl}}) - \text{Macro PR-AUC}(V_{\text{noctrl}}) \ge +0.005$$
    $$\text{AND } \sum_{f \in \mathcal{F}} \mathbf{1}[\text{PR-AUC}_f(V_{\text{ctrl}}) > \text{PR-AUC}_f(V_{\text{noctrl}})] \ge 2$$
  - **REFUTED**:
    Does not satisfy SUPPORTED or PARTIALLY SUPPORTED (i.e. Macro PR-AUC delta $< +0.005$ or fewer than 2 families show improvement).

---

### Claim C2: "The proposed model ($V_{\text{ctrl}}$) outperforms simple heuristic and shallow baselines"
- **Primary Comparison**: $V_{\text{ctrl}}$ versus $\max(B_0\_rarity, T_3, SB\_lite)$.
- **Primary Metrics**: Macro-averaged PR-AUC and Macro-averaged ROC-AUC across the 4 families, averaged across 5 random seeds.
- **Mathematical Decision Rule**:
  - **SUPPORTED**:
    $$\forall M \in \{B_0\_rarity, T_3, SB\_lite\}:$$
    $$\text{Macro PR-AUC}(V_{\text{ctrl}}) > \text{Macro PR-AUC}(M) \text{ AND } \text{Macro ROC-AUC}(V_{\text{ctrl}}) > \text{Macro ROC-AUC}(M)$$
  - **PARTIALLY SUPPORTED**:
    $$\forall M \in \{B_0\_rarity, T_3, SB\_lite\}: \text{Macro PR-AUC}(V_{\text{ctrl}}) > \text{Macro PR-AUC}(M)$$
    $$\text{BUT trails on Macro ROC-AUC for at least one baseline.}$$
  - **REFUTED**:
    $$\exists M \in \{B_0\_rarity, T_3, SB\_lite\}: \text{Macro PR-AUC}(M) \ge \text{Macro PR-AUC}(V_{\text{ctrl}})$$

---

## 3. Enforcement
These rules are binding. The evaluation script `scripts/evaluate_claims.py` programmatically evaluates these formulas on the computed results and automatically outputs the verdict in `results/CLAIMS_VERDICT.md`. No manual overrides or post-hoc adjustments are permitted.
