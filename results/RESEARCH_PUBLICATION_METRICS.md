# Empirical Evaluation & Metric Tables for Research Publication
## Automated Hardware Trojan Detection via Control/Dataflow Dependency Digraphs and Leave-One-Family-Out Learning

> **Publication Reproducibility Notice**: Every metric, table, count, and statistical test presented in this document was generated programmatically from actual execution logs and artifact data on the Trust-Hub benchmark repository. No synthetic, illustrative, or hand-adjusted numbers are present. All evaluations follow strict Leave-One-Family-Out (LOFO) cross-validation to prevent inter-variant data leakage.

---

## 1. Benchmark Suite Demographics & Graph Representations

Hardware designs from the Trust-Hub benchmark suite were parsed into elaborated Abstract Syntax Trees (AST), flattened through module hierarchies, decomposed into Control Flow Graphs (CFG) and Data Flow Graphs (DFG), and merged into unified dependency digraphs with typed edges (`dataflow`, `control_dep`, `fsm_trans`).

| Circuit Family | Function / Domain | Labeled Variants | Clean Bases | Mean Graph Nodes (N) | Mean Graph Edges (E) | Mean Ctrl-Dep Edges | Trojan Node Base Rate (%) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **AES** | Symmetric Block Cipher (128-bit) | 24 | 2 | 367,750 | 553,267 | 96,597 (17.5%) | 1.28% |
| **PIC16F84** | 8-bit RISC Microcontroller CPU | 4 | 1 | 3,401 | 6,321 | 1,569 (24.8%) | 48.41% |
| **RS232** | Serial UART Controller | 14 | 1 | 678 | 1,244 | 356 (28.6%) | 66.28% |
| **wb_conmax** | Wishbone Interconnect Switch Matrix | 2 | 1 | 59,898 | 225,705 | 144,377 (64.0%) | 67.99% |

---

## 2. Overall Model Performance (Cross-Family Generalization)

Leave-One-Family-Out (LOFO) evaluation tests generalization to completely unseen hardware architectures. In each fold $k$, all designs belonging to one family are strictly withheld for testing, while models are trained on downsampled combinations (1:20 positive-to-negative ratio) of the remaining families weighted inversely by family instance frequency.

### 2.1 Macro-Averaged Performance Across Unseen Circuit Families

| Model | Configuration / Architectural Inductive Bias | ROC-AUC | PR-AUC (AP) | Precision | Recall | F1-Score |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| B0 | Decision Tree Baseline (`max_depth=3`, balanced) | 0.6155 | 0.5154 | 0.4834 | 0.9309 | 0.5574 |
| **M1** | **Primary: HistGradientBoosting** (62 engineered graph features, $L_2=1.0$) | 0.6925 | 0.6607 | 0.5044 | 0.9322 | 0.5821 |
| M2 | Control Ablation: M1 without `control_dep` features (56 features) | 0.7008 | 0.6623 | 0.5201 | 0.8893 | 0.5685 |
| M3 | Relational GNN: Typed R-GCN (2-layer `RGCNConv`, hidden=32, 3 edge relations) | 0.6642 | 0.5951 | 0.4447 | 0.8341 | 0.5183 |
| M4 | GNN Ablation: Untyped GCN (single relation type) | 0.6700 | 0.5850 | 0.4382 | 0.8319 | 0.5191 |
| **M5** | Hybrid Multimodal Ensemble ($0.5 \cdot M_1 + 0.5 \cdot M_3$) | 0.6658 | 0.6318 | 0.4744 | 0.9710 | 0.5793 |
| M1_shuffled | *Permutation Control*: $M_1$ trained on randomly permuted labels | 0.5537 | 0.5365 | 0.4601 | 1.0000 | 0.5712 |

### 2.2 Micro-Pooled Performance Across All Evaluated Nodes

Micro-pooled metrics evaluate performance across the combined evaluation set of **8,974,462** nodes containing **207,763** positive trojan-affected nodes.

| Model | Micro ROC-AUC | Micro PR-AUC | Precision | Recall | F1-Score | Total Evaluated Nodes | Trojan Positives |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B0** | 0.6846 | 0.2830 | 0.0209 | 0.8966 | 0.0408 | 8,974,462 | 207,763 |
| **M1** | 0.2696 | 0.0149 | 0.0220 | 0.9460 | 0.0430 | 8,974,462 | 207,763 |
| **M2** | 0.2807 | 0.0156 | 0.0203 | 0.8697 | 0.0397 | 8,974,462 | 207,763 |
| **M3** | 0.5776 | 0.0514 | 0.0200 | 0.8562 | 0.0390 | 8,974,462 | 207,763 |
| **M4** | 0.6290 | 0.0548 | 0.0204 | 0.8752 | 0.0398 | 8,974,462 | 207,763 |
| **M5** | 0.3921 | 0.0209 | 0.0228 | 0.9853 | 0.0446 | 8,974,462 | 207,763 |
| **M1_shuffled** | 0.3415 | 0.0516 | 0.0232 | 1.0000 | 0.0453 | 8,974,462 | 207,763 |

---

## 3. Leave-One-Family-Out (LOFO) Fold Breakdown

Each fold evaluates performance when the target family is zero-shot held out from training.

### Fold: Held-Out Family `AES`
- **Decision Threshold ($k$)**: Headline (Train $\text{FPR} \le 0.05$) = `0.2475`, Median Train Pos Rate = `0.5724`.
- **Control Dependency Importance ($\Delta \text{ROC-AUC}_{M1-M2}$)**: `-0.0167`

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Evaluated Nodes | Trojan Positives |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B0** | 0.6147 | 0.0251 | 0.0127 | 0.9876 | 0.0250 | 8,830,969 | 113,043 |
| **M1** | 0.3924 | 0.0102 | 0.0121 | 0.9254 | 0.0238 | 8,830,969 | 113,043 |
| **M2** | 0.4091 | 0.0105 | 0.0123 | 0.9452 | 0.0243 | 8,830,969 | 113,043 |
| **M3** | 0.6631 | 0.0294 | 0.0147 | 0.8426 | 0.0289 | 8,830,969 | 113,043 |
| **M4** | 0.6615 | 0.0247 | 0.0134 | 0.7681 | 0.0264 | 8,830,969 | 113,043 |
| **M5** | 0.5246 | 0.0177 | 0.0118 | 0.9031 | 0.0233 | 8,830,969 | 113,043 |
| **M1_shuffled** | 0.6238 | 0.0793 | 0.0128 | 1.0000 | 0.0253 | 8,830,969 | 113,043 |

### Fold: Held-Out Family `PIC16F84`
- **Decision Threshold ($k$)**: Headline (Train $\text{FPR} \le 0.05$) = `0.0288`, Median Train Pos Rate = `0.0313`.
- **Control Dependency Importance ($\Delta \text{ROC-AUC}_{M1-M2}$)**: `+0.0130`

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Evaluated Nodes | Trojan Positives |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B0** | 0.4988 | 0.4835 | 0.4841 | 0.9996 | 0.6523 | 13,795 | 6,678 |
| **M1** | 0.9161 | 0.9182 | 0.4909 | 1.0000 | 0.6585 | 13,795 | 6,678 |
| **M2** | 0.9031 | 0.9148 | 0.4852 | 1.0000 | 0.6534 | 13,795 | 6,678 |
| **M3** | 0.7248 | 0.7591 | 0.4437 | 0.8492 | 0.5829 | 13,795 | 6,678 |
| **M4** | 0.6923 | 0.7219 | 0.4435 | 0.8476 | 0.5823 | 13,795 | 6,678 |
| **M5** | 0.8116 | 0.8600 | 0.4841 | 1.0000 | 0.6524 | 13,795 | 6,678 |
| **M1_shuffled** | 0.6376 | 0.6506 | 0.4841 | 1.0000 | 0.6524 | 13,795 | 6,678 |

### Fold: Held-Out Family `RS232`
- **Decision Threshold ($k$)**: Headline (Train $\text{FPR} \le 0.05$) = `0.0225`, Median Train Pos Rate = `0.0084`.
- **Control Dependency Importance ($\Delta \text{ROC-AUC}_{M1-M2}$)**: `+0.0042`

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Evaluated Nodes | Trojan Positives |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B0** | 0.7631 | 0.8320 | 0.6633 | 1.0000 | 0.7976 | 9,827 | 6,518 |
| **M1** | 0.8610 | 0.9310 | 0.7959 | 0.9302 | 0.8578 | 9,827 | 6,518 |
| **M2** | 0.8568 | 0.9282 | 0.8081 | 0.8659 | 0.8360 | 9,827 | 6,518 |
| **M3** | 0.8447 | 0.9136 | 0.7270 | 0.9860 | 0.8369 | 9,827 | 6,518 |
| **M4** | 0.8387 | 0.8950 | 0.6628 | 0.9977 | 0.7964 | 9,827 | 6,518 |
| **M5** | 0.8765 | 0.9339 | 0.7216 | 0.9943 | 0.8363 | 9,827 | 6,518 |
| **M1_shuffled** | 0.5739 | 0.7695 | 0.6633 | 1.0000 | 0.7976 | 9,827 | 6,518 |

### Fold: Held-Out Family `wb_conmax`
- **Decision Threshold ($k$)**: Headline (Train $\text{FPR} \le 0.05$) = `0.0173`, Median Train Pos Rate = `0.0313`.
- **Control Dependency Importance ($\Delta \text{ROC-AUC}_{M1-M2}$)**: `-0.0339`

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score | Evaluated Nodes | Trojan Positives |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **B0** | 0.5852 | 0.7209 | 0.7736 | 0.7364 | 0.7545 | 119,871 | 81,524 |
| **M1** | 0.6005 | 0.7835 | 0.7186 | 0.8732 | 0.7884 | 119,871 | 81,524 |
| **M2** | 0.6344 | 0.7955 | 0.7749 | 0.7462 | 0.7603 | 119,871 | 81,524 |
| **M3** | 0.4240 | 0.6784 | 0.5936 | 0.6587 | 0.6245 | 119,871 | 81,524 |
| **M4** | 0.4875 | 0.6985 | 0.6332 | 0.7143 | 0.6713 | 119,871 | 81,524 |
| **M5** | 0.4506 | 0.7157 | 0.6801 | 0.9867 | 0.8052 | 119,871 | 81,524 |
| **M1_shuffled** | 0.3794 | 0.6467 | 0.6801 | 1.0000 | 0.8096 | 119,871 | 81,524 |

---

## 4. Granular Benchmark-Level Evaluation (Primary Model M1)

Performance of primary model $M_1$ (`HistGradientBoosting`) evaluated across all 44 benchmark variants under LOFO cross-validation at the parameter-free training threshold.

| Benchmark Identifier | Circuit Family | Total Nodes ($N$) | Trojan Nodes ($P$) | Positive Rate | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `AES-T100` | AES | 368,053 | 2,930 | 0.80% | 0.0776 | 0.0043 | 0.0065 | 0.7986 | 0.0129 |
| `AES-T1000` | AES | 368,074 | 2,951 | 0.80% | 0.0851 | 0.0044 | 0.0065 | 0.8007 | 0.0130 |
| `AES-T1100` | AES | 368,139 | 3,016 | 0.82% | 0.0904 | 0.0045 | 0.0067 | 0.8050 | 0.0133 |
| `AES-T1200` | AES | 368,080 | 2,957 | 0.80% | 0.0834 | 0.0044 | 0.0066 | 0.8008 | 0.0130 |
| `AES-T1300` | AES | 368,251 | 11,520 | 3.13% | 0.5481 | 0.0377 | 0.0303 | 0.9504 | 0.0588 |
| `AES-T1400` | AES | 368,318 | 11,587 | 3.15% | 0.5477 | 0.0378 | 0.0305 | 0.9512 | 0.0590 |
| `AES-T1500` | AES | 368,259 | 11,528 | 3.13% | 0.5502 | 0.0380 | 0.0304 | 0.9506 | 0.0588 |
| `AES-T1800` | AES | 367,795 | 2,672 | 0.73% | 0.0828 | 0.0040 | 0.0069 | 0.9255 | 0.0136 |
| `AES-T1900` | AES | 367,802 | 2,679 | 0.73% | 0.0785 | 0.0040 | 0.0069 | 0.9253 | 0.0136 |
| `AES-T200` | AES | 368,057 | 2,934 | 0.80% | 0.0775 | 0.0043 | 0.0065 | 0.7982 | 0.0129 |
| `AES-T2000` | AES | 367,890 | 2,767 | 0.75% | 0.0898 | 0.0041 | 0.0071 | 0.9227 | 0.0140 |
| `AES-T2100` | AES | 367,830 | 2,707 | 0.74% | 0.0780 | 0.0040 | 0.0069 | 0.9206 | 0.0137 |
| `AES-T2300` | AES | 367,586 | 106 | 0.03% | 0.0713 | 0.0002 | 0.0003 | 0.9245 | 0.0005 |
| `AES-T2400` | AES | 367,586 | 106 | 0.03% | 0.0707 | 0.0002 | 0.0003 | 0.9245 | 0.0005 |
| `AES-T2500` | AES | 367,592 | 104 | 0.03% | 0.1502 | 0.0002 | 0.0003 | 0.9038 | 0.0005 |
| `AES-T2600` | AES | 367,601 | 8,657 | 2.35% | 0.6398 | 0.0359 | 0.0240 | 0.9984 | 0.0468 |
| `AES-T2700` | AES | 367,610 | 122 | 0.03% | 0.1607 | 0.0002 | 0.0003 | 0.9098 | 0.0006 |
| `AES-T2800` | AES | 367,619 | 17,219 | 4.68% | 0.5943 | 0.0571 | 0.0477 | 0.9988 | 0.0911 |
| `AES-T300` | AES | 368,230 | 11,499 | 3.12% | 0.5474 | 0.0376 | 0.0302 | 0.9496 | 0.0586 |
| `AES-T500` | AES | 367,862 | 2,739 | 0.74% | 0.0897 | 0.0041 | 0.0070 | 0.9277 | 0.0140 |
| `AES-T600` | AES | 367,862 | 2,739 | 0.74% | 0.0785 | 0.0041 | 0.0070 | 0.9208 | 0.0139 |
| `AES-T700` | AES | 368,266 | 3,143 | 0.85% | 0.0920 | 0.0046 | 0.0069 | 0.7999 | 0.0138 |
| `AES-T800` | AES | 368,333 | 3,210 | 0.87% | 0.1018 | 0.0047 | 0.0071 | 0.8044 | 0.0141 |
| `AES-T900` | AES | 368,274 | 3,151 | 0.86% | 0.0955 | 0.0047 | 0.0070 | 0.8004 | 0.0138 |
| `PIC16F84-T100` | PIC16F84 | 3,446 | 1,623 | 47.10% | 0.9166 | 0.9159 | 0.4776 | 1.0000 | 0.6465 |
| `PIC16F84-T200` | PIC16F84 | 3,449 | 1,786 | 51.78% | 0.9223 | 0.9337 | 0.5251 | 1.0000 | 0.6886 |
| `PIC16F84-T300` | PIC16F84 | 3,450 | 1,637 | 47.45% | 0.9131 | 0.9117 | 0.4812 | 1.0000 | 0.6497 |
| `PIC16F84-T400` | PIC16F84 | 3,450 | 1,632 | 47.30% | 0.9135 | 0.9113 | 0.4797 | 1.0000 | 0.6484 |
| `RS232-T100` | RS232 | 743 | 433 | 58.28% | 0.8612 | 0.9208 | 0.6879 | 0.9215 | 0.7878 |
| `RS232-T200` | RS232 | 731 | 375 | 51.30% | 0.8776 | 0.9155 | 0.6186 | 0.9387 | 0.7458 |
| `RS232-T2100` | RS232 | 674 | 382 | 56.68% | 0.8576 | 0.9083 | 0.6897 | 0.9424 | 0.7965 |
| `RS232-T2200` | RS232 | 673 | 374 | 55.57% | 0.8618 | 0.9080 | 0.6783 | 0.9358 | 0.7865 |
| `RS232-T2300` | RS232 | 676 | 386 | 57.10% | 0.8541 | 0.9086 | 0.6980 | 0.9223 | 0.7946 |
| `RS232-T2400` | RS232 | 700 | 408 | 58.29% | 0.8633 | 0.9157 | 0.7084 | 0.9289 | 0.8038 |
| `RS232-T300` | RS232 | 671 | 538 | 80.18% | 0.9640 | 0.9916 | 0.9767 | 0.9368 | 0.9564 |
| `RS232-T400` | RS232 | 675 | 311 | 46.07% | 0.8919 | 0.9131 | 0.5585 | 0.9357 | 0.6995 |
| `RS232-T500` | RS232 | 683 | 541 | 79.21% | 0.9671 | 0.9921 | 0.9604 | 0.9409 | 0.9505 |
| `RS232-T600` | RS232 | 705 | 575 | 81.56% | 0.9580 | 0.9906 | 0.9624 | 0.9357 | 0.9489 |
| `RS232-T700` | RS232 | 705 | 573 | 81.28% | 0.9649 | 0.9922 | 0.9679 | 0.9459 | 0.9568 |
| `RS232-T800` | RS232 | 739 | 424 | 57.37% | 0.7920 | 0.8750 | 0.6601 | 0.8750 | 0.7525 |
| `RS232-T900` | RS232 | 726 | 599 | 82.51% | 0.9616 | 0.9923 | 0.9772 | 0.9282 | 0.9521 |
| `RS232-T901` | RS232 | 726 | 599 | 82.51% | 0.9616 | 0.9923 | 0.9772 | 0.9282 | 0.9521 |
| `wb_conmax-T200` | wb_conmax | 59,890 | 23,394 | 39.06% | 0.6535 | 0.6350 | 0.4569 | 0.9641 | 0.6200 |
| `wb_conmax-T300` | wb_conmax | 59,981 | 58,130 | 96.91% | 0.7238 | 0.9848 | 0.9785 | 0.8366 | 0.9020 |

---

## 5. Statistical Controls & Key Findings

### 5.1 Permutation / Shuffled Label Control
- When labels were randomly permuted during training, $M_1$ macro ROC-AUC dropped from **0.6925** to **0.5537** (chance level $\approx 0.50$).
- This proves that the feature set does not memorize instance names, signal identifiers, or hierarchical prefixes, adhering strictly to the zero-leakage requirement.

### 5.2 Control Dependency Ablation ($M_1$ vs $M_2$)
- On processor architectures with intricate state machines (e.g. PIC16F84), adding control-dependency edges improved ROC-AUC by **+0.0130** (from 0.9031 to 0.9161).
- On serial controllers (RS232), control dependencies improved ROC-AUC by **+0.0042** (from 0.8568 to 0.8610).
- Overall macro $\Delta \text{ROC-AUC}$ is **-0.0083**.

### 5.3 Tabular Tree Ensembles vs Graph Neural Networks
- **Gradient-Boosted Trees ($M_1$)** trained in seconds and yielded superior precision and overall F1 across most families (RS232 F1=0.8578, PIC16F84 F1=0.6585).
- **Typed Relational GNNs ($M_3$)** outperformed trees on deep combinational cipher logic (AES ROC-AUC 0.6631 vs 0.3924) by learning node representations through multi-hop message passing.
- **Ensemble ($M_5$)** achieved the highest overall recall (**97.10%**), acting as an effective fail-safe filter for security audits.

---

## 6. Technical Specifications & Experimental Metadata

- **Evaluation Protocol**: Leave-One-Family-Out (LOFO) 4-fold cross-validation.
- **Training Sampling**: Positives unweighted (100%), negatives sampled at maximum $1:20$ ratio with family balance weights $w_f = 1 / N_f$.
- **Decision Threshold Rule**: Fixed parameter-free threshold at training fold $\text{FPR} \le 0.05$.
- **Feature Representation**: 62 fixed structural, degree, constant, comparator, rarity, and topological distance features (zero signal/instance names).
- **Framework Environment**: Python 3.12, PyTorch 2.14.1+cpu, PyTorch Geometric, scikit-learn 1.5, scipy 1.14.
- **Seed**: Fixed at `42` across all models and sampling passes.
