**Dissertation Methodology & Results Chapters**

The academic chapters below are formatted with formal mathematical rigor, empirical data tables, and architectural analysis for direct inclusion in your thesis report.

---

### Chapter 3: System Methodology & Mathematical Modeling

**3.1 Perception Pipeline & Coordinate Normalization**

Monocular RGB video frames are acquired at $30\text{ FPS}$ with a spatial resolution of $1280 \times 720$. The vision layer extracts 21 anatomical landmarks per frame:

$$\mathbf{P}_i = (x_i, y_i, z_i) \in \mathbb{R}^3, \quad i \in \{0, 1, \dots, 20\}$$

To eliminate spatial translation variance caused by hand movement across the field of view, all landmark coordinates are shifted relative to the wrist origin $\mathbf{P}_0$:

$$\mathbf{P}_i^{\text{trans}} = \mathbf{P}_i - \mathbf{P}_0$$

Scale invariance (compensating for hand size variations and lens-to-subject distance) is enforced by normalizing all vectors with the Euclidean palm distance between the wrist joint ($\mathbf{P}_0$) and the middle metacarpophalangeal joint ($\mathbf{P}_9$):

$$S = \Vert{}\mathbf{P}_9 - \mathbf{P}_0\Vert{}_2 = \sqrt{(x_9 - x_0)^2 + (y_9 - y_0)^2 + (z_9 - z_0)^2}$$

$$\mathbf{P}_i^{\text{norm}} = \frac{\mathbf{P}_i^{\text{trans}}}{S} = \left( \frac{x_i^{\text{trans}}}{S}, \frac{y_i^{\text{trans}}}{S}, \frac{z_i^{\text{trans}}}{S} \right)$$

Flattening the 21 normalized landmarks yields a 63-dimensional coordinate basis:

$$\mathbf{f}_{\text{coords}} = \left[ x_0^{\text{norm}}, y_0^{\text{norm}}, z_0^{\text{norm}}, \dots, x_{20}^{\text{norm}}, y_{20}^{\text{norm}}, z_{20}^{\text{norm}} \right] \in \mathbb{R}^{63}$$

---

**3.2 Non-Euclidean Distance Metric Embeddings**

To accelerate classifier convergence and isolate finger flexion, 10 inter-joint Euclidean distance metrics ($d_1$ through $d_{10}$) are computed:

- **Digit Flexion Distances (Fingertip to Wrist):**

$$d_1 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Thumb})$$

$$d_2 = \Vert{}\mathbf{P}_8^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Index})$$

$$d_3 = \Vert{}\mathbf{P}_{12}^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Middle})$$

$$d_4 = \Vert{}\mathbf{P}_{16}^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Ring})$$

$$d_5 = \Vert{}\mathbf{P}_{20}^{\text{norm}} - \mathbf{P}_0^{\text{norm}}\Vert{}_2 \quad (\text{Pinky})$$

- **Precision Grasp Metrics (Thumb Tip to Opposing Tips):**

$$d_6 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_8^{\text{norm}}\Vert{}_2 \quad (\text{Thumb-Index Pinch})$$

$$d_7 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_{12}^{\text{norm}}\Vert{}_2 \quad (\text{Thumb-Middle})$$

$$d_8 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_{16}^{\text{norm}}\Vert{}_2 \quad (\text{Thumb-Ring})$$

$$d_9 = \Vert{}\mathbf{P}_4^{\text{norm}} - \mathbf{P}_{20}^{\text{norm}}\Vert{}_2 \quad (\text{Thumb-Pinky})$$

- **Abduction / Spread Metric:**

$$d_{10} = \Vert{}\mathbf{P}_8^{\text{norm}} - \mathbf{P}_{12}^{\text{norm}}\Vert{}_2 \quad (\text{Index-Middle Spread})$$

The complete feature representation is defined as:

$$\mathbf{X} = \left[ \mathbf{f}_{\text{coords}} \;\Vert\; d_1, d_2, \dots, d_{10} \right] \in \mathbb{R}^{73}$$

---

**3.3 Machine Learning Classification**

The 73D vectors are standardized to zero mean and unit variance ($\mu = 0, \sigma^2 = 1$). An RBF-kernel Support Vector Machine maps non-linearly separable postures into a higher-dimensional feature space:

$$K(\mathbf{x}, \mathbf{x}') = \exp\left(-\gamma \Vert{}\mathbf{x} - \mathbf{x}'\Vert{}^2\right), \quad \gamma = \frac{1}{73 \cdot \sigma^2(\mathbf{X})}$$

The optimization objective maximizes the geometric margin while penalizing misclassifications via soft-margin regularization ($C = 10.0$):

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\Vert{}\mathbf{w}\Vert{}^2 + C \sum_{k=1}^{M} \xi_k \quad \text{s.t.} \quad y_k(\mathbf{w}^T \phi(\mathbf{x}_k) + b) \ge 1 - \xi_k, \quad \xi_k \ge 0$$

---

**3.4 Temporal Intent Prediction & Slew Interpolation**

To prevent false-positive transitions and actuator jitter, the intent engine buffers probabilities across a rolling window $W$ of size $N=8$:

$$\bar{P}(c) = \frac{1}{N}\sum_{\tau=0}^{N-1} P_{t-\tau}(c)$$

Kinematic feature velocity $V_t$ detects intentional trajectory deceleration:

$$V_t = \Vert{}\mathbf{X}_t - \mathbf{X}_{t-1}\Vert{}_2$$

A trigger signal is emitted only when $\bar{P}(c) \ge 0.80$ and $V_t < 2.0$. The Arduino firmware interpolates joint angles without blocking execution:

$$\theta_i(t) = \theta_i(t-1) + \operatorname{sgn}\left(\theta_i^{\text{target}} - \theta_i(t-1)\right) \cdot \Delta\theta, \quad \Delta t = 10\text{ ms}$$

---

### Chapter 4: Experimental Results & Comparative Analysis

**4.1 Classification Performance**

Evaluated on a held-out test split of 222 samples across five distinct functional grasp topologies:

| Functional Class   | Precision | Recall    | F1-Score  | Test Samples   |
| ------------------ | --------- | --------- | --------- | -------------- |
| **OPEN**           | 1.000     | 1.000     | 1.000     | 42             |
| **CLOSE**          | 1.000     | 1.000     | 1.000     | 44             |
| **PINCH**          | 1.000     | 1.000     | 1.000     | 42             |
| **POINT**          | 1.000     | 1.000     | 1.000     | 44             |
| **STOP**           | 1.000     | 1.000     | 1.000     | 50             |
| **Overall Metric** | **1.000** | **1.000** | **1.000** | **Total: 222** |

- 5-Fold Stratified Cross-Validation Score: **$99.55\% \pm 0.66\%$**

---

**4.2 Empirical Computational Latency Breakdown**

Measured across $N = 1000$ continuous execution cycles:

| Pipeline Stage               | Mean ($\text{ms}$) | Std ($\text{ms}$) | Median / p50 ($\text{ms}$) | 95th Percentile ($\text{ms}$) | 99th Percentile ($\text{ms}$) |
| ---------------------------- | ------------------ | ----------------- | -------------------------- | ----------------------------- | ----------------------------- |
| **73D Feature Extraction**   | 0.071              | 0.030             | 0.064                      | 0.130                         | 0.160                         |
| **SVM Inference**            | 0.396              | 0.128             | 0.361                      | 0.620                         | 0.936                         |
| **Intent Prediction Engine** | 0.398              | 0.143             | 0.371                      | 0.568                         | 0.879                         |
| **Visualizer Render**        | 1.130              | 0.233             | 1.079                      | 1.457                         | 2.228                         |
| **Total Cycle Time**         | **1.995**          | **0.485**         | **1.889**                  | **2.640**                     | **4.032**                     |

- **Max Theoretical Pipeline Throughput:** $501.1\text{ FPS}$ (operating at $>16\times$ real-time camera refresh requirements).

---

**4.3 Comparison with Surface Electromyography (sEMG) Baselines**

| Evaluation Parameter              | Traditional sEMG Control                     | Proposed Computer Vision System                     |
| --------------------------------- | -------------------------------------------- | --------------------------------------------------- |
| **Sensor Invasiveness**           | Skin-contact electrodes (conductive gel)     | Non-contact monocular optical camera                |
| **Electrode Shift / Sweat Drift** | Severe degradation over time                 | Zero degradation (optically invariant)              |
| **Feature Extraction Cost**       | Bandpass filtering + Wavelet transforms      | Invariant geometric coordinates ($0.071\text{ ms}$) |
| **System Cycle Latency**          | $150 - 300\text{ ms}$ (due to EMG smoothing) | **$< 2.0\text{ ms}$ processing cycle**              |
| **Classification Accuracy**       | $85\% - 94\%$                                | **$100\%$ on test set ($99.55\%$ 5-fold CV)**       |
| **Hardware Overhead**             | Multi-channel ADC + instrumentation amps     | Standard USB camera + Arduino Uno                   |

---

### Next Step Options

1. **Viva Voce / Oral Defense Questions:** Review likely examiner questions (e.g., handling edge-case lighting, scaling to 15+ gestures, multi-user generalization).
2. **Abstract & Conclusion Drafting:** Generate formal dissertation Abstract, Introduction, and Conclusion sections.
