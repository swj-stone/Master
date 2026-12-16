### Step 1: Faithful Formalisation Requirements from the Source

I analyze the provided source document to determine what a faithful formalisation of the "single_peer" domain must contain, based on the standing assumptions, objects, solution concept, timing and information structure, and exact statements of theorems used as calibration targets.

---

#### **1. Objects and Standing Assumptions**

The model is defined over a ridge regression setting with a training matrix $Z$ and response vector $Y$. The key objects are:

- **Training matrix**: A matrix $Z \in \mathbb{R}^{n \times p}$, where $n$ is the number of rows (observations) and $p$ is the number of features (columns).
- **Peer definition**: A "peer" is a feature that is already included in the ridge model when evaluating a candidate feature $j$. This is a dynamic, conditional concept based on the current set of selected features.
- **Standardization**: The training columns are centered (mean-zero) and divided by their population standard deviation. Constant columns are mapped to zero. This results in a standardized matrix $Z$.
- **Penalty**: The ridge penalty is set to $\lambda = \sqrt{m}$, where $m = \min(n, m_{\text{limit}})$, with $m_{\text{limit}} = 768$ for $p \leq 32$ and $384$ for $p > 32$.
- **Row sampling**: When $n > m$, the row indices are divided into $m$ consecutive intervals of nearly equal size, and one row is drawn uniformly from each interval. Otherwise, all rows are used.

**Standing assumptions**:
- The model assumes that the feature selection process is based on conditional marginal gains, defined via the ridge objective.
- The peer set $H$ is sampled uniformly without replacement from the $p$ features when $p > 32$; for $p \leq 32$, $H$ contains all $p$ features.
- The selection process is based on a scoring function $s_j$ that is the minimum of:
  - The marginal gain in isolation ($\gain_j(\varnothing)$),
  - The mean gain conditional on a peer ($\frac{1}{h_j} \sum_{k \in H_j} \gain_j(\{k\})$).
- The final width $K$ is determined by a weighted sum of scores, with weights $w_j$ that depend on the feature's score $s_j$ and a baseline $b$ derived from expected random gain.

---

#### **2. Solution Concept**

The solution concept is **feature selection via conditional marginal gains** in a ridge regression setting. The key elements are:

- **Marginal gain in isolation** ($\gain_j(\varnothing)$): The improvement in the penalized training loss when feature $j$ is added alone to the model.
- **Conditional gain with a peer** ($\gain_j(\{k\})$): The improvement when feature $j$ is added to a model that already includes peer $k$.
- **Peer sampling**: For $p > 32$, a fixed set $H$ of 8 distinct column indices is drawn uniformly at random from the $p$ features. This set is shared across all candidates.
- **Ranking**: Each feature $j$ is scored as $s_j = \min\left\{ \gain_j(\varnothing), \frac{1}{h_j} \sum_{k \in H_j} \gain_j(\{k\}) \right\}$, where $h_j = |H_j| = p - 1$ (since $j$ is excluded from $H_j$).
- **Width selection**: For $p \leq 32$, the width $K$ is the number of features with the highest $s_j$ scores. For $p > 32$, a modified score $w_j = \frac{s_j^2}{s_j + b}$ is used, where $b$ is the expected marginal gain under a random permutation of the response, derived from $\mathbb{E}_\pi \|z_j^\top Y_\pi\|_2^2 = \frac{m \|Y\|_F^2}{m-1}$.

---

#### **3. Timing and Information Structure**

- **Timing**: The timing of the feature selection process is defined as the time from when the feature matrices are loaded into memory until the final predictions are generated for the test batch. This includes:
  - Selection of features (based on peer gains),
  - Column slicing (to extract the selected features),
  - Preprocessing (standardization),
  - Fitting the ridge model,
  - Prediction on the test set.
- **Information structure**: The information is structured such that:
  - The row sample is fixed and drawn from the training data in a deterministic way (based on interval division).
  - The peer set $H$ is fixed and drawn from a pseudorandom stream initialized from the configuration seed.
  - The selection process is evaluated on a fixed set of training rows and features, with no re-sampling during selection or prediction.

---

#### **4. Exact Statements of Theorems Used as Calibration Targets**

The paper provides several key theorems or equations that must be formally captured in the Lean formalisation:

1. **Marginal gain in isolation** (Equation \eqref{eq:empty}):
   $$
   \gain_j(\varnothing) = \frac{\|B_j\|_2^2}{A_{jj}}, \quad \text{where } A = Z^\top Z + \lambda I, B = Z^\top Y.
   $$

2. **Conditional gain with a peer** (Equation \eqref{eq:peer}):
   $$
   \gain_j(\{k\}) = \frac{\|B_j - (A_{jk}/A_{kk}) B_k\|_2^2}{A_{jj} - A_{jk}^2 / A_{kk}}, \quad k \ne j.
   $$

3. **Score function** (Equation \eqref{eq:score}):
   $$
   s_j = \min\left\{ \gain_j(\varnothing), \frac{1}{h_j} \sum_{k \in H_j} \gain_j(\{k\}) \right\}.
   $$

4. **Expected marginal gain under random permutation** (Equation \eqref{eq:null}):
   $$
   b = \frac{m \|Y\|_F^2}{(m-1)(m + \sqrt{m})}, \quad w_j = \frac{s_j^2}{s_j + b} \quad (p > 32).
   $$

5. **Width calculation** (Equation \eqref{eq:width}):
   $$
   K = \left\lceil \frac{(\sum_j w_j)^2}{\sum_j w_j^2} \right\rceil.
   $$

6. **Row sampling rule**:
   - If $n > m$, divide row indices into $m$ intervals of nearly equal size and draw one row uniformly from each.
   - Otherwise, use all rows.

7. **Standardization**:
   - Each column is centered (sum of entries is zero) and divided by its population standard deviation.
   - Constant columns are mapped to zero.

8. **Peer sampling**:
   - For $p \leq 32