After reading the source document titled "Feature selection with sampled single-peer ridge gains," I have extracted and analyzed the relevant content for the Setup Reviewer's first step.

Step 1: Read the source first, without opening the Setup. Write down, in your run directory, what a faithful formalisation must contain: the objects, the standing assumptions, the solution concept, the timing and information structure, and the exact statement of each theorem that is used as a calibration target.

Based on the provided source material, here is what a faithful formalisation must contain:

1. Objects:
   - A training matrix with n rows and p columns
   - A response vector Y (standardized target for regression or centered class-indicator columns for classification)
   - A standardized matrix Z (centered and divided by population standard deviation)
   - A peer set H of up to 8 distinct column indices when p > 32
   - A feature j being evaluated for inclusion in the model

2. Standing assumptions:
   - The model uses ridge regression with penalty λ = m
   - The training matrix is sampled with m rows (m = min(n, applicable limit))
   - For p ≤ 32, the peer set H contains all p columns
   - For p > 32, a single set H of eight distinct column indices is drawn uniformly without replacement
   - The feature selection process uses the smaller of the gain in isolation and the mean gain conditional on a peer

3. Solution concept:
   - The solution concept is feature selection based on ridge gains with a sampled peer approach
   - Features are scored by the minimum of their gain in isolation and their mean gain conditional on a peer
   - The width of the selected subset is determined by a weighted sum of the scores, with a bias correction for gains near the level expected under random permutation

4. Timing and information structure:
   - The timing includes selection, column slicing, preprocessing, fitting, and prediction
   - The selection process evaluates up to 768 training rows when p ≤ 32 and up to 384 when p > 32
   - The information structure is defined by the standardized training matrix Z and response vector Y

5. Exact statements of theorems used as calibration targets:
   - Equation (1): The gain from adding feature j is the drop in the minimum ridge objective after refitting the coefficients
   - Equation (2): The gain with an empty peer set is given by kBj k²₂ / Ajj
   - Equation (3): The gain with a single peer k is given by kBj − (Ajk /Akk)Bk k²₂ / (Ajj − A²jk /Akk)
   - Equation (4): The ranking of features is based on the minimum of the gain in isolation and the mean gain conditional on a peer
   - Equation (5): The relationship between marginal and conditional gains when the peer set misses correlated peers of j
   - Equation (6): The calculation of the width wj for p > 32, which includes a bias correction term b
   - Equation (7): The number of columns retained K is determined by the sum of the squared weights

These elements form the foundation of a faithful formalisation of the feature selection process described in the paper. The formalisation captures the core mechanics of the sampled single-peer ridge gain method as presented in the source material.