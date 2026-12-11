## 7/12/2025
### Pipeline Details
#### Basic Knowledge

1. A binary star system consists of two stars orbiting their common centre of mass.
2. Primary eclipse is when the brighter star is obsecured, producing the deeper brightness reduction.
3. Secondary eclipse is when the fainter star is obscured, producing a shallower brightness reduction.

#### Overall Pipeline

1. Download and clean observations
2. Find an approximate orbital period
3. Detrend and phase fold
4. Find primary and second orbital periods
5. Measure individual eclipse periods
6. Fit ephemerides and select methods

#### Stage 1: Download and clean observations

1.1 The pipeline downloads the data for a specific star system from TESS. 

1.2 The pipeline cleans the data, which include the following steps:
![image-20261208161236048](C:\Users\kiwirafe\Downloads\Typora\image-20261208161236048.png)

#### Stage 2: Find an approximate orbital period

2.1 Estimate a sensible search range: detects all the local maxima, and  mark the ones under a certain threshold as candidate eclipses.

2.2 Box Least Squares (BLS): estimate the eclipses as boxes, and loop through different parameters (period, duration, starting time) so that the boxes fit the eclipses the best.

2.3 During BLS, the algorithm find harmonic aliases:
![image-20261209140152035](C:\Users\kiwirafe\Downloads\Typora\image-20261209140152035.png)
thus we must find the correct one.

Phase Folding: fold all the eclipses according to each period alias, and see which one has exactly one primary eclipse and one secondary eclipse.

2.4  Transit Least Squares (TLS): loop through different parameters and find the best fitting for the eclipses. TLS searches only within ±1% of the corrected BLS period.

#### Stage 3: Detrending and phase folding

3.1 Detrending: unwanted trends outside eclipses may affect the depth of the eclipses, so we must neutralize them. In this pipeline, we mask out the eclipses and then run a smoothing algorithm called Savitzky–Golay filter. 
![image-20261209150507140](C:\Users\kiwirafe\Downloads\Typora\image-20261209150507140.png)

3.2 Phase Folding: fold all eclipses.

#### Stage 4: Separating primary and secondary eclipses

4.1 Identify the primary eclipse:

1. Divide the phase axis into small bins, each with width 0.001.
2. Calculate the median flux in each bin. 
3. Identify the lowest point of the binned curve and mark it as $\phi$. This gives an approximate location of the primary eclipse.
4. Calculate half-depth and find the two points on the left and right of the minimum that are just below the half-depth. Calculate the distance between these two points and mark it as $W$.
5. Assume everything between $\phi - 3W$ and $\phi + 3W$ as the primary eclipse, and mask it.

4.2 Calculate the period of the secondary eclipse: unfold the light curve (because we need the unfolded curve to determine the frequency) and run TLS again to identify the period of the secondary eclipse.

4.3 Identify the secondary eclipse:

1. Slide a window through the light curve.
2. For each window, calculate the rank percentile of the brightness. 
3. Find the window with the minimum rank percentile and mark it as $\phi$. This gives an approximate location of the secondary eclipse.
4. Calculate half-depth and find the small windows of observations whose fluxes are closest to the half-depth value.
5. Mask the secondary eclipse.

4.4 Calculate the period of the primary eclipse: unfold the light curve and run TLS again to identify the period of the primary eclipse.

**Stage 5: Extract individual eclipses**

5.1 Extract local windows: Use the predicted eclipse period, duration, and starting time to find the center of the eclipses, and extract a window around the eclipses. ($0.1P$ to the left and right of local maxima for regular algorithms, $0.2P$ for BATMAN, where $P$ is the predicted period)

5.2 Reject poorly observed eclipses: check how many observations on left and right of the predicted center and reject if there's not enough or the observation is too sparse.

#### Stage 6: Eclipse fitting

This stage estimates the precise mid-eclipse time (midpoint) of each individual eclipse, along with its measurement uncertainty.

6.1 Different timing methods (algorithms to fit the eclipses):

1. Half-depth (`hd`): Calculate half-depth and find the two points on the left and right of the minimum that are just below the half-depth. Return the halfway between the left and right points as the eclipse midpoint.

2. Folding Symmetry (`fold`): Loop through different candidate midpoints, fold the curve around the midpoint (like folding a paper in half), and calculate the difference between the reflected ingress and egress curves. Return the midpoint with the minimum difference.

3. Cross-correlation (`cc`): Find a global eclipse fitting and use it as an estimate, continue to shift the template horizontally until it best matches the individual observations

4. Ingress/egress (`gress`): Similar to cross-correlation, but fits the ingress and egress instead of fitting the entire eclipse.

5. BATMAN (`batman`): Uses physics concept to fit the eclipses.

   1. Global eclipse fitting:

      1. Pool all the primary eclipses together and attempt to fit a general eclipse for the primary eclipses.
      2. Pool all the secondary eclipses together and attempt to fit a general eclipse for the secondary eclipses.
      
   2. Individual eclipse fitting:

      Use the global eclipse fitting as an estimate, attempt to fit each individual eclipse. The pipeline attempts to balance between the data fitting error (difference between the fitting model and the actual data) and the deviation from the global model (difference between the fitting model and the global model).
      ![image-20261209160038328](C:\Users\kiwirafe\Downloads\Typora\image-20261209160038328.png)

6. Conclusion
   ![image-20261209164952960](C:\Users\kiwirafe\Downloads\Typora\image-20261209164952960.png)

The pipeline apply all 5 timing methods to both the primary eclipse and the secondary eclipse. Then the pipeline selects the best timing method for each kind of eclipses (or same timing method for both kinds of eclipses if specified). 



## 8/12/2026
### Testing the Pipeline

#### Progress

1. Created a script that automatically run the pipeline on given TIC IDs and create `summary.csv`.
2. Run 3 different experiments
   1. First experiment on 10 selected stars in the Thornton et al. (2026) paper.
   2. Second experiment on 4 outlier stars.
   3. Third experiment on all 36 stars listed in the Thornton et al. (2026) paper.

#### Findings

Summarized issues and their associated root causes:
![image-20261208163451663](C:\Users\kiwirafe\Downloads\Typora\image-20261208163451663.png)

Overall we can summarize the issues into two main sections:

1. The pipeline failed to estimate the correct orbital period, leading to further failures down the pipeline. This could be due to the following reasons:
   1. Insufficient data in a sector (e.g. there could be just one eclipse detected in a sector).
   2. Fixed window frame when searching for and estimating eclipses. 
2. If one timing method fails, then the entire pipeline halts.

#### Future Plan

1. Make the timing methods independent, so that if one fails, the pipeline will select the best from the remaining ones.
2. Investigate the root cause for the failure of estimating the correct orbital method.



## 10/12/2026

### Timing Method Isolation

#### Overall Plan

1. First run BATMAN for global fit and individual fit. (This can be turned off through parameters). 
   1. This can be turned off through parameters. If turned off, the pipeline will straight use TLS for predicting midpoints.
   2. If BATMAN fails to fit the global eclipse, fall back to TLS.
   3. If BATMAN fails to fit individual eclipses, fall back to TLS for that specific eclipse.
2. After BATMAN/TLS processing, separate four timing methods into individual functions. If one timing method fails, discard this method and choose the best one from the other ones. 
3. CC and Gress share a preprocessing function.

| Current Pipeline                                             | Proposed Pipeline                                            |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| ![image-20261210134317432](C:\Users\kiwirafe\Downloads\Typora\image-20261210134317432.png) | ![image-20261210135517511](C:\Users\kiwirafe\Downloads\Typora\image-20261210135517511.png) |

#### Stage 1: Implement BATMAN fallback

This stage implements the BATMAN fallback. So there's two options, `disable_batman` and `disable_refinement`. If`disable_batman` is true, then we run TLS to predict midpoints and run the four classical timing methods. If `disable_refinement` is true, then we run TLS to predict midpoints and run the four classical timing methods, while running BATMAN in parallel (completely separate from BATMAN and the four classical timing methods). If none is disabled, then we run BATMAN first to predict the midpoints (save the result for comparison as well), and then run the four classical timing methods.
![image-20261210151136110](C:\Users\kiwirafe\Downloads\Typora\image-20261210151136110.png)

#### Stage 2: Extract Common Preprocessing

This stage extracts common preprocessing steps for the four classical timing methods. Common preprocessing steps include:

1. Window extraction: select a window around the midpoint predictions for further analysis.
2. Array checking: check that time, flux and error arrays are aligned.
3. Value checking: check that values in the arrays are finite.
4. Cadence estimation: cadence is the time interval between consecutive observations. Calculate relevant cadence information.
5. Coverage information: coverage describes how much of the eclipse was actually observed. Calculate relevant coverage information.

#### Stage 3: Separate the Timing Methods

This stage separates the timing methods into individual functions.

CC and Gress will share a sub-preprocessing function that prepares the data specifically for CC and Gress.

#### Stage 4: Individual Error Handling

This stage covers error handling. The new pipeline's error handling work like this. If the overall method function fails, discard this method completely. If one of the eclipses fails, then skip over this eclipse and continue the rest. The new pipeline does **not** use another timing function to fit the eclipse with error. 

Then, Weighted RMS (Weighted Root Mean Square) is calculated from the successful eclipses for each timing method. The disadvantage of this is that it's possible for timing methods to have a better Weighted RMS by rejecting eclipses. A possible further improvement is to have a minimum passing threshold.

#### Stage 5: Adapt O-C Calculations

5.1 Validate Data: first check if the timing methods produces sufficient distinct eclipse epochs, etc.

5.2 Preserve Default Method Selection: keep `get_single_best_method = True`. (This means select the same best  method for both primary and secondary eclipses)

5.3 Fix Default Fallback: fix `fallback_index = 4`, since there might be less eligible timing methods.

#### Stage 6 Testing

Test with 36 stars listed in the Thornton et al. (2026) paper.

### 

### 11/12/2026



