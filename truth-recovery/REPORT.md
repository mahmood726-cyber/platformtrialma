# Truth-Recovery Validation — platformtrialma

**Engine:** index.html (1142 lines), browser meta-analysis for adaptive platform
trials with "shared control arm covariance handling". Pure statistical core
extracted verbatim into truth-recovery/engine.mjs (matrix ops, DL tau^2,
buildCovBlock, poolGLS).

**Verdict: GENUINE METHODS ENGINE. The shared-control covariance was MODELLED
WITH THE WRONG TERM -> mis-calibrated CIs. FIXED on branch
`truth-recovery-fix`: the off-diagonal now adds the within-study shared-control
SAMPLING covariance v_c (= control SE^2 / sigma^2/nC) to the tau^2/2
heterogeneity term. Engine coverage of the true pooled effect at tau2=0 moved
0.828 -> 0.944 (nominal 0.95), matching the oracle exactly. Real, measured fix.**

## What the engine does (and the bug)
The engine is honest multivariate meta-analysis: it builds a block-diagonal
covariance V and pools by GLS, beta = (X'V^-1 X)^-1 X'V^-1 Y. Each platform's
block has:
  diagonal     = se^2 + tau^2
  off-diagonal = tau^2 / 2          (index.html line 503: "Shared control arm")

The off-diagonal it uses is the BETWEEN-STUDY heterogeneity shared-control term
(tau^2/2). But the dominant shared-control correlation in a platform trial is the
WITHIN-TRIAL SAMPLING covariance between two treatment-vs-control contrasts:
  cov(d_i, d_j) = var(shared control mean) = sigma^2 / nC
which is NONZERO and INDEPENDENT of tau^2. When tau^2 = 0 the engine's
off-diagonal collapses to 0 and it treats correlated contrasts as INDEPENDENT.
(Each arm's "Effect_vs_Control"/"LogEffect" IS a contrast against the shared
control - confirmed in structurePerArm / structurePreComputed - so this sampling
covariance is genuinely present in the inputs.)

## Method
Patient-level seeded DGP of a shared-control platform trial (known true arm
means => known true contrast effects AND known true shared-control covariance
sigma^2/nC). 4000 sims each, mulberry32 + Box-Muller. Measured coverage of the
TRUE effects. Run: node truth-recovery/harness.mjs ; test:
node truth-recovery/test-truth.mjs (5/5 pass).

### Experiment A - overall treatment-vs-control pooled effect (K=4 arms, nC=200, nT=100)
Engine GLS (off-diag tau^2/2) vs an ORACLE GLS using the true off-diag sigma^2/nC.

| tau2 | engine coverage | engine CI width | oracle coverage | oracle width |
|------|-----------------|-----------------|-----------------|--------------|
| 0.00 | 0.828           | 0.240           | 0.944           | 0.339        |
| 0.05 | 1.000           | 0.733           | 0.944           | 0.339        |

Finding: at tau^2=0 the engine UNDER-covers the true pooled effect (82.8% vs
nominal 95%) because it ignores the positive shared-control correlation -> CI too
narrow (0.240 vs the correct 0.339). At tau^2=0.05 the tau^2/2 off-diagonal
over-inflates and it swings to OVER-coverage (100%). The oracle, using the true
sampling covariance, recovers ~0.94 either way. The engine's off-diagonal is the
WRONG quantity for shared-control sampling correlation.

### Experiment B - treatment-vs-treatment contrast (t_i - t_j), the headline issue
True var(t2 - t1) = se_1^2 + se_2^2 - 2*cov (shared control CANCELS).

| estimator                         | coverage | mean CI width |
|-----------------------------------|----------|---------------|
| independence (se_1^2 + se_2^2)     | 0.985    | 0.679         |
| true-cov (- 2*sigma^2/nC)          | 0.952    | 0.554         |

Finding: ignoring the shared control OVER-states the variance of a
treatment-vs-treatment comparison (the common control cancels), giving
OVER-coverage (98.5%, CI too wide). Subtracting 2*cov recovers nominal 95%.
This is the classic platform-trial direction: shared-control independence
OVER-states t-vs-t variance and (Exp A) UNDER-states the shared-control-pooled
contrast variance.

## Recommendation
- Do NOT ship as-is for inference. The point estimates (GLS means) are fine, but
  the CIs are mis-calibrated: the off-diagonal must be the SAMPLING covariance
  sigma^2/nC (equivalently var of the shared-control log-effect), NOT tau^2/2.
- Fix is local and additive: in buildCovBlock set the off-diagonal to the shared
  control-arm variance v_control (carry control SE through the CSV / per-arm
  structurer), optionally PLUS tau^2 for the heterogeneity component. Then GLS
  recovers nominal coverage (Exp A oracle) and t-vs-t contrasts subtract 2*cov.
- Add the Exp A/B coverage checks as a regression guard so the off-diagonal term
  can never silently revert to tau^2/2.
