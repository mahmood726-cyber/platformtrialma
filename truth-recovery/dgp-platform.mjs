// dgp-platform.mjs — Standalone seeded known-truth DGP for a PLATFORM TRIAL
// with a single SHARED CONTROL arm and K treatment arms.
//
// Patient-level Gaussian model (arm means; works the same on any additive
// scale such as log-odds / log-rate after the delta method):
//   true control mean   thetaC
//   true treatment means thetaT[k]
//   observed arm means:  ybarC  ~ N(thetaC,  sigma^2 / nC)
//                        ybarT[k] ~ N(thetaT[k], sigma^2 / nT[k])
//
// Each treatment-vs-control CONTRAST handed to the engine:
//   d[k]  = ybarT[k] - ybarC          (engine's "Effect_vs_Control")
//   se[k] = sqrt(sigma^2/nT[k] + sigma^2/nC)   (engine's "SE")
// TRUE contrast effect:  muTrue[k] = thetaT[k] - thetaC.
//
// KEY: because every contrast subtracts the SAME ybarC, the contrasts are
// CORRELATED with TRUE covariance
//        cov(d[i], d[j]) = var(ybarC) = sigma^2 / nC        (i != j)
// which is NONZERO and INDEPENDENT of between-study tau^2. A method that sets
// the off-diagonal to 0 (independence) or to tau^2/2 (heterogeneity only) does
// NOT use this sampling covariance and will mis-calibrate contrast CIs.
//
// Seeded mulberry32 + Box-Muller, reproducible.

export function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  let u1 = rng(), u2 = rng();
  if (u1 < 1e-12) u1 = 1e-12;
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// Generate one platform with a shared control + K treatments.
// thetaT: array of K true treatment means; thetaC: true control mean.
// nC, nT[k]: arm sizes; sigma: patient-level SD (same across arms).
// Returns the engine-shaped platform {name, arms:[{name,se,effect,...}]},
// plus the TRUE contrast effects and the TRUE shared-control covariance.
export function generatePlatform(name, thetaC, thetaT, nC, nT, sigma, rng) {
  const K = thetaT.length;
  const ybarC = thetaC + (sigma / Math.sqrt(nC)) * randn(rng);
  const arms = [];
  const muTrue = [];
  for (let k = 0; k < K; k++) {
    const ybarT = thetaT[k] + (sigma / Math.sqrt(nT[k])) * randn(rng);
    const d = ybarT - ybarC;
    const se = Math.sqrt((sigma * sigma) / nT[k] + (sigma * sigma) / nC);
    arms.push({
      name: `${name}_T${k + 1}`, type: 'Treatment',
      effect: d, se,
      startMonth: 0, endMonth: 12, n: nT[k],
    });
    muTrue.push(thetaT[k] - thetaC);
  }
  const sharedControlCov = (sigma * sigma) / nC; // true off-diagonal
  // Carry the shared-control sampling variance so the engine's buildCovBlock
  // can place it on the off-diagonal (v_c), as it would from a real control arm.
  return { platform: { name, arms, control: null, vControl: sharedControlCov },
           muTrue, sharedControlCov };
}
