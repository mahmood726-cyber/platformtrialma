// harness.mjs — Truth-recovery harness for platformtrialma.
//
// Wires the repo's OWN poolGLS / buildCovBlock against a known-truth shared-
// control platform-trial DGP and measures coverage of the TRUE effects.
//
// The engine builds each platform's covariance block with diagonal se^2+tau^2
// and OFF-DIAGONAL = tau^2/2 (a between-study heterogeneity term). The real
// shared-control SAMPLING covariance between two treatment-vs-control contrasts
// is cov = var(control mean) = sigma^2/nC, which is NONZERO and INDEPENDENT of
// tau^2. So we test three things:
//
//   A. Overall pooled treatment-vs-control effect: engine GLS (off-diag tau^2/2)
//      vs an ORACLE GLS that uses the TRUE off-diagonal sigma^2/nC. Coverage of
//      the true mean treatment effect.
//
//   B. Treatment-vs-treatment contrast (t_i - t_j): the headline platform issue.
//      True var = se_i^2 + se_j^2 - 2*cov. A method that ignores the shared
//      control uses se_i^2 + se_j^2 (independence) and MIS-STATES this variance.
//      Measure coverage of the true t_i - t_j under (independence) vs (true cov).

import { poolGLS, buildCovBlock, invertMatrix, matMul, matT } from './engine.mjs';
import { makeRng, generatePlatform } from './dgp-platform.mjs';

const covered = (lo, hi, truth) => truth >= lo && truth <= hi;

// Oracle GLS pool of one platform's K shared-control contrasts using the TRUE
// covariance (diagonal se^2, off-diagonal = trueCov). Returns {beta, se}.
function oracleGLS(arms, trueCov) {
  const K = arms.length;
  const V = [];
  for (let i = 0; i < K; i++) {
    V.push([]);
    for (let j = 0; j < K; j++) {
      V[i].push(i === j ? arms[i].se * arms[i].se : trueCov);
    }
  }
  const Vinv = invertMatrix(V);
  const Y = arms.map(a => [a.effect]);
  const X = arms.map(() => [1]);
  const Xt = matT(X);
  const XtVinv = matMul(Xt, Vinv);
  const XtVinvX = matMul(XtVinv, X);
  const XtVinvY = matMul(XtVinv, Y);
  const betaVar = 1 / XtVinvX[0][0];
  return { beta: XtVinvY[0][0] * betaVar, se: Math.sqrt(betaVar) };
}

// ================= Experiment A =================
// Single platform, K shared-control treatment arms, all true effects equal to
// muBar so the pooled target is well defined. Coverage of muBar.
export function experimentOverall({ K = 4, nC = 200, nT = 100, sigma = 1.0,
                                    muBar = -0.30, tau2 = 0.0,
                                    nSim = 4000, seed0 = 13579 } = {}) {
  const thetaC = 0;
  const thetaT = Array.from({ length: K }, () => muBar); // homogeneous truth
  const nTarr = Array.from({ length: K }, () => nT);
  let covEngine = 0, covOracle = 0, wEngine = 0, wOracle = 0;
  for (let s = 0; s < nSim; s++) {
    const rng = makeRng(seed0 + s * 7919);
    const { platform, sharedControlCov } =
      generatePlatform('P', thetaC, thetaT, nC, nTarr, sigma, rng);
    // Engine GLS (its own off-diagonal = tau2/2)
    const r = poolGLS([platform], tau2, false);
    const eLo = r.overall.beta - 1.96 * r.overall.se;
    const eHi = r.overall.beta + 1.96 * r.overall.se;
    if (covered(eLo, eHi, muBar)) covEngine++;
    wEngine += eHi - eLo;
    // Oracle GLS (true shared-control covariance)
    const o = oracleGLS(platform.arms, sharedControlCov);
    const oLo = o.beta - 1.96 * o.se, oHi = o.beta + 1.96 * o.se;
    if (covered(oLo, oHi, muBar)) covOracle++;
    wOracle += oHi - oLo;
  }
  return { K, nC, nT, tau2, muBar, nSim,
           covEngine: covEngine / nSim, covOracle: covOracle / nSim,
           meanWidthEngine: wEngine / nSim, meanWidthOracle: wOracle / nSim };
}

// ================= Experiment B =================
// Treatment-vs-treatment contrast t_i - t_j on a single platform.
// d_i, d_j are the engine's contrasts (vs shared control). The TRUE contrast
// t_i - t_j = d_i - d_j, true var = se_i^2 + se_j^2 - 2*cov.
// "independence" estimator: var = se_i^2 + se_j^2 (ignores shared control).
// "true-cov" estimator: var = se_i^2 + se_j^2 - 2*cov.
export function experimentContrast({ nC = 200, nT = 100, sigma = 1.0,
                                     muT1 = -0.20, muT2 = -0.50, tau2 = 0.0,
                                     nSim = 4000, seed0 = 24681 } = {}) {
  const thetaC = 0;
  const trueContrast = muT2 - muT1; // t2 - t1
  let covIndep = 0, covTrue = 0, wIndep = 0, wTrue = 0;
  for (let s = 0; s < nSim; s++) {
    const rng = makeRng(seed0 + s * 6271);
    const { platform, sharedControlCov } =
      generatePlatform('P', thetaC, [muT1, muT2], nC, [nT, nT], sigma, rng);
    const [a1, a2] = platform.arms;
    const dContrast = a2.effect - a1.effect;
    const vIndep = a1.se * a1.se + a2.se * a2.se;
    const vTrue = a1.se * a1.se + a2.se * a2.se - 2 * sharedControlCov;
    const seI = Math.sqrt(vIndep), seT = Math.sqrt(Math.max(1e-12, vTrue));
    if (covered(dContrast - 1.96 * seI, dContrast + 1.96 * seI, trueContrast)) covIndep++;
    if (covered(dContrast - 1.96 * seT, dContrast + 1.96 * seT, trueContrast)) covTrue++;
    wIndep += 2 * 1.96 * seI;
    wTrue += 2 * 1.96 * seT;
  }
  return { nC, nT, trueContrast, nSim,
           covIndep: covIndep / nSim, covTrue: covTrue / nSim,
           meanWidthIndep: wIndep / nSim, meanWidthTrue: wTrue / nSim };
}

// CLI run
if (process.argv[1]?.endsWith('harness.mjs')) {
  console.log('=== Exp A: overall t-vs-control pooled effect, engine vs oracle GLS ===');
  for (const tau2 of [0.0, 0.05]) {
    const r = experimentOverall({ tau2 });
    console.log(`tau2=${tau2.toFixed(2)} | engine cov=${r.covEngine.toFixed(3)} ` +
      `(w=${r.meanWidthEngine.toFixed(3)}) | oracle cov=${r.covOracle.toFixed(3)} ` +
      `(w=${r.meanWidthOracle.toFixed(3)})`);
  }
  console.log('\n=== Exp B: treatment-vs-treatment contrast coverage ===');
  const c = experimentContrast({});
  console.log(`true t2-t1=${c.trueContrast.toFixed(2)} | ` +
    `independence cov=${c.covIndep.toFixed(3)} (w=${c.meanWidthIndep.toFixed(3)}) | ` +
    `true-cov cov=${c.covTrue.toFixed(3)} (w=${c.meanWidthTrue.toFixed(3)})`);
}
