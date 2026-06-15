// test-truth.mjs — assertions for the platformtrialma truth-recovery harness.
// Run: node truth-recovery/test-truth.mjs   (exit 0 = all pass)

import { experimentOverall, experimentContrast } from './harness.mjs';

let pass = 0, fail = 0;
function check(name, cond, detail) {
  if (cond) { pass++; console.log(`  PASS ${name}` + (detail ? ` (${detail})` : '')); }
  else { fail++; console.log(`  FAIL ${name}` + (detail ? ` (${detail})` : '')); }
}

// 1. FIXED: with tau2=0 the engine now places the shared-control SAMPLING
//    covariance v_c = sigma^2/nC on the off-diagonal, so it recovers nominal
//    coverage (~0.95) of the true pooled treatment effect instead of the old
//    0.828 under-coverage. (Regression guard: the off-diagonal must NOT revert
//    to the bare tau^2/2 heterogeneity term, which collapses to 0 here.)
const a0 = experimentOverall({ tau2: 0.0 });
check('engine recovers ~0.95 coverage of overall effect at tau2=0 (fixed)',
      a0.covEngine >= 0.93 && a0.covEngine <= 0.97, `engine cov=${a0.covEngine.toFixed(3)}`);

// 2. An oracle GLS that uses the TRUE shared-control covariance recovers
//    nominal coverage of the true effect (~0.95).
check('oracle GLS (true shared-control cov) recovers ~0.95 coverage',
      a0.covOracle >= 0.93 && a0.covOracle <= 0.97,
      `oracle cov=${a0.covOracle.toFixed(3)}`);

// 3. FIXED: the engine's CI now MATCHES the correctly-covariance'd oracle at
//    tau2=0 (both use v_c on the off-diagonal), instead of being too narrow.
check('engine CI matches oracle at tau2=0 (fixed)',
      Math.abs(a0.meanWidthEngine - a0.meanWidthOracle) < 1e-6,
      `engine w=${a0.meanWidthEngine.toFixed(3)} ~= oracle w=${a0.meanWidthOracle.toFixed(3)}`);

// 4. Treatment-vs-treatment contrast: ignoring the shared control OVER-states
//    the variance (shared control cancels), so an independence CI OVER-covers,
//    while subtracting 2*cov recovers ~0.95.
const c = experimentContrast({});
check('independence OVER-covers the t-vs-t contrast (>0.97)',
      c.covIndep > 0.97, `indep cov=${c.covIndep.toFixed(3)}`);
check('true-covariance t-vs-t contrast recovers ~0.95',
      c.covTrue >= 0.93 && c.covTrue <= 0.97,
      `true-cov cov=${c.covTrue.toFixed(3)}`);

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail === 0 ? 0 : 1);
