// engine.mjs — VERBATIM extraction of the pure statistical core of
// platformtrialma/index.html (lines ~272-660): matrix ops, DL tau^2,
// the shared-control covariance block builder, and the GLS pool. Additive,
// no edits to the functions themselves.
//
// Minimal DOM stub so the file loads standalone (the engine functions
// below do not touch the DOM; the host page does).
const document = { getElementById: () => ({ value: '0.05' }) };

// ===== MATRIX OPERATIONS =====
function matCreate(rows, cols) {
  const m = [];
  for (let i = 0; i < rows; i++) {
    m.push(new Array(cols).fill(0));
  }
  return m;
}

function matCopy(m) {
  return m.map(r => [...r]);
}

// Invert 1x1
function inv1(m) {
  if (Math.abs(m[0][0]) < 1e-15) return null;
  return [[1 / m[0][0]]];
}

// Invert 2x2
function inv2(m) {
  const det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
  if (Math.abs(det) < 1e-15) return null;
  return [
    [m[1][1] / det, -m[0][1] / det],
    [-m[1][0] / det, m[0][0] / det]
  ];
}

// Invert 3x3
function inv3(m) {
  const a = m[0][0], b = m[0][1], c = m[0][2];
  const d = m[1][0], e = m[1][1], f = m[1][2];
  const g = m[2][0], h = m[2][1], k = m[2][2];
  const det = a*(e*k - f*h) - b*(d*k - f*g) + c*(d*h - e*g);
  if (Math.abs(det) < 1e-15) return null;
  const inv = [
    [(e*k - f*h)/det, (c*h - b*k)/det, (b*f - c*e)/det],
    [(f*g - d*k)/det, (a*k - c*g)/det, (c*d - a*f)/det],
    [(d*h - e*g)/det, (b*g - a*h)/det, (a*e - b*d)/det]
  ];
  return inv;
}

// Gauss-Jordan inversion for larger matrices
function invertMatrix(m) {
  const n = m.length;
  if (n === 1) return inv1(m);
  if (n === 2) return inv2(m);
  if (n === 3) return inv3(m);

  // Gauss-Jordan elimination
  const aug = matCreate(n, 2 * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) aug[i][j] = m[i][j];
    aug[i][n + i] = 1;
  }

  for (let col = 0; col < n; col++) {
    // Partial pivoting
    let maxVal = Math.abs(aug[col][col]);
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(aug[row][col]) > maxVal) {
        maxVal = Math.abs(aug[row][col]);
        maxRow = row;
      }
    }
    if (maxVal < 1e-15) return null; // Singular
    if (maxRow !== col) {
      [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];
    }

    const pivot = aug[col][col];
    for (let j = 0; j < 2 * n; j++) aug[col][j] /= pivot;

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = 0; j < 2 * n; j++) aug[row][j] -= factor * aug[col][j];
    }
  }

  const result = matCreate(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) result[i][j] = aug[i][n + j];
  }
  return result;
}

// Matrix multiply
function matMul(a, b) {
  const m = a.length, n = b[0].length, p = b.length;
  const r = matCreate(m, n);
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++)
      for (let k = 0; k < p; k++)
        r[i][j] += a[i][k] * b[k][j];
  return r;
}

// Matrix transpose
function matT(m) {
  const rows = m.length, cols = m[0].length;
  const r = matCreate(cols, rows);
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++)
      r[j][i] = m[i][j];
  return r;
}

// Ensure positive definiteness by clamping eigenvalues (for 2x2 and small)
// Using nearPD approach: Higham's algorithm (simplified)
function ensurePD(m) {
  const n = m.length;
  // Check if already PD via Cholesky attempt
  if (choleskyCheck(m)) return m;

  // Simple fix: add small diagonal
  const fixed = matCopy(m);
  let eps = 1e-8;
  for (let iter = 0; iter < 20; iter++) {
    for (let i = 0; i < n; i++) fixed[i][i] = m[i][i] + eps;
    if (choleskyCheck(fixed)) return fixed;
    eps *= 10;
  }
  return fixed;
}

function choleskyCheck(m) {
  const n = m.length;
  const L = matCreate(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) sum += L[i][k] * L[j][k];
      if (i === j) {
        const val = m[i][i] - sum;
        if (val <= 0) return false;
        L[i][j] = Math.sqrt(val);
      } else {
        L[i][j] = (m[i][j] - sum) / L[j][j];
      }
    }
  }
  return true;
}

// ===== DerSimonian-Laird TAU^2 ESTIMATION =====
function estimateTauDL(effects, variances) {
  const k = effects.length;
  if (k < 2) return 0;

  const w = variances.map(v => 1 / v);
  const sumW = w.reduce((a, b) => a + b, 0);
  const weightedMean = effects.reduce((s, e, i) => s + w[i] * e, 0) / sumW;

  let Q = 0;
  for (let i = 0; i < k; i++) {
    Q += w[i] * Math.pow(effects[i] - weightedMean, 2);
  }

  const sumW2 = w.reduce((s, wi) => s + wi * wi, 0);
  const C = sumW - sumW2 / sumW;
  const tau2 = Math.max(0, (Q - (k - 1)) / C);
  return tau2;
}

// ===== NON-CONCURRENT CONTROL ADJUSTMENT =====
function computeDriftAdjustment(platform) {
  // Estimate temporal drift from the control arm
  // If all arms start at same time, no adjustment needed
  const arms = platform.arms;
  if (arms.length < 2) return arms.map(() => 0);

  const control = platform.control;
  if (!control) return arms.map(() => 0);

  // Check if any non-concurrency exists
  const starts = arms.map(a => a.startMonth);
  const allSame = starts.every(s => s === starts[0]);
  if (allSame) return arms.map(() => 0);

  // Estimate drift: use the difference in effects between arms that started
  // at different times as a proxy (simplified approach)
  // Drift rate = slope of effect vs. start month
  // Using weighted regression of effect on start time
  const n = arms.length;
  let sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
  for (let i = 0; i < n; i++) {
    const x = arms[i].startMonth;
    const y = arms[i].effect;
    sumX += x; sumY += y; sumXY += x * y; sumXX += x * x;
  }
  const meanX = sumX / n;
  const denom = sumXX - n * meanX * meanX;
  if (Math.abs(denom) < 1e-10) return arms.map(() => 0);

  const driftRate = (sumXY - n * meanX * (sumY / n)) / denom;

  // Control midpoint
  const controlMid = control ? (control.startMonth + control.endMonth) / 2 : 0;

  // Correction for each arm
  return arms.map(arm => {
    const armMid = (arm.startMonth + arm.endMonth) / 2;
    const deltaT = armMid - controlMid;
    return driftRate * deltaT;
  });
}

// ===== GLS POOLING WITH SHARED CONTROL COVARIANCE =====
// Shared-control SAMPLING covariance v_c between two treatment-vs-control
// contrasts on the same platform: cov(d_i, d_j) = var(shared control mean).
// Resolution order: explicit platform.vControl; else the Control arm's se^2
// (per-arm CSV path); else recovered from controlN/treatmentN under the
// equal-variance contrast model se^2 = sigma^2/nT + sigma^2/nC; else 0.
function sharedControlVar(platform) {
  if (typeof platform.vControl === 'number' && isFinite(platform.vControl)) {
    return Math.max(0, platform.vControl);
  }
  if (platform.control && isFinite(platform.control.se)) {
    return platform.control.se * platform.control.se;
  }
  const a = platform.arms && platform.arms[0];
  if (a && isFinite(a.se) && a.controlN > 0 && a.treatmentN > 0) {
    // se^2 = sigma^2/nT + sigma^2/nC  =>  v_c = sigma^2/nC = se^2 * nT/(nT+nC)
    return (a.se * a.se) * a.treatmentN / (a.treatmentN + a.controlN);
  }
  return 0;
}

function buildCovBlock(platform, tau2) {
  const K = platform.arms.length;
  if (K === 0) return { V: [], effects: [], arms: [] };
  if (K === 1) {
    const v = platform.arms[0].se * platform.arms[0].se + tau2;
    return {
      V: [[v]],
      effects: [platform.arms[0].effect],
      arms: [platform.arms[0]]
    };
  }

  // Multi-arm platform sharing a common control. Off-diagonal =
  //   v_c (within-study shared-control SAMPLING covariance) + tau^2/2
  //   (multi-arm random-effects shared-control heterogeneity term).
  // The sampling term v_c was previously omitted, mis-calibrating the CIs.
  const vC = sharedControlVar(platform);
  const V = matCreate(K, K);
  for (let i = 0; i < K; i++) {
    for (let j = 0; j < K; j++) {
      if (i === j) {
        V[i][j] = platform.arms[i].se * platform.arms[i].se + tau2;
      } else {
        V[i][j] = vC + tau2 / 2; // Shared control: sampling cov + heterogeneity
      }
    }
  }

  return {
    V: V,
    effects: platform.arms.map(a => a.effect),
    arms: platform.arms
  };
}

function poolGLS(platforms, tau2, useNCA) {
  // Build block-diagonal covariance matrix and effect vector
  const blocks = [];
  let totalK = 0;

  platforms.forEach(p => {
    const block = buildCovBlock(p, tau2);
    if (block.effects.length > 0) {
      // Apply NCA if enabled
      let effects = [...block.effects];
      let adjustments = null;
      if (useNCA) {
        adjustments = computeDriftAdjustment(p);
        effects = effects.map((e, i) => e - adjustments[i]);
      }
      blocks.push({
        ...block,
        effects: effects,
        adjustments: adjustments,
        platform: p.name,
        K: block.effects.length
      });
      totalK += block.effects.length;
    }
  });

  if (totalK === 0) return null;

  // Assemble block-diagonal matrix
  const fullV = matCreate(totalK, totalK);
  const Y = [];
  let offset = 0;

  blocks.forEach(b => {
    for (let i = 0; i < b.K; i++) {
      Y.push(b.effects[i]);
      for (let j = 0; j < b.K; j++) {
        fullV[offset + i][offset + j] = b.V[i][j];
      }
    }
    offset += b.K;
  });

  // Ensure PD
  const pdV = ensurePD(fullV);

  // GLS: beta = (X'V^{-1}X)^{-1} X'V^{-1}Y
  // X is column of 1s (overall pooled effect)
  const Vinv = invertMatrix(pdV);
  if (!Vinv) return null;

  // X = column vector of 1s
  const X = Y.map(() => [1]);
  const Xt = matT(X);

  const XtVinv = matMul(Xt, Vinv);
  const XtVinvX = matMul(XtVinv, X);
  const XtVinvY = matMul(XtVinv, Y.map(y => [y]));

  const betaVar = 1 / XtVinvX[0][0];
  const beta = XtVinvY[0][0] * betaVar;
  const betaSE = Math.sqrt(betaVar);

  // Per-treatment pooling (for treatments appearing in multiple platforms)
  const treatmentMap = {};
  offset = 0;
  blocks.forEach(b => {
    b.arms.forEach((arm, i) => {
      const key = arm.name;
      if (!treatmentMap[key]) treatmentMap[key] = [];
      treatmentMap[key].push({
        platform: b.platform,
        effect: b.effects[i],
        rawEffect: b.adjustments ? b.effects[i] + b.adjustments[i] : b.effects[i],
        adjustment: b.adjustments ? b.adjustments[i] : 0,
        se: arm.se,
        n: arm.n,
        globalIdx: offset + i
      });
      offset++;
    });
    // offset already advanced inside the loop
    offset -= b.arms.length; // fix: we advanced inside forEach
    offset += b.K;
  });

  // Compute per-treatment pooled estimates (using weights from Vinv diagonal)
  const treatmentResults = {};
  for (const [trt, entries] of Object.entries(treatmentMap)) {
    if (entries.length === 1) {
      const e = entries[0];
      const v = e.se * e.se + tau2;
      treatmentResults[trt] = {
        pooled: e.effect,
        se: Math.sqrt(v),
        entries: entries,
        nTrials: 1
      };
    } else {
      // Simple inverse-variance pooling for same treatment across platforms
      let sumW = 0, sumWE = 0;
      entries.forEach(e => {
        const v = e.se * e.se + tau2;
        const w = 1 / v;
        sumW += w;
        sumWE += w * e.effect;
      });
      treatmentResults[trt] = {
        pooled: sumWE / sumW,
        se: Math.sqrt(1 / sumW),
        entries: entries,
        nTrials: entries.length
      };
    }
  }

  // Compute Q and I^2
  const allEffects = [];
  const allVars = [];
  offset = 0;
  blocks.forEach(b => {
    b.arms.forEach((arm, i) => {
      allEffects.push(b.effects[i]);
      allVars.push(arm.se * arm.se);
    });
  });
  const w = allVars.map(v => 1 / v);
  const sumW = w.reduce((a, b) => a + b, 0);
  const wMean = allEffects.reduce((s, e, i) => s + w[i] * e, 0) / sumW;
  let Q = 0;
  for (let i = 0; i < allEffects.length; i++) {
    Q += w[i] * Math.pow(allEffects[i] - wMean, 2);
  }
  const df = allEffects.length - 1;
  const I2 = df > 0 ? Math.max(0, (Q - df) / Q) * 100 : 0;

  return {
    overall: { beta, se: betaSE, ci_lo: beta - 1.96 * betaSE, ci_hi: beta + 1.96 * betaSE },
    blocks,
    treatments: treatmentResults,
    tau2,
    Q,
    I2,
    k: totalK
  };
}

export { matCreate, matCopy, invertMatrix, matMul, matT, ensurePD, choleskyCheck,
         estimateTauDL, computeDriftAdjustment, sharedControlVar, buildCovBlock, poolGLS };
