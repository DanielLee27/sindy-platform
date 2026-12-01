// Small, dependency-free SINDy for the landing page's live demo.
//
// Mirrors the demo systems in pipeline/systems.py (equations, default
// parameters, x0, dt). Durations are kept short so each fit stays fast enough
// to run on every slider move: clean trajectories are cached per system and
// smoothed derivatives per (system, noise, seed), so a threshold change only
// re-runs the (tiny) STLSQ solve and the forward simulation.

export type SystemId = 'lorenz' | 'lotka' | 'vanderpol' | 'rossler' | 'pendulum'
export type Term = { name: string; coef: number }
export type Equation = { lhs: string; terms: Term[] }
export type SystemInfo = {
  id: SystemId
  label: string
  vars: string[]
  truth: Equation[]
  plotAxes: [number, number]
  blurb: string
}
export type FitResult = {
  library: string[]
  equations: Equation[]
  data: number[][]
  recovered: number[][]
  r2: number
  kept: number
  total: number
  termsCorrect: boolean
}

// ---------------------------------------------------------------------------
// Libraries

type LibKind = 'poly2_3d' | 'poly2_2d' | 'poly3_2d' | 'pend'

const LIB_NAMES: Record<LibKind, string[]> = {
  poly2_3d: ['1', 'x', 'y', 'z', 'x²', 'xy', 'xz', 'y²', 'yz', 'z²'],
  poly2_2d: ['1', 'x', 'y', 'x²', 'xy', 'y²'],
  poly3_2d: ['1', 'x', 'y', 'x²', 'xy', 'y²', 'x³', 'x²y', 'xy²', 'y³'],
  pend: ['1', 'θ', 'ω', 'θ²', 'θω', 'ω²', 'sin(θ)', 'cos(θ)'],
}

function evalLib(kind: LibKind, s: ArrayLike<number>, out: Float64Array): void {
  if (kind === 'poly2_3d') {
    const x = s[0], y = s[1], z = s[2]
    out[0] = 1; out[1] = x; out[2] = y; out[3] = z
    out[4] = x * x; out[5] = x * y; out[6] = x * z
    out[7] = y * y; out[8] = y * z; out[9] = z * z
  } else if (kind === 'poly2_2d') {
    const x = s[0], y = s[1]
    out[0] = 1; out[1] = x; out[2] = y
    out[3] = x * x; out[4] = x * y; out[5] = y * y
  } else if (kind === 'poly3_2d') {
    const x = s[0], y = s[1]
    out[0] = 1; out[1] = x; out[2] = y
    out[3] = x * x; out[4] = x * y; out[5] = y * y
    out[6] = x * x * x; out[7] = x * x * y; out[8] = x * y * y; out[9] = y * y * y
  } else {
    const t = s[0], w = s[1]
    out[0] = 1; out[1] = t; out[2] = w
    out[3] = t * t; out[4] = t * w; out[5] = w * w
    out[6] = Math.sin(t); out[7] = Math.cos(t)
  }
}

// ---------------------------------------------------------------------------
// Systems (pipeline/systems.py)

type Rhs = (s: ArrayLike<number>, out: Float64Array) => void

type SysDef = {
  info: SystemInfo
  lib: LibKind
  rhs: Rhs
  x0: number[]
  dt: number
  tEnd: number
  defaultThreshold: number
  range: [number, number]
  // Savitzky-Golay half-window in samples when noise > 0: base + slope * noise.
  // Lorenz is fast relative to dt, so it needs a much narrower window.
  smooth: [number, number]
}

function eq(lhs: string, names: string[], coefs: Record<string, number>): Equation {
  return { lhs, terms: names.map((name) => ({ name, coef: coefs[name] ?? 0 })) }
}

const L3 = LIB_NAMES.poly2_3d
const L2 = LIB_NAMES.poly3_2d
const L22 = LIB_NAMES.poly2_2d
const LP = LIB_NAMES.pend

// Lorenz: sigma=10, rho=28, beta=8/3
const SIG = 10, RHO = 28, BETA = 8 / 3
// Lotka-Volterra: a=1, b=0.5, d=0.25, g=1
const LV_A = 1, LV_B = 0.5, LV_D = 0.25, LV_G = 1
// Van der Pol: mu=1
const MU = 1
// Rossler: a=0.2, b=0.2, c=5.7
const RA = 0.2, RB = 0.2, RC = 5.7
// Pendulum: g/L=4, damping=0.2
const GL = 4, DAMP = 0.2

const DEFS: Record<SystemId, SysDef> = {
  lorenz: {
    info: {
      id: 'lorenz',
      label: 'Lorenz',
      vars: ['x', 'y', 'z'],
      truth: [
        eq('ẋ', L3, { x: -SIG, y: SIG }),
        eq('ẏ', L3, { x: RHO, y: -1, xz: -1 }),
        eq('ż', L3, { z: -BETA, xy: 1 }),
      ],
      plotAxes: [0, 2],
      blurb: 'Chaotic 3-variable system; the classic SINDy benchmark.',
    },
    lib: 'poly2_3d',
    rhs: (s, o) => {
      const x = s[0], y = s[1], z = s[2]
      o[0] = SIG * (y - x); o[1] = x * (RHO - z) - y; o[2] = x * y - BETA * z
    },
    // python starts at (1, 1, 1); starting on the attractor skips the transient so the plot shows the butterfly
    x0: [-8, 8, 27],
    dt: 0.01,
    tEnd: 20,
    defaultThreshold: 0.5,
    range: [0.002, 15],
    smooth: [3, 150],
  },
  lotka: {
    info: {
      id: 'lotka',
      label: 'Lotka-Volterra',
      vars: ['x', 'y'],
      truth: [
        eq('ẋ', L22, { x: LV_A, xy: -LV_B }),
        eq('ẏ', L22, { y: -LV_G, xy: LV_D }),
      ],
      plotAxes: [0, 1],
      blurb: 'Predator-prey: x = prey, y = predators. Periodic orbits.',
    },
    lib: 'poly2_2d',
    rhs: (s, o) => {
      const x = s[0], y = s[1]
      o[0] = LV_A * x - LV_B * x * y; o[1] = LV_D * x * y - LV_G * y
    },
    x0: [6, 3],
    dt: 0.01,
    tEnd: 20,
    defaultThreshold: 0.1,
    range: [0.0005, 1.2],
    smooth: [10, 900],
  },
  vanderpol: {
    info: {
      id: 'vanderpol',
      label: 'Van der Pol',
      vars: ['x', 'y'],
      truth: [
        eq('ẋ', L2, { y: 1 }),
        eq('ẏ', L2, { x: -1, y: MU, 'x²y': -MU }),
      ],
      plotAxes: [0, 1],
      blurb: 'Self-sustained oscillator. Has an x²y term, so it needs degree 3.',
    },
    lib: 'poly3_2d',
    rhs: (s, o) => {
      const x = s[0], y = s[1]
      o[0] = y; o[1] = MU * (1 - x * x) * y - x
    },
    x0: [2, 0],
    dt: 0.01,
    tEnd: 20,
    defaultThreshold: 0.2,
    range: [0.0005, 1.2],
    smooth: [10, 900],
  },
  rossler: {
    info: {
      id: 'rossler',
      label: 'Rössler',
      vars: ['x', 'y', 'z'],
      truth: [
        eq('ẋ', L3, { y: -1, z: -1 }),
        eq('ẏ', L3, { x: 1, y: RA }),
        eq('ż', L3, { '1': RB, z: -RC, xz: 1 }),
      ],
      plotAxes: [0, 1],
      blurb: 'Chaotic attractor with one nonlinear term (xz); spiky z.',
    },
    lib: 'poly2_3d',
    rhs: (s, o) => {
      const x = s[0], y = s[1], z = s[2]
      o[0] = -y - z; o[1] = x + RA * y; o[2] = RB + z * (x - RC)
    },
    x0: [1, 1, 0],
    dt: 0.01,
    tEnd: 25, // python uses 50 s; halved to keep the demo fast
    defaultThreshold: 0.1,
    range: [0.0005, 6],
    smooth: [10, 900],
  },
  pendulum: {
    info: {
      id: 'pendulum',
      label: 'Pendulum',
      vars: ['θ', 'ω'],
      truth: [
        eq('θ̇', LP, { 'ω': 1 }),
        eq('ω̇', LP, { 'sin(θ)': -GL, 'ω': -DAMP }),
      ],
      plotAxes: [0, 1],
      blurb: 'Damped large-angle pendulum: not polynomial, so it needs sin(θ) in the library.',
    },
    lib: 'pend',
    rhs: (s, o) => {
      o[0] = s[1]; o[1] = -GL * Math.sin(s[0]) - DAMP * s[1]
    },
    x0: [2.5, 0],
    dt: 0.01,
    tEnd: 20,
    defaultThreshold: 0.1,
    range: [0.0005, 4.5],
    smooth: [10, 900],
  },
}

export const SYSTEMS: SystemInfo[] = (['lorenz', 'lotka', 'vanderpol', 'rossler', 'pendulum'] as const).map(
  (id) => DEFS[id].info,
)

export function defaultThreshold(system: SystemId): number {
  return DEFS[system].defaultThreshold
}

export function thresholdRange(system: SystemId): [number, number] {
  const r = DEFS[system].range
  return [r[0], r[1]]
}

// ---------------------------------------------------------------------------
// Numerics

function rk4(rhs: Rhs, x0: number[], dt: number, n: number, abort?: (s: Float64Array) => boolean): Float64Array[] {
  const d = x0.length
  const out: Float64Array[] = []
  let s = Float64Array.from(x0)
  const k1 = new Float64Array(d), k2 = new Float64Array(d), k3 = new Float64Array(d), k4 = new Float64Array(d)
  const tmp = new Float64Array(d)
  out.push(s)
  for (let i = 1; i < n; i++) {
    rhs(s, k1)
    for (let j = 0; j < d; j++) tmp[j] = s[j] + 0.5 * dt * k1[j]
    rhs(tmp, k2)
    for (let j = 0; j < d; j++) tmp[j] = s[j] + 0.5 * dt * k2[j]
    rhs(tmp, k3)
    for (let j = 0; j < d; j++) tmp[j] = s[j] + dt * k3[j]
    rhs(tmp, k4)
    const next = new Float64Array(d)
    for (let j = 0; j < d; j++) next[j] = s[j] + (dt / 6) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
    s = next
    if (abort && abort(s)) break
    out.push(s)
  }
  return out
}

/** Solve A x = b (A symmetric positive definite, n x n row-major) by Cholesky. */
function cholSolve(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const L = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = A[i * n + j]
      for (let k = 0; k < j; k++) sum -= L[i * n + k] * L[j * n + k]
      if (i === j) L[i * n + i] = Math.sqrt(Math.max(sum, 1e-300))
      else L[i * n + j] = sum / L[j * n + j]
    }
  }
  const y = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    let sum = b[i]
    for (let k = 0; k < i; k++) sum -= L[i * n + k] * y[k]
    y[i] = sum / L[i * n + i]
  }
  const x = new Float64Array(n)
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i]
    for (let k = i + 1; k < n; k++) sum -= L[k * n + i] * x[k]
    x[i] = sum / L[i * n + i]
  }
  return x
}

/** Savitzky-Golay weights (window 2m+1, polynomial order p) for value (deriv 0) and slope (deriv 1). */
function sgWeights(m: number, p: number): { smooth: Float64Array; slope: Float64Array } {
  const w = 2 * m + 1
  const q = p + 1
  // Normal matrix V^T V for the Vandermonde in k = -m..m
  const G = new Float64Array(q * q)
  for (let k = -m; k <= m; k++) {
    for (let a = 0; a < q; a++) for (let b = 0; b < q; b++) G[a * q + b] += k ** (a + b)
  }
  // Row r of (V^T V)^{-1} V^T is ((V^T V)^{-1} e_r)^T V^T
  const row = (r: number): Float64Array => {
    const e = new Float64Array(q)
    e[r] = 1
    const c = cholSolve(G, e, q)
    const out = new Float64Array(w)
    for (let k = -m; k <= m; k++) {
      let s = 0
      for (let a = 0; a < q; a++) s += c[a] * k ** a
      out[k + m] = s
    }
    return out
  }
  return { smooth: row(0), slope: row(1) }
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function gaussian(rand: () => number): () => number {
  let spare: number | null = null
  return () => {
    if (spare !== null) {
      const v = spare
      spare = null
      return v
    }
    let u = 0
    while (u <= 1e-12) u = rand()
    const v = rand()
    const r = Math.sqrt(-2 * Math.log(u))
    spare = r * Math.sin(2 * Math.PI * v)
    return r * Math.cos(2 * Math.PI * v)
  }
}

// ---------------------------------------------------------------------------
// Caches

type Clean = { X: Float64Array[]; std: number[]; min: number[]; max: number[] }
type Prepared = {
  noisy: Float64Array[]   // all samples, noisy
  rows: number            // number of regression rows
  Theta: Float64Array     // rows x L, normalised columns (row-major)
  scale: Float64Array     // column scales
  dX: Float64Array[]      // per var, derivative estimates (length rows)
}

const cleanCache = new Map<SystemId, Clean>()
const prepCache = new Map<string, Prepared>()

function getClean(id: SystemId): Clean {
  const hit = cleanCache.get(id)
  if (hit) return hit
  const def = DEFS[id]
  const n = Math.round(def.tEnd / def.dt)
  const X = rk4(def.rhs, def.x0, def.dt, n)
  const d = def.x0.length
  const std: number[] = [], min: number[] = [], max: number[] = []
  for (let j = 0; j < d; j++) {
    let s = 0, s2 = 0, lo = Infinity, hi = -Infinity
    for (const r of X) {
      s += r[j]; s2 += r[j] * r[j]
      if (r[j] < lo) lo = r[j]
      if (r[j] > hi) hi = r[j]
    }
    const mean = s / X.length
    std.push(Math.sqrt(Math.max(s2 / X.length - mean * mean, 0)))
    min.push(lo); max.push(hi)
  }
  const c = { X, std, min, max }
  cleanCache.set(id, c)
  return c
}

function prepare(id: SystemId, noise: number, seed: number): Prepared {
  const key = `${id}|${noise}|${seed}`
  const hit = prepCache.get(key)
  if (hit) return hit
  const def = DEFS[id]
  const clean = getClean(id)
  const n = clean.X.length
  const d = def.x0.length
  const dt = def.dt

  // Noisy samples
  const noisy: Float64Array[] = new Array<Float64Array>(n)
  if (noise > 0) {
    const g = gaussian(mulberry32(seed))
    for (let i = 0; i < n; i++) {
      const r = new Float64Array(d)
      for (let j = 0; j < d; j++) r[j] = clean.X[i][j] + noise * clean.std[j] * g()
      noisy[i] = r
    }
  } else {
    for (let i = 0; i < n; i++) noisy[i] = clean.X[i]
  }

  // Smoothed states + derivatives on interior rows
  let m: number
  let smoothW: Float64Array, slopeW: Float64Array
  if (noise > 0) {
    // Window grows with noise; a quintic Savitzky-Golay fit keeps peak bias small.
    m = Math.max(3, Math.min(50, Math.round(def.smooth[0] + def.smooth[1] * noise)))
    const w = sgWeights(m, 5)
    smoothW = w.smooth
    slopeW = w.slope
  } else {
    // Clean data: 4th-order centred differences, no smoothing.
    m = 2
    smoothW = Float64Array.from([0, 0, 1, 0, 0])
    slopeW = Float64Array.from([1 / 12, -8 / 12, 0, 8 / 12, -1 / 12])
  }
  const rows = n - 2 * m
  const S: Float64Array[] = new Array<Float64Array>(rows)
  const dX: Float64Array[] = []
  for (let j = 0; j < d; j++) dX.push(new Float64Array(rows))
  for (let i = 0; i < rows; i++) {
    const c = i + m
    const s = new Float64Array(d)
    for (let j = 0; j < d; j++) {
      let v = 0, sl = 0
      for (let k = -m; k <= m; k++) {
        const x = noisy[c + k][j]
        v += smoothW[k + m] * x
        sl += slopeW[k + m] * x
      }
      s[j] = v
      dX[j][i] = sl / dt
    }
    S[i] = s
  }

  // Library matrix, normalised columns
  const L = LIB_NAMES[def.lib].length
  const Theta = new Float64Array(rows * L)
  const tmp = new Float64Array(L)
  for (let i = 0; i < rows; i++) {
    evalLib(def.lib, S[i], tmp)
    Theta.set(tmp, i * L)
  }
  const scale = new Float64Array(L)
  for (let k = 0; k < L; k++) {
    let s2 = 0
    for (let i = 0; i < rows; i++) s2 += Theta[i * L + k] ** 2
    const sc = Math.sqrt(s2 / rows) || 1
    scale[k] = sc
    for (let i = 0; i < rows; i++) Theta[i * L + k] /= sc
  }
  const p: Prepared = { noisy, rows, Theta, scale, dX }
  if (prepCache.size > 64) prepCache.clear()
  prepCache.set(key, p)
  return p
}

/**
 * Least squares of dX[j] on the normalised library columns in `support`,
 * via Householder QR (robust when columns are nearly collinear). A tiny ridge
 * (1e-8, relative to the unit-RMS columns) is added as extra rows.
 */
function solveSupport(prep: Prepared, L: number, j: number, support: number[]): Float64Array {
  const k = support.length
  const rows = prep.rows
  const m = rows + k
  const ridge = Math.sqrt(1e-8 * rows)
  // Column-major copy A (m x k) and right-hand side y (m)
  const A = new Float64Array(m * k)
  for (let c = 0; c < k; c++) {
    const col = support[c]
    const o = c * m
    for (let i = 0; i < rows; i++) A[o + i] = prep.Theta[i * L + col]
    A[o + rows + c] = ridge
  }
  const y = new Float64Array(m)
  y.set(prep.dX[j])
  for (let c = 0; c < k; c++) {
    const o = c * m
    let norm = 0
    for (let i = c; i < m; i++) norm += A[o + i] * A[o + i]
    norm = Math.sqrt(norm)
    if (norm === 0) continue
    const alpha = A[o + c] > 0 ? -norm : norm
    // v = a - alpha e_c, stored in place of column c (rows c..m)
    A[o + c] -= alpha
    let vv = 0
    for (let i = c; i < m; i++) vv += A[o + i] * A[o + i]
    if (vv > 0) {
      for (let c2 = c + 1; c2 < k; c2++) {
        const o2 = c2 * m
        let dot = 0
        for (let i = c; i < m; i++) dot += A[o + i] * A[o2 + i]
        const f = (2 * dot) / vv
        for (let i = c; i < m; i++) A[o2 + i] -= f * A[o + i]
      }
      let dot = 0
      for (let i = c; i < m; i++) dot += A[o + i] * y[i]
      const f = (2 * dot) / vv
      for (let i = c; i < m; i++) y[i] -= f * A[o + i]
    }
    // R diagonal
    A[o + c] = alpha
  }
  const x = new Float64Array(k)
  for (let c = k - 1; c >= 0; c--) {
    let sum = y[c]
    for (let c2 = c + 1; c2 < k; c2++) sum -= A[c2 * m + c] * x[c2]
    const diag = A[c * m + c]
    x[c] = diag !== 0 ? sum / diag : 0
  }
  return x
}

// ---------------------------------------------------------------------------
// Fit

export function fit(system: SystemId, opts: { noise: number; threshold: number; seed?: number }): FitResult {
  const def = DEFS[system]
  const seed = opts.seed ?? 0
  const noise = Math.max(0, opts.noise)
  const thr = Math.max(0, opts.threshold)
  const prep = prepare(system, noise, seed)
  const names = LIB_NAMES[def.lib]
  const L = names.length
  const d = def.x0.length

  // STLSQ per variable (threshold on unscaled coefficients)
  const Xi: Float64Array[] = [] // unscaled, per var
  for (let j = 0; j < d; j++) {
    let support = Array.from({ length: L }, (_, k) => k)
    let coef = new Float64Array(L)
    for (let it = 0; it < 10; it++) {
      coef = new Float64Array(L)
      if (support.length === 0) break
      const sol = solveSupport(prep, L, j, support)
      for (let a = 0; a < support.length; a++) coef[support[a]] = sol[a] / prep.scale[support[a]]
      const next = support.filter((k) => Math.abs(coef[k]) >= thr)
      if (next.length === support.length) break
      support = next
      if (support.length === 0) coef = new Float64Array(L)
    }
    // Final coefficients correspond to the last solved support; zero anything below threshold
    for (let k = 0; k < L; k++) if (Math.abs(coef[k]) < thr) coef[k] = 0
    Xi.push(coef)
  }

  // R² of predicted vs estimated derivatives
  let r2sum = 0
  for (let j = 0; j < d; j++) {
    const y = prep.dX[j]
    let mean = 0
    for (let i = 0; i < prep.rows; i++) mean += y[i]
    mean /= prep.rows
    let ssr = 0, sst = 0
    const cs = new Float64Array(L)
    for (let k = 0; k < L; k++) cs[k] = Xi[j][k] * prep.scale[k]
    for (let i = 0; i < prep.rows; i++) {
      let pred = 0
      const o = i * L
      for (let k = 0; k < L; k++) if (cs[k] !== 0) pred += cs[k] * prep.Theta[o + k]
      ssr += (y[i] - pred) ** 2
      sst += (y[i] - mean) ** 2
    }
    r2sum += sst > 0 ? 1 - ssr / sst : 0
  }

  // Equations, counts, pattern check
  const equations: Equation[] = def.info.truth.map((t, j) => ({
    lhs: t.lhs,
    terms: names.map((name, k) => ({ name, coef: Xi[j][k] })),
  }))
  let kept = 0
  let termsCorrect = true
  for (let j = 0; j < d; j++) {
    for (let k = 0; k < L; k++) {
      const on = Xi[j][k] !== 0
      if (on) kept++
      if (on !== (def.info.truth[j].terms[k].coef !== 0)) termsCorrect = false
    }
  }

  // Forward simulation of the recovered model
  const clean = getClean(system)
  const n = prep.noisy.length
  const lib = new Float64Array(L)
  const rhs: Rhs = (s, o) => {
    evalLib(def.lib, s, lib)
    for (let j = 0; j < d; j++) {
      let v = 0
      const c = Xi[j]
      for (let k = 0; k < L; k++) if (c[k] !== 0) v += c[k] * lib[k]
      o[j] = v
    }
  }
  const limit: number[] = []
  for (let j = 0; j < d; j++) {
    const range = clean.max[j] - clean.min[j]
    limit.push(1e3 * Math.max(range, Math.abs(clean.max[j]), Math.abs(clean.min[j]), 1e-9))
  }
  const sim = rk4(rhs, def.x0, def.dt, n, (s) => {
    for (let j = 0; j < d; j++) if (!Number.isFinite(s[j]) || Math.abs(s[j]) > limit[j]) return true
    return false
  })

  // Downsample for plotting
  const stride = Math.max(1, Math.ceil(n / 1500))
  const data: number[][] = []
  const recovered: number[][] = []
  for (let i = 0; i < n; i += stride) {
    data.push(Array.from(prep.noisy[i]))
    recovered.push(i < sim.length ? Array.from(sim[i]) : new Array<number>(d).fill(NaN))
  }

  return {
    library: names.slice(),
    equations,
    data,
    recovered,
    r2: r2sum / d,
    kept,
    total: L * d,
    termsCorrect,
  }
}
