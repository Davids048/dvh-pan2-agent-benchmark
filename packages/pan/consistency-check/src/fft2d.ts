/**
 * Pure TypeScript arbitrary-size 1D/2D FFT (memoized Stockham Mixed-Radix Cooley-Tukey +
 * Radix-2 + Bluestein chirp-z fallback) and phase-correlation global shift estimator,
 * matching `transitions.py::global_shift` without any Python subprocesses.
 *
 * @module @pan/consistency-check/fft2d
 */
import type { GrayImage } from '@pan/render'

interface Radix2Stage {
  readonly len: number
  readonly half: number
  readonly cos: Float64Array
  readonly sin: Float64Array
}

interface Radix2Plan {
  readonly n: number
  /** Flattened `(i, j)` swap index pairs where `i < j`. */
  readonly swapPairs: Int32Array
  readonly stages: readonly Radix2Stage[]
}

interface MixedRadixStage {
  readonly radix: number
  readonly l: number
  readonly m: number
  readonly twRe: Float64Array
  readonly twIm: Float64Array
  readonly dftRe: Float64Array | null
  readonly dftIm: Float64Array | null
}

interface MixedRadixPlan {
  readonly n: number
  readonly sign: 1 | -1
  readonly maxGenericRadix: number
  readonly stages: readonly MixedRadixStage[]
}

interface BluesteinPlan {
  readonly n: number
  readonly m: number
  readonly wRe: Float64Array
  readonly wIm: Float64Array
  readonly bFftRe: Float64Array
  readonly bFftIm: Float64Array
}

/** Precomputed Hanning-windowed 2D forward FFT of a grayscale frame. */
export interface WindowedFft2 {
  readonly width: number
  readonly height: number
  readonly re: Float64Array
  readonly im: Float64Array
}

const SQRT3_OVER_2 = Math.sqrt(3) / 2
const SMALL_ODD_PRIMES = [3, 5, 7, 11, 13, 17, 19] as const

const radix2PlanCache = new Map<string, Radix2Plan>()
const mixedRadixPlanCache = new Map<string, MixedRadixPlan | null>()
const bluesteinPlanCache = new Map<string, BluesteinPlan>()
const hanningCache = new Map<number, Float64Array>()

function isPowerOfTwo(n: number): boolean {
  return n > 0 && (n & (n - 1)) === 0
}

function nextPowerOfTwo(minValue: number): number {
  let m = 1
  while (m < minValue) m <<= 1
  return m
}

function factorSmallRadices(n: number): number[] | null {
  const factors: number[] = []
  let rem = n
  while (rem % 4 === 0) {
    factors.push(4)
    rem /= 4
  }
  while (rem % 2 === 0) {
    factors.push(2)
    rem /= 2
  }
  for (const p of SMALL_ODD_PRIMES) {
    while (rem % p === 0) {
      factors.push(p)
      rem /= p
    }
  }
  return rem === 1 ? factors : null
}

function getRadix2Plan(n: number, inverse: boolean): Radix2Plan {
  const key = `${n}:${inverse ? 1 : 0}`
  const cached = radix2PlanCache.get(key)
  if (cached !== undefined) return cached

  const swaps: number[] = []
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; (j & bit) !== 0; bit >>= 1) {
      j ^= bit
    }
    j ^= bit
    if (i < j) {
      swaps.push(i, j)
    }
  }

  const sign = inverse ? 1 : -1
  const stages: Radix2Stage[] = []
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1
    const baseAngle = (sign * 2 * Math.PI) / len
    const cos = new Float64Array(half)
    const sin = new Float64Array(half)
    for (let k = 0; k < half; k++) {
      const angle = baseAngle * k
      cos[k] = Math.cos(angle)
      sin[k] = Math.sin(angle)
    }
    stages.push({ len, half, cos, sin })
  }

  const plan: Radix2Plan = { n, swapPairs: Int32Array.from(swaps), stages }
  radix2PlanCache.set(key, plan)
  return plan
}

/**
 * In-place Radix-2 Cooley-Tukey 1D FFT / IFFT on power-of-2 length arrays.
 * Inverse transforms are scaled by `1 / n` to match NumPy's `np.fft.ifft`.
 */
export function radix2Fft(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length
  if (im.length !== n) {
    throw new RangeError(`Real/imaginary length mismatch: ${n} vs ${im.length}.`)
  }
  if (n <= 1) return
  if (!isPowerOfTwo(n)) {
    throw new RangeError(`radix2Fft requires a power-of-2 length; got ${n}.`)
  }

  const plan = getRadix2Plan(n, inverse)
  const swapPairs = plan.swapPairs
  for (let s = 0; s < swapPairs.length; s += 2) {
    const i = swapPairs[s] as number
    const j = swapPairs[s + 1] as number
    const tmpRe = re[i] as number
    re[i] = re[j] as number
    re[j] = tmpRe
    const tmpIm = im[i] as number
    im[i] = im[j] as number
    im[j] = tmpIm
  }

  const stages = plan.stages
  for (let s = 0; s < stages.length; s++) {
    const stage = stages[s] as Radix2Stage
    const len = stage.len
    const half = stage.half
    const cos = stage.cos
    const sin = stage.sin

    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const idx1 = i + k
        const idx2 = idx1 + half
        const uRe = re[idx1] as number
        const uIm = im[idx1] as number
        const vReRaw = re[idx2] as number
        const vImRaw = im[idx2] as number
        const wRe = cos[k] as number
        const wIm = sin[k] as number
        const vRe = vReRaw * wRe - vImRaw * wIm
        const vIm = vReRaw * wIm + vImRaw * wRe
        re[idx1] = uRe + vRe
        im[idx1] = uIm + vIm
        re[idx2] = uRe - vRe
        im[idx2] = uIm - vIm
      }
    }
  }

  if (inverse) {
    const invN = 1 / n
    for (let i = 0; i < n; i++) {
      re[i] = (re[i] as number) * invN
      im[i] = (im[i] as number) * invN
    }
  }
}

function getMixedRadixPlan(n: number, inverse: boolean): MixedRadixPlan | null {
  const key = `${n}:${inverse ? 1 : 0}`
  const cached = mixedRadixPlanCache.get(key)
  if (cached !== undefined) return cached

  const factors = factorSmallRadices(n)
  if (factors === null) {
    mixedRadixPlanCache.set(key, null)
    return null
  }

  const sign: 1 | -1 = inverse ? 1 : -1
  const stages: MixedRadixStage[] = []
  let l = 1
  let maxGenericRadix = 0

  for (const radix of factors) {
    const m = n / (radix * l)
    const twLen = (radix - 1) * l
    const twRe = new Float64Array(twLen)
    const twIm = new Float64Array(twLen)
    const baseAngle = (sign * 2 * Math.PI) / (radix * l)
    for (let p = 1; p < radix; p++) {
      const pBase = (p - 1) * l
      for (let j = 0; j < l; j++) {
        const angle = baseAngle * p * j
        twRe[pBase + j] = Math.cos(angle)
        twIm[pBase + j] = Math.sin(angle)
      }
    }

    let dftRe: Float64Array | null = null
    let dftIm: Float64Array | null = null
    if (radix > 4) {
      maxGenericRadix = Math.max(maxGenericRadix, radix)
      dftRe = new Float64Array(radix * radix)
      dftIm = new Float64Array(radix * radix)
      const dftAngle = (sign * 2 * Math.PI) / radix
      for (let u = 0; u < radix; u++) {
        const row = u * radix
        for (let p = 0; p < radix; p++) {
          const angle = dftAngle * u * p
          dftRe[row + p] = Math.cos(angle)
          dftIm[row + p] = Math.sin(angle)
        }
      }
    }

    stages.push({ radix, l, m, twRe, twIm, dftRe, dftIm })
    l *= radix
  }

  const plan: MixedRadixPlan = { n, sign, maxGenericRadix, stages }
  mixedRadixPlanCache.set(key, plan)
  return plan
}

function mixedRadixWithPlan(
  re: Float64Array,
  im: Float64Array,
  inverse: boolean,
  plan: MixedRadixPlan,
  scratchRe: Float64Array,
  scratchIm: Float64Array,
  tmpRe: Float64Array,
  tmpIm: Float64Array,
): void {
  const { n, sign, stages } = plan
  let inRe = re
  let inIm = im
  let outRe = scratchRe
  let outIm = scratchIm
  const s3 = sign * SQRT3_OVER_2

  for (let s = 0; s < stages.length; s++) {
    const stage = stages[s] as MixedRadixStage
    const { radix, l, m, twRe, twIm, dftRe, dftIm } = stage
    const ml = m * l

    if (radix === 2) {
      for (let q = 0; q < m; q++) {
        const in0 = q * l
        const in1 = in0 + ml
        const out0 = q * 2 * l
        const out1 = out0 + l
        for (let j = 0; j < l; j++) {
          const aRe = inRe[in0 + j] as number
          const aIm = inIm[in0 + j] as number
          const rawRe = inRe[in1 + j] as number
          const rawIm = inIm[in1 + j] as number
          const wRe = twRe[j] as number
          const wIm = twIm[j] as number
          const bRe = rawRe * wRe - rawIm * wIm
          const bIm = rawRe * wIm + rawIm * wRe
          outRe[out0 + j] = aRe + bRe
          outIm[out0 + j] = aIm + bIm
          outRe[out1 + j] = aRe - bRe
          outIm[out1 + j] = aIm - bIm
        }
      }
    } else if (radix === 4) {
      const ml2 = 2 * ml
      const ml3 = 3 * ml
      const l2 = 2 * l
      const l3 = 3 * l
      for (let q = 0; q < m; q++) {
        const in0 = q * l
        const in1 = in0 + ml
        const in2 = in0 + ml2
        const in3 = in0 + ml3
        const out0 = q * 4 * l
        const out1 = out0 + l
        const out2 = out0 + l2
        const out3 = out0 + l3
        for (let j = 0; j < l; j++) {
          const t0Re = inRe[in0 + j] as number
          const t0Im = inIm[in0 + j] as number

          const r1Re = inRe[in1 + j] as number
          const r1Im = inIm[in1 + j] as number
          const w1Re = twRe[j] as number
          const w1Im = twIm[j] as number
          const t1Re = r1Re * w1Re - r1Im * w1Im
          const t1Im = r1Re * w1Im + r1Im * w1Re

          const r2Re = inRe[in2 + j] as number
          const r2Im = inIm[in2 + j] as number
          const w2Re = twRe[l + j] as number
          const w2Im = twIm[l + j] as number
          const t2Re = r2Re * w2Re - r2Im * w2Im
          const t2Im = r2Re * w2Im + r2Im * w2Re

          const r3Re = inRe[in3 + j] as number
          const r3Im = inIm[in3 + j] as number
          const w3Re = twRe[l2 + j] as number
          const w3Im = twIm[l2 + j] as number
          const t3Re = r3Re * w3Re - r3Im * w3Im
          const t3Im = r3Re * w3Im + r3Im * w3Re

          const a0Re = t0Re + t2Re
          const a0Im = t0Im + t2Im
          const a1Re = t0Re - t2Re
          const a1Im = t0Im - t2Im
          const b0Re = t1Re + t3Re
          const b0Im = t1Im + t3Im
          const b1Re = t1Re - t3Re
          const b1Im = t1Im - t3Im

          const jb1Re = -sign * b1Im
          const jb1Im = sign * b1Re

          outRe[out0 + j] = a0Re + b0Re
          outIm[out0 + j] = a0Im + b0Im
          outRe[out1 + j] = a1Re + jb1Re
          outIm[out1 + j] = a1Im + jb1Im
          outRe[out2 + j] = a0Re - b0Re
          outIm[out2 + j] = a0Im - b0Im
          outRe[out3 + j] = a1Re - jb1Re
          outIm[out3 + j] = a1Im - jb1Im
        }
      }
    } else if (radix === 3) {
      const ml2 = 2 * ml
      const l2 = 2 * l
      for (let q = 0; q < m; q++) {
        const in0 = q * l
        const in1 = in0 + ml
        const in2 = in0 + ml2
        const out0 = q * 3 * l
        const out1 = out0 + l
        const out2 = out0 + l2
        for (let j = 0; j < l; j++) {
          const t0Re = inRe[in0 + j] as number
          const t0Im = inIm[in0 + j] as number

          const r1Re = inRe[in1 + j] as number
          const r1Im = inIm[in1 + j] as number
          const w1Re = twRe[j] as number
          const w1Im = twIm[j] as number
          const t1Re = r1Re * w1Re - r1Im * w1Im
          const t1Im = r1Re * w1Im + r1Im * w1Re

          const r2Re = inRe[in2 + j] as number
          const r2Im = inIm[in2 + j] as number
          const w2Re = twRe[l + j] as number
          const w2Im = twIm[l + j] as number
          const t2Re = r2Re * w2Re - r2Im * w2Im
          const t2Im = r2Re * w2Im + r2Im * w2Re

          const b0Re = t1Re + t2Re
          const b0Im = t1Im + t2Im
          const b1Re = t1Re - t2Re
          const b1Im = t1Im - t2Im

          const midRe = t0Re - 0.5 * b0Re
          const midIm = t0Im - 0.5 * b0Im
          const dRe = -s3 * b1Im
          const dIm = s3 * b1Re

          outRe[out0 + j] = t0Re + b0Re
          outIm[out0 + j] = t0Im + b0Im
          outRe[out1 + j] = midRe + dRe
          outIm[out1 + j] = midIm + dIm
          outRe[out2 + j] = midRe - dRe
          outIm[out2 + j] = midIm - dIm
        }
      }
    } else if (dftRe !== null && dftIm !== null) {
      for (let q = 0; q < m; q++) {
        const inBase = q * l
        const outBase = q * radix * l
        for (let j = 0; j < l; j++) {
          const t0Re = inRe[inBase + j] as number
          const t0Im = inIm[inBase + j] as number
          tmpRe[0] = t0Re
          tmpIm[0] = t0Im
          let sum0Re = t0Re
          let sum0Im = t0Im

          for (let p = 1; p < radix; p++) {
            const idx = inBase + p * ml + j
            const rawRe = inRe[idx] as number
            const rawIm = inIm[idx] as number
            const wIdx = (p - 1) * l + j
            const wRe = twRe[wIdx] as number
            const wIm = twIm[wIdx] as number
            const tpRe = rawRe * wRe - rawIm * wIm
            const tpIm = rawRe * wIm + rawIm * wRe
            tmpRe[p] = tpRe
            tmpIm[p] = tpIm
            sum0Re += tpRe
            sum0Im += tpIm
          }

          outRe[outBase + j] = sum0Re
          outIm[outBase + j] = sum0Im

          for (let u = 1; u < radix; u++) {
            let sumRe = t0Re
            let sumIm = t0Im
            const row = u * radix
            for (let p = 1; p < radix; p++) {
              const tpRe = tmpRe[p] as number
              const tpIm = tmpIm[p] as number
              const c = dftRe[row + p] as number
              const sn = dftIm[row + p] as number
              sumRe += tpRe * c - tpIm * sn
              sumIm += tpRe * sn + tpIm * c
            }
            const outIdx = outBase + u * l + j
            outRe[outIdx] = sumRe
            outIm[outIdx] = sumIm
          }
        }
      }
    }

    const nextInRe = outRe
    const nextInIm = outIm
    outRe = inRe
    outIm = inIm
    inRe = nextInRe
    inIm = nextInIm
  }

  if (inRe !== re) {
    re.set(inRe)
    im.set(inIm)
  }

  if (inverse) {
    const invN = 1 / n
    for (let i = 0; i < n; i++) {
      re[i] = (re[i] as number) * invN
      im[i] = (im[i] as number) * invN
    }
  }
}

function getBluesteinPlan(n: number, inverse: boolean): BluesteinPlan {
  const key = `${n}:${inverse ? 1 : 0}`
  const cached = bluesteinPlanCache.get(key)
  if (cached !== undefined) return cached

  const m = nextPowerOfTwo(2 * n - 1)
  const wRe = new Float64Array(n)
  const wIm = new Float64Array(n)
  const bFftRe = new Float64Array(m)
  const bFftIm = new Float64Array(m)
  const sign = inverse ? 1 : -1
  const twoN = 2 * n

  for (let i = 0; i < n; i++) {
    const angle = (sign * Math.PI * ((i * i) % twoN)) / n
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    wRe[i] = c
    wIm[i] = s
    if (i === 0) {
      bFftRe[0] = c
      bFftIm[0] = -s
    } else {
      bFftRe[i] = c
      bFftIm[i] = -s
      bFftRe[m - i] = c
      bFftIm[m - i] = -s
    }
  }

  radix2Fft(bFftRe, bFftIm, false)
  const plan: BluesteinPlan = { n, m, wRe, wIm, bFftRe, bFftIm }
  bluesteinPlanCache.set(key, plan)
  return plan
}

function bluesteinWithPlan(
  re: Float64Array,
  im: Float64Array,
  inverse: boolean,
  plan: BluesteinPlan,
  aRe: Float64Array,
  aIm: Float64Array,
): void {
  const { n, m, wRe, wIm, bFftRe, bFftIm } = plan
  aRe.fill(0, n)
  aIm.fill(0, n)

  for (let i = 0; i < n; i++) {
    const xr = re[i] as number
    const xi = im[i] as number
    const wr = wRe[i] as number
    const wi = wIm[i] as number
    aRe[i] = xr * wr - xi * wi
    aIm[i] = xr * wi + xi * wr
  }

  radix2Fft(aRe, aIm, false)
  for (let i = 0; i < m; i++) {
    const ar = aRe[i] as number
    const ai = aIm[i] as number
    const br = bFftRe[i] as number
    const bi = bFftIm[i] as number
    aRe[i] = ar * br - ai * bi
    aIm[i] = ar * bi + ai * br
  }
  radix2Fft(aRe, aIm, true)

  const scale = inverse ? 1 / n : 1
  for (let i = 0; i < n; i++) {
    const cr = aRe[i] as number
    const ci = aIm[i] as number
    const wr = wRe[i] as number
    const wi = wIm[i] as number
    re[i] = (cr * wr - ci * wi) * scale
    im[i] = (cr * wi + ci * wr) * scale
  }
}

/**
 * In-place arbitrary-size 1D FFT / IFFT using memoized Radix-2 / Stockham Mixed-Radix
 * Cooley-Tukey for smooth lengths and cached Bluestein chirp-z for large-prime lengths.
 */
export function fft1d(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length
  if (im.length !== n) {
    throw new RangeError(`Real/imaginary length mismatch: ${n} vs ${im.length}.`)
  }
  if (n <= 1) return
  if (isPowerOfTwo(n)) {
    radix2Fft(re, im, inverse)
    return
  }
  const mixed = getMixedRadixPlan(n, inverse)
  if (mixed !== null) {
    mixedRadixWithPlan(
      re,
      im,
      inverse,
      mixed,
      new Float64Array(n),
      new Float64Array(n),
      new Float64Array(Math.max(1, mixed.maxGenericRadix)),
      new Float64Array(Math.max(1, mixed.maxGenericRadix)),
    )
    return
  }
  const plan = getBluesteinPlan(n, inverse)
  const aRe = new Float64Array(plan.m)
  const aIm = new Float64Array(plan.m)
  bluesteinWithPlan(re, im, inverse, plan, aRe, aIm)
}

function createLineExecutor(
  n: number,
  inverse: boolean,
): (lineRe: Float64Array, lineIm: Float64Array) => void {
  if (isPowerOfTwo(n)) {
    return (lineRe, lineIm) => { radix2Fft(lineRe, lineIm, inverse) }
  }
  const mixed = getMixedRadixPlan(n, inverse)
  if (mixed !== null) {
    const scratchRe = new Float64Array(n)
    const scratchIm = new Float64Array(n)
    const tmpRe = new Float64Array(Math.max(1, mixed.maxGenericRadix))
    const tmpIm = new Float64Array(Math.max(1, mixed.maxGenericRadix))
    return (lineRe, lineIm) => {
      mixedRadixWithPlan(lineRe, lineIm, inverse, mixed, scratchRe, scratchIm, tmpRe, tmpIm)
    }
  }
  const bluestein = getBluesteinPlan(n, inverse)
  const workRe = new Float64Array(bluestein.m)
  const workIm = new Float64Array(bluestein.m)
  return (lineRe, lineIm) => {
    bluesteinWithPlan(lineRe, lineIm, inverse, bluestein, workRe, workIm)
  }
}

function transform2d(
  re: Float64Array,
  im: Float64Array,
  height: number,
  width: number,
  inverse: boolean,
): void {
  if (height <= 0 || width <= 0) return
  const expected = height * width
  if (re.length !== expected || im.length !== expected) {
    throw new RangeError(`2D FFT buffer length mismatch: expected ${expected}, got re=${re.length}, im=${im.length}.`)
  }

  // Row pass
  if (width > 1) {
    const rowRe = new Float64Array(width)
    const rowIm = new Float64Array(width)
    const runRow = createLineExecutor(width, inverse)

    for (let y = 0; y < height; y++) {
      const offset = y * width
      for (let x = 0; x < width; x++) {
        rowRe[x] = re[offset + x] as number
        rowIm[x] = im[offset + x] as number
      }
      runRow(rowRe, rowIm)
      for (let x = 0; x < width; x++) {
        re[offset + x] = rowRe[x] as number
        im[offset + x] = rowIm[x] as number
      }
    }
  }

  // Column pass
  if (height > 1) {
    const colRe = new Float64Array(height)
    const colIm = new Float64Array(height)
    const runCol = createLineExecutor(height, inverse)

    for (let x = 0; x < width; x++) {
      for (let y = 0; y < height; y++) {
        const idx = y * width + x
        colRe[y] = re[idx] as number
        colIm[y] = im[idx] as number
      }
      runCol(colRe, colIm)
      for (let y = 0; y < height; y++) {
        const idx = y * width + x
        re[idx] = colRe[y] as number
        im[idx] = colIm[y] as number
      }
    }
  }
}

/** In-place row-major 2D forward FFT matching `numpy.fft.fft2`. */
export function fft2(re: Float64Array, im: Float64Array, height: number, width: number): void {
  transform2d(re, im, height, width, false)
}

/** In-place row-major 2D inverse FFT (scaled by `1 / (height * width)`) matching `numpy.fft.ifft2`. */
export function ifft2(re: Float64Array, im: Float64Array, height: number, width: number): void {
  transform2d(re, im, height, width, true)
}

function getHanningCached(n: number): Float64Array {
  const cached = hanningCache.get(n)
  if (cached !== undefined) return cached
  if (n <= 0) return new Float64Array(0)
  const out = new Float64Array(n)
  if (n === 1) {
    out[0] = 1.0
  } else {
    const denom = n - 1
    for (let i = 0; i < n; i++) {
      out[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / denom)
    }
  }
  hanningCache.set(n, out)
  return out
}

/** Symmetric Hanning window matching `numpy.hanning(n)`. */
export function hanning(n: number): Float64Array {
  return new Float64Array(getHanningCached(n))
}

function refinePeak(minus: number, peak: number, plus: number): number {
  const denominator = minus - 2 * peak + plus
  return Math.abs(denominator) < 1e-12 ? 0.0 : (0.5 * (minus - plus)) / denominator
}

/**
 * Apply a 2D Hanning window to `img` and compute its forward 2D FFT once, so consecutive
 * frame pairs can reuse each frame's spectrum via `shiftFromFft2`.
 */
export function prepareWindowedFft2(img: GrayImage): WindowedFft2 {
  const h = img.height
  const w = img.width
  const size = h * w
  const re = new Float64Array(size)
  const im = new Float64Array(size)
  if (h === 0 || w === 0) {
    return { width: w, height: h, re, im }
  }

  const winY = getHanningCached(h)
  const winX = getHanningCached(w)
  for (let y = 0; y < h; y++) {
    const wy = winY[y] as number
    const rowBase = y * w
    for (let x = 0; x < w; x++) {
      const idx = rowBase + x
      re[idx] = (img.data[idx] as number) * wy * (winX[x] as number)
    }
  }

  fft2(re, im, h, w)
  return { width: w, height: h, re, im }
}

/**
 * Estimate global shift between two precomputed Hanning-windowed 2D FFTs via normalized
 * cross-power spectrum, inverse 2D FFT, and parabolic sub-pixel peak refinement.
 */
export function shiftFromFft2(fftA: WindowedFft2, fftB: WindowedFft2): number {
  if (fftA.width !== fftB.width || fftA.height !== fftB.height) {
    throw new RangeError(
      `shiftFromFft2 dimension mismatch: a is ${fftA.width}x${fftA.height}, b is ${fftB.width}x${fftB.height}.`,
    )
  }
  const h = fftA.height
  const w = fftA.width
  if (h === 0 || w === 0) return 0

  const size = h * w
  const aRe = fftA.re
  const aIm = fftA.im
  const bRe = fftB.re
  const bIm = fftB.im
  const cRe = new Float64Array(size)
  const cIm = new Float64Array(size)

  for (let i = 0; i < size; i++) {
    const ar = aRe[i] as number
    const ai = aIm[i] as number
    const br = bRe[i] as number
    const bi = bIm[i] as number
    const re = ar * br + ai * bi
    const im = ai * br - ar * bi
    const norm = Math.hypot(re, im) + 1e-9
    cRe[i] = re / norm
    cIm[i] = im / norm
  }

  ifft2(cRe, cIm, h, w)

  let maxIdx = 0
  let maxVal = cRe[0] as number
  for (let i = 1; i < size; i++) {
    const val = cRe[i] as number
    if (val > maxVal) {
      maxVal = val
      maxIdx = i
    }
  }

  const py = Math.floor(maxIdx / w)
  const px = maxIdx % w
  const peak = cRe[maxIdx] as number
  const pyMinus = (py - 1 + h) % h
  const pyPlus = (py + 1) % h
  const pxMinus = (px - 1 + w) % w
  const pxPlus = (px + 1) % w

  let dy = py + refinePeak(cRe[pyMinus * w + px] as number, peak, cRe[pyPlus * w + px] as number)
  let dx = px + refinePeak(cRe[py * w + pxMinus] as number, peak, cRe[py * w + pxPlus] as number)
  if (dy > h / 2) dy -= h
  if (dx > w / 2) dx -= w
  return Math.hypot(dy, dx)
}

/**
 * Estimate how far the whole picture moved between two small grayscale frames, in their pixels,
 * by Hanning-windowed phase correlation with parabolic sub-pixel peak refinement.
 *
 * Exact port of `transitions.py::global_shift`.
 */
export function globalShift(a: GrayImage, b: GrayImage): number {
  if (a.width !== b.width || a.height !== b.height) {
    throw new RangeError(
      `globalShift dimension mismatch: a is ${a.width}x${a.height}, b is ${b.width}x${b.height}.`,
    )
  }
  if (a.height === 0 || a.width === 0) return 0
  return shiftFromFft2(prepareWindowedFft2(a), prepareWindowedFft2(b))
}
