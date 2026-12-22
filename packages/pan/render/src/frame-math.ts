/**
 * Pure TypeScript frame math and keyframe quality thresholds for PAN2 world-model rendering,
 * seam analysis, and keyframe degradation gating (zero Python).
 *
 * @module @pan/render/frame-math
 */

/** Raw 24-bit RGB frame in row-major `[y][x][c]` layout (`data.length === width * height * 3`). */
export interface RgbFrame {
  readonly width: number
  readonly height: number
  readonly data: Uint8Array
}

/** Downsampled single-channel float32 grayscale image in row-major layout (`data.length === width * height`). */
export interface GrayImage {
  readonly width: number
  readonly height: number
  readonly data: Float32Array
}

/** Objective sharpness, colour distance, and detail energy ratio of a keyframe against a reference frame. */
export interface KeyframeMetrics {
  sharpness: number
  colour_distance: number
  detail_ratio: number
}

/** A conditioning keyframe is restored by the image editor when its detail ratio reaches this multiple. */
export const RESTORE_RATIO = 1.8
/** A clip whose ending frame reaches this detail ratio is rejected as degraded. */
export const DEGRADED_RATIO = 2.5

function roundDecimals(value: number, decimals: number): number {
  const scale = 10 ** decimals
  const rounded = Math.round(value * scale) / scale
  return rounded === 0 ? 0 : rounded
}

/**
 * Downsample an RGB frame to grayscale by averaging RGB channels and then averaging `factor x factor` blocks
 * over the truncated multiple of `factor` in height and width.
 */
export function graySmall(frame: RgbFrame, factor = 8): GrayImage {
  if (!Number.isInteger(factor) || factor < 1) {
    throw new RangeError(`graySmall factor must be a positive integer; got ${factor}.`)
  }
  const outHeight = Math.floor(frame.height / factor)
  const outWidth = Math.floor(frame.width / factor)
  const data = new Float32Array(outHeight * outWidth)
  if (outHeight === 0 || outWidth === 0) {
    return { width: outWidth, height: outHeight, data }
  }
  const src = frame.data
  const srcWidth = frame.width
  const blockPixels = factor * factor
  for (let by = 0; by < outHeight; by++) {
    const y0 = by * factor
    for (let bx = 0; bx < outWidth; bx++) {
      const x0 = bx * factor
      let sum = 0
      for (let dy = 0; dy < factor; dy++) {
        let rowOffset = ((y0 + dy) * srcWidth + x0) * 3
        for (let dx = 0; dx < factor; dx++) {
          const r = src[rowOffset] ?? 0
          const g = src[rowOffset + 1] ?? 0
          const b = src[rowOffset + 2] ?? 0
          sum += Math.fround((r + g + b) / 3)
          rowOffset += 3
        }
      }
      data[by * outWidth + bx] = sum / blockPixels
    }
  }
  return { width: outWidth, height: outHeight, data }
}

/**
 * Variance (`ddof = 0`) of the 4-neighbor Laplacian (`4*c - u - d - l - r`) of the 2x-downsampled grayscale frame.
 * Higher values indicate sharper detail (or high-frequency noise).
 */
export function sharpness(frame: RgbFrame): number {
  const gray = graySmall(frame, 2)
  const gh = gray.height
  const gw = gray.width
  if (gh < 3 || gw < 3) return 0
  const gd = gray.data
  const interiorHeight = gh - 2
  const interiorWidth = gw - 2
  const count = interiorHeight * interiorWidth
  const lap = new Float64Array(count)
  let sum = 0
  let outIdx = 0
  for (let y = 1; y < gh - 1; y++) {
    const row = y * gw
    const rowUp = (y - 1) * gw
    const rowDown = (y + 1) * gw
    for (let x = 1; x < gw - 1; x++) {
      const val =
        4 * (gd[row + x] ?? 0)
        - (gd[rowUp + x] ?? 0)
        - (gd[rowDown + x] ?? 0)
        - (gd[row + x - 1] ?? 0)
        - (gd[row + x + 1] ?? 0)
      lap[outIdx++] = val
      sum += val
    }
  }
  const mean = sum / count
  let varSum = 0
  for (let i = 0; i < count; i++) {
    const diff = (lap[i] ?? 0) - mean
    varSum += diff * diff
  }
  return varSum / count
}

function stridedChannelStats(frame: RgbFrame): { mean: [number, number, number]; std: [number, number, number] } {
  const src = frame.data
  const w = frame.width
  const h = frame.height
  let count = 0
  let s0 = 0
  let s1 = 0
  let s2 = 0
  for (let y = 0; y < h; y += 4) {
    const rowBase = y * w
    for (let x = 0; x < w; x += 4) {
      const idx = (rowBase + x) * 3
      s0 += src[idx] ?? 0
      s1 += src[idx + 1] ?? 0
      s2 += src[idx + 2] ?? 0
      count++
    }
  }
  if (count === 0) {
    return { mean: [0, 0, 0], std: [0, 0, 0] }
  }
  const m0 = s0 / count
  const m1 = s1 / count
  const m2 = s2 / count
  let v0 = 0
  let v1 = 0
  let v2 = 0
  for (let y = 0; y < h; y += 4) {
    const rowBase = y * w
    for (let x = 0; x < w; x += 4) {
      const idx = (rowBase + x) * 3
      const d0 = (src[idx] ?? 0) - m0
      const d1 = (src[idx + 1] ?? 0) - m1
      const d2 = (src[idx + 2] ?? 0) - m2
      v0 += d0 * d0
      v1 += d1 * d1
      v2 += d2 * d2
    }
  }
  return {
    mean: [m0, m1, m2],
    std: [Math.sqrt(v0 / count), Math.sqrt(v1 / count), Math.sqrt(v2 / count)],
  }
}

/**
 * Overall colour and contrast distance between two frames:
 * stride-4 (`[::4, ::4]`) per-channel mean gap plus population std (`ddof = 0`) gap, rounded to 2 decimal places.
 */
export function colourDistance(a: RgbFrame, b: RgbFrame): number {
  const sa = stridedChannelStats(a)
  const sb = stridedChannelStats(b)
  const meanGap = (
    Math.abs(sa.mean[0] - sb.mean[0])
    + Math.abs(sa.mean[1] - sb.mean[1])
    + Math.abs(sa.mean[2] - sb.mean[2])
  ) / 3
  const stdGap = (
    Math.abs(sa.std[0] - sb.std[0])
    + Math.abs(sa.std[1] - sb.std[1])
    + Math.abs(sa.std[2] - sb.std[2])
  ) / 3
  return roundDecimals(meanGap + stdGap, 2)
}

/**
 * Sharpness, colour distance, and detail energy ratio of `frame` relative to `reference` (typically the world's first image).
 */
export function keyframeMetrics(frame: RgbFrame, reference: RgbFrame): KeyframeMetrics {
  const frameSharpness = sharpness(frame)
  const referenceSharpness = sharpness(reference)
  return {
    sharpness: roundDecimals(frameSharpness, 1),
    colour_distance: colourDistance(frame, reference),
    detail_ratio: referenceSharpness > 1e-6 ? roundDecimals(frameSharpness / referenceSharpness, 2) : 1.0,
  }
}

/**
 * Return `clip` with its leading `frames` frames linearly crossfaded in from `previousLast`
 * using `alpha = (i + 1) / (frames + 1)`.
 */
export function crossfadeHead(previousLast: RgbFrame, clip: readonly RgbFrame[], frames = 6): RgbFrame[] {
  const out = [...clip]
  const blendCount = Math.min(frames, clip.length)
  for (let i = 0; i < blendCount; i++) {
    const src = clip[i]
    if (src === undefined) continue
    if (src.width !== previousLast.width || src.height !== previousLast.height) {
      throw new Error(
        `crossfadeHead dimension mismatch: previousLast is ${previousLast.width}x${previousLast.height}, clip[${i}] is ${src.width}x${src.height}.`,
      )
    }
    const alpha = (i + 1) / (frames + 1)
    const invAlpha = 1 - alpha
    const prevData = previousLast.data
    const srcData = src.data
    const blended = new Uint8Array(srcData.length)
    for (let p = 0; p < srcData.length; p++) {
      const value = Math.fround((prevData[p] ?? 0) * invAlpha + (srcData[p] ?? 0) * alpha)
      const clamped = value < 0 ? 0 : value > 255 ? 255 : value
      blended[p] = Math.trunc(clamped)
    }
    out[i] = { width: src.width, height: src.height, data: blended }
  }
  return out
}

/**
 * Round `x` to the nearest integer using Python's round-half-to-even (banker's rounding) tie-breaking.
 */
export function roundHalfToEven(x: number): number {
  const floor = Math.floor(x)
  const frac = x - floor
  if (Math.abs(frac - 0.5) < 1e-12) {
    return floor % 2 === 0 ? floor : floor + 1
  }
  return Math.round(x)
}

/**
 * `count` frame indices spread evenly from the first frame (`0`) to the last (`total - 1`),
 * matching Python's `video_utils.sample_indices` (banker's rounding).
 */
export function sampleIndices(total: number, count: number): number[] {
  if (total <= 0 || count <= 0) return []
  const effective = Math.min(count, total)
  if (effective === 1) return [total - 1]
  const indices: number[] = []
  for (let i = 0; i < effective; i++) {
    indices.push(roundHalfToEven((i * (total - 1)) / (effective - 1)))
  }
  return indices
}
