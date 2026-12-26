/**
 * Seam transition & pure-TS 2D FFT tests: ports all 11 tests from `test_transitions.py`
 * plus explicit non-power-of-2 Radix-2/Bluestein FFT round-trip and sub-pixel/integer shift accuracy checks.
 *
 * Uses `os.tmpdir()` with `afterEach` cleanup (L12) and zero Python subprocesses (L21).
 */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import {
  TracedKimiClient,
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type LlmEndpoint,
} from '@pan/kimi-transport'
import PanRenderService, {
  colourDistance,
  crossfadeHead,
  DEGRADED_RATIO,
  keyframeMetrics,
  RESTORE_RATIO,
  type GrayImage,
  type RgbFrame,
} from '@pan/render'
import { afterEach, describe, expect, it } from 'vitest'
import PanConsistencyCheckService, {
  analyzeSeam,
  buildSeamNumericSummary,
  fft1d,
  fft2,
  globalShift,
  ifft2,
  isSeamAccepted,
  normalizeSeamAnalysis,
  prepareWindowedFft2,
  seamGuidance,
  seamMetrics,
  seamMetricsAsync,
  seamTimes,
  shiftFromFft2,
  summarizeSeams,
  windowFrames,
} from '../src/index.ts'

const FFMPEG_PATH = process.env.DV_FFMPEG || 'ffmpeg'
const FFPROBE_PATH = process.env.DV_FFPROBE || 'ffprobe'

const PAN2_FACTS: ModelFactsConfig = {
  modelId: 'fastpan2',
  frameSizes: { '16:9': { '704p': [1248, 704] } },
  numFramesByDurationSec: Object.fromEntries(
    Array.from({ length: 13 }, (_, index) => {
      const sec = 8 + index
      return [String(sec), sec * 24 + 1]
    }),
  ),
  maxReferences: 1,
  referenceMediaTypes: { image: { maxCount: 1 } },
}

const roots: Context[] = []
const tempDirs: string[] = []

afterEach(async () => {
  await Promise.all(roots.splice(0).map(root => root.fiber.dispose()))
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true })
  }
})

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'pan-transitions-test-'))
  tempDirs.push(dir)
  return dir
}

/** Deterministic PRNG (Mulberry32) for reproducible textured frames. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function solidFrame(value = 100, height = 64, width = 96): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  data.fill(value)
  return { width, height, data }
}

function texturedFrame(seed = 0, shiftX = 0, height = 64, width = 96): RgbFrame {
  const rand = mulberry32(seed + 1)
  const paddedWidth = width + 40
  const base = new Uint8Array(height * paddedWidth)
  for (let i = 0; i < base.length; i++) {
    base[i] = Math.floor(rand() * 255)
  }
  const data = new Uint8Array(height * width * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const v = base[y * paddedWidth + (20 + shiftX + x)]!
      const idx = (y * width + x) * 3
      data[idx] = v
      data[idx + 1] = v
      data[idx + 2] = v
    }
  }
  return { width, height, data }
}

function boxBlurFrame(frame: RgbFrame, radius = 3): RgbFrame {
  const { width, height, data } = frame
  const out = new Uint8Array(data.length)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0
      let g = 0
      let b = 0
      let count = 0
      for (let dy = -radius; dy <= radius; dy++) {
        const ny = Math.max(0, Math.min(height - 1, y + dy))
        for (let dx = -radius; dx <= radius; dx++) {
          const nx = Math.max(0, Math.min(width - 1, x + dx))
          const idx = (ny * width + nx) * 3
          r += data[idx]!
          g += data[idx + 1]!
          b += data[idx + 2]!
          count++
        }
      }
      const dst = (y * width + x) * 3
      out[dst] = Math.round(r / count)
      out[dst + 1] = Math.round(g / count)
      out[dst + 2] = Math.round(b / count)
    }
  }
  return { width, height, data: out }
}

function tintFrame(frame: RgbFrame, dr: number, dg: number, db: number): RgbFrame {
  const out = new Uint8Array(frame.data.length)
  for (let i = 0; i < frame.data.length; i += 3) {
    out[i] = Math.max(0, Math.min(255, frame.data[i]! + dr))
    out[i + 1] = Math.max(0, Math.min(255, frame.data[i + 1]! + dg))
    out[i + 2] = Math.max(0, Math.min(255, frame.data[i + 2]! + db))
  }
  return { width: frame.width, height: frame.height, data: out }
}

async function writeSyntheticMp4(
  ffmpeg: DvFfmpeg,
  frames: readonly RgbFrame[],
  outputPath: string,
  fps: number,
): Promise<void> {
  const dir = makeTempDir()
  const rawPath = join(dir, 'in.raw')
  const first = frames[0]!
  const combined = Buffer.concat(
    frames.map(f => Buffer.from(f.data.buffer, f.data.byteOffset, f.data.byteLength)),
  )
  writeFileSync(rawPath, combined)
  const result = await ffmpeg.run({
    argv: [
      'ffmpeg', '-y', '-v', 'error',
      '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${first.width}x${first.height}`, '-r', String(fps),
      '-i', '{{in:0}}',
      '-c:v', 'libx264', '-crf', '18', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
      '{{out:clip.mp4}}',
    ],
    inputs: [rawPath],
    outputs: ['clip.mp4'],
    dir,
  })
  writeFileSync(outputPath, readFileSync(result.outputs[0]!))
}

class MockEndpoint implements LlmEndpoint {
  readonly model = 'moonshotai/Kimi-K3'
  readonly calls: ChatCompletionRequest[] = []
  private readonly replies: string[]

  constructor(replies: string[]) {
    this.replies = [...replies]
  }

  async complete(request: ChatCompletionRequest): Promise<ChatCompletionResponse> {
    this.calls.push(request)
    const content = this.replies.shift()
    if (content === undefined) {
      throw new Error('MockEndpoint ran out of replies.')
    }
    return {
      content,
      reasoning: '',
      tool_calls: [],
      finish_reason: 'stop',
      usage: { total_tokens: 1 },
    }
  }
}

describe('transitions & pure-TS 2D FFT (ported from test_transitions.py)', () => {
  it('1. computes seamTimes every chunk requiring at least 1 s of video after each seam', () => {
    expect(seamTimes(120.04)).toEqual([20.0, 40.0, 60.0, 80.0, 100.0])
    expect(seamTimes(60.5)).toEqual([20.0, 40.0])
    expect(seamTimes(19.0)).toEqual([])
  })

  it('2. detects a large jerk when the picture jumps sideways right after the seam', () => {
    const base = texturedFrame(1, 0)
    const shifted = texturedFrame(1, 6)
    const steady = Array.from({ length: 40 }, () => base)
    const jumpy = [...Array.from({ length: 3 }, () => base), ...Array.from({ length: 37 }, () => shifted)]

    const calm = seamMetrics(steady.slice(0, 20), steady.slice(20))
    const jerk = seamMetrics(steady.slice(0, 20), jumpy)

    expect(calm.jerk_px).toBeLessThan(0.5)
    expect(jerk.jerk_px).toBeGreaterThan(4)
    expect(jerk.jerk_before_px).toBeLessThan(0.5)
  })

  it('3. measures onset_ratio and colour_shift across the seam', () => {
    const still = Array.from({ length: 30 }, () => solidFrame(100))
    const moving = Array.from({ length: 30 }, (_, i) => solidFrame(100 + 20 * (i % 2)))

    const metrics = seamMetrics(still, moving)

    expect(metrics.onset_ratio).toBeGreaterThan(5)
    expect(Math.abs(metrics.colour_shift - 10.0)).toBeLessThanOrEqual(0.5)
  })

  it('4. shows every frame just after the seam and coarser frames further out in windowFrames', () => {
    const tail = Array.from({ length: 48 }, (_, i) => solidFrame(i))
    const head = Array.from({ length: 120 }, (_, i) => solidFrame(100 + i))

    const shown = windowFrames(tail, head)
    const times = shown.map(item => Math.round(item.seconds * 1000) / 1000)

    expect(times[0]).toBe(-1.5)
    expect(times).toContain(0.0)
    expect(times[times.length - 1]).toBe(4.0)
    expect(times.filter(t => t > 0 && t <= 0.25)).toEqual(
      [1, 2, 3, 4, 5, 6].map(k => Math.round((k / 24) * 1000) / 1000),
    )
    expect(shown[times.indexOf(0.0)]?.frame).toBe(tail[tail.length - 1])
  })

  it('5. normalizes seam analyses and rejects scores below 4 or any major problem', () => {
    const good = normalizeSeamAnalysis({
      score: 4.4,
      problems: [{ kind: 'framing', severity: 'minor', at_s: 0.5, evidence: 'tilts' }],
    })
    const bad = normalizeSeamAnalysis({
      score: 5,
      problems: [{ kind: 'cut', evidence: 'new shot', at_s: 2 }],
      keyframe: { usable: false, problems: ['blur'], edit_instruction: 'sharpen' },
    })

    expect(good.score).toBe(4)
    expect(isSeamAccepted(good)).toBe(true)
    expect(bad.major).toBe(1)
    expect(isSeamAccepted(bad)).toBe(false) // unstated severity counts as major
    expect(bad.keyframe).toEqual({ usable: false, problems: ['blur'], edit_instruction: 'sharpen' })
    expect(isSeamAccepted(normalizeSeamAnalysis({ score: 3 }))).toBe(false)
    expect(normalizeSeamAnalysis('junk').score).toBeNull()
    expect(seamGuidance(bad)).toContain('cut at 2.0 s')
  })

  it('6. summarizes broken seams and keeps the worst numeric jerk', () => {
    const seams = [
      {
        score: 5,
        major: 0,
        numeric: {
          jerk_px: 1.0, jerk_before_px: 0, jerk_at_s: 0.04, onset_ratio: 1, colour_shift: 0, sharpness_ratio: 1,
        },
      },
      {
        score: 3,
        major: 1,
        numeric: {
          jerk_px: 12.0, jerk_before_px: 0, jerk_at_s: 0.04, onset_ratio: 1, colour_shift: 0, sharpness_ratio: 1,
        },
      },
      {
        score: null,
        major: 0,
        numeric: {
          jerk_px: 0.5, jerk_before_px: 0, jerk_at_s: 0.04, onset_ratio: 1, colour_shift: 0, sharpness_ratio: 1,
        },
      },
    ]

    const summary = summarizeSeams(seams)

    expect(summary.scored).toBe(2)
    expect(summary.mean_score).toBe(4.0)
    expect(summary.min_score).toBe(3)
    expect(summary.broken).toBe(2)
    expect(summary.major).toBe(1)
    expect(summary.max_jerk_px).toBe(12.0)
  })

  it('7. seam numeric summary and guidance texts stay scene-agnostic and contain required metrics', () => {
    const summaryText = buildSeamNumericSummary({
      jerk_px: 3.4,
      jerk_before_px: 0.2,
      jerk_at_s: 0.08,
      onset_ratio: 1.5,
      colour_shift: 2.1,
      sharpness_ratio: 0.95,
    })
    const lower = summaryText.toLowerCase()

    expect(summaryText).toContain('Measured on every frame around the seam')
    expect(summaryText).toContain('3.4 px (and 0.2 px before the seam)')
    expect(summaryText).toContain('1.5 times as much per frame')
    expect(summaryText).toContain('2.1 levels')
    expect(summaryText).toContain('0.95 of what it was before.')
    for (const word of ['hob', 'burner', 'kitchen', 'pasta', 'sink']) {
      expect(lower).not.toContain(word)
    }
  })

  it('8. analyzes a real video seam via PanConsistencyCheckService.analyzeTransition and formats signed timestamps', async () => {
    const dir = makeTempDir()
    const root = new Context()
    roots.push(root)
    const ffmpeg = new DvFfmpeg(root, {
      ffmpegPath: FFMPEG_PATH,
      ffprobePath: FFPROBE_PATH,
      outputLimitBytes: 1_048_576,
    })
    new DvFastvideoGeneration(root, {
      baseUrl: 'http://127.0.0.1:9',
      modelFacts: PAN2_FACTS,
      discoverOutputCapabilities: false,
      task: null,
    })
    new PanRenderService(root)
    const checker = new PanConsistencyCheckService(root, { gateMode: 'strict' })

    const prevFrames = Array.from({ length: 40 }, () => texturedFrame(2, 0, 32, 48))
    const nextFrames = Array.from({ length: 30 }, () => texturedFrame(2, 0, 32, 48))
    const prevVideoPath = join(dir, 'prev.mp4')
    await writeSyntheticMp4(ffmpeg, prevFrames, prevVideoPath, 24)

    const reply = JSON.stringify({
      score: 4,
      problems: [{ kind: 'jerk', severity: 'minor', at_s: 0.1, evidence: 'shift' }],
      keyframe: { usable: true, problems: [], edit_instruction: '' },
      summary: 'ok',
    })
    const endpoint = new MockEndpoint([reply, 'not valid json'])
    const session = new TracedKimiClient({
      role: 'transition_checker',
      traceDir: join(dir, 'traces'),
      endpoint,
      imagePacking: { mode: 'native' },
    })

    const analysis = await checker.analyzeTransition(session, {
      prevVideoPath,
      headFrames: nextFrames,
      repaired: false,
      seamIndex: 1,
      prompt: 'Judge the seam.',
      fps: 24.0,
      thinking: 'low',
    })

    expect(analysis.score).toBe(4)
    expect(analysis.repaired_keyframe).toBe(false)
    expect(analysis.numeric).toBeDefined()
    const summary = summarizeSeams([analysis])
    expect(summary.seams).toBe(1)
    expect(summary.mean_score).toBe(4.0)

    const serializedUser = JSON.stringify(endpoint.calls[0]?.messages[1]?.content)
    expect(serializedUser).toContain('t = +0.042 s')
    expect(serializedUser).toContain('Measured on every frame')

    // Unusable JSON from Kimi degrades gracefully with exact fallback summary
    const fallback = await analyzeSeam(session, prevFrames, nextFrames, {
      prompt: 'Judge the seam.',
      encodeRgbToJpeg: async () => Buffer.from([0xff, 0xd8, 0xff, 0xd9]),
    })
    expect(fallback.score).toBeNull()
    expect(fallback.summary).toBe('K3 returned no usable JSON.')
    expect(fallback.numeric).toBeDefined()
  })

  it('9. blends a repaired keyframe in over its first frames with crossfadeHead', () => {
    const previousLast = solidFrame(0)
    const clip = Array.from({ length: 10 }, () => solidFrame(200))

    const blended = crossfadeHead(previousLast, clip, 4)

    expect(blended.slice(0, 5).map(f => f.data[0])).toEqual([40, 80, 120, 160, 200])
    expect(blended.length).toBe(10)
    expect(blended[9]?.data[0]).toBe(200)
  })

  it('10. detects blur and colour cast in keyframeMetrics and colourDistance', () => {
    const sharp = texturedFrame(3)
    const reference = texturedFrame(3)
    const blurred = boxBlurFrame(sharp, 3)
    const tinted = tintFrame(sharp, 0, 0, 40)

    expect(keyframeMetrics(blurred, reference).sharpness).toBeLessThan(
      keyframeMetrics(sharp, reference).sharpness,
    )
    expect(colourDistance(tinted, reference)).toBeGreaterThan(colourDistance(sharp, reference) + 5)
  })

  it('11. sees corrupted texture as a higher detail_ratio than DEGRADED_RATIO > RESTORE_RATIO', () => {
    const rand = mulberry32(5)
    const width = 96
    const height = 64
    const calmData = new Uint8Array(width * height * 3)
    const noisyData = new Uint8Array(width * height * 3)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const baseVal = Math.round(60 + (140 * x) / (width - 1))
        const idx = (y * width + x) * 3
        calmData[idx] = baseVal
        calmData[idx + 1] = baseVal
        calmData[idx + 2] = baseVal
        for (let c = 0; c < 3; c++) {
          const delta = Math.floor(rand() * 120) - 60
          noisyData[idx + c] = Math.max(0, Math.min(255, baseVal + delta))
        }
      }
    }
    const calm: RgbFrame = { width, height, data: calmData }
    const noisy: RgbFrame = { width, height, data: noisyData }

    expect(keyframeMetrics(calm, calm).detail_ratio).toBe(1.0)
    expect(keyframeMetrics(noisy, calm).detail_ratio).toBeGreaterThan(DEGRADED_RATIO)
    expect(DEGRADED_RATIO).toBeGreaterThan(RESTORE_RATIO)
  })

  it('12. matches exact mathematical DFT and round-trips arbitrary non-power-of-2 1D & 2D FFTs to < 1e-11', () => {
    const rand = mulberry32(42)

    // Direct O(N^2) DFT oracle check on mixed-radix (15), radix-2 (16), and Bluestein large-prime (23)
    for (const n of [15, 16, 23]) {
      const xRe = new Float64Array(n)
      const xIm = new Float64Array(n)
      for (let i = 0; i < n; i++) {
        xRe[i] = rand() * 2 - 1
        xIm[i] = rand() * 2 - 1
      }
      const expectedRe = new Float64Array(n)
      const expectedIm = new Float64Array(n)
      for (let k = 0; k < n; k++) {
        let sumRe = 0
        let sumIm = 0
        for (let t = 0; t < n; t++) {
          const angle = (-2 * Math.PI * k * t) / n
          const c = Math.cos(angle)
          const s = Math.sin(angle)
          sumRe += xRe[t]! * c - xIm[t]! * s
          sumIm += xRe[t]! * s + xIm[t]! * c
        }
        expectedRe[k] = sumRe
        expectedIm[k] = sumIm
      }
      const gotRe = new Float64Array(xRe)
      const gotIm = new Float64Array(xIm)
      fft1d(gotRe, gotIm, false)
      let maxDftErr = 0
      for (let k = 0; k < n; k++) {
        maxDftErr = Math.max(maxDftErr, Math.abs(gotRe[k]! - expectedRe[k]!), Math.abs(gotIm[k]! - expectedIm[k]!))
      }
      expect(maxDftErr).toBeLessThan(1e-11)
    }

    for (const n of [15, 16, 23, 29, 36, 60, 352, 624]) {
      const origRe = new Float64Array(n)
      const origIm = new Float64Array(n)
      for (let i = 0; i < n; i++) {
        origRe[i] = rand() * 2 - 1
        origIm[i] = rand() * 2 - 1
      }
      const re = new Float64Array(origRe)
      const im = new Float64Array(origIm)
      fft1d(re, im, false)
      fft1d(re, im, true)
      let maxErr = 0
      for (let i = 0; i < n; i++) {
        maxErr = Math.max(maxErr, Math.abs(re[i]! - origRe[i]!), Math.abs(im[i]! - origIm[i]!))
      }
      expect(maxErr).toBeLessThan(1e-11)
    }

    // 2D round-trip on non-power-of-2 24x36
    const h = 24
    const w = 36
    const origRe = new Float64Array(h * w)
    const origIm = new Float64Array(h * w)
    for (let i = 0; i < origRe.length; i++) {
      origRe[i] = rand() * 10 - 5
      origIm[i] = rand() * 10 - 5
    }
    const re = new Float64Array(origRe)
    const im = new Float64Array(origIm)
    fft2(re, im, h, w)
    ifft2(re, im, h, w)
    let maxErr2d = 0
    for (let i = 0; i < origRe.length; i++) {
      maxErr2d = Math.max(maxErr2d, Math.abs(re[i]! - origRe[i]!), Math.abs(im[i]! - origIm[i]!))
    }
    expect(maxErr2d).toBeLessThan(1e-11)
  })

  it('13. measures exact integer and sub-pixel shifts on non-power-of-2 frames (24x36 and 60x80) within 0.05 px', () => {
    // Independent broadband random texture canvas for exact integer shifts
    const rand = mulberry32(7)
    const padH = 120
    const padW = 140
    const canvas = new Float32Array(padH * padW)
    for (let i = 0; i < canvas.length; i++) {
      canvas[i] = rand() * 255
    }
    const crop = (width: number, height: number, dx: number, dy: number): GrayImage => {
      const data = new Float32Array(width * height)
      const x0 = 20 + dx
      const y0 = 20 + dy
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          data[y * width + x] = canvas[(y0 + y) * padW + (x0 + x)]!
        }
      }
      return { width, height, data }
    }

    // 24x36 integer shift (3, -4) -> exact distance 5.0 px
    const aSmall = crop(36, 24, 0, 0)
    const bSmall = crop(36, 24, 3, -4)
    expect(Math.abs(globalShift(aSmall, bSmall) - 5.0)).toBeLessThan(0.05)

    // 60x80 integer shift (-5, 2) -> exact distance sqrt(29)
    const aLarge = crop(80, 60, 0, 0)
    const bLargeInt = crop(80, 60, -5, 2)
    expect(Math.abs(globalShift(aLarge, bLargeInt) - Math.hypot(-5, 2))).toBeLessThan(0.05)

    // 60x80 sub-pixel shift (2.4, -1.7) synthesized via bandlimited Fourier shift of broadband texture
    const subWidth = 80
    const subHeight = 60
    const baseRe = new Float64Array(subWidth * subHeight)
    const baseIm = new Float64Array(subWidth * subHeight)
    for (let i = 0; i < baseRe.length; i++) {
      baseRe[i] = aLarge.data[i]!
    }
    const shiftedRe = new Float64Array(baseRe)
    const shiftedIm = new Float64Array(baseIm)
    fft2(shiftedRe, shiftedIm, subHeight, subWidth)
    const subDx = 2.4
    const subDy = -1.7
    for (let ky = 0; ky < subHeight; ky++) {
      const fy = ky <= subHeight / 2 ? ky : ky - subHeight
      for (let kx = 0; kx < subWidth; kx++) {
        const fx = kx <= subWidth / 2 ? kx : kx - subWidth
        const angle = -2 * Math.PI * ((fx * subDx) / subWidth + (fy * subDy) / subHeight)
        const c = Math.cos(angle)
        const s = Math.sin(angle)
        const idx = ky * subWidth + kx
        const r = shiftedRe[idx]!
        const im = shiftedIm[idx]!
        shiftedRe[idx] = r * c - im * s
        shiftedIm[idx] = r * s + im * c
      }
    }
    ifft2(shiftedRe, shiftedIm, subHeight, subWidth)
    const bLargeSub: GrayImage = {
      width: subWidth,
      height: subHeight,
      data: Float32Array.from(shiftedRe),
    }
    expect(Math.abs(globalShift(aLarge, bLargeSub) - Math.hypot(subDx, subDy))).toBeLessThan(0.05)

    // Zero shift returns ~0
    expect(globalShift(aLarge, aLarge)).toBeLessThan(1e-6)
  })

  it('14. formats whole floats with .0 in buildSeamNumericSummary matching Python str(float) (D4)', () => {
    const whole = buildSeamNumericSummary({
      jerk_px: 0,
      jerk_before_px: 2,
      jerk_at_s: 0.04,
      onset_ratio: 1,
      colour_shift: 0,
      sharpness_ratio: 1,
    })
    expect(whole).toContain('0.0 px (and 2.0 px before the seam)')
    expect(whole).toContain('1.0 times as much per frame')
    expect(whole).toContain('0.0 levels')
    expect(whole).toContain('1.0 of what it was before.')

    const nullSharpness = buildSeamNumericSummary({
      jerk_px: 0,
      jerk_before_px: 0,
      jerk_at_s: 0.04,
      onset_ratio: 1,
      colour_shift: 0,
      sharpness_ratio: null,
    })
    expect(nullSharpness).toContain('None of what it was before.')
  })

  it('15. seamMetricsAsync matches seamMetrics identically and yields to the event loop between pairs (C2)', async () => {
    const base = texturedFrame(11, 0)
    const shifted = texturedFrame(11, 5)
    const tail = Array.from({ length: 16 }, () => base)
    const head = [...Array.from({ length: 3 }, () => base), ...Array.from({ length: 24 }, () => shifted)]

    const syncMetrics = seamMetrics(tail, head)

    let timerTicks = 0
    let done = false
    const tickLoop = (): void => {
      if (done) return
      timerTicks++
      setImmediate(tickLoop)
    }
    setImmediate(tickLoop)

    const asyncMetrics = await seamMetricsAsync(tail, head)
    done = true

    expect(asyncMetrics).toEqual(syncMetrics)
    expect(timerTicks).toBeGreaterThan(5)
  })

  it('16. cached 2D FFT globalShift on 1248x704 half-res (624x352) runs fast (< 200 ms/pair) and reuses spectra (C2)', () => {
    const w = 624
    const h = 352
    const rand = mulberry32(99)
    const dataA = new Float32Array(w * h)
    const dataB = new Float32Array(w * h)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        dataA[y * w + x] = rand() * 255
      }
    }
    // Shift right by 3 px and down by 2 px (mod wrap)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const srcY = (y + 2) % h
        const srcX = (x + 3) % w
        dataB[y * w + x] = dataA[srcY * w + srcX] ?? 0
      }
    }
    const imgA: GrayImage = { width: w, height: h, data: dataA }
    const imgB: GrayImage = { width: w, height: h, data: dataB }

    // Warm up plan caches once
    const warm = globalShift(imgA, imgB)
    expect(Math.abs(warm - Math.hypot(3, 2))).toBeLessThan(0.1)

    const t0 = performance.now()
    const shiftFull = globalShift(imgA, imgB)
    const pairMs = performance.now() - t0
    expect(Math.abs(shiftFull - warm)).toBeLessThan(1e-9)
    expect(pairMs).toBeLessThan(200)

    // Precomputed spectra produce identical shift
    const fftA = prepareWindowedFft2(imgA)
    const fftB = prepareWindowedFft2(imgB)
    expect(Math.abs(shiftFromFft2(fftA, fftB) - shiftFull)).toBeLessThan(1e-9)
  })
})
