/**
 * Seam analysis between consecutive clips: window frame selection, numeric seam metrics
 * (via pure-TS 2D FFT phase correlation), Kimi seam judgement, normalization, and guidance.
 *
 * Exact port of `transitions.py` (zero Python subprocesses).
 *
 * @module @pan/consistency-check/transitions
 */
import {
  formatPyFloat,
  imagePart,
  parseJsonResponse,
  textPart,
  type ChatContentPart,
  type ThinkingLevel,
  type TracedKimiSession,
} from '@pan/kimi-transport'
import { graySmall, sharpness, type RgbFrame } from '@pan/render'
import { prepareWindowedFft2, shiftFromFft2 } from './fft2d.ts'

export const SEAM_KINDS = ['cut', 'jerk', 'framing', 'lighting', 'object', 'motion', 'degradation'] as const
export const SEAM_SEVERITIES = ['minor', 'major'] as const
/** A seam scoring below this, or with any major problem, is not accepted. */
export const SEAM_ACCEPT_MIN_SCORE = 4
export const BEFORE_S = 1.5
export const AFTER_S = 4.0
export const STEP_S = 0.5

/** Frame offsets relative to the seam frame shown to Kimi K3. */
export const BEFORE_FRAMES = [-36, -24, -12, -6, -3, -1] as const
export const AFTER_FRAMES = [1, 2, 3, 4, 5, 6, 8, 12, 24, 36, 48, 72, 96] as const

export type SeamKind = (typeof SEAM_KINDS)[number]
export type SeamSeverity = (typeof SEAM_SEVERITIES)[number]

export interface SeamNumericMetrics {
  jerk_px: number
  jerk_before_px: number
  jerk_at_s: number | null
  onset_ratio: number
  colour_shift: number
  sharpness_ratio: number | null
}

export interface SeamProblem {
  kind: SeamKind
  severity: SeamSeverity
  at_s: number | null
  evidence: string
}

export interface SeamKeyframeReport {
  usable: boolean
  problems: string[]
  edit_instruction: string
}

export interface SeamAnalysis {
  score: number | null
  problems: SeamProblem[]
  major: number
  keyframe: SeamKeyframeReport
  summary: string
  numeric?: SeamNumericMetrics
  repaired_keyframe?: boolean
}

export interface SeamSummary {
  seams: number
  scored: number
  mean_score: number | null
  min_score: number | null
  broken: number
  major: number
  max_jerk_px: number | null
}

export interface WindowedSeamFrame {
  seconds: number
  frame: RgbFrame
}

export interface AnalyzeSeamParams {
  prompt: string
  plan?: string
  seamIndex?: number
  thinking?: ThinkingLevel
  fps?: number
  encodeRgbToJpeg: (frame: RgbFrame) => Promise<Buffer>
  signal?: AbortSignal
}

function roundDecimals(value: number, decimals: number): number {
  const scale = 10 ** decimals
  const rounded = Math.round(value * scale) / scale
  return rounded === 0 ? 0 : rounded
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function toStringOrEmpty(value: unknown): string {
  if (typeof value === 'string') return value
  if (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'bigint') {
    return String(value)
  }
  return ''
}

function isSeamKind(value: string): value is SeamKind {
  return (SEAM_KINDS as readonly string[]).includes(value)
}

function meanRgb(frame: RgbFrame): [number, number, number] {
  const pixels = frame.width * frame.height
  if (pixels === 0) return [0, 0, 0]
  const data = frame.data
  let r = 0
  let g = 0
  let b = 0
  for (let i = 0; i < data.length; i += 3) {
    r += data[i] ?? 0
    g += data[i + 1] ?? 0
    b += data[i + 2] ?? 0
  }
  return [r / pixels, g / pixels, b / pixels]
}

function averageRgbMeans(frames: readonly RgbFrame[]): [number, number, number] {
  if (frames.length === 0) return [0, 0, 0]
  let r = 0
  let g = 0
  let b = 0
  for (const frame of frames) {
    const m = meanRgb(frame)
    r += m[0]
    g += m[1]
    b += m[2]
  }
  return [r / frames.length, g / frames.length, b / frames.length]
}

function meanAbsDiff(a: Float32Array, b: Float32Array): number {
  const n = a.length
  if (n === 0) return 0
  let sum = 0
  for (let i = 0; i < n; i++) {
    sum += Math.abs((b[i] ?? 0) - (a[i] ?? 0))
  }
  return sum / n
}

function meanSlice(values: readonly number[], start: number, end: number): number {
  const clampedStart = Math.max(0, start)
  const clampedEnd = Math.min(values.length, end)
  const count = clampedEnd - clampedStart
  if (count <= 0) return 0
  let sum = 0
  for (let i = clampedStart; i < clampedEnd; i++) {
    sum += values[i] ?? 0
  }
  return sum / count
}

/** Seam times inside a video made of `chunkSec`-second clips (requiring at least 1 s after each seam). */
export function seamTimes(durationSec: number, chunkSec = 20.0): number[] {
  const count = Math.floor(durationSec / chunkSec)
  const out: number[] = []
  for (let k = 1; k <= count; k++) {
    const t = chunkSec * k
    if (t + 1.0 < durationSec) {
      out.push(t)
    }
  }
  return out
}

function yieldToEventLoop(): Promise<void> {
  return new Promise<void>((resolve) => {
    setImmediate(resolve)
  })
}

function finalizeSeamMetrics(
  tail: readonly RgbFrame[],
  head: readonly RgbFrame[],
  beforeLength: number,
  steps: readonly number[],
  shifts: readonly number[],
): SeamNumericMetrics {
  const seam = Math.max(0, beforeLength - 1)
  const stepBefore = seam > 0 ? meanSlice(steps, 0, seam) : 0.0
  const stepAfter = steps.length > seam ? meanSlice(steps, seam, seam + 4) : 0.0

  const second = 24
  const beforeMean = averageRgbMeans(tail.slice(-second))
  const afterMean = head.length > 0 ? averageRgbMeans(head.slice(0, second)) : beforeMean
  const colourShift = (
    Math.abs(afterMean[0] - beforeMean[0])
    + Math.abs(afterMean[1] - beforeMean[1])
    + Math.abs(afterMean[2] - beforeMean[2])
  ) / 3

  const sharpBeforeFrames = tail.slice(-6)
  const sharpBefore = sharpBeforeFrames.length > 0
    ? sharpBeforeFrames.reduce((sum, f) => sum + sharpness(f), 0) / sharpBeforeFrames.length
    : 0.0
  const sharpAfterFrames = head.slice(0, 6)
  const sharpAfter = sharpAfterFrames.length > 0
    ? sharpAfterFrames.reduce((sum, f) => sum + sharpness(f), 0) / sharpAfterFrames.length
    : sharpBefore

  const afterShifts = shifts.slice(seam, seam + 8)
  const beforeShifts = shifts.slice(0, seam)

  let jerk = 0.0
  let jerkArgmax = 0
  if (afterShifts.length > 0) {
    jerk = afterShifts[0] ?? 0.0
    for (let i = 1; i < afterShifts.length; i++) {
      const value = afterShifts[i] ?? 0.0
      if (value > jerk) {
        jerk = value
        jerkArgmax = i
      }
    }
  }
  let jerkBefore = 0.0
  if (beforeShifts.length > 0) {
    jerkBefore = beforeShifts[0] ?? 0.0
    for (let i = 1; i < beforeShifts.length; i++) {
      const value = beforeShifts[i] ?? 0.0
      if (value > jerkBefore) {
        jerkBefore = value
      }
    }
  }

  return {
    jerk_px: roundDecimals(jerk, 1),
    jerk_before_px: roundDecimals(jerkBefore, 1),
    jerk_at_s: afterShifts.length > 0 ? roundDecimals((jerkArgmax + 1) / 24.0, 2) : null,
    onset_ratio: roundDecimals(stepAfter / Math.max(stepBefore, 0.5), 2),
    colour_shift: roundDecimals(colourShift, 2),
    sharpness_ratio: sharpBefore > 1e-6 ? roundDecimals(sharpAfter / sharpBefore, 3) : null,
  }
}

/**
 * Numeric measures around a seam: `tail` ends with the seam frame, `head` is what follows it.
 * Computes each frame's forward 2D FFT once and reuses it across adjacent pairs.
 * Exact port of `transitions.py::seam_metrics`.
 */
export function seamMetrics(tail: readonly RgbFrame[], head: readonly RgbFrame[]): SeamNumericMetrics {
  const before = tail.slice(-13)
  const afterFrames = head.slice(0, 24)
  const frames = [...before, ...afterFrames]
  const small = frames.map(frame => graySmall(frame, 8))
  const quarter = frames.map(frame => graySmall(frame, 2))

  const stepCount = Math.max(0, frames.length - 1)
  const steps: number[] = new Array<number>(stepCount)
  const shifts: number[] = new Array<number>(stepCount)
  const firstQuarter = quarter[0]
  if (stepCount > 0 && firstQuarter !== undefined) {
    let prevFft = prepareWindowedFft2(firstQuarter)
    for (let i = 0; i < stepCount; i++) {
      const smallA = small[i]
      const smallB = small[i + 1]
      const nextQuarter = quarter[i + 1]
      if (smallA === undefined || smallB === undefined || nextQuarter === undefined) continue
      steps[i] = meanAbsDiff(smallA.data, smallB.data)
      const nextFft = prepareWindowedFft2(nextQuarter)
      shifts[i] = shiftFromFft2(prevFft, nextFft) * 2
      prevFft = nextFft
    }
  }

  return finalizeSeamMetrics(tail, head, before.length, steps, shifts)
}

/**
 * Non-blocking async variant of `seamMetrics` that computes identical numeric metrics while
 * yielding to the event loop between consecutive frame pairs so HTTP routes stay responsive.
 */
export async function seamMetricsAsync(
  tail: readonly RgbFrame[],
  head: readonly RgbFrame[],
): Promise<SeamNumericMetrics> {
  const before = tail.slice(-13)
  const afterFrames = head.slice(0, 24)
  const frames = [...before, ...afterFrames]

  const stepCount = Math.max(0, frames.length - 1)
  const steps: number[] = new Array<number>(stepCount)
  const shifts: number[] = new Array<number>(stepCount)
  const firstFrame = frames[0]
  if (stepCount > 0 && firstFrame !== undefined) {
    let prevSmall = graySmall(firstFrame, 8)
    let prevFft = prepareWindowedFft2(graySmall(firstFrame, 2))
    await yieldToEventLoop()
    for (let i = 0; i < stepCount; i++) {
      const nextFrame = frames[i + 1]
      if (nextFrame === undefined) continue
      const nextSmall = graySmall(nextFrame, 8)
      const nextFft = prepareWindowedFft2(graySmall(nextFrame, 2))
      steps[i] = meanAbsDiff(prevSmall.data, nextSmall.data)
      shifts[i] = shiftFromFft2(prevFft, nextFft) * 2
      prevSmall = nextSmall
      prevFft = nextFft
      await yieldToEventLoop()
    }
  }

  return finalizeSeamMetrics(tail, head, before.length, steps, shifts)
}

/**
 * Frames shown to Kimi K3 around the seam, as `{ seconds, frame }` pairs:
 * negative offsets before the seam, `0.0` for `tail[tail.length - 1]`, and positive offsets in `head`.
 */
export function windowFrames(
  tail: readonly RgbFrame[],
  head: readonly RgbFrame[],
  fps = 24.0,
): WindowedSeamFrame[] {
  const shown: WindowedSeamFrame[] = []
  for (const offset of BEFORE_FRAMES) {
    const index = tail.length - 1 + offset
    const frame = index >= 0 ? tail[index] : undefined
    if (frame !== undefined) {
      shown.push({ seconds: offset / fps, frame })
    }
  }
  const lastTail = tail[tail.length - 1]
  if (lastTail !== undefined) {
    shown.push({ seconds: 0.0, frame: lastTail })
  }
  for (const offset of AFTER_FRAMES) {
    const frame = head[offset - 1]
    if (frame !== undefined) {
      shown.push({ seconds: offset / fps, frame })
    }
  }
  return shown
}

/** Subsample an RGB frame by stride 2 in both axes (`frame[::2, ::2]`). */
export function subsampleHalf(frame: RgbFrame): RgbFrame {
  const outHeight = Math.ceil(frame.height / 2)
  const outWidth = Math.ceil(frame.width / 2)
  const out = new Uint8Array(outHeight * outWidth * 3)
  const src = frame.data
  const srcWidth = frame.width
  let dstIdx = 0
  for (let y = 0; y < frame.height; y += 2) {
    const rowBase = y * srcWidth
    for (let x = 0; x < frame.width; x += 2) {
      const srcIdx = (rowBase + x) * 3
      out[dstIdx++] = src[srcIdx] ?? 0
      out[dstIdx++] = src[srcIdx + 1] ?? 0
      out[dstIdx++] = src[srcIdx + 2] ?? 0
    }
  }
  return { width: outWidth, height: outHeight, data: out }
}

/** Format signed seconds relative to the seam matching Python's `f"t = {seconds:+.3f} s"`. */
export function formatSignedSeamSeconds(seconds: number): string {
  const sign = seconds < 0 || Object.is(seconds, -0) ? '-' : '+'
  return `t = ${sign}${Math.abs(seconds).toFixed(3)} s`
}

/** Normalize Kimi K3's seam analysis answer: clamp score, repair problems and keyframe report. */
export function normalizeSeamAnalysis(parsed: unknown): SeamAnalysis {
  const obj = isPlainObject(parsed) ? parsed : {}
  const rawScore = obj.score
  const score = typeof rawScore === 'number' && Number.isFinite(rawScore)
    ? Math.min(5, Math.max(1, Math.round(rawScore)))
    : null

  const problems: SeamProblem[] = []
  const rawProblems = Array.isArray(obj.problems) ? obj.problems : []
  for (const raw of rawProblems) {
    if (!isPlainObject(raw)) continue
    const evidenceText = toStringOrEmpty(raw.evidence).trim()
    const kindText = toStringOrEmpty(raw.kind).trim()
    if (!evidenceText && !kindText) continue

    const kindLower = kindText.toLowerCase()
    const kind: SeamKind = isSeamKind(kindLower)
      ? kindLower
      : kindLower.includes('degrad')
        ? 'degradation'
        : 'framing'
    const sevLower = toStringOrEmpty(raw.severity).trim().toLowerCase()
    const severity: SeamSeverity = sevLower === 'minor' || sevLower === 'major' ? sevLower : 'major'
    const rawAt = raw.at_s
    const atSec = typeof rawAt === 'number' && Number.isFinite(rawAt) ? roundDecimals(rawAt, 1) : null

    problems.push({
      kind,
      severity,
      at_s: atSec,
      evidence: evidenceText,
    })
  }

  const keyframeObj = isPlainObject(obj.keyframe) ? obj.keyframe : {}
  const keyframeProblems = Array.isArray(keyframeObj.problems)
    ? keyframeObj.problems.map(item => toStringOrEmpty(item).trim()).filter(Boolean)
    : []

  return {
    score,
    problems,
    major: problems.reduce((sum, p) => sum + (p.severity === 'major' ? 1 : 0), 0),
    keyframe: {
      usable: keyframeObj.usable !== false,
      problems: keyframeProblems,
      edit_instruction: toStringOrEmpty(keyframeObj.edit_instruction).trim(),
    },
    summary: toStringOrEmpty(obj.summary).trim(),
  }
}

/** Whether a seam is acceptable: scored at least `minScore` (default 4) with zero major problems. */
export function isSeamAccepted(
  analysis: Pick<SeamAnalysis, 'score' | 'major'>,
  minScore = SEAM_ACCEPT_MIN_SCORE,
): boolean {
  return analysis.score !== null && analysis.score >= minScore && !analysis.major
}

/** Writer retry guidance for a broken seam. Exact verbatim match to `transitions.py::guidance`. */
export function seamGuidance(analysis: Pick<SeamAnalysis, 'problems'>): string {
  const parts = analysis.problems.map(p =>
    p.at_s !== null
      ? `${p.kind} at ${p.at_s.toFixed(1)} s: ${p.evidence}`
      : `${p.kind}: ${p.evidence}`,
  )
  if (parts.length === 0) return ''
  return (
    'The seam with the earlier clip broke ('
    + parts.join('; ')
    + '). Keep the camera and the light as the starting '
    + 'frame has them for the whole clip, start every action from the pose that frame shows, and avoid any cut or '
    + 'change of framing.'
  )
}

/** Verbatim numeric summary sentence passed to Kimi K3 alongside seam frames. */
export function buildSeamNumericSummary(numeric: SeamNumericMetrics): string {
  const sharpnessText = numeric.sharpness_ratio === null ? 'None' : formatPyFloat(numeric.sharpness_ratio)
  return (
    'Measured on every frame around the seam, for what the pictures cannot show: the largest shift of '
    + 'the whole picture between consecutive frames in the first 8 frames after the seam is '
    + `${formatPyFloat(numeric.jerk_px)} px (and ${formatPyFloat(numeric.jerk_before_px)} px before the seam); the picture `
    + `changes ${formatPyFloat(numeric.onset_ratio)} times as much per frame just after the seam as just before it; `
    + `the mean colour moves by ${formatPyFloat(numeric.colour_shift)} levels; sharpness after the seam is `
    + `${sharpnessText} of what it was before.`
  )
}

export interface PreparedSeamPrompt {
  readonly numeric: SeamNumericMetrics
  readonly parts: ChatContentPart[]
  readonly frameCount: number
}

/**
 * Compute async seam metrics and encode the windowed half-size JPEGs so raw RGB frame buffers
 * can be released before awaiting the Kimi K3 seam-judgement network call.
 */
export async function prepareSeamPrompt(
  tail: readonly RgbFrame[],
  head: readonly RgbFrame[],
  params: Pick<AnalyzeSeamParams, 'plan' | 'fps' | 'encodeRgbToJpeg'>,
): Promise<PreparedSeamPrompt> {
  const fps = params.fps ?? 24.0
  const shown = windowFrames(tail, head, fps)
  const numeric = await seamMetricsAsync(tail, head)

  const parts: ChatContentPart[] = [
    textPart(
      'Frames around the seam, with their time in seconds from the seam (the first '
      + 'frames after it are one frame apart, 1/24 s):',
    ),
  ]

  for (const { seconds, frame } of shown) {
    const small = subsampleHalf(frame)
    const jpeg = await params.encodeRgbToJpeg(small)
    parts.push(textPart(formatSignedSeamSeconds(seconds)), await imagePart(jpeg))
  }

  parts.push(textPart(buildSeamNumericSummary(numeric)))
  if (params.plan) {
    parts.push(textPart(`What the video is doing overall:\n${params.plan}`))
  }

  return { numeric, parts, frameCount: shown.length }
}

/** Submit a pre-encoded seam prompt to Kimi K3 and normalize the returned seam judgement. */
export async function submitSeamPrompt(
  session: TracedKimiSession,
  prepared: PreparedSeamPrompt,
  params: Pick<AnalyzeSeamParams, 'prompt' | 'seamIndex' | 'thinking' | 'signal'>,
): Promise<SeamAnalysis> {
  const seamIndex = params.seamIndex ?? 1
  const thinking = params.thinking ?? 'low'

  const result = await session.chat(
    [
      { role: 'system', content: params.prompt },
      { role: 'user', content: prepared.parts },
    ],
    {
      kind: 'transition',
      thinking,
      meta: { seam: seamIndex, frames: prepared.frameCount },
      ...(params.signal !== undefined ? { signal: params.signal } : {}),
    },
  )

  let analysis: SeamAnalysis
  try {
    analysis = normalizeSeamAnalysis(parseJsonResponse(result.content))
  } catch {
    analysis = normalizeSeamAnalysis(null)
    analysis.summary = 'K3 returned no usable JSON.'
  }
  analysis.numeric = prepared.numeric
  return analysis
}

/** Run numeric seam measurement and Kimi K3 seam judgement on one transition window. */
export async function analyzeSeam(
  session: TracedKimiSession,
  tail: readonly RgbFrame[],
  head: readonly RgbFrame[],
  params: AnalyzeSeamParams,
): Promise<SeamAnalysis> {
  const prepared = await prepareSeamPrompt(tail, head, params)
  return await submitSeamPrompt(session, prepared, params)
}

/** Aggregate mean/lowest score, broken count, major count, and worst jerk across seams. */
export function summarizeSeams(
  seams: readonly Pick<SeamAnalysis, 'score' | 'major' | 'numeric'>[],
): SeamSummary {
  const scored = seams.map(s => s.score).filter((s): s is number => s !== null)
  const jumps = seams
    .map(s => s.numeric?.jerk_px)
    .filter((j): j is number => j !== undefined)

  return {
    seams: seams.length,
    scored: scored.length,
    mean_score: scored.length > 0 ? roundDecimals(scored.reduce((a, b) => a + b, 0) / scored.length, 2) : null,
    min_score: scored.length > 0 ? Math.min(...scored) : null,
    broken: seams.reduce((sum, seam) => sum + (isSeamAccepted(seam) ? 0 : 1), 0),
    major: seams.reduce((sum, seam) => sum + seam.major, 0),
    max_jerk_px: jumps.length > 0 ? Math.max(...jumps) : null,
  }
}
