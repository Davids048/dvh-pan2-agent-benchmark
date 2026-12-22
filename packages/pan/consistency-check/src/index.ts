/**
 * `@pan/consistency-check`: Isolated Cordis service owning PAN2 consistency checking,
 * pure-TS 2D FFT seam analysis, permanence scoring, and the `loose` vs `strict` gate policies.
 *
 * @module @pan/consistency-check
 */
import { Service, type Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import {
  imagePart,
  pyFloat,
  pythonJsonDumps,
  textPart,
  type ChatContentPart,
  type ThinkingLevel,
  type TracedKimiSession,
} from '@pan/kimi-transport'
import { crossfadeHead, type KeyframeMetrics, type RgbFrame } from '@pan/render'
import type {
  CameraState,
  HistoryEntry,
  ReferencePayloadItem,
  WorldInventory,
} from '@pan/world-state'
import { GATE_POLICIES, type GateMode, type GatePolicy } from './gate-policies.ts'
import { applyVerdictGates, type ConsistencyVerdict } from './gates.ts'
import { prepareSeamPrompt, submitSeamPrompt, type SeamAnalysis } from './transitions.ts'

export * from './fft2d.ts'
export * from './gate-policies.ts'
export * from './gates.ts'
export * from './permanence.ts'
export * from './transitions.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** Isolated PAN2 consistency check, seam analysis, and verdict gate service. */
    panConsistencyCheck: PanConsistencyCheckService
  }
}

export interface Config {
  /** Consistency gate mode (`loose` or `strict`), owned exclusively by `@pan/consistency-check`. */
  gateMode: GateMode
}

export const Config: z<Config> = z.object({
  gateMode: z.union([z.const('loose'), z.const('strict')]).default('loose'),
})

export interface AnalyzeTransitionParams {
  prevVideoPath: string
  /** Leading RGB frames of the new attempt (at most 97 frames). */
  headFrames?: readonly RgbFrame[]
  /** Backwards-compatible alias for `headFrames`. */
  frames?: readonly RgbFrame[]
  repaired: boolean
  seamIndex: number
  prompt: string
  plan?: string
  fps: number
  thinking: ThinkingLevel
  signal?: AbortSignal
}

export interface ExamineAttemptParams {
  action: string
  durationSec: number
  segmentPrompt: string
  worldView: { scene: string | null; layout: string | null; camera: CameraState | null }
  inventory: WorldInventory | null
  references: ReferencePayloadItem[]
  history: HistoryEntry[]
  historyClips: number
  index: number
  attempt: number
  startImagePath: string
  sampledFrames: ReadonlyArray<{ seconds: number; jpeg: Buffer }>
  transition?: SeamAnalysis
  endQuality?: KeyframeMetrics
  examinerPrompt: string
  signal?: AbortSignal
}

/**
 * Cordis service executing seam transition analysis and examiner verdict gating
 * under the configured `loose` or `strict` `GatePolicy`.
 */
export class PanConsistencyCheckService extends Service {
  static inject = ['panRender']
  static Config = Config

  readonly policy: GatePolicy

  constructor(ctx: Context, config: Config = { gateMode: 'loose' }) {
    super(ctx, 'panConsistencyCheck')
    this.policy = GATE_POLICIES[config.gateMode]
  }

  /**
   * Decode only the previous kept clip's final 37 frames, apply head crossfade when the keyframe
   * was repaired, compute non-blocking 2D FFT seam metrics and encode the 20 half-size JPEGs,
   * release all raw pixel buffers, and then await Kimi K3's seam judgement.
   */
  async analyzeTransition(
    session: TracedKimiSession,
    params: AnalyzeTransitionParams,
  ): Promise<SeamAnalysis> {
    let tail: RgbFrame[] | undefined = await this.ctx.panRender.decodeVideoTailFrames(params.prevVideoPath, 37)
    const lastTailFrame = tail[tail.length - 1]
    if (tail.length === 0 || lastTailFrame === undefined) {
      throw new Error(`Previous video has zero decodable frames: ${params.prevVideoPath}`)
    }
    const headSource = params.headFrames ?? params.frames ?? []
    let head: RgbFrame[] | undefined = params.repaired
      ? crossfadeHead(lastTailFrame, headSource.slice(0, 97))
      : headSource.slice(1, 97)

    const prepared = await prepareSeamPrompt(tail, head, {
      plan: params.plan ?? '',
      fps: params.fps,
      encodeRgbToJpeg: frame => this.ctx.panRender.encodeRgbToJpeg(frame),
    })

    // Release raw RGB frame references before awaiting multi-minute Kimi network I/O.
    tail = undefined
    head = undefined

    const analysis = await submitSeamPrompt(session, prepared, {
      prompt: params.prompt,
      seamIndex: params.seamIndex,
      thinking: params.thinking,
      ...(params.signal !== undefined ? { signal: params.signal } : {}),
    })
    analysis.repaired_keyframe = params.repaired
    return analysis
  }

  /**
   * Ask Kimi K3 to examine a generated attempt against the world state, then run the full
   * fixed-order gate pipeline under `this.policy`.
   */
  async examineAttempt(
    session: TracedKimiSession,
    params: ExamineAttemptParams,
  ): Promise<ConsistencyVerdict> {
    const payload = {
      action: params.action,
      duration_sec: pyFloat(params.durationSec),
      description_it_was_generated_from: params.segmentPrompt,
      world: params.worldView,
      inventory: params.inventory,
      references: params.references,
      history: params.historyClips > 0 ? params.history.slice(-params.historyClips) : [],
    }

    const parts: ChatContentPart[] = [
      textPart('The image the clip started from:'),
      await imagePart(params.startImagePath),
      textPart('Frames of the generated clip, in time order:'),
    ]
    for (const frame of params.sampledFrames) {
      parts.push(textPart(`t = ${frame.seconds.toFixed(1)} s`), await imagePart(frame.jpeg))
    }
    parts.push(textPart(pythonJsonDumps(payload)))

    const rawVerdict = await session.askJson({
      kind: 'examine',
      system: params.examinerPrompt,
      parts,
      meta: { segment: params.index, attempt: params.attempt },
      ...(params.signal !== undefined ? { signal: params.signal } : {}),
    })

    return applyVerdictGates({
      verdict: rawVerdict,
      policy: this.policy,
      ...(params.transition !== undefined ? { transition: params.transition } : {}),
      ...(params.endQuality !== undefined ? { endQuality: params.endQuality } : {}),
    })
  }
}

export default PanConsistencyCheckService
