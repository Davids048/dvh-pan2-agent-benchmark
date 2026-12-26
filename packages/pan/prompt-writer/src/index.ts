/**
 * `@pan/prompt-writer`: Cordis service providing verbatim world prompt loading,
 * world builder & clip writer callers, PAN 2 structured caption normalization,
 * and optional pure-TS BPE token-budget enforcement.
 *
 * @module @pan/prompt-writer
 */
import { Service, type Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import {
  imagePart,
  pythonJsonDumps,
  textPart,
  type AskJsonParams,
  type ChatContentPart,
  type ThinkingLevel,
  type TracedKimiSession,
} from '@pan/kimi-transport'
import type {
  CameraState,
  HistoryEntry,
  PlacementRecord,
  ReferencePayloadItem,
  WorldInventory,
} from '@pan/world-state'
import {
  buildCaptionUserPayload,
  CaptionError,
  compactCaptionJson,
  extractCaptionObject,
  normalizeCaption,
  wrapPlainPromptAsCaption,
} from './pan2-caption.ts'
import {
  availableWorldVersions,
  buildCaptionCorrectionPrompt,
  CAPTION_REFERENCES_RULE,
  DEFAULT_PROMPTS_DIR,
  loadCaptionPolicyPrompt,
  loadWorldPrompts,
  type WorldPromptSet,
} from './prompts.ts'
import { HARD_LIMIT, loadBpeTokenCounter, SOFT_LIMIT, type TokenCounter } from './token-counter.ts'

export * from './pan2-caption.ts'
export * from './prompts.ts'
export * from './token-counter.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** World prompt loader, builder/writer/captioner, and PAN 2 caption normalizer. */
    panPromptWriter: PanPromptWriterService
  }
}

export interface Config {
  /** Optional override directory containing `world/*.md` and `pan2_caption_reference_policy.md`. */
  promptsDir?: string | null
  /** Optional directory containing `tokenizer.json` (or `tokenizer/tokenizer.json`) for budget checking. */
  tokenizerPath?: string | null
}

export const Config: z<Config> = z.object({
  promptsDir: z.union([z.string(), z.const(null)]).default(null),
  tokenizerPath: z.union([z.string(), z.const(null)]).default(null),
})

export interface PanPromptWriterDeps {
  tokenCounter?: TokenCounter | null
}

export interface BuilderResult {
  scene: string | null
  layout: string | null
  camera: CameraState | null
  inventory: WorldInventory
  placements: PlacementRecord[]
}

export interface WriterResult {
  segment_prompt: string
  duration_sec: unknown
  notes?: unknown
}

export interface CaptionWriteInfo {
  fallback_used: boolean
  error: string | null
  tokens?: number
  tokens_first_draft?: number
  token_corrections?: number
}

export interface CaptionWriteResult {
  captionJson: string
  info: CaptionWriteInfo
}

export interface BuildWorldParams {
  description: string
  initialImagePath: string
  prompts: WorldPromptSet
  thinking: ThinkingLevel
  signal?: AbortSignal
}

export interface WriteSegmentParams {
  action: string
  worldView: { scene: string | null; layout: string | null; camera: CameraState | null }
  inventory: WorldInventory | null
  references: ReferencePayloadItem[]
  history: HistoryEntry[]
  historyClips: number
  retry: Record<string, unknown> | null
  index: number
  startImagePath: string
  prompts: WorldPromptSet
  signal?: AbortSignal
}

export interface WriteCaptionParams {
  segmentPrompt: string
  durationSec: number
  index: number
  startImagePath: string
  history: HistoryEntry[]
  visibleReferences: ReferencePayloadItem[]
  prompts: WorldPromptSet
  signal?: AbortSignal
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isCaptionFallbackError(error: unknown): boolean {
  if (error instanceof CaptionError || error instanceof SyntaxError) {
    return true
  }
  if (error instanceof Error && error.message.startsWith('Kimi returned no usable JSON')) {
    return true
  }
  return false
}

export class PanPromptWriterService extends Service {
  static Config = Config

  readonly promptsDir: string
  readonly tokenCounter: TokenCounter | null

  constructor(ctx: Context, config: Config = {}, deps?: PanPromptWriterDeps) {
    super(ctx, 'panPromptWriter')
    this.promptsDir = config.promptsDir ?? DEFAULT_PROMPTS_DIR
    this.tokenCounter =
      deps !== undefined && 'tokenCounter' in deps
        ? (deps.tokenCounter ?? null)
        : loadBpeTokenCounter(config.tokenizerPath ?? null)
  }

  loadPrompts(version: string): WorldPromptSet {
    return loadWorldPrompts(version, this.promptsDir)
  }

  availableVersions(): string[] {
    return availableWorldVersions(this.promptsDir)
  }

  captionPolicyPrompt(): string {
    return loadCaptionPolicyPrompt(this.promptsDir)
  }

  /** Run the world builder once on the initial image and description to seed world memory. */
  async buildWorld(session: TracedKimiSession, params: BuildWorldParams): Promise<BuilderResult> {
    const parts: ChatContentPart[] = [
      textPart('This is the first image: the view at the start.'),
      await imagePart(params.initialImagePath),
      textPart(pythonJsonDumps({ description: params.description })),
    ]
    const askParams: AskJsonParams = {
      kind: 'build_world',
      system: params.prompts.builder,
      parts,
      meta: {},
      thinking: params.thinking,
    }
    if (params.signal !== undefined) {
      askParams.signal = params.signal
    }
    const result = await session.askJson(askParams)

    const rawInventory = result.inventory
    if (
      !isPlainRecord(rawInventory) ||
      !Array.isArray(rawInventory.fixed_scene) ||
      rawInventory.fixed_scene.length === 0 ||
      !Array.isArray(rawInventory.objects)
    ) {
      throw new Error('The world builder returned no inventory.')
    }

    const inventory: WorldInventory = {
      fixed_scene: rawInventory.fixed_scene as string[],
      objects: rawInventory.objects as WorldInventory['objects'],
      areas: Array.isArray(rawInventory.areas) ? (rawInventory.areas as WorldInventory['areas']) : [],
    }

    const rawCamera = result.camera
    const camera: CameraState | null = isPlainRecord(rawCamera)
      ? {
        position: typeof rawCamera.position === 'string' ? rawCamera.position : '',
        facing: typeof rawCamera.facing === 'string' ? rawCamera.facing : '',
      }
      : null

    return {
      scene: typeof result.scene === 'string' ? result.scene : null,
      layout: typeof result.layout === 'string' ? result.layout : null,
      camera,
      inventory,
      placements: Array.isArray(result.placements) ? (result.placements as PlacementRecord[]) : [],
    }
  }

  /** Ask the clip writer to author one clip description and duration for an action. */
  async writeSegment(session: TracedKimiSession, params: WriteSegmentParams): Promise<WriterResult> {
    const historySlice = params.historyClips > 0 ? params.history.slice(-params.historyClips) : []
    const payload = {
      action: params.action,
      world: params.worldView,
      inventory: params.inventory,
      references: params.references,
      history: historySlice,
      previous_attempt: params.retry,
    }
    const parts: ChatContentPart[] = [
      textPart('The starting image for this clip (the last frame of the previous clip, or the first image):'),
      await imagePart(params.startImagePath),
      textPart(pythonJsonDumps(payload)),
    ]
    const attempt = params.retry ? (Number(params.retry.attempt) || 0) + 1 : 1
    const askParams: AskJsonParams = {
      kind: 'write_segment',
      system: params.prompts.writer,
      parts,
      meta: { segment: params.index, attempt },
    }
    if (params.signal !== undefined) {
      askParams.signal = params.signal
    }
    const result = await session.askJson(askParams)

    const segmentPrompt = result.segment_prompt
    if (typeof segmentPrompt !== 'string' || segmentPrompt.trim().length === 0) {
      throw new Error('The clip writer returned no segment_prompt.')
    }
    const writerResult: WriterResult = {
      segment_prompt: segmentPrompt,
      duration_sec: result.duration_sec,
    }
    if ('notes' in result) {
      writerResult.notes = result.notes
    }
    return writerResult
  }

  /**
   * Turn a segment description into a normalized one-line PAN 2 caption JSON,
   * optionally enforcing the `SOFT_LIMIT`/`HARD_LIMIT` token budget and falling
   * back to `wrapPlainPromptAsCaption` on caption or JSON failures.
   */
  async writeCaption(session: TracedKimiSession, params: WriteCaptionParams): Promise<CaptionWriteResult> {
    const captionSystem = params.prompts.caption ?? this.captionPolicyPrompt()
    const payload = buildCaptionUserPayload({
      prompt: params.segmentPrompt,
      durationSec: params.durationSec,
      segmentIdx: params.index,
      previousPrompts: params.history.map(item => item.prompt),
      continuesPreviousSegment: params.index > 1,
      hasStartImage: true,
      references: params.visibleReferences,
      referencesRule: CAPTION_REFERENCES_RULE,
    })
    const parts: ChatContentPart[] = [
      textPart('The clip starts from this image:'),
      await imagePart(params.startImagePath),
      textPart(pythonJsonDumps(payload)),
    ]

    const info: CaptionWriteInfo = { fallback_used: false, error: null }
    try {
      const askParams: AskJsonParams = {
        kind: 'write_caption',
        system: captionSystem,
        parts,
        meta: { segment: params.index },
      }
      if (params.signal !== undefined) {
        askParams.signal = params.signal
      }
      const parsed = await session.askJson(askParams)
      const normalized = normalizeCaption(extractCaptionObject(parsed), params.durationSec)
      let text = compactCaptionJson(normalized)
      if (this.tokenCounter !== null) {
        text = await this.fitCaptionBudget(
          session,
          this.tokenCounter,
          captionSystem,
          parts,
          text,
          params.durationSec,
          params.index,
          info,
          params.signal,
        )
      }
      return { captionJson: text, info }
    } catch (error) {
      if (!isCaptionFallbackError(error)) {
        throw error
      }
      const fallbackInfo: CaptionWriteInfo = {
        fallback_used: true,
        error: error instanceof Error ? error.message : String(error),
      }
      if (info.tokens !== undefined) {
        fallbackInfo.tokens = info.tokens
      }
      if (info.tokens_first_draft !== undefined) {
        fallbackInfo.tokens_first_draft = info.tokens_first_draft
      }
      const wrapped = wrapPlainPromptAsCaption(params.segmentPrompt, params.durationSec)
      return { captionJson: compactCaptionJson(wrapped), info: fallbackInfo }
    }
  }

  private async fitCaptionBudget(
    session: TracedKimiSession,
    counter: TokenCounter,
    captionSystem: string,
    parts: ChatContentPart[],
    initialText: string,
    durationSec: number,
    index: number,
    info: CaptionWriteInfo,
    signal: AbortSignal | undefined,
  ): Promise<string> {
    let text = initialText
    let tokens = counter(text)
    info.tokens = tokens
    info.tokens_first_draft = tokens
    info.token_corrections = 0

    while (tokens > SOFT_LIMIT && info.token_corrections < 2) {
      info.token_corrections += 1
      const asPolicy = captionSystem.includes('refined_prompt')
      const reply = pythonJsonDumps(asPolicy ? { refined_prompt: text } : { caption: JSON.parse(text) as unknown })
      const correction = buildCaptionCorrectionPrompt(tokens, SOFT_LIMIT, HARD_LIMIT)
      const askParams: AskJsonParams = {
        kind: 'write_caption_correction',
        system: captionSystem,
        parts,
        meta: { segment: index, tokens },
        history: [
          { role: 'assistant', content: reply },
          { role: 'user', content: correction },
        ],
      }
      if (signal !== undefined) {
        askParams.signal = signal
      }
      const parsed = await session.askJson(askParams)
      text = compactCaptionJson(normalizeCaption(extractCaptionObject(parsed), durationSec))
      tokens = counter(text)
      info.tokens = tokens
    }

    if (tokens > HARD_LIMIT) {
      throw new CaptionError(`The caption is ${tokens} tokens, over the encoder's capacity of ${HARD_LIMIT}.`)
    }
    return text
  }
}

export default PanPromptWriterService
