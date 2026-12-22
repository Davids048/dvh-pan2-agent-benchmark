/**
 * Per-world orchestrator (`WorldHarnessInstance`) and multi-world manager (`WorldManager`)
 * for the PAN2 world-model harness server.
 *
 * Mirrors `world_harness.py` and `rollout_director.py` (`_attempt`, `_settle_segment`, `_check_cancelled`)
 * while delegating state persistence, Kimi transport, prompt/caption writing, rendering, optional
 * keyframe repair, and consistency gating to their single-owner `@pan/*` services.
 *
 * @module @pan/server/orchestrator
 */
import { randomUUID } from 'node:crypto'
import { mkdir, writeFile } from 'node:fs/promises'
import { join, relative, sep } from 'node:path'
import {
  compareAttempts,
  isSeamAccepted,
  scoreVerdict,
  unearnedReveals,
  type ConsistencyVerdict,
  type PanConsistencyCheckService,
  type SeamAnalysis,
} from '@pan/consistency-check'
import type { PanKeyframeRepairService } from '@pan/keyframe-repair'
import type { PanKimiTransportService, TracedKimiSession } from '@pan/kimi-transport'
import {
  clipSecondsFor,
  framesFor,
  type PanPromptWriterService,
  type WorldPromptSet,
} from '@pan/prompt-writer'
import {
  keyframeMetrics,
  RESTORE_RATIO,
  type KeyframeMetrics,
  type PanRenderService,
  type RgbFrame,
} from '@pan/render'
import {
  NOTE_FOR,
  NOT_RENDERED,
  parseWorldConfig,
  ReferenceRegistry,
  type ActionState,
  type AttemptRecord,
  type CameraState,
  type ClipSegmentRecord,
  type HistoryEntry,
  type PanWorldStateService,
  type RenderRecord,
  type RenderStatus,
  type WorldConfig,
  type WorldInventory,
  type WorldState,
  type WorldStatus,
  type WorldSummary,
} from '@pan/world-state'

/** Raised when the harness cannot continue a setup, render, or finish cleanly. */
export class DirectorError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'DirectorError'
  }
}

/** Raised when an operation targets a world id that does not exist in memory. */
export class UnknownWorldError extends Error {
  constructor(worldId: string) {
    super(`unknown world: ${worldId}`)
    this.name = 'UnknownWorldError'
  }
}

/** FIFO async mutex serializing per-world render and finish operations. */
export class AsyncLock {
  private chain: Promise<void> = Promise.resolve()

  async run<T>(fn: () => Promise<T>): Promise<T> {
    let release!: () => void
    const next = new Promise<void>((resolve) => {
      release = resolve
    })
    const previous = this.chain
    this.chain = previous.then(() => next)
    await previous
    try {
      return await fn()
    } finally {
      release()
    }
  }
}

export interface HarnessServices {
  readonly worldState: PanWorldStateService
  readonly kimiTransport: PanKimiTransportService
  readonly promptWriter: PanPromptWriterService
  readonly render: PanRenderService
  readonly consistencyCheck: PanConsistencyCheckService
  /** Resolved dynamically so `@pan/keyframe-repair` remains optional (disabled by default in M2). */
  readonly getKeyframeRepair: () => PanKeyframeRepairService | undefined
}

export interface KeptClip {
  videoPath: string
  repairedStart: boolean
}

export interface WorldHarnessOptions {
  readonly worldId: string
  readonly worldDir: string
  readonly config: WorldConfig
  readonly prompts: WorldPromptSet
  readonly session: TracedKimiSession
  readonly services: HarnessServices
}

/** UTC ISO-8601 timestamp matching Python's `time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())`. */
export function utcNow(): string {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z')
}

function generateWorldId(): string {
  const stamp = utcNow().replace(/[-:]/g, '')
  const suffix = randomUUID().replace(/-/g, '').slice(0, 6)
  return `${stamp}-${suffix}`
}

function plain(value: unknown): string {
  return typeof value === 'string' ? value.trim().split(/\s+/).filter(Boolean).join(' ') : ''
}

function roundTenths(value: number): number {
  const rounded = Math.round(value * 10) / 10
  return rounded === 0 ? 0 : rounded
}

function toPosixRelative(rootDir: string, targetPath: string): string {
  return relative(rootDir, targetPath).split(sep).join('/')
}

/**
 * Recognizes expected director-level stops thrown either directly as `DirectorError` or
 * from upstream leaf services (`panKimiTransport.askJson`, `panPromptWriter`).
 */
function isDirectorFailure(err: unknown): err is Error {
  if (err instanceof DirectorError) return true
  if (!(err instanceof Error)) return false
  if (err.name === 'DirectorError') return true
  if (err.message.startsWith('Kimi returned no usable JSON for ')) return true
  if (err.message === 'The world builder returned no inventory.') return true
  if (err.message === 'The clip writer returned no segment_prompt.') return true
  return false
}

interface EvaluatedAttempt {
  record: AttemptRecord
  verdict: ConsistencyVerdict
  score: number
  transition?: SeamAnalysis
}

/**
 * One PAN2 world: built once from an initial image and description, then rendered one action at a time.
 */
export class WorldHarnessInstance {
  readonly worldId: string
  readonly worldDir: string
  readonly config: WorldConfig
  readonly prompts: WorldPromptSet
  readonly session: TracedKimiSession
  readonly registry: ReferenceRegistry
  readonly state: WorldState
  readonly history: HistoryEntry[] = []
  readonly kept: KeptClip[] = []
  readonly renderLock = new AsyncLock()

  firstImagePath: string | null = null
  currentFramePath: string | null = null
  currentRender: RenderRecord | null = null
  cancelled = false

  private readonly services: HarnessServices
  private readonly usesPermanence: boolean
  private readonly usesTransitions: boolean
  private currentAction = ''

  constructor(options: WorldHarnessOptions) {
    this.worldId = options.worldId
    this.worldDir = options.worldDir
    this.config = options.config
    this.prompts = options.prompts
    this.session = options.session
    this.services = options.services
    this.registry = new ReferenceRegistry()
    this.usesPermanence = options.prompts.examiner.includes('"tracked"')
    this.usesTransitions = options.prompts.transition !== undefined

    this.state = {
      world_id: options.worldId,
      status: 'queued',
      created: utcNow(),
      config: { ...options.config },
      description: null,
      scene: null,
      layout: null,
      camera: null,
      inventory: null,
      placements: [],
      references: [],
      renders: [],
      events: [],
      final_video: null,
      error: null,
    }
  }

  /** Persist `world.json` atomically through `panWorldState`. */
  async save(): Promise<void> {
    await this.services.worldState.saveStateAtomic(this.worldDir, this.state)
  }

  private async setStatus(status: WorldStatus | RenderStatus): Promise<void> {
    if (this.currentRender !== null) {
      this.currentRender.status = status as RenderStatus
      this.state.status = 'rendering'
    } else {
      this.state.status = status as WorldStatus
    }
    await this.save()
  }

  private async addEvent(message: string, extra?: Record<string, unknown>): Promise<void> {
    this.state.events.push({ t: utcNow(), message, ...(extra ?? {}) })
    await this.save()
  }

  private checkCancelled(): void {
    if (this.cancelled) {
      throw new DirectorError('Rollout cancelled.')
    }
  }

  private worldView(): { scene: string | null; layout: string | null; camera: CameraState | null } {
    return {
      scene: this.state.scene,
      layout: this.state.layout,
      camera: this.state.camera,
    }
  }

  /** Build the world's memory from the first image and the agent's world description. */
  async setup(description: string, initialImagePath: string): Promise<WorldState> {
    try {
      this.firstImagePath = initialImagePath
      this.currentFramePath = initialImagePath
      this.state.description = description
      await this.setStatus('setting_up')
      await this.addEvent('setting up the world')

      const result = await this.services.promptWriter.buildWorld(this.session, {
        description,
        initialImagePath,
        prompts: this.prompts,
        thinking: this.config.builder_thinking,
      })

      const inventory = result.inventory
      if (
        !Array.isArray(inventory.fixed_scene)
        || inventory.fixed_scene.length === 0
        || !Array.isArray(inventory.objects)
      ) {
        throw new DirectorError('The world builder returned no inventory.')
      }

      const normalizedInventory: WorldInventory = {
        fixed_scene: inventory.fixed_scene,
        objects: inventory.objects,
        areas: Array.isArray(inventory.areas) ? inventory.areas : [],
      }

      this.state.scene = result.scene ?? null
      this.state.layout = result.layout ?? null
      this.state.camera = result.camera ?? null
      this.state.inventory = normalizedInventory
      this.state.placements = Array.isArray(result.placements) ? result.placements : []

      this.registry.seed(normalizedInventory)
      this.state.references = this.registry.payload()

      await this.setStatus('ready')
      await this.addEvent('the world is ready', {
        objects: normalizedInventory.objects.length,
        areas: normalizedInventory.areas.length,
      })
    } catch (err) {
      if (isDirectorFailure(err)) {
        this.state.error = err.message
        await this.setStatus('failed')
        await this.addEvent(`setup stopped: ${err.message}`)
      } else {
        const name = err instanceof Error ? err.name : 'Error'
        const msg = err instanceof Error ? err.message : String(err)
        this.state.error = `${name}: ${msg}`
        await this.setStatus('failed')
        await this.addEvent(`setup crashed: ${msg}`)
        throw err
      }
    }
    return this.state
  }

  /**
   * Synchronously validate readiness, allocate a `'queued'` `RenderRecord`, append it to
   * `state.renders`, and transition `state.status` to `'rendering'` before returning.
   */
  enqueueRender(action: string, renderId?: string): RenderRecord {
    if (this.state.status !== 'ready' || this.currentRender !== null) {
      throw new DirectorError(`The world is ${this.state.status}, not ready for an action.`)
    }

    const number = this.state.renders.length + 1
    const record: RenderRecord = {
      render_id: renderId ?? `render${String(number).padStart(2, '0')}`,
      number,
      action,
      status: 'queued',
      started: utcNow(),
      duration_sec: null,
      action_state: null,
      video: null,
      last_frame: null,
      quality: null,
      clips: [],
      error: null,
    }

    this.state.renders.push(record)
    this.currentRender = record
    this.currentAction = action
    this.state.status = 'rendering'
    return record
  }

  /**
   * Execute an already-queued `RenderRecord` under `renderLock`, transitioning it to
   * `'done'`, `'cancelled'`, or `'failed'` and restoring `state.status` to `'ready'`.
   */
  async executeQueuedRender(record: RenderRecord): Promise<RenderRecord> {
    return await this.renderLock.run(async () => {
      this.currentRender = record
      this.currentAction = record.action
      this.state.status = 'rendering'
      await this.save()

      try {
        this.checkCancelled()
        await this.renderClip(record)
        record.status = 'done'
      } catch (err) {
        if (isDirectorFailure(err)) {
          record.error = err.message
          record.agent_error = this.cancelled ? 'The clip was cancelled.' : NOT_RENDERED
          record.status = this.cancelled ? 'cancelled' : 'failed'
          await this.addEvent(`render stopped: ${err.message}`, { render: record.render_id })
        } else {
          const name = err instanceof Error ? err.name : 'Error'
          const msg = err instanceof Error ? err.message : String(err)
          record.error = `${name}: ${msg}`
          record.agent_error = NOT_RENDERED
          record.status = 'failed'
          await this.addEvent(`render crashed: ${msg}`, { render: record.render_id })
          throw err
        }
      } finally {
        record.finished = utcNow()
        this.currentRender = null
        this.cancelled = false
        this.state.status = 'ready'
        await this.save()
      }

      return record
    })
  }

  /** Render one action as one clip and update the world memory from what the clip shows. */
  async render(action: string, renderId?: string): Promise<RenderRecord> {
    const record = this.enqueueRender(action, renderId)
    return await this.executeQueuedRender(record)
  }

  private async renderClip(render: RenderRecord): Promise<void> {
    if (this.currentFramePath === null || this.firstImagePath === null) {
      throw new DirectorError('The world has no initial frame.')
    }

    const index = this.kept.length + 1
    await this.addEvent(`${render.render_id}: ${render.action}`, { render: render.render_id })

    const prevClip = this.kept.length > 0 ? this.kept[this.kept.length - 1] : undefined
    const { segState, best } = await this.settleSegment({
      index,
      segDir: join(this.worldDir, 'renders', render.render_id),
      segments: render.clips,
      startImagePath: this.currentFramePath,
      prevVideoPath: prevClip?.videoPath ?? null,
    })

    const verdict = best.verdict
    const hidden = unearnedReveals(verdict)
    if (hidden.length > 0) {
      // Every attempt showed something out of view; keep nothing and leave world memory unchanged.
      throw new DirectorError(
        `Every attempt shows something out of view that the action does not bring into view: ${hidden.join('; ')}`,
      )
    }

    const bestVideoRel = best.record.video
    const bestLastFrameRel = best.record.last_frame
    if (bestVideoRel === undefined || bestLastFrameRel === undefined) {
      throw new DirectorError('Best render attempt is missing video or last_frame output.')
    }

    this.kept.push({
      videoPath: join(this.worldDir, bestVideoRel),
      repairedStart: Boolean(best.record.repaired_start),
    })

    const verdictObj = verdict as unknown as Record<string, unknown>
    this.history.push({
      index,
      action: render.action,
      prompt: best.record.segment_prompt ?? '',
      what_happened: typeof verdictObj['what_happened'] === 'string' ? verdictObj['what_happened'] : null,
      end_state: typeof verdictObj['end_state'] === 'string' ? verdictObj['end_state'] : null,
      scene_state: typeof verdictObj['scene_state'] === 'string' ? verdictObj['scene_state'] : null,
    })

    if (this.usesPermanence) {
      this.registry.update(verdictObj['ledger'], index)
      this.state.references = this.registry.payload()
    }

    const rawCamera = verdictObj['camera']
    if (rawCamera && typeof rawCamera === 'object') {
      const camObj = rawCamera as Record<string, unknown>
      const position = plain(camObj['position'])
      const facing = plain(camObj['facing'])
      if (position || facing) {
        this.state.camera = { position, facing }
      }
    }

    this.currentFramePath = join(this.worldDir, bestLastFrameRel)

    const rejected = segState.attempts.filter(
      item => (item.verdict)?.['verdict'] !== 'accept',
    ).length
    const rawIssues = Array.isArray(verdictObj['issues']) ? verdictObj['issues'] : []
    const issues = rawIssues.slice(0, 4).map(plain).filter(Boolean)
    const gatedBy = verdictObj['gated_by']
    const note =
      verdict.verdict !== 'accept' && typeof gatedBy === 'string' && gatedBy in NOTE_FOR
        ? NOTE_FOR[gatedBy as keyof typeof NOTE_FOR]
        : undefined

    render.duration_sec = best.record.duration_sec ?? null
    render.action_state = (verdictObj['action_status'] ?? null) as ActionState | null
    render.video = bestVideoRel
    render.last_frame = bestLastFrameRel
    render.quality = {
      rejected_attempts: rejected,
      kept_after_rejection: verdict.verdict !== 'accept',
      issues,
      notes: note !== undefined ? [note] : [],
    }
    await this.save()
  }

  private async settleSegment(params: {
    index: number
    segDir: string
    segments: ClipSegmentRecord[]
    startImagePath: string
    prevVideoPath: string | null
  }): Promise<{ segState: ClipSegmentRecord; best: EvaluatedAttempt }> {
    const segState: ClipSegmentRecord = {
      index: params.index,
      start_image: toPosixRelative(this.worldDir, params.startImagePath),
      attempts: [],
      accepted_attempt: null,
    }
    params.segments.push(segState)

    const evaluated: EvaluatedAttempt[] = []
    let retry: Record<string, unknown> | null = null
    const repairedChunks = new Set<number>()
    const maxAttempts = this.config.max_retries + 1

    for (let attempt = 1; attempt <= maxAttempts; attempt++) {
      const result = await this.runAttempt({
        index: params.index,
        startImagePath: params.startImagePath,
        retry,
        attempt,
        segDir: params.segDir,
        prevVideoPath: params.prevVideoPath,
      })
      segState.attempts.push(result.record)
      evaluated.push(result)
      await this.save()
      await this.addEvent(`segment ${params.index} attempt ${attempt}: ${result.verdict.verdict}`, {
        segment: params.index,
        attempt,
        score: result.score,
      })

      if (result.verdict.verdict === 'accept') {
        break
      }

      const verdictObj = result.verdict as unknown as Record<string, unknown>
      const nextRetry: Record<string, unknown> = {
        attempt,
        segment_prompt: result.record.segment_prompt,
        issues: verdictObj['issues'],
        what_happened: verdictObj['what_happened'],
        retry_guidance: verdictObj['retry_guidance'],
      }

      const seam = result.transition
      const editInstruction = seam?.keyframe.edit_instruction
      if (seam && !isSeamAccepted(seam) && editInstruction && !repairedChunks.has(params.index)) {
        nextRetry['repair_keyframe'] = editInstruction
        repairedChunks.add(params.index)
      }
      retry = nextRetry
    }

    // Select the highest-ranked attempt (preserving the first on ties, matching Python `max()`).
    let best = evaluated[0]
    if (best === undefined) {
      throw new DirectorError('Segment produced no attempts.')
    }
    for (const candidate of evaluated.slice(1)) {
      if (compareAttempts(candidate, best) > 0) {
        best = candidate
      }
    }
    segState.accepted_attempt = best.record.attempt
    return { segState, best }
  }

  private async runAttempt(params: {
    index: number
    startImagePath: string
    retry: Record<string, unknown> | null
    attempt: number
    segDir: string
    prevVideoPath: string | null
  }): Promise<EvaluatedAttempt> {
    this.checkCancelled()
    const attemptDir = join(params.segDir, `attempt${params.attempt}`)
    await mkdir(join(attemptDir, 'frames'), { recursive: true })
    const dirRel = toPosixRelative(this.worldDir, attemptDir)
    const record: AttemptRecord = {
      attempt: params.attempt,
      dir: dirRel,
      started: utcNow(),
    }

    const originalStart = params.startImagePath
    let effectiveStart = params.startImagePath
    const retryRepair = params.retry?.['repair_keyframe']
    let instruction = typeof retryRepair === 'string' && retryRepair.length > 0 ? retryRepair : undefined
    const firstImagePath = this.firstImagePath
    let firstFrameRgb: RgbFrame | undefined

    // Reflection #5: always compute start_quality for index > 1 using @pan/render, even when
    // optional @pan/keyframe-repair is disabled.
    if (firstImagePath !== null && params.index > 1) {
      const [startRgb, refRgb] = await Promise.all([
        this.services.render.decodeImageFile(effectiveStart),
        this.services.render.decodeImageFile(firstImagePath),
      ])
      firstFrameRgb = refRgb
      record.start_quality = keyframeMetrics(startRgb, refRgb)
      if (!instruction && record.start_quality.detail_ratio >= RESTORE_RATIO && this.prompts.restore) {
        instruction = this.prompts.restore
      }
    }

    if (instruction && firstImagePath !== null) {
      const repairService = this.services.getKeyframeRepair()
      if (repairService === undefined) {
        record.repair = { instruction, used: false, error: 'no image editor is available' }
        await this.addEvent('keyframe repair skipped: no image editor is available')
      } else {
        const repaired = await repairService.repairKeyframe(this.session, {
          startImagePath: effectiveStart,
          firstImagePath,
          instruction,
          segDir: params.segDir,
          attempt: params.attempt,
          ...(this.prompts.repair_check !== undefined ? { repairCheckPrompt: this.prompts.repair_check } : {}),
        })
        record.repair = repaired.info as unknown as Record<string, unknown>
        if (repaired.info.error === 'no image editor is available') {
          await this.addEvent('keyframe repair skipped: no image editor is available')
        } else {
          const errorSuffix = repaired.info.error ? ` (${repaired.info.error})` : ''
          await this.addEvent(`keyframe repair ${repaired.info.used ? 'used' : 'not used'}${errorSuffix}`)
        }
        if (repaired.framePath !== originalStart) {
          effectiveStart = repaired.framePath
          record.repaired_start = toPosixRelative(this.worldDir, effectiveStart)
        }
      }
    }

    await this.setStatus('writing')
    const written = await this.services.promptWriter.writeSegment(this.session, {
      action: this.currentAction,
      worldView: this.worldView(),
      inventory: this.state.inventory,
      references: this.registry.payload(),
      history: this.history,
      historyClips: this.config.history_clips,
      retry: params.retry,
      index: params.index,
      startImagePath: effectiveStart,
      prompts: this.prompts,
    })
    const segmentPrompt = typeof written.segment_prompt === 'string' ? written.segment_prompt.trim() : ''
    if (!segmentPrompt) {
      throw new DirectorError('The clip writer returned no segment_prompt.')
    }
    record.segment_prompt = segmentPrompt
    record.writer_notes = written.notes ?? null

    const durationSec = clipSecondsFor(written.duration_sec, this.services.render.longestSeconds)
    const numFrames = framesFor(durationSec, this.services.render.fps)
    record.duration_sec = durationSec
    record.num_frames = numFrames
    this.checkCancelled()

    const visibleReferences = this.usesPermanence ? this.registry.visibleIn(segmentPrompt) : []
    const { captionJson, info: captionInfo } = await this.services.promptWriter.writeCaption(this.session, {
      segmentPrompt,
      durationSec,
      index: params.index,
      startImagePath: effectiveStart,
      history: this.history,
      visibleReferences,
      prompts: this.prompts,
    })
    await writeFile(join(attemptDir, 'caption.json'), captionJson, 'utf8')
    record.caption_file = `${dirRel}/caption.json`
    record.caption_chars = captionJson.length
    record.caption = captionInfo as unknown as Record<string, unknown>
    this.checkCancelled()

    await this.setStatus('generating')
    await this.addEvent(`segment ${params.index} attempt ${params.attempt}: generating`, {
      segment: params.index,
      attempt: params.attempt,
    })
    const seedOffset = params.attempt > 1 ? 1000 * (params.attempt - 1) : 0
    let sampledFrames: Array<{ seconds: number; jpeg: Buffer }>
    let transition: SeamAnalysis | undefined
    let endQuality: KeyframeMetrics | undefined
    {
      const media = await this.services.render.generateAndExtractAttempt({
        captionJson,
        startImagePath: effectiveStart,
        attemptDir,
        worldDir: this.worldDir,
        durationSec,
        numFrames,
        seedOffset,
        examineFrames: this.config.examine_frames,
      })
      record.video = `${dirRel}/video.mp4`
      record.generation_s = roundTenths(media.generationSec)
      this.checkCancelled()

      record.frames_total = media.framesTotal
      record.frames = media.sampledFrames.map(frame => frame.relPath).sort()
      record.last_frame = `${dirRel}/last_frame.png`
      sampledFrames = media.sampledFrames.map(frame => ({
        seconds: frame.seconds,
        jpeg: frame.jpeg,
      }))

      // Reflection #5: always compute end_quality using @pan/render so the Degradation Gate (>= 2.5)
      // always runs on M2 even when @pan/keyframe-repair is disabled.
      if (firstImagePath !== null) {
        firstFrameRgb ??= await this.services.render.decodeImageFile(firstImagePath)
        endQuality = keyframeMetrics(media.lastFrame, firstFrameRgb)
        record.end_quality = endQuality
      }
      firstFrameRgb = undefined

      if (this.usesTransitions && params.prevVideoPath !== null && this.prompts.transition !== undefined) {
        await this.setStatus('checking the seam')
        transition = await this.services.consistencyCheck.analyzeTransition(this.session, {
          prevVideoPath: params.prevVideoPath,
          headFrames: media.headFrames,
          repaired: effectiveStart !== originalStart,
          seamIndex: params.index,
          prompt: this.prompts.transition,
          fps: this.services.render.fps,
          thinking: this.config.thinking,
        })
        record.transition = transition as unknown as Record<string, unknown>
      }
      // Drop raw RGB head frames immediately so they are eligible for GC before examineAttempt.
      media.headFrames.length = 0
    }

    this.checkCancelled()
    await this.setStatus('examining')
    const verdict = await this.services.consistencyCheck.examineAttempt(this.session, {
      action: this.currentAction,
      durationSec,
      segmentPrompt,
      worldView: this.worldView(),
      inventory: this.state.inventory,
      references: this.registry.payload(),
      history: this.history,
      historyClips: this.config.history_clips,
      index: params.index,
      attempt: params.attempt,
      startImagePath: effectiveStart,
      sampledFrames,
      ...(transition !== undefined ? { transition } : {}),
      ...(endQuality !== undefined ? { endQuality } : {}),
      examinerPrompt: this.prompts.examiner,
    })

    await writeFile(join(attemptDir, 'verdict.json'), JSON.stringify(verdict, null, 2), 'utf8')
    const score = scoreVerdict(verdict)
    record.verdict = verdict
    record.score = score
    record.finished = utcNow()

    return {
      record,
      verdict,
      score,
      ...(transition !== undefined ? { transition } : {}),
    }
  }

  /** Stitch every kept clip in this world into `final.mp4`, or return `null` if no clip exists yet. */
  async finish(): Promise<string | null> {
    return await this.renderLock.run(async () => {
      if (this.state.status !== 'ready') {
        throw new DirectorError(`The world is ${this.state.status}; wait until it is ready before finishing.`)
      }
      if (this.kept.length === 0) {
        this.state.final_video = null
        await this.addEvent('the final video is stitched', { clips: 0 })
        return null
      }
      const outName = 'final.mp4'
      const outputPath = join(this.worldDir, outName)
      await this.services.render.stitchClips(this.kept, outputPath)
      this.state.final_video = outName
      await this.addEvent('the final video is stitched', { clips: this.kept.length })
      return outName
    })
  }
}

/**
 * Multi-world lifecycle manager backing the `/tool/*` HTTP routes and `PanServerService`.
 */
export class WorldManager {
  readonly worlds = new Map<string, WorldHarnessInstance>()
  readonly setupTasks = new Map<string, Promise<WorldState>>()
  readonly renderTasks = new Map<string, Promise<void>>()

  private readonly activeRenders = new Set<string>()
  private readonly services: HarnessServices

  constructor(services: HarnessServices) {
    this.services = services
  }

  get worldsRoot(): string {
    return this.services.worldState.worldsRoot
  }

  /** Create a new world directory, launch asynchronous world setup, and return its `world_id`. */
  async create(
    description: string,
    imageBytes: Buffer,
    rawConfig?: Record<string, unknown> | null,
  ): Promise<string> {
    const config = parseWorldConfig(rawConfig)
    const prompts = this.services.promptWriter.loadPrompts(config.prompt_version)

    const promptsUsed: Record<string, string> = {}
    for (const [role, text] of Object.entries(prompts)) {
      if (typeof text === 'string') {
        promptsUsed[`${role}_${config.prompt_version}.md`] = text
      }
    }
    if (prompts.caption === undefined) {
      promptsUsed['pan2_caption_reference_policy.md'] = this.services.promptWriter.captionPolicyPrompt()
    }

    const worldId = generateWorldId()
    const { worldDir, initialImagePath } = await this.services.worldState.createWorldDirectory(
      worldId,
      description,
      imageBytes,
      promptsUsed,
    )

    const session = this.services.kimiTransport.createSession({
      role: 'harness',
      traceDir: join(worldDir, 'traces'),
      defaultThinking: config.thinking,
    })

    const world = new WorldHarnessInstance({
      worldId,
      worldDir,
      config,
      prompts,
      session,
      services: this.services,
    })
    await world.save()

    this.worlds.set(worldId, world)
    const setupTask = world.setup(description, initialImagePath)
    setupTask.catch(() => undefined)
    this.setupTasks.set(worldId, setupTask)
    return worldId
  }

  /** Return live in-memory state if present, otherwise read persisted `world.json` from disk. */
  async get(worldId: string): Promise<WorldState | null> {
    const world = this.worlds.get(worldId)
    if (world !== undefined) {
      return world.state
    }
    return await this.services.worldState.readState(worldId)
  }

  /** Whether a background render task is currently active for `worldId`. */
  isRendering(worldId: string): boolean {
    return this.activeRenders.has(worldId)
  }

  /** Queue one action render serialized through `panRender.withGpuSlot`; returns `render_id`. */
  render(worldId: string, action: string): string {
    const world = this.worlds.get(worldId)
    if (world === undefined) {
      throw new UnknownWorldError(worldId)
    }
    if (world.state.status !== 'ready' || this.isRendering(worldId)) {
      throw new DirectorError(`The world is ${world.state.status}, not ready for an action.`)
    }

    const record = world.enqueueRender(action)
    this.activeRenders.add(worldId)

    const task = (async () => {
      try {
        await world.save()
        await this.services.render.withGpuSlot(worldId, async () => {
          await world.executeQueuedRender(record)
        })
      } catch (err) {
        if (world.currentRender === record) {
          const name = err instanceof Error ? err.name : 'Error'
          const msg = err instanceof Error ? err.message : String(err)
          record.error = `${name}: ${msg}`
          record.agent_error = NOT_RENDERED
          record.status = 'failed'
          record.finished = utcNow()
          world.currentRender = null
          world.cancelled = false
          world.state.status = 'ready'
          await world.save().catch(() => undefined)
        }
        throw err
      } finally {
        this.activeRenders.delete(worldId)
      }
    })()
    task.catch(() => undefined)
    this.renderTasks.set(worldId, task)
    return record.render_id
  }

  /** Stitch all kept clips for `worldId` into `final.mp4`. */
  async finish(worldId: string): Promise<string | null> {
    const world = this.worlds.get(worldId)
    if (world === undefined) {
      throw new UnknownWorldError(worldId)
    }
    if (this.isRendering(worldId)) {
      throw new DirectorError(
        `The world is ${world.state.status}; wait until it is ready before finishing.`,
      )
    }
    return await world.finish()
  }

  /** Request cancellation of an in-flight render; returns whether a render was active. */
  cancel(worldId: string): boolean {
    const world = this.worlds.get(worldId)
    if (world === undefined || !this.isRendering(worldId)) {
      return false
    }
    world.cancelled = true
    return true
  }

  /** List summaries of all worlds persisted under `worldsRoot`. */
  async list(): Promise<WorldSummary[]> {
    return await this.services.worldState.listWorlds()
  }

  /** Await completion of active setup/render tasks for `worldId` (or all worlds when omitted). */
  async waitForIdle(worldId?: string): Promise<void> {
    const pending: Promise<unknown>[] = []
    if (worldId !== undefined) {
      const setup = this.setupTasks.get(worldId)
      const render = this.renderTasks.get(worldId)
      if (setup !== undefined) pending.push(setup)
      if (render !== undefined) pending.push(render)
    } else {
      for (const task of this.setupTasks.values()) pending.push(task)
      for (const task of this.renderTasks.values()) pending.push(task)
    }
    if (pending.length > 0) {
      await Promise.allSettled(pending)
    }
  }
}
