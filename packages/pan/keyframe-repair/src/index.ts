/**
 * `@pan/keyframe-repair`: Optional Qwen-Image-Edit keyframe repair and Kimi verification
 * service for the PAN2 world-model harness. Disabled by default in the M2 bundle.
 *
 * @module @pan/keyframe-repair
 */
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { Service, type Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import {
  keyframeMetrics,
  type KeyframeMetrics,
  type RgbFrame,
} from '@pan/render'
import {
  DEFAULT_EDIT_SEED,
  DEFAULT_EDIT_STEPS,
  DEFAULT_EDIT_TIMEOUT_MS,
  resolveImageEditClient,
  type ImageEditOptions,
  type ImageEditor,
} from './edit-client.ts'

export { DEGRADED_RATIO, RESTORE_RATIO } from '@pan/render'
export * from './edit-client.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** Optional keyframe repair service (re-edits degraded or broken-seam conditioning frames). */
    panKeyframeRepair: PanKeyframeRepairService
  }
}

/**
 * Verbatim fallback system prompt for `repair_check` (byte-identical to `rollout_director.py:57-61`).
 */
export const REPAIR_CHECK_FALLBACK =
  'You compare an original video frame with a repaired version of it, and the first image of the video for reference. '
  + 'Reply with JSON only: {"accept": true or false, "preserves_content": true or false, "fixed": true or false, '
  + '"problems": ["what is wrong with the repair"]}. Accept only if the repair fixes what was asked and every object, person '
  + 'and fixture, and the framing, are as in the original.'

/**
 * Verbatim prompt wrapper sent to the image editor (byte-identical to `keyframes.py:55-61`).
 */
export function editRequestText(instruction: string): string {
  return (
    'Image 1 is a video frame to repair. Image 2 shows how the same scene looked at the start of the video. '
    + `${instruction.trim()} Change nothing about what the scene contains, where anything is or how it is lit `
    + 'beyond what the repair needs, and keep every object, person and fixture exactly as image 1 has it. Keep the '
    + 'framing and the camera viewpoint of image 1.'
  )
}

export type KeyframeRepairContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string } }

/**
 * Structural subset of `TracedKimiSession` so `@pan/keyframe-repair` stays decoupled from `@pan/kimi-transport`.
 */
export interface KeyframeRepairKimiSession {
  askJson(params: {
    kind: string
    system: string
    parts: KeyframeRepairContentPart[]
    meta: Record<string, unknown>
    signal?: AbortSignal
  }): Promise<Record<string, unknown>>
}

export interface KeyframeRepairInfo {
  instruction: string
  used: boolean
  error: string | null
  seconds?: number
  metrics?: { before: KeyframeMetrics; after: KeyframeMetrics }
  check?: Record<string, unknown>
}

export interface KeyframeRepairResult {
  framePath: string
  info: KeyframeRepairInfo
}

export interface RepairKeyframeParams {
  startImagePath: string
  firstImagePath: string
  instruction: string
  segDir: string
  attempt: number
  repairCheckPrompt?: string
  signal?: AbortSignal
}

export interface Config {
  endpointFile?: string | null
  baseUrl?: string | null
  timeoutMs?: number
  steps?: number
  seed?: number
}

export const Config: z<Config> = z.object({
  endpointFile: z.union([z.string(), z.const(null)]).default(null),
  baseUrl: z.union([z.string(), z.const(null)]).default(null),
  timeoutMs: z.natural().min(1).default(DEFAULT_EDIT_TIMEOUT_MS),
  steps: z.natural().min(1).default(DEFAULT_EDIT_STEPS),
  seed: z.number().default(DEFAULT_EDIT_SEED),
})

export interface PanKeyframeRepairDeps {
  editorResolver?: () => Promise<ImageEditor | null> | ImageEditor | null
  fetchImpl?: typeof globalThis.fetch
}

/**
 * Pure TypeScript bilinear resize of an RGB24 frame to `(targetWidth, targetHeight)` (zero Python).
 */
export function resizeRgbFrame(frame: RgbFrame, targetWidth: number, targetHeight: number): RgbFrame {
  if (!Number.isInteger(targetWidth) || targetWidth <= 0 || !Number.isInteger(targetHeight) || targetHeight <= 0) {
    throw new RangeError(`Invalid target dimensions ${targetWidth}x${targetHeight}.`)
  }
  if (frame.width === targetWidth && frame.height === targetHeight) {
    return frame
  }
  const srcWidth = frame.width
  const srcHeight = frame.height
  if (srcWidth <= 0 || srcHeight <= 0) {
    throw new RangeError(`Invalid source dimensions ${srcWidth}x${srcHeight}.`)
  }

  const src = frame.data
  const dst = new Uint8Array(targetWidth * targetHeight * 3)
  const scaleX = srcWidth / targetWidth
  const scaleY = srcHeight / targetHeight

  for (let y = 0; y < targetHeight; y++) {
    const sy = Math.max(0, Math.min(srcHeight - 1, (y + 0.5) * scaleY - 0.5))
    const y0 = Math.floor(sy)
    const y1 = Math.min(srcHeight - 1, y0 + 1)
    const wy = sy - y0
    const invWy = 1 - wy

    for (let x = 0; x < targetWidth; x++) {
      const sx = Math.max(0, Math.min(srcWidth - 1, (x + 0.5) * scaleX - 0.5))
      const x0 = Math.floor(sx)
      const x1 = Math.min(srcWidth - 1, x0 + 1)
      const wx = sx - x0
      const invWx = 1 - wx

      const w00 = invWx * invWy
      const w10 = wx * invWy
      const w01 = invWx * wy
      const w11 = wx * wy

      const i00 = (y0 * srcWidth + x0) * 3
      const i10 = (y0 * srcWidth + x1) * 3
      const i01 = (y1 * srcWidth + x0) * 3
      const i11 = (y1 * srcWidth + x1) * 3
      const out = (y * targetWidth + x) * 3

      for (let c = 0; c < 3; c++) {
        const value =
          (src[i00 + c] ?? 0) * w00
          + (src[i10 + c] ?? 0) * w10
          + (src[i01 + c] ?? 0) * w01
          + (src[i11 + c] ?? 0) * w11
        const rounded = Math.round(value)
        dst[out + c] = rounded < 0 ? 0 : rounded > 255 ? 255 : rounded
      }
    }
  }

  return { width: targetWidth, height: targetHeight, data: dst }
}

function toImagePart(bytes: Buffer): { type: 'image_url'; image_url: { url: string } } {
  return {
    type: 'image_url',
    image_url: { url: `data:image/jpeg;base64,${bytes.toString('base64')}` },
  }
}

function roundTenths(seconds: number): number {
  const rounded = Math.round(seconds * 10) / 10
  return rounded === 0 ? 0 : rounded
}

/**
 * Cordis service that repairs a conditioning keyframe through the configured image editor
 * and asks Kimi (`repair_check`) to verify faithfulness before accepting the edited frame.
 */
export class PanKeyframeRepairService extends Service {
  static inject = ['panRender']
  static Config = Config

  private readonly serviceConfig: Config
  private readonly deps: PanKeyframeRepairDeps

  constructor(ctx: Context, config: Config = {}, deps: PanKeyframeRepairDeps = {}) {
    super(ctx, 'panKeyframeRepair')
    this.serviceConfig = config
    this.deps = deps
  }

  private async resolveEditor(): Promise<ImageEditor | null> {
    if (this.deps.editorResolver !== undefined) {
      return await this.deps.editorResolver()
    }
    return await resolveImageEditClient(
      this.serviceConfig.endpointFile,
      this.serviceConfig.baseUrl,
      this.deps.fetchImpl,
      this.serviceConfig.timeoutMs,
    )
  }

  /**
   * Repair `startImagePath` using `firstImagePath` as the scene reference, save artifacts under
   * `segDir/repair<attempt>/`, compute objective before/after metrics, and verify with `session.askJson`.
   * Any editor or verification error is captured into `info.error` and falls back to `startImagePath`.
   */
  async repairKeyframe(
    session: KeyframeRepairKimiSession,
    params: RepairKeyframeParams,
  ): Promise<KeyframeRepairResult> {
    const info: KeyframeRepairInfo = {
      instruction: params.instruction,
      used: false,
      error: null,
    }

    const editor = await this.resolveEditor()
    if (editor === null) {
      info.error = 'no image editor is available'
      return { framePath: params.startImagePath, info }
    }

    const outDir = join(params.segDir, `repair${params.attempt}`)
    await mkdir(outDir, { recursive: true })
    const repairedPath = join(outDir, 'repaired.png')
    const originalCopyPath = join(outDir, 'original.png')

    try {
      const [startBytes, firstBytes] = await Promise.all([
        readFile(params.startImagePath),
        readFile(params.firstImagePath),
      ])

      const editOpts: ImageEditOptions = {
        ...(this.serviceConfig.steps === undefined ? {} : { steps: this.serviceConfig.steps }),
        ...(this.serviceConfig.seed === undefined ? {} : { seed: this.serviceConfig.seed }),
        ...(params.signal === undefined ? {} : { signal: params.signal }),
      }

      const began = performance.now()
      const editedPng = await editor.edit([startBytes, firstBytes], editRequestText(params.instruction), editOpts)
      info.seconds = roundTenths((performance.now() - began) / 1000)

      await writeFile(repairedPath, editedPng)
      await copyFile(params.startImagePath, originalCopyPath)

      const originalRgb = await this.ctx.panRender.decodeImageFile(params.startImagePath)
      let repairedRgb = await this.ctx.panRender.decodeImageFile(repairedPath)
      const referenceRgb = await this.ctx.panRender.decodeImageFile(params.firstImagePath)

      let finalRepairedBytes = editedPng
      if (repairedRgb.width !== originalRgb.width || repairedRgb.height !== originalRgb.height) {
        repairedRgb = resizeRgbFrame(repairedRgb, originalRgb.width, originalRgb.height)
        finalRepairedBytes = await this.ctx.panRender.encodeRgbToPng(repairedRgb)
        await writeFile(repairedPath, finalRepairedBytes)
      }

      info.metrics = {
        before: keyframeMetrics(originalRgb, referenceRgb),
        after: keyframeMetrics(repairedRgb, referenceRgb),
      }

      const systemPrompt =
        params.repairCheckPrompt && params.repairCheckPrompt.length > 0
          ? params.repairCheckPrompt
          : REPAIR_CHECK_FALLBACK

      const parts: KeyframeRepairContentPart[] = [
        { type: 'text', text: 'Image 1, the original frame:' },
        toImagePart(startBytes),
        { type: 'text', text: 'Image 2, the repaired frame:' },
        toImagePart(finalRepairedBytes),
        { type: 'text', text: 'Image 3, the first image of the video:' },
        toImagePart(firstBytes),
        { type: 'text', text: `The repair that was asked for:\n${params.instruction}` },
      ]

      const check = await session.askJson({
        kind: 'repair_check',
        system: systemPrompt,
        parts,
        meta: {},
        ...(params.signal === undefined ? {} : { signal: params.signal }),
      })

      info.check = check
      info.used = Boolean(check.accept) && check.preserves_content !== false
    } catch (error) {
      if (error instanceof Error) {
        info.error = `${error.name}: ${error.message}`
      } else {
        info.error = `Error: ${String(error)}`
      }
    }

    return {
      framePath: info.used ? repairedPath : params.startImagePath,
      info,
    }
  }
}

export default PanKeyframeRepairService
