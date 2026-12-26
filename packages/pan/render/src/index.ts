/**
 * `panRender`: Pure TypeScript + `@dv/ffmpeg` rendering service for PAN2 world-model segments.
 * Holds zero video model configuration — all model facts, fps, baseSeed, steps, guidance, and
 * negative caption handling are owned exclusively by `@dv/fastvideo-generation-client`.
 *
 * @module @pan/render
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join, relative, sep } from 'node:path'
import { Service, type Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type {} from '@dv/fastvideo-generation-client'
import type {} from '@dv/ffmpeg'
import { type RgbFrame } from './frame-math.ts'
import {
  decodeImageFile,
  decodeVideoFrames,
  decodeVideoHeadFrames,
  decodeVideoTailFrames,
  encodeRgbToJpeg,
  encodeRgbToPng,
  extractAttemptSlices,
  stitchClips,
  type StitchClipInput,
} from './media.ts'

export * from './frame-math.ts'
export * from './media.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** PAN2 segment rendering, frame extraction, GPU-slot lock, and clip stitching service. */
    panRender: PanRenderService
  }
}

/** `panRender` configuration: intentionally empty (all video model settings belong to `@dv/fastvideo-generation-client`). */
export type Config = Record<string, never>

export interface GenerateAttemptParams {
  captionJson: string
  startImagePath: string
  attemptDir: string
  worldDir: string
  durationSec: number
  numFrames: number
  seedOffset: number
  examineFrames: number
  signal?: AbortSignal
}

export interface SampledFrame {
  seconds: number
  jpeg: Buffer
  relPath: string
}

export interface RenderedAttemptMedia {
  videoPath: string
  generationSec: number
  timings: Record<string, number>
  framesTotal: number
  /** At most 97 leading standalone RGB frames for seam checking. */
  headFrames: RgbFrame[]
  /** Standalone final RGB frame for `end_quality` scoring. */
  lastFrame: RgbFrame
  sampledFrames: SampledFrame[]
  lastFramePath: string
}

function detectImageMimeType(bytes: Uint8Array): string {
  if (
    bytes.length >= 8
    && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47
    && bytes[4] === 0x0d && bytes[5] === 0x0a && bytes[6] === 0x1a && bytes[7] === 0x0a
  ) {
    return 'image/png'
  }
  if (
    bytes.length >= 12
    && bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46
    && bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50
  ) {
    return 'image/webp'
  }
  return 'image/jpeg'
}

function formatSampleFilename(index: number, seconds: number): string {
  const num = String(index).padStart(2, '0')
  const sec = seconds.toFixed(1).padStart(5, '0')
  return `f${num}_${sec}s.jpg`
}

/** Renders PAN2 clips via `ctx.dvFastvideoGeneration` and decodes/samples/stitches via `ctx.dvFfmpeg`. */
export class PanRenderService extends Service {
  static inject = ['dvFastvideoGeneration', 'dvFfmpeg']
  static Config: z<Config> = z.object({}) as z<Config>

  private gpuQueue: Promise<void> = Promise.resolve()

  constructor(ctx: Context, _config?: Config) {
    super(ctx, 'panRender')
  }

  /** Frames per second owned by `dvFastvideoGeneration.defaults`. */
  get fps(): number {
    return this.ctx.dvFastvideoGeneration.defaults.fps
  }

  /** Longest segment duration in whole seconds owned by `dvFastvideoGeneration.facts`. */
  get longestSeconds(): number {
    return this.ctx.dvFastvideoGeneration.facts.maxDurationSec
  }

  /**
   * Serialize GPU slot access in strict FIFO order across concurrent renders.
   */
  async withGpuSlot<T>(_ownerId: string, fn: () => Promise<T>): Promise<T> {
    let release!: () => void
    const next = new Promise<void>((resolve) => { release = resolve })
    const previous = this.gpuQueue
    this.gpuQueue = previous.then(() => next)
    await previous
    try {
      return await fn()
    } finally {
      release()
    }
  }

  /**
   * Verify the served model once, generate one stateless i2v segment, save `video.mp4`,
   * extract sampled examination JPEGs (`frames/f{02d}_{ss.s}s.jpg`), and save `last_frame.png`.
   */
  async generateAndExtractAttempt(params: GenerateAttemptParams): Promise<RenderedAttemptMedia> {
    const client = this.ctx.dvFastvideoGeneration
    const facts = await client.model(params.signal)

    const firstAspect = facts.aspectRatios[0]
    const firstResolution = facts.resolutions[0]
    const frameSize = firstAspect !== undefined && firstResolution !== undefined
      ? facts.frameSizes[firstAspect]?.[firstResolution]
      : undefined
    if (frameSize === undefined) {
      throw new Error(`FastVideo model ${facts.modelId} has no configured frame size.`)
    }
    const [frameWidth, frameHeight] = frameSize

    const startBytes = await readFile(params.startImagePath)
    const mimeType = detectImageMimeType(startBytes)

    const startedAt = performance.now()
    const generated = await client.generateSegment({
      prompt: params.captionJson,
      frameWidth,
      frameHeight,
      numFrames: params.numFrames,
      references: [{ mimeType, bytes: startBytes }],
      seed: client.defaults.baseSeed + params.seedOffset,
      ...params.signal === undefined ? {} : { signal: params.signal },
    })
    const generationSec = (performance.now() - startedAt) / 1000

    const framesDir = join(params.attemptDir, 'frames')
    await mkdir(framesDir, { recursive: true })
    const videoPath = join(params.attemptDir, 'video.mp4')
    await writeFile(videoPath, generated.video)

    const slices = await extractAttemptSlices(this.ctx.dvFfmpeg, videoPath, params.examineFrames, 97)
    const sampledFrames: SampledFrame[] = []
    for (let number = 0; number < slices.sampledIndices.length; number++) {
      const frameIndex = slices.sampledIndices[number]
      const rgbFrame = slices.sampledRgbFrames[number]
      if (frameIndex === undefined || rgbFrame === undefined) continue
      const jpeg = await encodeRgbToJpeg(this.ctx.dvFfmpeg, rgbFrame)
      const seconds = frameIndex / this.fps
      const filename = formatSampleFilename(number, seconds)
      const fullPath = join(framesDir, filename)
      await writeFile(fullPath, jpeg)
      const relPath = relative(params.worldDir, fullPath).split(sep).join('/')
      sampledFrames.push({ seconds, jpeg, relPath })
    }

    const lastFramePath = join(params.attemptDir, 'last_frame.png')
    const lastPng = await encodeRgbToPng(this.ctx.dvFfmpeg, slices.lastFrame)
    await writeFile(lastFramePath, lastPng)

    return {
      videoPath,
      generationSec,
      timings: generated.timings,
      framesTotal: slices.framesTotal,
      headFrames: slices.headFrames,
      lastFrame: slices.lastFrame,
      sampledFrames,
      lastFramePath,
    }
  }

  async decodeVideoFrames(videoPath: string): Promise<RgbFrame[]> {
    return await decodeVideoFrames(this.ctx.dvFfmpeg, videoPath)
  }

  async decodeVideoTailFrames(videoPath: string, maxFrames = 37): Promise<RgbFrame[]> {
    return await decodeVideoTailFrames(this.ctx.dvFfmpeg, videoPath, maxFrames)
  }

  async decodeVideoHeadFrames(videoPath: string, maxFrames = 97): Promise<RgbFrame[]> {
    return await decodeVideoHeadFrames(this.ctx.dvFfmpeg, videoPath, maxFrames)
  }

  async decodeImageFile(imagePath: string): Promise<RgbFrame> {
    return await decodeImageFile(this.ctx.dvFfmpeg, imagePath)
  }

  async encodeRgbToJpeg(frame: RgbFrame, quality = 88): Promise<Buffer> {
    return await encodeRgbToJpeg(this.ctx.dvFfmpeg, frame, quality)
  }

  async encodeRgbToPng(frame: RgbFrame): Promise<Buffer> {
    return await encodeRgbToPng(this.ctx.dvFfmpeg, frame)
  }

  async stitchClips(clips: readonly StitchClipInput[], outputPath: string): Promise<void> {
    await stitchClips(this.ctx.dvFfmpeg, clips, outputPath, this.fps)
  }
}

export default PanRenderService
