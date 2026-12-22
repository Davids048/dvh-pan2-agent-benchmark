/**
 * Pure TypeScript + `@dv/ffmpeg` video/image decoding, encoding, and clip stitching (zero Python).
 * Video decoding and stitching stream frame-by-frame over pipes with O(1) memory and zero raw
 * video temp files on disk.
 *
 * @module @pan/render/media
 */
import { spawn } from 'node:child_process'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import type DvFfmpeg from '@dv/ffmpeg'
import { crossfadeHead, sampleIndices, type RgbFrame } from './frame-math.ts'

const CROSSFADE_FRAMES = 6
const MAX_STDERR_CHARS = 65_536

interface ProcessOutcome {
  readonly code: number | null
  readonly signal: NodeJS.Signals | null
  readonly error: Error | null
}

function appendStderrTail(current: string, chunk: Buffer): string {
  const combined = current + chunk.toString('utf8')
  return combined.length > MAX_STDERR_CHARS
    ? combined.slice(combined.length - MAX_STDERR_CHARS)
    : combined
}

function resolveFfmpegBinary(ffmpeg: DvFfmpeg): string {
  const rawConfig: unknown = Reflect.get(ffmpeg, 'config')
  if (typeof rawConfig === 'object' && rawConfig !== null) {
    const configured: unknown = Reflect.get(rawConfig, 'ffmpegPath')
    if (typeof configured === 'string' && configured.length > 0) {
      return configured
    }
  }
  return process.env.DV_FFMPEG || 'ffmpeg'
}

async function withTempDir<T>(prefix: string, fn: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(tmpdir(), prefix))
  try {
    return await fn(dir)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

function jpegQualityToQscale(quality: number): number {
  const clamped = Math.max(1, Math.min(100, quality))
  // Smooth monotonic mapping onto ffmpeg's JPEG qscale [2..31]: 100 -> 2, 88 -> 4, 1 -> 31.
  const q = 2 + (((100 - clamped) ** 1.2) / (99 ** 1.2)) * 29
  return Math.max(2, Math.min(31, Math.round(q)))
}

async function probeVideoDimensions(
  ffmpeg: DvFfmpeg,
  videoPath: string,
): Promise<{ width: number; height: number }> {
  const probe = await ffmpeg.probe(videoPath)
  const width = probe.width
  const height = probe.height
  if (width === null || height === null || width <= 0 || height <= 0) {
    throw new Error(`Could not determine video dimensions for ${videoPath}.`)
  }
  return { width, height }
}

async function probeVideoFrameCount(ffmpeg: DvFfmpeg, videoPath: string): Promise<number | null> {
  try {
    const result = await ffmpeg.run({
      argv: [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames', '-of', 'default=nokey=1:noprint_wrappers=1',
        '{{in:0}}',
      ],
      inputs: [videoPath],
      outputs: [],
      dir: tmpdir(),
    })
    const parsed = Number.parseInt(result.stdout.trim(), 10)
    return Number.isInteger(parsed) && parsed > 0 ? parsed : null
  } catch {
    return null
  }
}

interface StreamDecodeOptions {
  readonly maxFrames?: number
  readonly onFrame: (frame: RgbFrame, index: number) => Promise<void> | void
}

/**
 * Stream raw RGB24 frames from `videoPath` via a piped `ffmpeg` decoder without writing any
 * intermediate raw file to disk. Every emitted frame owns a standalone `Uint8Array` buffer of
 * exact length `width * height * 3`.
 */
async function streamDecodedRgbFrames(
  ffmpeg: DvFfmpeg,
  videoPath: string,
  options: StreamDecodeOptions,
): Promise<{ width: number; height: number; framesTotal: number; lastFrame: RgbFrame | null }> {
  const { width, height } = await probeVideoDimensions(ffmpeg, videoPath)
  const frameBytes = width * height * 3
  const ffmpegPath = resolveFfmpegBinary(ffmpeg)

  const args = ['-v', 'error', '-i', videoPath]
  if (options.maxFrames !== undefined) {
    args.push('-vframes', String(options.maxFrames))
  }
  args.push('-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1')

  const child = spawn(ffmpegPath, args, { stdio: ['ignore', 'pipe', 'pipe'] })
  let stderrTail = ''
  child.stderr.on('data', (chunk: Buffer) => {
    stderrTail = appendStderrTail(stderrTail, chunk)
  })

  const exitPromise = new Promise<ProcessOutcome>((resolve) => {
    child.once('error', (error) => { resolve({ code: null, signal: null, error }) })
    child.once('close', (code, signal) => { resolve({ code, signal, error: null }) })
  })

  let frameIndex = 0
  let current: Uint8Array | null = null
  let filled = 0
  let lastFrame: RgbFrame | null = null

  try {
    for await (const rawChunk of child.stdout) {
      const chunk = rawChunk as Buffer
      let offset = 0
      while (offset < chunk.length) {
        if (current === null) {
          current = new Uint8Array(frameBytes)
          filled = 0
        }
        const take = Math.min(frameBytes - filled, chunk.length - offset)
        current.set(chunk.subarray(offset, offset + take), filled)
        filled += take
        offset += take
        if (filled === frameBytes) {
          const completed = current
          current = null
          filled = 0
          const frame: RgbFrame = { width, height, data: completed }
          lastFrame = frame
          await options.onFrame(frame, frameIndex++)
        }
      }
    }
  } catch (err) {
    child.kill('SIGKILL')
    await exitPromise
    throw err
  }

  const outcome = await exitPromise
  if (outcome.error !== null) {
    throw new Error(`Failed to spawn ffmpeg (${ffmpegPath}) for ${videoPath}: ${outcome.error.message}`)
  }
  if (outcome.code !== 0) {
    throw new Error(
      `ffmpeg decode failed for ${videoPath} (exit ${String(outcome.code)}, `
      + `signal ${String(outcome.signal)}): ${stderrTail.trim()}`,
    )
  }

  return { width, height, framesTotal: frameIndex, lastFrame }
}

/**
 * Decode all frames of a video file into standalone RGB24 frames by streaming `ffmpeg` stdout
 * (zero intermediate temp files on disk). Intended for tests and small videos; production code
 * should prefer `decodeVideoHeadFrames`, `decodeVideoTailFrames`, or `extractAttemptSlices`.
 */
export async function decodeVideoFrames(ffmpeg: DvFfmpeg, videoPath: string): Promise<RgbFrame[]> {
  const frames: RgbFrame[] = []
  await streamDecodedRgbFrames(ffmpeg, videoPath, {
    onFrame: (frame) => {
      frames.push(frame)
    },
  })
  return frames
}

/**
 * Decode at most the first `maxFrames` frames of a video file into standalone RGB24 frames
 * using `ffmpeg -vframes` over stdout (zero temp files on disk).
 */
export async function decodeVideoHeadFrames(
  ffmpeg: DvFfmpeg,
  videoPath: string,
  maxFrames = 97,
): Promise<RgbFrame[]> {
  if (maxFrames <= 0) return []
  const frames: RgbFrame[] = []
  await streamDecodedRgbFrames(ffmpeg, videoPath, {
    maxFrames,
    onFrame: (frame) => {
      if (frames.length < maxFrames) {
        frames.push(frame)
      }
    },
  })
  return frames
}

/**
 * Decode at most the last `maxFrames` frames of a video file into standalone RGB24 frames
 * by streaming `ffmpeg` stdout through a fixed-size ring buffer (O(`maxFrames`) RAM, zero disk temp files).
 */
export async function decodeVideoTailFrames(
  ffmpeg: DvFfmpeg,
  videoPath: string,
  maxFrames = 37,
): Promise<RgbFrame[]> {
  if (maxFrames <= 0) return []
  const ring: Array<RgbFrame | undefined> = new Array<RgbFrame | undefined>(maxFrames)
  let totalSeen = 0
  await streamDecodedRgbFrames(ffmpeg, videoPath, {
    onFrame: (frame) => {
      ring[totalSeen % maxFrames] = frame
      totalSeen++
    },
  })
  const kept = Math.min(totalSeen, maxFrames)
  const start = totalSeen >= maxFrames ? totalSeen % maxFrames : 0
  const out: RgbFrame[] = []
  for (let i = 0; i < kept; i++) {
    const item = ring[(start + i) % maxFrames]
    if (item !== undefined) {
      out.push(item)
    }
  }
  return out
}

export interface ExtractedAttemptSlices {
  readonly framesTotal: number
  readonly headFrames: RgbFrame[]
  readonly lastFrame: RgbFrame
  readonly sampledIndices: number[]
  readonly sampledRgbFrames: RgbFrame[]
}

/**
 * Stream a generated attempt video once to extract only the bounded slices needed downstream:
 * - at most `maxHeadFrames` leading frames for seam analysis,
 * - the final frame for `last_frame.png` and `end_quality`, and
 * - `sampleIndices(framesTotal, examineFrames)` frames for Kimi examination.
 *
 * Every retained frame owns its own compact `Uint8Array` buffer (no backing full-video `ArrayBuffer`).
 */
export async function extractAttemptSlices(
  ffmpeg: DvFfmpeg,
  videoPath: string,
  examineFrames: number,
  maxHeadFrames = 97,
): Promise<ExtractedAttemptSlices> {
  const probedCount = await probeVideoFrameCount(ffmpeg, videoPath)
  const precomputedIndices = probedCount !== null ? sampleIndices(probedCount, examineFrames) : []
  const precomputedSet = new Set<number>(precomputedIndices)

  const headFrames: RgbFrame[] = []
  const sampledMap = new Map<number, RgbFrame>()

  const { framesTotal, lastFrame } = await streamDecodedRgbFrames(ffmpeg, videoPath, {
    onFrame: (frame, index) => {
      if (index < maxHeadFrames) {
        headFrames.push(frame)
      }
      if (precomputedSet.has(index)) {
        sampledMap.set(index, frame)
      }
    },
  })

  if (framesTotal === 0 || lastFrame === null) {
    throw new Error(`Generated video has zero decodable frames: ${videoPath}`)
  }

  const finalIndices = sampleIndices(framesTotal, examineFrames)
  const missingSet = new Set<number>()
  for (const idx of finalIndices) {
    if (sampledMap.has(idx)) continue
    const fromHead = idx < headFrames.length ? headFrames[idx] : undefined
    if (fromHead !== undefined) {
      sampledMap.set(idx, fromHead)
    } else if (idx === framesTotal - 1) {
      sampledMap.set(idx, lastFrame)
    } else {
      missingSet.add(idx)
    }
  }

  if (missingSet.size > 0) {
    await streamDecodedRgbFrames(ffmpeg, videoPath, {
      onFrame: (frame, index) => {
        if (missingSet.has(index)) {
          sampledMap.set(index, frame)
        }
      },
    })
  }

  const sampledRgbFrames: RgbFrame[] = []
  for (const idx of finalIndices) {
    const frame = sampledMap.get(idx)
    if (frame === undefined) {
      throw new Error(`Failed to extract sampled frame index ${idx} from ${videoPath}.`)
    }
    sampledRgbFrames.push(frame)
  }

  return {
    framesTotal,
    headFrames,
    lastFrame,
    sampledIndices: finalIndices,
    sampledRgbFrames,
  }
}

/**
 * Decode a single image file (PNG, JPEG, WebP, etc.) into an RGB24 frame via `@dv/ffmpeg`.
 */
export async function decodeImageFile(ffmpeg: DvFfmpeg, imagePath: string): Promise<RgbFrame> {
  const probe = await ffmpeg.probe(imagePath)
  const width = probe.width
  const height = probe.height
  if (width === null || height === null || width <= 0 || height <= 0) {
    throw new Error(`Could not determine image dimensions for ${imagePath}.`)
  }
  return await withTempDir('pan-render-img-', async (dir) => {
    const result = await ffmpeg.run({
      argv: [
        'ffmpeg', '-y', '-v', 'error', '-i', '{{in:0}}',
        '-vframes', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '{{out:frame.raw}}',
      ],
      inputs: [imagePath],
      outputs: ['frame.raw'],
      dir,
    })
    const outputPath = result.outputs[0]
    if (outputPath === undefined) {
      throw new Error(`ffmpeg did not produce decoded frame output for ${imagePath}.`)
    }
    const raw = await readFile(outputPath)
    const frameBytes = width * height * 3
    if (raw.byteLength < frameBytes) {
      throw new Error(`Decoded image ${imagePath} has ${raw.byteLength} bytes; expected at least ${frameBytes}.`)
    }
    return { width, height, data: new Uint8Array(raw.subarray(0, frameBytes)) }
  })
}

/**
 * Encode an RGB24 frame to JPEG bytes via `@dv/ffmpeg`.
 */
export async function encodeRgbToJpeg(ffmpeg: DvFfmpeg, frame: RgbFrame, quality = 88): Promise<Buffer> {
  const qscale = jpegQualityToQscale(quality)
  return await withTempDir('pan-render-jpg-', async (dir) => {
    const rawPath = join(dir, 'frame.raw')
    await writeFile(rawPath, frame.data)
    const result = await ffmpeg.run({
      argv: [
        'ffmpeg', '-y', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${frame.width}x${frame.height}`,
        '-i', '{{in:0}}', '-frames:v', '1', '-q:v', String(qscale), '{{out:out.jpg}}',
      ],
      inputs: [rawPath],
      outputs: ['out.jpg'],
      dir,
    })
    const outputPath = result.outputs[0]
    if (outputPath === undefined) {
      throw new Error('ffmpeg did not produce JPEG output.')
    }
    return await readFile(outputPath)
  })
}

/**
 * Encode an RGB24 frame to lossless PNG bytes via `@dv/ffmpeg`.
 */
export async function encodeRgbToPng(ffmpeg: DvFfmpeg, frame: RgbFrame): Promise<Buffer> {
  return await withTempDir('pan-render-png-', async (dir) => {
    const rawPath = join(dir, 'frame.raw')
    await writeFile(rawPath, frame.data)
    const result = await ffmpeg.run({
      argv: [
        'ffmpeg', '-y', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${frame.width}x${frame.height}`,
        '-i', '{{in:0}}', '-frames:v', '1', '{{out:out.png}}',
      ],
      inputs: [rawPath],
      outputs: ['out.png'],
      dir,
    })
    const outputPath = result.outputs[0]
    if (outputPath === undefined) {
      throw new Error('ffmpeg did not produce PNG output.')
    }
    return await readFile(outputPath)
  })
}

export interface StitchClipInput {
  readonly videoPath: string
  readonly repairedStart: boolean
}

/**
 * Stitch clips directly into one H.264 MP4 (`crf 20`, `preset fast`, `yuv420p`) by streaming
 * decoded RGB24 frames one frame at a time into a single `ffmpeg` encoder process over `stdin`
 * (O(1) RAM, zero uncompressed `stitched.raw` temp file on disk):
 * - Clip 0 keeps all frames.
 * - Later non-repaired clips drop frame 0 (which duplicates the previous clip's last frame).
 * - Later repaired clips keep frame 0 and blend their first 6 frames from the previous clip's last frame.
 */
export async function stitchClips(
  ffmpeg: DvFfmpeg,
  clips: readonly StitchClipInput[],
  outputPath: string,
  fps: number,
): Promise<void> {
  const firstClip = clips[0]
  if (firstClip === undefined) return

  const { width, height } = await probeVideoDimensions(ffmpeg, firstClip.videoPath)
  await mkdir(dirname(outputPath), { recursive: true })

  const ffmpegPath = resolveFfmpegBinary(ffmpeg)
  const rate = String(Math.max(1, Math.round(fps)))
  const encoder = spawn(
    ffmpegPath,
    [
      '-y', '-v', 'error',
      '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${width}x${height}`, '-r', rate,
      '-i', 'pipe:0',
      '-c:v', 'libx264', '-crf', '20', '-preset', 'fast', '-pix_fmt', 'yuv420p',
      outputPath,
    ],
    { stdio: ['pipe', 'ignore', 'pipe'] },
  )

  let stderrTail = ''
  encoder.stderr.on('data', (chunk: Buffer) => {
    stderrTail = appendStderrTail(stderrTail, chunk)
  })

  let stdinError: Error | null = null
  encoder.stdin.on('error', (error: Error) => {
    stdinError = error
  })

  const exitPromise = new Promise<ProcessOutcome>((resolve) => {
    encoder.once('error', (error) => { resolve({ code: null, signal: null, error }) })
    encoder.once('close', (code, signal) => { resolve({ code, signal, error: null }) })
  })

  const writeToEncoder = async (data: Uint8Array): Promise<void> => {
    if (stdinError !== null) {
      throw stdinError
    }
    if (!encoder.stdin.write(data)) {
      await new Promise<void>((resolve, reject) => {
        const cleanup = (): void => {
          encoder.stdin.off('drain', onDrain)
          encoder.stdin.off('error', onError)
          encoder.stdin.off('close', onClose)
        }
        const onDrain = (): void => { cleanup(); resolve() }
        const onError = (error: Error): void => { cleanup(); reject(error) }
        const onClose = (): void => {
          cleanup()
          reject(new Error('ffmpeg stitch encoder stdin closed unexpectedly.'))
        }
        encoder.stdin.once('drain', onDrain)
        encoder.stdin.once('error', onError)
        encoder.stdin.once('close', onClose)
      })
    }
  }

  try {
    let previousLast: RgbFrame | null = null

    for (let position = 0; position < clips.length; position++) {
      const entry = clips[position]
      if (entry === undefined) continue
      const crossfadeBuffer: RgbFrame[] = []
      const prevForClip = previousLast

      const decoded = await streamDecodedRgbFrames(ffmpeg, entry.videoPath, {
        onFrame: async (frame, frameIndex) => {
          if (frameIndex === 0 && (frame.width !== width || frame.height !== height)) {
            throw new Error(
              `Clip ${entry.videoPath} has dimensions ${frame.width}x${frame.height}; expected ${width}x${height}.`,
            )
          }

          if (position === 0) {
            await writeToEncoder(frame.data)
            return
          }
          if (!entry.repairedStart) {
            if (frameIndex > 0) {
              await writeToEncoder(frame.data)
            }
            return
          }
          if (prevForClip === null) {
            throw new Error(`Missing previous clip frame before repaired clip ${entry.videoPath}.`)
          }
          if (frameIndex < CROSSFADE_FRAMES) {
            crossfadeBuffer.push(frame)
            if (crossfadeBuffer.length === CROSSFADE_FRAMES) {
              const blended = crossfadeHead(prevForClip, crossfadeBuffer, CROSSFADE_FRAMES)
              crossfadeBuffer.length = 0
              for (const blendedFrame of blended) {
                await writeToEncoder(blendedFrame.data)
              }
            }
            return
          }
          await writeToEncoder(frame.data)
        },
      })

      if (decoded.framesTotal === 0 || decoded.lastFrame === null) {
        throw new Error(`Cannot stitch empty video clip: ${entry.videoPath}`)
      }
      if (crossfadeBuffer.length > 0 && prevForClip !== null) {
        const blended = crossfadeHead(prevForClip, crossfadeBuffer, CROSSFADE_FRAMES)
        crossfadeBuffer.length = 0
        for (const blendedFrame of blended) {
          await writeToEncoder(blendedFrame.data)
        }
      }
      previousLast = decoded.lastFrame
    }

    encoder.stdin.end()
    const outcome = await exitPromise
    if (outcome.error !== null) {
      throw new Error(`Failed to spawn ffmpeg (${ffmpegPath}) for stitching: ${outcome.error.message}`)
    }
    if (outcome.code !== 0) {
      throw new Error(
        `ffmpeg stitch encode failed for ${outputPath} (exit ${String(outcome.code)}, `
        + `signal ${String(outcome.signal)}): ${stderrTail.trim()}`,
      )
    }
  } catch (err) {
    encoder.stdin.destroy()
    encoder.kill('SIGKILL')
    const outcome = await exitPromise
    const detail = stderrTail.trim()
    if (detail.length > 0 && err instanceof Error && !err.message.includes(detail)) {
      throw new Error(`${err.message} (ffmpeg exit ${String(outcome.code)}: ${detail})`, { cause: err })
    }
    throw err
  }
}
