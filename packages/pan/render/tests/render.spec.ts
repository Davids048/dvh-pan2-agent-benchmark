/** Pure TypeScript frame math, @dv/ffmpeg media helpers, and PanRenderService tests. */
import { mkdtempSync, existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import { afterEach, describe, expect, it } from 'vitest'
import PanRenderService, {
  colourDistance,
  crossfadeHead,
  DEGRADED_RATIO,
  decodeImageFile,
  decodeVideoFrames,
  decodeVideoHeadFrames,
  decodeVideoTailFrames,
  encodeRgbToJpeg,
  encodeRgbToPng,
  extractAttemptSlices,
  graySmall,
  keyframeMetrics,
  RESTORE_RATIO,
  roundHalfToEven,
  sampleIndices,
  sharpness,
  stitchClips,
  type RgbFrame,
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
  const dir = mkdtempSync(join(tmpdir(), 'pan-render-test-'))
  tempDirs.push(dir)
  return dir
}

function solidFrame(width: number, height: number, r: number, g: number, b: number): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  for (let i = 0; i < data.length; i += 3) {
    data[i] = r
    data[i + 1] = g
    data[i + 2] = b
  }
  return { width, height, data }
}

function checkerboardFrame(width: number, height: number, cell: number, low: number, high: number): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const val = ((Math.floor(x / cell) + Math.floor(y / cell)) & 1) === 0 ? low : high
      const idx = (y * width + x) * 3
      data[idx] = val
      data[idx + 1] = val
      data[idx + 2] = val
    }
  }
  return { width, height, data }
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
  const combined = Buffer.concat(frames.map(f => Buffer.from(f.data.buffer, f.data.byteOffset, f.data.byteLength)))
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

function makeFfmpegService(): DvFfmpeg {
  const root = new Context()
  roots.push(root)
  return new DvFfmpeg(root, {
    ffmpegPath: FFMPEG_PATH,
    ffprobePath: FFPROBE_PATH,
    outputLimitBytes: 1_048_576,
  })
}

describe('frame-math pure TypeScript parity', () => {
  it('exports exact keyframe quality ratio constants', () => {
    expect(RESTORE_RATIO).toBe(1.8)
    expect(DEGRADED_RATIO).toBe(2.5)
  })

  it('computes graySmall block averages over truncated multiples of factor', () => {
    // 19x13 with factor 8 -> floor(19/8)=2, floor(13/8)=1; right 3 cols & bottom 5 rows truncated.
    const width = 19
    const height = 13
    const data = new Uint8Array(width * height * 3)
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 3
        if (x < 8 && y < 8) {
          data[idx] = 30
          data[idx + 1] = 60
          data[idx + 2] = 90 // mean = 60
        } else if (x < 16 && y < 8) {
          data[idx] = 120
          data[idx + 1] = 120
          data[idx + 2] = 120 // mean = 120
        } else {
          // Truncated border pixels should not affect output.
          data[idx] = 255
          data[idx + 1] = 255
          data[idx + 2] = 255
        }
      }
    }
    const small = graySmall({ width, height, data }, 8)
    expect(small.width).toBe(2)
    expect(small.height).toBe(1)
    expect(small.data[0]).toBeCloseTo(60, 4)
    expect(small.data[1]).toBeCloseTo(120, 4)
  })

  it('computes Laplacian sharpness variance and keyframeMetrics detail_ratio accurately', () => {
    const flat = solidFrame(32, 32, 100, 100, 100)
    expect(sharpness(flat)).toBe(0)

    // 2x2 cell checkerboard -> 1x1 alternating pixels after graySmall(frame, 2):
    // interior Laplacian alternates +4*(high-low) and -4*(high-low), so variance = (4*(high-low))^2.
    const lowContrast = checkerboardFrame(32, 32, 2, 100, 110) // delta = 10 -> lap = +/-40 -> var = 1600
    const highContrast = checkerboardFrame(32, 32, 2, 100, 120) // delta = 20 -> lap = +/-80 -> var = 6400
    expect(sharpness(lowContrast)).toBeCloseTo(1600, 3)
    expect(sharpness(highContrast)).toBeCloseTo(6400, 3)

    const metrics = keyframeMetrics(highContrast, lowContrast)
    expect(metrics.sharpness).toBe(6400)
    expect(metrics.detail_ratio).toBe(4)

    // Flat reference (sharpness <= 1e-6) falls back to detail_ratio = 1.0.
    const flatRef = keyframeMetrics(highContrast, flat)
    expect(flatRef.detail_ratio).toBe(1.0)
  })

  it('computes stride-4 colourDistance (mean gap + std gap, rounded to 2 decimals)', () => {
    const a = solidFrame(32, 32, 10, 20, 30)
    const b = solidFrame(32, 32, 40, 50, 60)
    expect(colourDistance(a, a)).toBe(0)
    expect(colourDistance(a, b)).toBe(30)

    // Frame with half pixels at 0 and half pixels at 100 on stride-4 grid: mean=50, std=50.
    // Solid frame at 50: mean=50, std=0 -> meanGap=0, stdGap=50 -> total 50.
    const split = solidFrame(16, 16, 0, 0, 0)
    for (let y = 0; y < 16; y++) {
      for (let x = 8; x < 16; x++) {
        const idx = (y * 16 + x) * 3
        split.data[idx] = 100
        split.data[idx + 1] = 100
        split.data[idx + 2] = 100
      }
    }
    const mid = solidFrame(16, 16, 50, 50, 50)
    expect(colourDistance(split, mid)).toBe(50)
  })

  it('crossfadeHead blends leading frames linearly with alpha = (i + 1) / (frames + 1)', () => {
    const prev = solidFrame(4, 4, 0, 0, 0)
    const clip = Array.from({ length: 8 }, () => solidFrame(4, 4, 210, 140, 70))
    const blended = crossfadeHead(prev, clip, 6)

    expect(blended).toHaveLength(8)
    for (let i = 0; i < 6; i++) {
      const alpha = (i + 1) / 7
      expect(blended[i]!.data[0]).toBe(Math.trunc(Math.fround(210 * alpha)))
      expect(blended[i]!.data[1]).toBe(Math.trunc(Math.fround(140 * alpha)))
      expect(blended[i]!.data[2]).toBe(Math.trunc(Math.fround(70 * alpha)))
    }
    // Frames past the crossfade window remain untouched.
    expect(blended[6]!.data[0]).toBe(210)
    expect(blended[7]!.data[0]).toBe(210)
  })

  it('sampleIndices spreads frames evenly using Python round-half-to-even (banker rounding) across edge cases', () => {
    expect(sampleIndices(0, 8)).toEqual([])
    expect(sampleIndices(10, 0)).toEqual([])
    expect(sampleIndices(10, 1)).toEqual([9])
    expect(sampleIndices(3, 8)).toEqual([0, 1, 2])
    expect(sampleIndices(10, 4)).toEqual([0, 3, 6, 9])

    // Banker's rounding tie-breaks (.5 -> nearest even integer) matching Python's video_utils.sample_indices
    expect(roundHalfToEven(0.5)).toBe(0)
    expect(roundHalfToEven(1.5)).toBe(2)
    expect(roundHalfToEven(2.5)).toBe(2)
    expect(roundHalfToEven(4.5)).toBe(4)
    expect(sampleIndices(10, 9)).toEqual([0, 1, 2, 3, 4, 6, 7, 8, 9])
    expect(sampleIndices(6, 5)).toEqual([0, 1, 2, 4, 5])
    expect(sampleIndices(4, 3)).toEqual([0, 2, 3])
    expect(sampleIndices(481, 8)).toEqual([0, 69, 137, 206, 274, 343, 411, 480])

    const eightOf193 = sampleIndices(193, 8)
    expect(eightOf193).toHaveLength(8)
    expect(eightOf193[0]).toBe(0)
    expect(eightOf193[7]).toBe(192)
  })
})

describe('media encoding/decoding and PanRenderService', () => {
  it('round-trips RGB frames through lossless PNG and encodes valid JPEG via @dv/ffmpeg', async () => {
    const ffmpeg = makeFfmpegService()
    const dir = makeTempDir()
    const frame = checkerboardFrame(16, 12, 4, 32, 224)

    const pngBytes = await encodeRgbToPng(ffmpeg, frame)
    expect(pngBytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(true)
    const pngPath = join(dir, 'check.png')
    writeFileSync(pngPath, pngBytes)

    const decoded = await decodeImageFile(ffmpeg, pngPath)
    expect(decoded.width).toBe(16)
    expect(decoded.height).toBe(12)
    expect(Buffer.from(decoded.data).equals(Buffer.from(frame.data))).toBe(true)

    const jpegBytes = await encodeRgbToJpeg(ffmpeg, frame, 88)
    expect(jpegBytes[0]).toBe(0xff)
    expect(jpegBytes[1]).toBe(0xd8)
  })

  it('calls client.model() once, sends baseSeed + seedOffset and stateless i2v ref, and extracts frames + last_frame.png', async () => {
    const dir = makeTempDir()
    const ffmpeg = makeFfmpegService()

    // Prepare a real 9-frame 48x32 synthetic MP4 that the mocked FastVideo server will return.
    const mp4Path = join(dir, 'mock_out.mp4')
    const synthFrames = Array.from({ length: 9 }, (_, i) => solidFrame(48, 32, 20 + i * 25, 80, 160))
    await writeSyntheticMp4(ffmpeg, synthFrames, mp4Path, 24)
    const mp4Bytes = readFileSync(mp4Path)

    // Prepare start images: one PNG and one JPEG.
    const startPngPath = join(dir, 'start.png')
    writeFileSync(startPngPath, await encodeRgbToPng(ffmpeg, solidFrame(48, 32, 50, 100, 150)))
    const startJpgPath = join(dir, 'start.jpg')
    writeFileSync(startJpgPath, await encodeRgbToJpeg(ffmpeg, solidFrame(48, 32, 50, 100, 150)))

    let modelInfoCalls = 0
    const segmentBodies: Record<string, unknown>[] = []

    const root = new Context()
    roots.push(root)
    new DvFfmpeg(root, { ffmpegPath: FFMPEG_PATH, ffprobePath: FFPROBE_PATH, outputLimitBytes: 1_048_576 })
    new DvFastvideoGeneration(root, {
      baseUrl: 'http://fastvideo.invalid',
      modelFacts: PAN2_FACTS,
      fps: 24,
      baseSeed: 1000,
      numInferenceSteps: 8,
      guidanceScale: 1.0,
      negativePromptPath: null,
    }, async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url
      if (url.endsWith('/v1/model_info')) {
        modelInfoCalls++
        return Response.json({ served_model_name: 'fastpan2' })
      }
      const bodyText = typeof init?.body === 'string' ? init.body : '{}'
      segmentBodies.push(JSON.parse(bodyText) as Record<string, unknown>)
      return new Response(mp4Bytes, {
        status: 200,
        headers: { 'content-type': 'video/mp4', 'x-inference-time-s': '12.5' },
      })
    })
    const render = new PanRenderService(root)

    expect(render.fps).toBe(24)
    expect(render.longestSeconds).toBe(20)

    const worldDir = join(dir, 'world')
    const attempt1 = await render.generateAndExtractAttempt({
      captionJson: '{"events":[]}',
      startImagePath: startPngPath,
      attemptDir: join(worldDir, 'renders', 'r01', 'attempt_1'),
      worldDir,
      durationSec: 8,
      numFrames: 193,
      seedOffset: 0,
      examineFrames: 4,
    })
    await render.generateAndExtractAttempt({
      captionJson: '{"events":[]}',
      startImagePath: startJpgPath,
      attemptDir: join(worldDir, 'renders', 'r01', 'attempt_2'),
      worldDir,
      durationSec: 8,
      numFrames: 193,
      seedOffset: 1000,
      examineFrames: 4,
    })
    await render.generateAndExtractAttempt({
      captionJson: '{"events":[]}',
      startImagePath: startPngPath,
      attemptDir: join(worldDir, 'renders', 'r01', 'attempt_3'),
      worldDir,
      durationSec: 8,
      numFrames: 193,
      seedOffset: 2000,
      examineFrames: 4,
    })

    // model() checked once and cached.
    expect(modelInfoCalls).toBe(1)
    expect(segmentBodies).toHaveLength(3)
    expect(segmentBodies.map(b => b.seed)).toEqual([1000, 2000, 3000])

    // Stateless single-reference i2v with magic-byte MIME detection.
    const ref0 = (segmentBodies[0]!.image_reference as Array<{ image_url: string }>)
    const ref1 = (segmentBodies[1]!.image_reference as Array<{ image_url: string }>)
    expect(ref0).toHaveLength(1)
    expect(ref0[0]!.image_url.startsWith('data:image/png;base64,')).toBe(true)
    expect(ref1).toHaveLength(1)
    expect(ref1[0]!.image_url.startsWith('data:image/jpeg;base64,')).toBe(true)
    expect(segmentBodies[0]).toMatchObject({ width: 1248, height: 704, num_frames: 193 })

    // Extracted outputs on disk & bounded standalone slices in memory.
    expect(attempt1.framesTotal).toBe(9)
    expect(attempt1.headFrames).toHaveLength(9)
    expect(attempt1.lastFrame.width).toBe(48)
    expect(attempt1.lastFrame.height).toBe(32)
    expect(attempt1.lastFrame.data.buffer.byteLength).toBe(attempt1.lastFrame.data.byteLength)
    for (const headFrame of attempt1.headFrames) {
      expect(headFrame.data.buffer.byteLength).toBe(headFrame.data.byteLength)
    }
    expect(attempt1.timings).toEqual({ inference_s: 12.5 })
    expect(existsSync(attempt1.videoPath)).toBe(true)
    expect(existsSync(attempt1.lastFramePath)).toBe(true)
    expect(attempt1.sampledFrames).toHaveLength(4)
    expect(attempt1.sampledFrames.map(f => f.relPath)).toEqual([
      'renders/r01/attempt_1/frames/f00_000.0s.jpg',
      'renders/r01/attempt_1/frames/f01_000.1s.jpg',
      'renders/r01/attempt_1/frames/f02_000.2s.jpg',
      'renders/r01/attempt_1/frames/f03_000.3s.jpg',
    ])
    for (const sample of attempt1.sampledFrames) {
      expect(existsSync(join(worldDir, sample.relPath))).toBe(true)
      expect(sample.jpeg[0]).toBe(0xff)
      expect(sample.jpeg[1]).toBe(0xd8)
    }

    const lastDecoded = await render.decodeImageFile(attempt1.lastFramePath)
    expect(lastDecoded.width).toBe(48)
    expect(lastDecoded.height).toBe(32)
  })

  it('stitches non-repaired clips with N + N - 1 frames and repaired clips with N + N crossfaded frames', async () => {
    const ffmpeg = makeFfmpegService()
    const dir = makeTempDir()
    const clip1 = join(dir, 'c1.mp4')
    const clip2 = join(dir, 'c2.mp4')
    const clip3 = join(dir, 'c3.mp4')

    await writeSyntheticMp4(ffmpeg, Array.from({ length: 9 }, () => solidFrame(48, 32, 30, 30, 30)), clip1, 8)
    await writeSyntheticMp4(ffmpeg, Array.from({ length: 9 }, () => solidFrame(48, 32, 220, 220, 220)), clip2, 8)
    await writeSyntheticMp4(ffmpeg, Array.from({ length: 9 }, () => solidFrame(48, 32, 120, 120, 120)), clip3, 8)

    // Non-repaired pair: 9 + 9 - 1 = 17 frames.
    const normalOut = join(dir, 'normal.mp4')
    await stitchClips(ffmpeg, [
      { videoPath: clip1, repairedStart: false },
      { videoPath: clip2, repairedStart: false },
    ], normalOut, 8)
    const normalFrames = await decodeVideoFrames(ffmpeg, normalOut)
    expect(normalFrames).toHaveLength(17)

    // Repaired pair: 9 + 9 = 18 frames, with 6-frame crossfade on frames 9..14.
    const repairedOut = join(dir, 'repaired.mp4')
    await stitchClips(ffmpeg, [
      { videoPath: clip1, repairedStart: false },
      { videoPath: clip2, repairedStart: true },
    ], repairedOut, 8)
    const repairedFrames = await decodeVideoFrames(ffmpeg, repairedOut)
    expect(repairedFrames).toHaveLength(18)

    // Frame 8 (end of clip1) is dark (~30), frame 9..14 rise monotonically toward ~220, frame 15 is ~220.
    const luma = (f: RgbFrame) => f.data[0]!
    expect(luma(repairedFrames[8]!)).toBeLessThan(50)
    expect(luma(repairedFrames[9]!)).toBeGreaterThan(luma(repairedFrames[8]!))
    expect(luma(repairedFrames[11]!)).toBeGreaterThan(luma(repairedFrames[9]!))
    expect(luma(repairedFrames[14]!)).toBeGreaterThan(luma(repairedFrames[11]!))
    expect(luma(repairedFrames[15]!)).toBeGreaterThan(200)

    // Mixed 3-clip stitch (matching Matt's test_stitch_rollout.py): 9 + 9 + 8 = 26 frames.
    const mixedOut = join(dir, 'mixed.mp4')
    const tmpBefore = new Set(readdirSync(tmpdir()))
    await stitchClips(ffmpeg, [
      { videoPath: clip1, repairedStart: false },
      { videoPath: clip2, repairedStart: true },
      { videoPath: clip3, repairedStart: false },
    ], mixedOut, 8)
    const tmpAfter = readdirSync(tmpdir()).filter(name => !tmpBefore.has(name))
    expect(tmpAfter.filter(name => name.includes('pan-render-stitch') || name.includes('stitched.raw'))).toEqual([])
    expect(existsSync(join(dir, 'stitched.raw'))).toBe(false)

    const mixedFrames = await decodeVideoFrames(ffmpeg, mixedOut)
    expect(mixedFrames).toHaveLength(26)
  })

  it('decodes bounded tail/head/attempt slices with standalone Uint8Array buffers and zero raw temp files', async () => {
    const ffmpeg = makeFfmpegService()
    const dir = makeTempDir()
    const videoPath = join(dir, 'ramp.mp4')
    // 20 distinct frames whose red channel ramps from 20 to 210 in steps of 10.
    const synthFrames = Array.from({ length: 20 }, (_, i) => solidFrame(48, 32, 20 + i * 10, 64, 128))
    await writeSyntheticMp4(ffmpeg, synthFrames, videoPath, 24)

    const allFrames = await decodeVideoFrames(ffmpeg, videoPath)
    expect(allFrames).toHaveLength(20)
    for (const frame of allFrames) {
      expect(frame.data.buffer.byteLength).toBe(frame.data.byteLength)
    }

    const tail5 = await decodeVideoTailFrames(ffmpeg, videoPath, 5)
    expect(tail5).toHaveLength(5)
    for (let i = 0; i < 5; i++) {
      const expected = allFrames[15 + i]
      const actual = tail5[i]
      expect(actual).toBeDefined()
      expect(expected).toBeDefined()
      expect(actual!.data.buffer.byteLength).toBe(actual!.data.byteLength)
      expect(Buffer.from(actual!.data).equals(Buffer.from(expected!.data))).toBe(true)
    }

    const head6 = await decodeVideoHeadFrames(ffmpeg, videoPath, 6)
    expect(head6).toHaveLength(6)
    for (let i = 0; i < 6; i++) {
      const expected = allFrames[i]
      const actual = head6[i]
      expect(actual!.data.buffer.byteLength).toBe(actual!.data.byteLength)
      expect(Buffer.from(actual!.data).equals(Buffer.from(expected!.data))).toBe(true)
    }

    const slices = await extractAttemptSlices(ffmpeg, videoPath, 4, 7)
    expect(slices.framesTotal).toBe(20)
    expect(slices.headFrames).toHaveLength(7)
    expect(slices.sampledIndices).toEqual(sampleIndices(20, 4))
    expect(slices.sampledRgbFrames).toHaveLength(4)
    expect(slices.lastFrame.data.buffer.byteLength).toBe(slices.lastFrame.data.byteLength)
    expect(Buffer.from(slices.lastFrame.data).equals(Buffer.from(allFrames[19]!.data))).toBe(true)
    for (const sampled of slices.sampledRgbFrames) {
      expect(sampled.data.buffer.byteLength).toBe(sampled.data.byteLength)
    }
  })

  it('serializes concurrent GPU work via withGpuSlot in strict FIFO order and releases on error', async () => {
    const root = new Context()
    roots.push(root)
    new DvFfmpeg(root, { ffmpegPath: FFMPEG_PATH, ffprobePath: FFPROBE_PATH, outputLimitBytes: 1_048_576 })
    new DvFastvideoGeneration(root, { baseUrl: 'http://fastvideo.invalid', modelFacts: PAN2_FACTS })
    const render = new PanRenderService(root)

    const trace: string[] = []
    let releaseFirst!: () => void
    const firstHold = new Promise<void>((resolve) => { releaseFirst = resolve })

    const p1 = render.withGpuSlot('world-1', async () => {
      trace.push('start-1')
      await firstHold
      trace.push('end-1')
      return 'ok-1'
    })
    const p2 = render.withGpuSlot('world-2', async () => {
      trace.push('start-2')
      throw new Error('boom-2')
    })
    const p3 = render.withGpuSlot('world-3', async () => {
      trace.push('start-3')
      trace.push('end-3')
      return 'ok-3'
    })

    // Give microtasks a tick: only world-1 should have started.
    await Promise.resolve()
    expect(trace).toEqual(['start-1'])

    releaseFirst()
    expect(await p1).toBe('ok-1')
    await expect(p2).rejects.toThrow('boom-2')
    expect(await p3).toBe('ok-3')
    expect(trace).toEqual(['start-1', 'end-1', 'start-2', 'start-3', 'end-3'])
  })
})
