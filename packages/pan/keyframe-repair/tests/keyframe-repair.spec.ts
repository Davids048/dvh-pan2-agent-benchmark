/**
 * Unit and integration tests for `@pan/keyframe-repair`:
 * ports all 11 relevant behaviors from `test_seam_repair.py` plus verbatim prompt parity,
 * `ImageEditClient` / `resolveImageEditClient`, pure-TS resize, `repair_check` verification,
 * and graceful fallback when the editor is absent or fails.
 */
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import PanRenderService, {
  decodeVideoFrames,
  encodeRgbToPng,
  keyframeMetrics,
  stitchClips,
  type RgbFrame,
} from '@pan/render'
import { afterEach, describe, expect, it } from 'vitest'
import PanKeyframeRepairService, {
  DEGRADED_RATIO,
  editRequestText,
  ImageEditClient,
  ImageEditError,
  REPAIR_CHECK_FALLBACK,
  resizeRgbFrame,
  resolveImageEditClient,
  RESTORE_RATIO,
  type ImageEditor,
  type KeyframeRepairContentPart,
  type KeyframeRepairKimiSession,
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
const servers: Server[] = []

afterEach(async () => {
  await Promise.all(servers.splice(0).map(server => new Promise<void>((resolve) => {
    server.close(() =>{  resolve() })
  })))
  await Promise.all(roots.splice(0).map(root => root.fiber.dispose()))
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true })
  }
})

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'pan-keyframe-repair-test-'))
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

function makeRenderContext(): { root: Context; ffmpeg: DvFfmpeg; render: PanRenderService } {
  const root = new Context()
  roots.push(root)
  const ffmpeg = new DvFfmpeg(root, {
    ffmpegPath: FFMPEG_PATH,
    ffprobePath: FFPROBE_PATH,
    outputLimitBytes: 1_048_576,
  })
  new DvFastvideoGeneration(root, {
    baseUrl: 'http://fastvideo.invalid',
    modelFacts: PAN2_FACTS,
  })
  const render = new PanRenderService(root)
  return { root, ffmpeg, render }
}

async function makePngBytes(ffmpeg: DvFfmpeg, value = 120, width = 48, height = 32): Promise<Buffer> {
  return await encodeRgbToPng(ffmpeg, solidFrame(width, height, value, value, value))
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

async function readBody(req: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = []
  for await (const rawChunk of req) {
    const chunk: unknown = rawChunk
    if (typeof chunk === 'string') {
      chunks.push(Buffer.from(chunk))
    } else if (Buffer.isBuffer(chunk)) {
      chunks.push(chunk)
    } else if (chunk instanceof Uint8Array) {
      chunks.push(Buffer.from(chunk))
    }
  }
  return Buffer.concat(chunks).toString('utf8')
}

async function startEditServer(options: {
  healthy?: boolean
  responsePng: Buffer
  onEdit?: (payload: Record<string, unknown>) => void
}): Promise<{ url: string; state: { healthy: boolean } }> {
  const state = { healthy: options.healthy ?? true }
  const server = createServer((req: IncomingMessage, res: ServerResponse) => {
    void (async () => {
      if (req.method === 'GET' && req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ status: state.healthy ? 'ok' : 'loading' }))
        return
      }
      if (req.method === 'POST' && req.url === '/edit') {
        const payload = JSON.parse(await readBody(req)) as Record<string, unknown>
        options.onEdit?.(payload)
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({
          image: options.responsePng.toString('base64'),
          seen: Array.isArray(payload.images) ? payload.images.length : 0,
          prompt: payload.prompt,
        }))
        return
      }
      res.writeHead(404)
      res.end()
    })()
  })
  servers.push(server)
  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', () =>{  resolve() }) })
  const address = server.address() as AddressInfo
  return { url: `http://127.0.0.1:${address.port}`, state }
}

async function getClosedPortUrl(): Promise<string> {
  const server = createServer()
  await new Promise<void>((resolve) => { server.listen(0, '127.0.0.1', () =>{  resolve() }) })
  const port = (server.address() as AddressInfo).port
  await new Promise<void>((resolve) => { server.close(() =>{  resolve() }) })
  return `http://127.0.0.1:${port}`
}

interface RecordedAskJsonCall {
  kind: string
  system: string
  parts: KeyframeRepairContentPart[]
  meta: Record<string, unknown>
  signal?: AbortSignal
}

function makeMockSession(reply: Record<string, unknown> | (() => Promise<Record<string, unknown>>)): {
  session: KeyframeRepairKimiSession
  calls: RecordedAskJsonCall[]
} {
  const calls: RecordedAskJsonCall[] = []
  const session: KeyframeRepairKimiSession = {
    async askJson(params) {
      calls.push(params)
      return typeof reply === 'function' ? await reply() : reply
    },
  }
  return { session, calls }
}

describe('verbatim prompt and threshold parity', () => {
  it('re-exports RESTORE_RATIO and DEGRADED_RATIO and matches verbatim REPAIR_CHECK_FALLBACK and editRequestText', () => {
    expect(RESTORE_RATIO).toBe(1.8)
    expect(DEGRADED_RATIO).toBe(2.5)

    // Byte-for-byte parity with rollout_director.py:57-61
    expect(REPAIR_CHECK_FALLBACK).toBe(
      'You compare an original video frame with a repaired version of it, and the first image of the video for reference. '
      + 'Reply with JSON only: {"accept": true or false, "preserves_content": true or false, "fixed": true or false, '
      + '"problems": ["what is wrong with the repair"]}. Accept only if the repair fixes what was asked and every object, person '
      + 'and fixture, and the framing, are as in the original.',
    )

    // Byte-for-byte parity with keyframes.py:55-61 (including leading/trailing whitespace trim)
    expect(editRequestText('  Remove the motion blur.  ')).toBe(
      'Image 1 is a video frame to repair. Image 2 shows how the same scene looked at the start of the video. '
      + 'Remove the motion blur. Change nothing about what the scene contains, where anything is or how it is lit '
      + 'beyond what the repair needs, and keep every object, person and fixture exactly as image 1 has it. Keep the '
      + 'framing and the camera viewpoint of image 1.',
    )
  })
})

describe('ImageEditClient and resolveImageEditClient (ported from test_seam_repair.py)', () => {
  it('sends frames and an instruction and returns the edited PNG', async () => {
    const { ffmpeg, render } = makeRenderContext()
    const dir = makeTempDir()
    const editedFixture = await makePngBytes(ffmpeg, 200)
    const received: Record<string, unknown>[] = []
    const { url, state } = await startEditServer({
      responsePng: editedFixture,
      onEdit: (payload) => { received.push(payload) },
    })

    const client = new ImageEditClient(`${url}/`)
    expect(client.baseUrl).toBe(url)
    expect(await client.healthy()).toBe(true)

    const img1 = await makePngBytes(ffmpeg, 10)
    const img2 = await makePngBytes(ffmpeg, 20)
    const edited = await client.edit([img1, img2], 'sharpen')

    const outPath = join(dir, 'edited.png')
    writeFileSync(outPath, edited)
    const decoded = await render.decodeImageFile(outPath)
    expect(decoded.width).toBe(48)
    expect(decoded.height).toBe(32)
    expect(decoded.data[0]).toBe(200)

    expect(received).toHaveLength(1)
    expect(received[0]).toMatchObject({
      prompt: 'sharpen',
      steps: 40,
      seed: 0,
    })
    expect(received[0]!.images).toEqual([img1.toString('base64'), img2.toString('base64')])

    // Custom steps and seed override defaults.
    await client.edit([img1], 'denoise', { steps: 12, seed: 7 })
    expect(received[1]).toMatchObject({ prompt: 'denoise', steps: 12, seed: 7 })

    // Server reporting non-"ok" status is unhealthy.
    state.healthy = false
    expect(await client.healthy()).toBe(false)
  })

  it('treats a down service as unhealthy and rejects edit() with ImageEditError', async () => {
    const { ffmpeg } = makeRenderContext()
    const downUrl = await getClosedPortUrl()
    const client = new ImageEditClient(downUrl, { timeoutMs: 2_000 })

    expect(await client.healthy()).toBe(false)
    await expect(client.edit([await makePngBytes(ffmpeg)], 'x')).rejects.toBeInstanceOf(ImageEditError)
  })

  it('rejects with ImageEditError on HTTP error, missing image field, invalid JSON, or aborted signal', async () => {
    const sample = Buffer.from('png-bytes')

    const httpErrClient = new ImageEditClient('http://edit.invalid', {
      fetchImpl: async () => new Response('bad request', { status: 400 }),
    })
    expect(await httpErrClient.healthy()).toBe(false)
    await expect(httpErrClient.edit([sample], 'fix')).rejects.toThrow(ImageEditError)

    const missingImgClient = new ImageEditClient('http://edit.invalid', {
      fetchImpl: async () => Response.json({ status: 'ok', image: '' }),
    })
    await expect(missingImgClient.edit([sample], 'fix')).rejects.toThrow('returned no image')

    const badJsonClient = new ImageEditClient('http://edit.invalid', {
      fetchImpl: async () => new Response('not-json', { status: 200 }),
    })
    expect(await badJsonClient.healthy()).toBe(false)
    await expect(badJsonClient.edit([sample], 'fix')).rejects.toBeInstanceOf(ImageEditError)

    const controller = new AbortController()
    controller.abort(new Error('cancelled'))
    const abortClient = new ImageEditClient('http://edit.invalid', {
      fetchImpl: async (_input, init) => {
        if (init?.signal?.aborted) throw init.signal.reason
        return Response.json({ image: sample.toString('base64') })
      },
    })
    await expect(abortClient.edit([sample], 'fix', { signal: controller.signal })).rejects.toBeInstanceOf(ImageEditError)
  })

  it('resolves a live client from endpoint.json or baseUrl and returns null when missing, malformed, or down', async () => {
    const { ffmpeg } = makeRenderContext()
    const dir = makeTempDir()
    const { url } = await startEditServer({ responsePng: await makePngBytes(ffmpeg, 200) })
    const downUrl = await getClosedPortUrl()

    const readyFile = join(dir, 'endpoint.json')
    writeFileSync(readyFile, JSON.stringify({ url }))
    const downFile = join(dir, 'down.json')
    writeFileSync(downFile, JSON.stringify({ url: downUrl }))
    const brokenFile = join(dir, 'broken.json')
    writeFileSync(brokenFile, '{not valid json')

    expect(await resolveImageEditClient(readyFile)).not.toBeNull()
    expect(await resolveImageEditClient(downFile)).toBeNull()
    expect(await resolveImageEditClient(brokenFile)).toBeNull()
    expect(await resolveImageEditClient(join(dir, 'none.json'))).toBeNull()
    expect(await resolveImageEditClient(null)).toBeNull()
    expect(await resolveImageEditClient(null, url)).not.toBeNull()
    expect(await resolveImageEditClient(null, downUrl)).toBeNull()
  })
})

describe('resizeRgbFrame pure-TS bilinear resize', () => {
  it('returns the original frame unchanged when dimensions match and resizes mismatched frames cleanly', () => {
    const original = solidFrame(48, 32, 9, 9, 9)
    expect(resizeRgbFrame(original, 48, 32)).toBe(original)

    const oversized = solidFrame(64, 40, 9, 128, 240)
    const resized = resizeRgbFrame(oversized, 48, 32)
    expect(resized.width).toBe(48)
    expect(resized.height).toBe(32)
    expect(resized.data.length).toBe(48 * 32 * 3)
    expect(resized.data[0]).toBe(9)
    expect(resized.data[1]).toBe(128)
    expect(resized.data[2]).toBe(240)

    expect(() => resizeRgbFrame(original, 0, 32)).toThrow(RangeError)
  })
})

describe('PanKeyframeRepairService (ported seam & restoration repair tests)', () => {
  it('repairs a broken-seam keyframe, saves artifacts, verifies with repair_check, and preserves 2*FRAMES on stitch', async () => {
    const { root, ffmpeg } = makeRenderContext()
    const dir = makeTempDir()
    const startPath = join(dir, 'start.png')
    const firstPath = join(dir, 'first.png')
    const segDir = join(dir, 'segments', 'seg02')

    const startPng = await makePngBytes(ffmpeg, 80, 48, 32)
    const firstPng = await makePngBytes(ffmpeg, 90, 48, 32)
    const repairedPng = await makePngBytes(ffmpeg, 33, 48, 32)
    writeFileSync(startPath, startPng)
    writeFileSync(firstPath, firstPng)

    const editorCalls: Array<{ imageCount: number; prompt: string }> = []
    const editor: ImageEditor = {
      async edit(images, prompt) {
        editorCalls.push({ imageCount: images.length, prompt })
        return repairedPng
      },
    }

    const service = new PanKeyframeRepairService(root, {}, { editorResolver: () => editor })
    const { session, calls } = makeMockSession({
      accept: true,
      preserves_content: true,
      fixed: true,
      problems: [],
    })

    const result = await service.repairKeyframe(session, {
      startImagePath: startPath,
      firstImagePath: firstPath,
      instruction: 'Remove the motion blur.',
      segDir,
      attempt: 2,
    })

    const expectedRepairedPath = join(segDir, 'repair2', 'repaired.png')
    expect(result.framePath).toBe(expectedRepairedPath)
    expect(result.info.used).toBe(true)
    expect(result.info.error).toBeNull()
    expect(result.info.instruction).toBe('Remove the motion blur.')
    expect(result.info.seconds).toBeGreaterThanOrEqual(0)
    expect(result.info.metrics?.before.sharpness).toBeGreaterThanOrEqual(0)
    expect(result.info.metrics?.after.sharpness).toBeGreaterThanOrEqual(0)
    expect(result.info.check).toEqual({
      accept: true,
      preserves_content: true,
      fixed: true,
      problems: [],
    })
    expect(existsSync(expectedRepairedPath)).toBe(true)
    expect(existsSync(join(segDir, 'repair2', 'original.png'))).toBe(true)

    // Editor received [startBytes, firstBytes] and verbatim editRequestText wrapper.
    expect(editorCalls).toHaveLength(1)
    expect(editorCalls[0]!.imageCount).toBe(2)
    expect(editorCalls[0]!.prompt).toContain('Image 1 is a video frame to repair')
    expect(editorCalls[0]!.prompt).toBe(editRequestText('Remove the motion blur.'))

    // Session received exact repair_check call with 7 parts and data:image/jpeg;base64,... URLs.
    expect(calls).toHaveLength(1)
    expect(calls[0]!.kind).toBe('repair_check')
    expect(calls[0]!.system).toBe(REPAIR_CHECK_FALLBACK)
    expect(calls[0]!.meta).toEqual({})
    expect(calls[0]!.parts).toEqual([
      { type: 'text', text: 'Image 1, the original frame:' },
      { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${startPng.toString('base64')}` } },
      { type: 'text', text: 'Image 2, the repaired frame:' },
      { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${repairedPng.toString('base64')}` } },
      { type: 'text', text: 'Image 3, the first image of the video:' },
      { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${firstPng.toString('base64')}` } },
      { type: 'text', text: 'The repair that was asked for:\nRemove the motion blur.' },
    ])

    // Stitching a clip that started from a repaired keyframe keeps all 2 * FRAMES frames (crossfade, no dropped frame).
    const framesPerClip = 9
    const clip1 = join(dir, 'c1.mp4')
    const clip2 = join(dir, 'c2.mp4')
    const stitched = join(dir, 'final_repaired.mp4')
    await writeSyntheticMp4(ffmpeg, Array.from({ length: framesPerClip }, () => solidFrame(48, 32, 40, 40, 40)), clip1, 8)
    await writeSyntheticMp4(ffmpeg, Array.from({ length: framesPerClip }, () => solidFrame(48, 32, 200, 200, 200)), clip2, 8)
    await stitchClips(ffmpeg, [
      { videoPath: clip1, repairedStart: false },
      { videoPath: clip2, repairedStart: result.info.used },
    ], stitched, 8)
    expect((await decodeVideoFrames(ffmpeg, stitched)).length).toBe(2 * framesPerClip)
  })

  it('resizes a dimension-mismatched edited image back to the original size and overwrites repaired.png', async () => {
    const { root, ffmpeg, render } = makeRenderContext()
    const dir = makeTempDir()
    const startPath = join(dir, 'start.png')
    const firstPath = join(dir, 'first.png')
    const segDir = join(dir, 'segments', 'seg02')

    writeFileSync(startPath, await makePngBytes(ffmpeg, 50, 48, 32))
    writeFileSync(firstPath, await makePngBytes(ffmpeg, 60, 48, 32))
    const oversizedPng = await makePngBytes(ffmpeg, 9, 64, 40)

    const service = new PanKeyframeRepairService(root, {}, {
      editorResolver: () => ({ async edit() { return oversizedPng } }),
    })
    const { session, calls } = makeMockSession({ accept: true, preserves_content: true })

    const result = await service.repairKeyframe(session, {
      startImagePath: startPath,
      firstImagePath: firstPath,
      instruction: 'sharpen',
      segDir,
      attempt: 1,
      repairCheckPrompt: 'Custom repair check prompt.',
    })

    expect(result.info.used).toBe(true)
    const decoded = await render.decodeImageFile(result.framePath)
    expect(decoded.width).toBe(48)
    expect(decoded.height).toBe(32)
    expect(decoded.data[0]).toBe(9)

    // Custom repairCheckPrompt was forwarded, and Image 2 sent to repair_check matches the overwritten resized PNG.
    expect(calls[0]!.system).toBe('Custom repair check prompt.')
    const diskBytes = readFileSync(result.framePath)
    expect(calls[0]!.parts[3]).toEqual({
      type: 'image_url',
      image_url: { url: `data:image/jpeg;base64,${diskBytes.toString('base64')}` },
    })
  })

  it('rejects a repair K3 does not trust (accept=false or preserves_content=false), keeps original frame, and drops duplicate seam frame on stitch', async () => {
    const { root, ffmpeg } = makeRenderContext()
    const dir = makeTempDir()
    const startPath = join(dir, 'start.png')
    const firstPath = join(dir, 'first.png')
    const segDir = join(dir, 'segments', 'seg02')
    writeFileSync(startPath, await makePngBytes(ffmpeg, 80))
    writeFileSync(firstPath, await makePngBytes(ffmpeg, 90))
    const editedPng = await makePngBytes(ffmpeg, 33)

    const service = new PanKeyframeRepairService(root, {}, {
      editorResolver: () => ({ async edit() { return editedPng } }),
    })

    // Case 1: accept === false
    const rejected = await service.repairKeyframe(
      makeMockSession({ accept: false, preserves_content: false, fixed: false, problems: ['altered mug'] }).session,
      { startImagePath: startPath, firstImagePath: firstPath, instruction: 'fix blur', segDir, attempt: 1 },
    )
    expect(rejected.info.used).toBe(false)
    expect(rejected.framePath).toBe(startPath)
    expect(rejected.info.error).toBeNull()

    // Case 2: accept === true but preserves_content === false
    const altered = await service.repairKeyframe(
      makeMockSession({ accept: true, preserves_content: false, fixed: true, problems: ['added chair'] }).session,
      { startImagePath: startPath, firstImagePath: firstPath, instruction: 'fix blur', segDir, attempt: 2 },
    )
    expect(altered.info.used).toBe(false)
    expect(altered.framePath).toBe(startPath)

    // Case 3: accept === true and preserves_content omitted (undefined !== false) -> accepted
    const omittedPreserves = await service.repairKeyframe(
      makeMockSession({ accept: true }).session,
      { startImagePath: startPath, firstImagePath: firstPath, instruction: 'fix blur', segDir, attempt: 3 },
    )
    expect(omittedPreserves.info.used).toBe(true)
    expect(omittedPreserves.framePath).toBe(join(segDir, 'repair3', 'repaired.png'))

    // Stitching without a repaired keyframe drops the duplicate boundary frame -> 2 * FRAMES - 1 frames.
    const framesPerClip = 9
    const clip1 = join(dir, 'c1.mp4')
    const clip2 = join(dir, 'c2.mp4')
    const stitched = join(dir, 'final_unrepaired.mp4')
    await writeSyntheticMp4(ffmpeg, Array.from({ length: framesPerClip }, () => solidFrame(48, 32, 40, 40, 40)), clip1, 8)
    await writeSyntheticMp4(ffmpeg, Array.from({ length: framesPerClip }, () => solidFrame(48, 32, 200, 200, 200)), clip2, 8)
    await stitchClips(ffmpeg, [
      { videoPath: clip1, repairedStart: false },
      { videoPath: clip2, repairedStart: rejected.info.used },
    ], stitched, 8)
    expect((await decodeVideoFrames(ffmpeg, stitched)).length).toBe(2 * framesPerClip - 1)
  })

  it('skips cleanly without throwing when no image editor is available', async () => {
    const { root, ffmpeg } = makeRenderContext()
    const dir = makeTempDir()
    const startPath = join(dir, 'start.png')
    const firstPath = join(dir, 'first.png')
    const segDir = join(dir, 'segments', 'seg02')
    writeFileSync(startPath, await makePngBytes(ffmpeg, 80))
    writeFileSync(firstPath, await makePngBytes(ffmpeg, 90))

    // Neither endpointFile nor baseUrl configured -> resolves to null.
    const service = new PanKeyframeRepairService(root, { endpointFile: null, baseUrl: null })
    const { session, calls } = makeMockSession({ accept: true })

    const result = await service.repairKeyframe(session, {
      startImagePath: startPath,
      firstImagePath: firstPath,
      instruction: 'Remove the motion blur.',
      segDir,
      attempt: 2,
    })

    expect(result.framePath).toBe(startPath)
    expect(result.info).toEqual({
      instruction: 'Remove the motion blur.',
      used: false,
      error: 'no image editor is available',
    })
    expect(calls).toHaveLength(0)
    expect(existsSync(join(segDir, 'repair2'))).toBe(false)
  })

  it('restores a keyframe whose detail_ratio >= RESTORE_RATIO and detects DEGRADED_RATIO >= 2.5', async () => {
    const { root, ffmpeg } = makeRenderContext()
    const dir = makeTempDir()

    // Reference: gentle contrast checkerboard (delta 10 -> sharpness 1600).
    // Noisy start: delta 15 -> sharpness 3600 -> detail_ratio = 2.25 (>= RESTORE_RATIO 1.8, < DEGRADED_RATIO 2.5).
    // Severely degraded: delta 20 -> sharpness 6400 -> detail_ratio = 4.0 (>= DEGRADED_RATIO 2.5).
    // Restored: delta 10 -> sharpness 1600 -> detail_ratio = 1.0.
    const refFrame = checkerboardFrame(48, 32, 2, 100, 110)
    const noisyStart = checkerboardFrame(48, 32, 2, 100, 115)
    const degradedEnd = checkerboardFrame(48, 32, 2, 100, 120)

    expect(keyframeMetrics(degradedEnd, refFrame).detail_ratio).toBeGreaterThanOrEqual(DEGRADED_RATIO)
    const startMetrics = keyframeMetrics(noisyStart, refFrame)
    expect(startMetrics.detail_ratio).toBeGreaterThanOrEqual(RESTORE_RATIO)

    const firstPath = join(dir, 'first.png')
    const startPath = join(dir, 'noisy_start.png')
    const segDir = join(dir, 'segments', 'seg02')
    writeFileSync(firstPath, await encodeRgbToPng(ffmpeg, refFrame))
    writeFileSync(startPath, await encodeRgbToPng(ffmpeg, noisyStart))
    const restoredPng = await encodeRgbToPng(ffmpeg, refFrame)

    const { url } = await startEditServer({ responsePng: restoredPng })
    const service = new PanKeyframeRepairService(root, { baseUrl: url })
    const { session } = makeMockSession({ accept: true, preserves_content: true, fixed: true, problems: [] })

    const restoreInstruction = 'Restore this video frame. Remove noise and warped texture to match image 2.'
    const result = await service.repairKeyframe(session, {
      startImagePath: startPath,
      firstImagePath: firstPath,
      instruction: restoreInstruction,
      segDir,
      attempt: 1,
    })

    expect(result.info.used).toBe(true)
    expect(result.framePath).toBe(join(segDir, 'repair1', 'repaired.png'))
    expect(result.info.instruction.startsWith('Restore this video frame.')).toBe(true)
    expect(result.info.metrics?.before.detail_ratio).toBeGreaterThanOrEqual(RESTORE_RATIO)
    expect(result.info.metrics?.after.detail_ratio).toBeLessThan(RESTORE_RATIO)
  })

  it('catches editor or verification errors into info.error and falls back to the original keyframe', async () => {
    const { root, ffmpeg } = makeRenderContext()
    const dir = makeTempDir()
    const startPath = join(dir, 'start.png')
    const firstPath = join(dir, 'first.png')
    const segDir = join(dir, 'segments', 'seg02')
    writeFileSync(startPath, await makePngBytes(ffmpeg, 80))
    writeFileSync(firstPath, await makePngBytes(ffmpeg, 90))

    // Editor throws ImageEditError
    const failingEditorService = new PanKeyframeRepairService(root, {}, {
      editorResolver: () => ({
        async edit() {
          throw new ImageEditError('GPU OOM')
        },
      }),
    })
    const { session, calls } = makeMockSession({ accept: true })

    const editErrResult = await failingEditorService.repairKeyframe(session, {
      startImagePath: startPath,
      firstImagePath: firstPath,
      instruction: 'Remove noise.',
      segDir,
      attempt: 1,
    })

    expect(editErrResult.framePath).toBe(startPath)
    expect(editErrResult.info.used).toBe(false)
    expect(editErrResult.info.error).toBe('ImageEditError: GPU OOM')
    expect(calls).toHaveLength(0)

    // Verification session throws (mounted on a fresh Cordis context)
    const { root: root2 } = makeRenderContext()
    const editedPng = await makePngBytes(ffmpeg, 33)
    const okEditorService = new PanKeyframeRepairService(root2, {}, {
      editorResolver: () => ({ async edit() { return editedPng } }),
    })
    const failingSession = makeMockSession(async () => {
      throw new Error('Kimi returned no usable JSON')
    }).session

    const checkErrResult = await okEditorService.repairKeyframe(failingSession, {
      startImagePath: startPath,
      firstImagePath: firstPath,
      instruction: 'Remove noise.',
      segDir,
      attempt: 2,
    })

    expect(checkErrResult.framePath).toBe(startPath)
    expect(checkErrResult.info.used).toBe(false)
    expect(checkErrResult.info.error).toBe('Error: Kimi returned no usable JSON')
  })

  it('mounts cleanly via Cordis ctx.plugin() with panRender injection and is absent when disabled', async () => {
    const { root } = makeRenderContext()
    expect(root.get('panKeyframeRepair')).toBeUndefined()

    const fork = root.plugin(PanKeyframeRepairService, {
      endpointFile: null,
      baseUrl: null,
      steps: 20,
      seed: 42,
    })
    await fork.await()

    const mounted = root.get('panKeyframeRepair')
    expect(mounted).toBeInstanceOf(PanKeyframeRepairService)
    await fork.dispose()
    expect(root.get('panKeyframeRepair')).toBeUndefined()

    // Also verifies Schemastery default config hydration when config is omitted/empty.
    const defaultFork = root.plugin(PanKeyframeRepairService, {})
    await defaultFork.await()
    expect(root.get('panKeyframeRepair')).toBeInstanceOf(PanKeyframeRepairService)
    await defaultFork.dispose()
  })
})
