/**
 * Level 1 (byte-identical prompt & wire payload parity) and Level 2 (deterministic
 * multi-action offline replay parity in both `loose` and `strict` modes over the full
 * HTTP `/tool/*` + `PanServerService` + `PanConsistencyCheckService` stack).
 */
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Context } from '@deepseek-ai/cordis'
import WebServer from '@deepseek-ai/dsh-host-webserver'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import PanConsistencyCheckService, {
  applyVerdictGates,
  buildSeamNumericSummary,
  GATE_POLICIES,
  type ConsistencyVerdict,
  type GateMode,
} from '@pan/consistency-check'
import PanKeyframeRepairService, { editRequestText, type ImageEditor } from '@pan/keyframe-repair'
import PanKimiTransportService, {
  decodePng,
  encodeRgbPng,
  JSON_RETRY_PROMPT,
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type ChatContentPart,
  type ImagePackingMode,
  type LlmEndpoint,
} from '@pan/kimi-transport'
import PanPromptWriterService, {
  buildCaptionCorrectionPrompt,
  CAPTION_REFERENCES_RULE,
  CLIP_SECONDS,
  clipSecondsFor,
  framesFor,
  HARD_LIMIT,
  SOFT_LIMIT,
  type TokenCounter,
} from '@pan/prompt-writer'
import PanRenderService, {
  DEGRADED_RATIO,
  RESTORE_RATIO,
  type RgbFrame,
} from '@pan/render'
import PanServerService from '@pan/server'
import {
  NOTE_FOR,
  NOT_RENDERED,
  type AgentView,
  type WorldState,
} from '@pan/world-state'
import PanWorldStateService from '@pan/world-state'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'

const THIS_DIR = fileURLToPath(new URL('.', import.meta.url))
const REPO_ROOT = resolve(THIS_DIR, '../../../..')
const TS_PROMPTS_DIR = resolve(REPO_ROOT, 'packages/pan/prompt-writer/prompts')
const TS_NEGATIVE_PROMPT_PATH = resolve(
  REPO_ROOT,
  'packages/dv/fastvideo-generation-client/assets/pan2_negative_prompt.json',
)
const PY_PROMPTS_DIR = '/mnt/weka/shrd/wm/matt/fastpan-world-gym/dreamverse/src/apps/dreamverse/dreamverse/prompts'

const FFMPEG_PATH = process.env['DV_FFMPEG'] || 'ffmpeg'
const FFPROBE_PATH = process.env['DV_FFPROBE'] || 'ffprobe'
const OPERATOR_TOKEN = 'pan-parity-operator-secret'
const CLIP_FRAME_COUNT = 40
const FRAME_WIDTH = 64
const FRAME_HEIGHT = 48

const FASTPAN2_MODEL_FACTS: ModelFactsConfig = {
  modelId: 'fastpan2',
  frameSizes: { '16:9': { '704p': [1248, 704] } },
  numFramesByDurationSec: Object.fromEntries(
    Array.from({ length: 13 }, (_, idx) => {
      const sec = idx + 8
      return [String(sec), 4 * Math.ceil((sec * 24) / 4) + 1]
    }),
  ),
  maxReferences: 1,
  referenceMediaTypes: { image: { maxCount: 1 } },
}

function sha256(bytes: Buffer): string {
  return createHash('sha256').update(bytes).digest('hex')
}

function makeSmoothFrame(width: number, height: number, phase = 0): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3
      const inPatch = x >= 24 && x < 40 && y >= 16 && y < 32
      const bump = inPatch ? 28 : 0
      data[idx] = Math.min(255, 80 + Math.floor((x / width) * 60) + phase + bump)
      data[idx + 1] = Math.min(255, 100 + Math.floor((y / height) * 50) + bump)
      data[idx + 2] = Math.min(255, 110 + Math.floor(((x + y) / (width + height)) * 40))
    }
  }
  return { width, height, data }
}

function makeDegradedFrame(width: number, height: number): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3
      const high = (((x >> 2) + (y >> 2)) & 1) === 0
      const value = high ? 235 : 20
      data[idx] = value
      data[idx + 1] = value
      data[idx + 2] = value
    }
  }
  return { width, height, data }
}

async function encodeFramesToMp4(ffmpeg: DvFfmpeg, frames: readonly RgbFrame[], dir: string, name: string): Promise<Buffer> {
  const first = frames[0]!
  const rawPath = join(dir, `${name}.raw`)
  const combined = Buffer.allocUnsafe(frames.length * first.width * first.height * 3)
  let offset = 0
  for (const frame of frames) {
    combined.set(frame.data, offset)
    offset += frame.data.byteLength
  }
  await writeFile(rawPath, combined)
  const result = await ffmpeg.run({
    argv: [
      'ffmpeg', '-y', '-v', 'error',
      '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${first.width}x${first.height}`, '-r', '24',
      '-i', '{{in:0}}',
      '-c:v', 'libx264', '-crf', '18', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
      `{{out:${name}.mp4}}`,
    ],
    inputs: [rawPath],
    outputs: [`${name}.mp4`],
    dir,
  })
  return await readFile(result.outputs[0]!)
}

interface CapturedFastvideoRequest {
  url: string
  body: Record<string, unknown>
}

interface CapturedKimiCall {
  index: number
  request: ChatCompletionRequest
}

type KimiResponder = (request: ChatCompletionRequest, index: number) => string | Record<string, unknown>

class CapturingEndpoint implements LlmEndpoint {
  readonly model: string
  readonly calls: CapturedKimiCall[] = []
  private readonly responder: KimiResponder

  constructor(model: string, responder: KimiResponder) {
    this.model = model
    this.responder = responder
  }

  async complete(request: ChatCompletionRequest): Promise<ChatCompletionResponse> {
    const index = this.calls.length
    this.calls.push({ index, request: structuredClone(request) })
    const reply = this.responder(request, index)
    const content = typeof reply === 'string' ? reply : JSON.stringify(reply)
    return {
      content,
      reasoning: '',
      tool_calls: [],
      finish_reason: 'stop',
      usage: { prompt_tokens: 100, completion_tokens: 50 },
    }
  }
}

function makeSampleCaption(durationSec: number, actionText: string, extraText = ''): Record<string, unknown> {
  return {
    refined_prompt: JSON.stringify({
      video_style: 'Realistic first-person footage in one continuous shot.',
      lighting: 'Warm indoor kitchen lighting from overhead lamps.',
      perspective_view: 'Steady eye-level first-person view.',
      subjects_lifecycle: [
        {
          subject_id: '<|Subject1|>',
          display_name: 'ceramic mug',
          subject_attribute: 'White glazed ceramic mug sitting on the oak countertop.',
        },
      ],
      init_frame_visual_description: `The first frame shows the oak countertop and white tile backsplash.${extraText}`,
      events: [
        {
          event_index: 0,
          time_range_sec: `0 to ${durationSec}`,
          event_description: `${actionText}${extraText}`,
          camera_motion: [{ time_range_sec: `0 to ${durationSec}`, camera_motion: ['static'] }],
          contained_actions: [{ time_range_sec: `0 to ${durationSec}`, action: actionText }],
        },
      ],
      quality: {
        video_quality: 'Sharp focus, natural color and steady exposure.',
        text_logos_overlays: null,
        artifacts: null,
      },
    }),
  }
}

function makeBuilderPayload(): Record<string, unknown> {
  return {
    scene: 'A small kitchen with an oak countertop and a white tile backsplash.',
    layout: 'The oak countertop spans the front view with a closed drawer underneath.',
    camera: { position: 'standing two steps back from the counter', facing: 'the oak countertop' },
    inventory: {
      fixed_scene: ['oak countertop', 'white tile backsplash'],
      objects: [
        { name: 'ceramic mug', where: 'on the oak countertop', appearance: 'white glazed ceramic mug' },
        { name: 'brass key', where: 'inside the closed drawer', appearance: 'small tarnish-free brass key', off_screen: true },
      ],
      areas: [
        { name: 'drawer', where: 'under the oak countertop', appearance: 'closed oak drawer', contains: ['brass key'] },
      ],
    },
    placements: [
      { object: 'brass key', place: 'drawer', reason: 'out of sight in the initial view' },
    ],
  }
}

function getUserParts(request: ChatCompletionRequest): ChatContentPart[] {
  const userMsg = request.messages.find(m => m.role === 'user')
  if (!userMsg || !Array.isArray(userMsg.content)) {
    throw new Error('Expected multipart user message')
  }
  return userMsg.content
}

function getUserJsonPayload(request: ChatCompletionRequest): Record<string, unknown> {
  const parts = getUserParts(request)
  for (let i = parts.length - 1; i >= 0; i--) {
    const part = parts[i]!
    if (part.type === 'text') {
      try {
        const parsed = JSON.parse(part.text) as unknown
        if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
          return parsed as Record<string, unknown>
        }
      } catch {
        // continue searching backwards
      }
    }
  }
  throw new Error('No JSON text part found in user message')
}

function classifyKimiCall(request: ChatCompletionRequest): string {
  const system = typeof request.messages[0]?.content === 'string' ? request.messages[0].content : ''
  const parts = getUserParts(request)
  const firstText = parts.find(p => p.type === 'text')?.text ?? ''
  if (firstText.startsWith('This is the first image:')) return 'build_world'
  if (firstText.startsWith('The starting image for this clip')) return 'write_segment'
  if (firstText.startsWith('The clip starts from this image:')) {
    return request.messages.length > 2 && request.messages.some(
      m => m.role === 'user' && typeof m.content === 'string' && m.content.includes('production-encoder tokens'),
    )
      ? 'write_caption_correction'
      : 'write_caption'
  }
  if (firstText.startsWith('Frames around the seam')) return 'transition'
  if (firstText.startsWith('The image the clip started from:')) return 'examine'
  if (firstText.startsWith('Image 1, the original frame:')) return 'repair_check'
  throw new Error(`Unrecognized Kimi call (firstText=${firstText.slice(0, 60)}, system=${system.slice(0, 40)})`)
}

/**
 * Test-only legacy parity diff adapter mapping TypeScript's `loose` gate labels to
 * historical Python `task` gate labels (`'loose' <-> 'task'` and `'Loose gate:' <-> 'Task gate:'`).
 * Lives strictly inside this test file (L19: zero production code mentions `'task'`).
 */
function normalizeLegacyVerdict(
  verdict: Record<string, unknown>,
  direction: 'to-legacy' | 'from-legacy',
): Record<string, unknown> {
  const clone = structuredClone(verdict)
  const fromGate = direction === 'to-legacy' ? 'loose' : 'task'
  const toGate = direction === 'to-legacy' ? 'task' : 'loose'
  const fromPrefix = direction === 'to-legacy' ? 'Loose gate:' : 'Task gate:'
  const toPrefix = direction === 'to-legacy' ? 'Task gate:' : 'Loose gate:'

  if (clone['gated_by'] === fromGate) {
    clone['gated_by'] = toGate
  }
  if (clone['strict_gated_by'] === fromGate) {
    clone['strict_gated_by'] = toGate
  }
  if (Array.isArray(clone['issues'])) {
    const issues: unknown[] = clone['issues']
    clone['issues'] = issues.map(issue =>
      typeof issue === 'string' && issue.startsWith(fromPrefix)
        ? `${toPrefix}${issue.slice(fromPrefix.length)}`
        : issue,
    )
  }
  return clone
}

interface HarnessStack {
  ctx: Context
  baseUrl: string
  worldsRoot: string
  endpoint: CapturingEndpoint
  fastvideoRequests: CapturedFastvideoRequest[]
  dispose: () => Promise<void>
}

interface BootHarnessOptions {
  gateMode: GateMode
  imagePackingMode: ImagePackingMode
  kimiResponder: KimiResponder
  videoForRequest: (body: Record<string, unknown>, callIndex: number) => Buffer
  tokenCounter?: TokenCounter | null
  imageEditor?: ImageEditor | null
  negativePromptPath?: string | null
  modelId?: string
}

async function bootHarnessStack(options: BootHarnessOptions): Promise<HarnessStack> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-parity-stack-'))
  const worldsRoot = join(dir, 'worlds')
  const fastvideoRequests: CapturedFastvideoRequest[] = []
  const modelId = options.modelId ?? 'fastpan2'

  const fakeFastvideoFetch: typeof globalThis.fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url
    if (url.endsWith('/v1/model_info')) {
      return new Response(JSON.stringify({ served_model_name: modelId }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }
    if (url.endsWith('/v1/videos/sync')) {
      const bodyText = typeof init?.body === 'string' ? init.body : '{}'
      const body = JSON.parse(bodyText) as Record<string, unknown>
      const callIndex = fastvideoRequests.length
      fastvideoRequests.push({ url, body })
      const mp4 = options.videoForRequest(body, callIndex)
      return new Response(new Uint8Array(mp4), {
        status: 200,
        headers: {
          'content-type': 'video/mp4',
          'x-inference-time-s': '0.1',
        },
      })
    }
    return new Response('not found', { status: 404 })
  }

  const endpoint = new CapturingEndpoint('moonshotai/Kimi-K3', options.kimiResponder)

  const ctx = new Context()
  await ctx.plugin(WebServer, { host: '127.0.0.1', port: 0 })
  await ctx.plugin(DvFfmpeg, {
    ffmpegPath: FFMPEG_PATH,
    ffprobePath: FFPROBE_PATH,
    outputLimitBytes: 1_048_576,
  })
  new DvFastvideoGeneration(
    ctx,
    {
      baseUrl: 'http://127.0.0.1:8029',
      task: null,
      modelFacts: { ...FASTPAN2_MODEL_FACTS, modelId },
      fps: 24,
      baseSeed: 1000,
      numInferenceSteps: 8,
      guidanceScale: 1.0,
      negativePromptPath: options.negativePromptPath ?? null,
    },
    fakeFastvideoFetch,
  )

  await ctx.plugin(PanWorldStateService, { worldsRoot })

  new PanKimiTransportService(
    ctx,
    {
      endpoint: {
        kind: 'openai-compatible',
        baseUrl: 'http://127.0.0.1:30000/v1',
        apiKey: 'EMPTY',
        model: 'moonshotai/Kimi-K3',
      },
      imagePacking: { mode: options.imagePackingMode, auditRoot: null },
      temperature: 0.6,
      maxTokens: 8192,
    },
    { endpoint },
  )

  new PanPromptWriterService(
    ctx,
    { promptsDir: TS_PROMPTS_DIR, tokenizerPath: null },
    options.tokenCounter !== undefined ? { tokenCounter: options.tokenCounter } : undefined,
  )

  await ctx.plugin(PanRenderService, {})

  if (options.imageEditor !== undefined) {
    const editor = options.imageEditor
    await ctx.plugin({
      name: 'test-pan-keyframe-repair',
      inject: ['panRender'],
      apply(innerCtx: Context) {
        new PanKeyframeRepairService(
          innerCtx,
          { steps: 8, seed: 42 },
          { editorResolver: () => editor ?? null },
        )
      },
    })
  }

  await ctx.plugin(PanConsistencyCheckService, { gateMode: options.gateMode })
  await ctx.plugin(PanServerService, {
    operatorToken: OPERATOR_TOKEN,
    pollIntervalMs: 25,
  })

  const baseUrl = `http://${ctx.webServer.host}:${ctx.webServer.port}`
  return {
    ctx,
    baseUrl,
    worldsRoot,
    endpoint,
    fastvideoRequests,
    dispose: async () => {
      await ctx.panServer.waitForIdle()
      await ctx.fiber.dispose()
      await rm(dir, { recursive: true, force: true })
    },
  }
}

function asString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback
}

async function httpJson(url: string, init?: RequestInit): Promise<{ status: number; body: unknown }> {
  const res = await fetch(url, init)
  const body: unknown = await res.json()
  return { status: res.status, body }
}

async function waitForWorldReady(baseUrl: string, worldId: string): Promise<AgentView> {
  for (let i = 0; i < 60; i++) {
    const { status, body } = await httpJson(`${baseUrl}/tool/worlds/${worldId}?wait=2`)
    expect(status).toBe(200)
    const view = body as AgentView
    if (view.status === 'ready' || view.status === 'failed') {
      return view
    }
  }
  throw new Error(`Timed out waiting for world ${worldId} to reach ready/failed`)
}

async function renderAndWait(baseUrl: string, worldId: string, action: string): Promise<{
  renderId: string
  view: AgentView
  fullState: WorldState
}> {
  const created = await httpJson(
    `${baseUrl}/tool/worlds/${worldId}/renders`,
    {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ action }),
    },
  )
  expect(created.status).toBe(202)
  const renderId = (created.body as { world_id: string; render_id: string; status: string }).render_id

  let view: AgentView | null = null
  for (let i = 0; i < 80; i++) {
    const polled = await httpJson(`${baseUrl}/tool/worlds/${worldId}?wait=2`)
    expect(polled.status).toBe(200)
    const polledView = polled.body as AgentView
    const target = polledView.renders.find(r => r.render_id === renderId)
    if (
      polledView.status === 'ready'
      && target !== undefined
      && (target.status === 'done' || target.status === 'failed' || target.status === 'cancelled')
    ) {
      view = polledView
      break
    }
  }
  if (view === null) {
    throw new Error(`Timed out waiting for render ${renderId} in world ${worldId}`)
  }

  const full = await httpJson(`${baseUrl}/tool/worlds/${worldId}?full=1`, {
    headers: { 'x-operator-token': OPERATOR_TOKEN },
  })
  expect(full.status).toBe(200)
  return { renderId, view, fullState: full.body as WorldState }
}

describe('PAN2 Level 1 Prompt/Payload Parity & Level 2 Offline Replay Parity', () => {
  let mediaDir: string
  let initialImagePng: Buffer
  let cleanMp4: Buffer
  let degradedMp4: Buffer
  let mediaFfmpegCtx: Context

  beforeAll(async () => {
    mediaDir = await mkdtemp(join(tmpdir(), 'pan-parity-media-'))
    mediaFfmpegCtx = new Context()
    await mediaFfmpegCtx.plugin(DvFfmpeg, {
      ffmpegPath: FFMPEG_PATH,
      ffprobePath: FFPROBE_PATH,
      outputLimitBytes: 1_048_576,
    })

    const smoothBase = makeSmoothFrame(FRAME_WIDTH, FRAME_HEIGHT, 0)
    initialImagePng = encodeRgbPng(FRAME_WIDTH, FRAME_HEIGHT, smoothBase.data)

    const cleanFrames: RgbFrame[] = Array.from({ length: CLIP_FRAME_COUNT }, (_, i) =>
      makeSmoothFrame(FRAME_WIDTH, FRAME_HEIGHT, i % 4),
    )
    cleanMp4 = await encodeFramesToMp4(mediaFfmpegCtx.dvFfmpeg, cleanFrames, mediaDir, 'clean')

    const degradedFrame = makeDegradedFrame(FRAME_WIDTH, FRAME_HEIGHT)
    const degradedFrames: RgbFrame[] = [
      ...cleanFrames.slice(0, CLIP_FRAME_COUNT - 4),
      degradedFrame,
      degradedFrame,
      degradedFrame,
      degradedFrame,
    ]
    degradedMp4 = await encodeFramesToMp4(mediaFfmpegCtx.dvFfmpeg, degradedFrames, mediaDir, 'degraded')
  })

  afterAll(async () => {
    await mediaFfmpegCtx.fiber.dispose()
    await rm(mediaDir, { recursive: true, force: true })
  })

  // =========================================================================
  // LEVEL 1: VERBATIM PROMPT & WIRE PAYLOAD PARITY (L6)
  // =========================================================================

  it('Level 1: verifies exact SHA-256 byte identity of all 7 prompt .md files and pan2_negative_prompt.json vs Python reference', async () => {
    const promptPairs: ReadonlyArray<{ label: string; tsPath: string; pyPath: string }> = [
      { label: 'world/builder_w1.md', tsPath: join(TS_PROMPTS_DIR, 'world/builder_w1.md'), pyPath: join(PY_PROMPTS_DIR, 'world/builder_w1.md') },
      { label: 'world/writer_w1.md', tsPath: join(TS_PROMPTS_DIR, 'world/writer_w1.md'), pyPath: join(PY_PROMPTS_DIR, 'world/writer_w1.md') },
      { label: 'world/examiner_w1.md', tsPath: join(TS_PROMPTS_DIR, 'world/examiner_w1.md'), pyPath: join(PY_PROMPTS_DIR, 'world/examiner_w1.md') },
      { label: 'world/transition_w1.md', tsPath: join(TS_PROMPTS_DIR, 'world/transition_w1.md'), pyPath: join(PY_PROMPTS_DIR, 'world/transition_w1.md') },
      { label: 'world/repair_check_w1.md', tsPath: join(TS_PROMPTS_DIR, 'world/repair_check_w1.md'), pyPath: join(PY_PROMPTS_DIR, 'world/repair_check_w1.md') },
      { label: 'world/restore_w1.md', tsPath: join(TS_PROMPTS_DIR, 'world/restore_w1.md'), pyPath: join(PY_PROMPTS_DIR, 'world/restore_w1.md') },
      { label: 'pan2_caption_reference_policy.md', tsPath: join(TS_PROMPTS_DIR, 'pan2_caption_reference_policy.md'), pyPath: join(PY_PROMPTS_DIR, 'pan2_caption_reference_policy.md') },
      { label: 'pan2_negative_prompt.json', tsPath: TS_NEGATIVE_PROMPT_PATH, pyPath: join(PY_PROMPTS_DIR, 'pan2_negative_prompt.json') },
    ]

    for (const pair of promptPairs) {
      const [tsBytes, pyBytes] = await Promise.all([readFile(pair.tsPath), readFile(pair.pyPath)])
      expect(tsBytes.byteLength, `byte length mismatch for ${pair.label}`).toBe(pyBytes.byteLength)
      expect(sha256(tsBytes), `SHA-256 mismatch for ${pair.label}`).toBe(sha256(pyBytes))
    }
  })

  it('Level 1: captures byte-identical Kimi (setup, json-retry, writer, caption, caption-correction, seam, repair-check, examiner) and FastVideo payloads in native mode', async () => {
    let builderCalls = 0
    let captionCalls = 0
    let seamCalls = 0
    let examineCalls = 0
    const editPrompts: string[] = []

    const fakeEditor: ImageEditor = {
      async edit(images, instruction) {
        expect(images).toHaveLength(2)
        editPrompts.push(instruction)
        return initialImagePng
      },
    }

    const tokenCounter: TokenCounter = captionJson =>
      captionJson.includes('EXTRA_PADDING_FOR_BUDGET') ? SOFT_LIMIT + 35 : 420

    const stack = await bootHarnessStack({
      gateMode: 'strict',
      imagePackingMode: 'native',
      imageEditor: fakeEditor,
      tokenCounter,
      videoForRequest: () => cleanMp4,
      kimiResponder: (req) => {
        const kind = classifyKimiCall(req)
        if (kind === 'build_world') {
          builderCalls++
          // First parse attempt returns invalid JSON so askJson exercises JSON_RETRY_PROMPT!
          if (builderCalls === 1) return 'Here is the world setup without valid json'
          return makeBuilderPayload()
        }
        if (kind === 'write_segment') {
          const payload = getUserJsonPayload(req)
          const isSecond = Array.isArray(payload['history']) && (payload['history'] as unknown[]).length > 0
          return {
            segment_prompt: isSecond
              ? 'Reach out steadily and lift the white ceramic mug from the oak countertop.'
              : 'Step forward toward the oak countertop where the white ceramic mug rests.',
            duration_sec: isSecond ? 12 : 10,
            notes: 'steady first-person clip',
          }
        }
        if (kind === 'write_caption') {
          captionCalls++
          if (captionCalls === 1) {
            return makeSampleCaption(10, 'Step forward toward the oak countertop', ' EXTRA_PADDING_FOR_BUDGET')
          }
          return makeSampleCaption(12, 'Lift the white ceramic mug from the oak countertop')
        }
        if (kind === 'write_caption_correction') {
          return makeSampleCaption(10, 'Step forward toward the oak countertop')
        }
        if (kind === 'transition') {
          seamCalls++
          if (seamCalls === 1) {
            return {
              score: 2,
              problems: [{ kind: 'cut', severity: 'major', at_s: 0.1, evidence: 'hard jump at seam' }],
              keyframe: { usable: false, problems: ['soft mug edge'], edit_instruction: 'Sharpen the mug edge.' },
              summary: 'Hard jump at seam.',
            }
          }
          return {
            score: 5,
            problems: [],
            keyframe: { usable: true, problems: [], edit_instruction: '' },
            summary: 'Smooth continuation.',
          }
        }
        if (kind === 'repair_check') {
          const check: Record<string, unknown> = { accept: true, preserves_content: true, fixed: true, problems: [] }
          return check
        }
        if (kind === 'examine') {
          examineCalls++
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [
              { item: 'oak countertop', kind: 'scene', status: 'consistent', before: 'oak', after: 'oak', evidence: 'unchanged' },
              { item: 'ceramic mug', kind: 'object', status: 'consistent', before: 'white mug', after: 'white mug', evidence: 'unchanged' },
            ],
            ledger: [{ name: 'ceramic mug', kind: 'object', appearance: 'white glazed ceramic mug', state: 'on countertop' }],
            camera: { position: 'at the counter', facing: 'the oak countertop' },
            what_happened: examineCalls === 1 ? 'Stepped closer to the counter.' : 'Lifted the ceramic mug.',
            end_state: 'Holding view at the counter.',
            scene_state: 'Kitchen counter intact.',
            issues: [],
            retry_guidance: '',
          }
        }
        throw new Error(`Unexpected kind: ${kind}`)
      },
    })

    try {
      const worldRes = await httpJson(`${stack.baseUrl}/tool/worlds`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          description: 'A quiet kitchen with an oak countertop, a white ceramic mug, and a small brass key.',
          initial_image_base64: initialImagePng.toString('base64'),
          config: { max_retries: 1, examine_frames: 4 },
        }),
      })
      expect(worldRes.status).toBe(202)
      const worldId = (worldRes.body as { world_id: string }).world_id
      const readyView = await waitForWorldReady(stack.baseUrl, worldId)
      expect(readyView.status).toBe('ready')

      // Action 1: clean pass (exercises build_world json-retry, write_segment, write_caption + correction, examine).
      const r1 = await renderAndWait(stack.baseUrl, worldId, 'Step forward toward the counter.')
      expect(r1.view.renders[0]?.status).toBe('done')

      // Action 2: bad seam on attempt 1 -> keyframe repair + repair_check + retry on attempt 2!
      const r2 = await renderAndWait(stack.baseUrl, worldId, 'Lift the ceramic mug from the counter.')
      expect(r2.view.renders[1]?.status).toBe('done')
      expect(r2.fullState.renders[1]?.clips[0]?.attempts).toHaveLength(2)

      // Load reference system prompts directly from Python reference directory.
      const pyBuilder = (await readFile(join(PY_PROMPTS_DIR, 'world/builder_w1.md'), 'utf8')).trim()
      const pyWriter = (await readFile(join(PY_PROMPTS_DIR, 'world/writer_w1.md'), 'utf8')).trim()
      const pyCaption = (await readFile(join(PY_PROMPTS_DIR, 'pan2_caption_reference_policy.md'), 'utf8')).trim()
      const pyTransition = (await readFile(join(PY_PROMPTS_DIR, 'world/transition_w1.md'), 'utf8')).trim()
      const pyExaminer = (await readFile(join(PY_PROMPTS_DIR, 'world/examiner_w1.md'), 'utf8')).trim()
      const pyRepairCheck = (await readFile(join(PY_PROMPTS_DIR, 'world/repair_check_w1.md'), 'utf8')).trim()

      // Every captured Kimi request uses exact temperature=0.6 & max_completion_tokens=8192.
      expect(stack.endpoint.calls.length).toBeGreaterThanOrEqual(11)
      for (const { request } of stack.endpoint.calls) {
        expect(request.temperature).toBe(0.6)
        expect(request.max_completion_tokens).toBe(8192)
      }

      const byKind = (target: string) =>
        stack.endpoint.calls.filter(({ request }) => classifyKimiCall(request) === target).map(c => c.request)

      // 1. build_world + all-json-retry turn
      const buildCalls = byKind('build_world')
      expect(buildCalls).toHaveLength(2)
      for (const req of buildCalls) {
        expect(req.messages[0]?.content).toBe(pyBuilder)
        expect(req.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'high' })
        const parts = getUserParts(req)
        expect(parts[0]).toEqual({ type: 'text', text: 'This is the first image: the view at the start.' })
        expect(parts[1]?.type).toBe('image_url')
        const rawPayload = (parts[2] as { type: 'text'; text: string }).text
        expect(rawPayload).toBe(
          '{"description": "A quiet kitchen with an oak countertop, a white ceramic mug, and a small brass key."}',
        )
        expect(JSON.parse(rawPayload)).toEqual({
          description: 'A quiet kitchen with an oak countertop, a white ceramic mug, and a small brass key.',
        })
      }
      // Second parse attempt appends assistant reply + verbatim JSON_RETRY_PROMPT!
      expect(buildCalls[1]!.messages).toHaveLength(4)
      expect(buildCalls[1]!.messages[2]).toEqual({
        role: 'assistant',
        content: 'Here is the world setup without valid json',
      })
      expect(buildCalls[1]!.messages[3]).toEqual({
        role: 'user',
        content: JSON_RETRY_PROMPT,
      })

      // 2. write_segment (clip 1 + clip 2 attempt 1 + clip 2 attempt 2)
      const writerCalls = byKind('write_segment')
      expect(writerCalls).toHaveLength(3)
      for (const req of writerCalls) {
        expect(req.messages[0]?.content).toBe(pyWriter)
        expect(req.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
        const parts = getUserParts(req)
        expect(parts[0]).toEqual({
          type: 'text',
          text: 'The starting image for this clip (the last frame of the previous clip, or the first image):',
        })
        expect(parts[1]?.type).toBe('image_url')
        const rawJson = (parts[parts.length - 1] as { type: 'text'; text: string }).text
        expect(rawJson).toContain('"action": ')
        expect(rawJson).toContain(', "world": {')
        const payload = getUserJsonPayload(req)
        expect(Object.keys(payload).sort()).toEqual([
          'action',
          'history',
          'inventory',
          'previous_attempt',
          'references',
          'world',
        ])
      }
      expect(getUserJsonPayload(writerCalls[2]!)['previous_attempt']).toMatchObject({
        attempt: 1,
        repair_keyframe: 'Sharpen the mug edge.',
      })

      // 3. write_caption + write_caption_correction
      const capCalls = byKind('write_caption')
      expect(capCalls).toHaveLength(3)
      for (const req of capCalls) {
        expect(req.messages[0]?.content).toBe(pyCaption)
        expect(req.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
        const parts = getUserParts(req)
        expect(parts[0]).toEqual({ type: 'text', text: 'The clip starts from this image:' })
        expect(parts[1]?.type).toBe('image_url')
        const rawJson = (parts[parts.length - 1] as { type: 'text'; text: string }).text
        expect(rawJson).toContain('"request": ')
        expect(rawJson).toContain(', "segment_prompt": ')
        const payload = getUserJsonPayload(req)
        expect(typeof payload['request']).toBe('string')
        expect(payload['request']).toContain(CAPTION_REFERENCES_RULE)
        expect(typeof payload['segment_prompt']).toBe('string')
        // Hidden object ('brass key') must NEVER be leaked to caption writer!
        expect(JSON.stringify(payload)).not.toContain('brass key')
      }
      // Clip 2 caption payload includes previous_segment_prompts
      expect(Array.isArray(getUserJsonPayload(capCalls[1]!)['previous_segment_prompts'])).toBe(true)

      const corrCalls = byKind('write_caption_correction')
      expect(corrCalls).toHaveLength(1)
      expect(corrCalls[0]!.messages[0]?.content).toBe(pyCaption)
      expect(corrCalls[0]!.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
      expect(corrCalls[0]!.messages[3]).toEqual({
        role: 'user',
        content: buildCaptionCorrectionPrompt(SOFT_LIMIT + 35, SOFT_LIMIT, HARD_LIMIT),
      })

      // 4. transition (seam judge) — native multi-image passthrough, signed timestamps & numeric summary
      const seamReqs = byKind('transition')
      expect(seamReqs).toHaveLength(2)
      for (const req of seamReqs) {
        expect(req.messages[0]?.content).toBe(pyTransition)
        expect(req.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
        const parts = getUserParts(req)
        expect(parts[0]).toEqual({
          type: 'text',
          text:
            'Frames around the seam, with their time in seconds from the seam (the first '
            + 'frames after it are one frame apart, 1/24 s):',
        })
        const textParts = parts.filter((p): p is { type: 'text'; text: string } => p.type === 'text').map(p => p.text)
        const imageParts = parts.filter(p => p.type === 'image_url')
        expect(imageParts.length).toBeGreaterThan(5)
        // Native mode: zero contact-sheet transport notes.
        expect(textParts.some(t => t.includes('Visual transport note:'))).toBe(false)
        // Signed timestamps including negative, zero (+0.000 s), and positive offsets.
        const signedTimestamps = textParts.filter(t => /^t = [+-]\d+\.\d{3} s$/.test(t))
        expect(signedTimestamps).toContain('t = -1.500 s')
        expect(signedTimestamps).toContain('t = +0.000 s')
        expect(signedTimestamps).toContain('t = +0.042 s')
        expect(signedTimestamps.length).toBe(imageParts.length)
        const summary = textParts[textParts.length - 1]!
        const seamSummaryPattern = new RegExp(
          '^Measured on every frame around the seam, for what the pictures cannot show: the largest shift of '
          + 'the whole picture between consecutive frames in the first 8 frames after the seam is '
          + '\\d+\\.\\d+ px \\(and \\d+\\.\\d+ px before the seam\\); the picture changes \\d+\\.\\d+ times as '
          + 'much per frame just after the seam as just before it; the mean colour moves by \\d+\\.\\d+ levels; '
          + 'sharpness after the seam is \\d+\\.\\d+ of what it was before\\.$',
        )
        expect(summary).toMatch(seamSummaryPattern)
      }

      // Whole-number float parity in seam numeric summary and degradation gate (D4)
      expect(
        buildSeamNumericSummary({
          jerk_px: 0,
          jerk_at_s: 0,
          jerk_before_px: 0,
          onset_ratio: 1,
          colour_shift: 0,
          sharpness_ratio: 1,
        }),
      ).toBe(
        'Measured on every frame around the seam, for what the pictures cannot show: the largest shift of '
        + 'the whole picture between consecutive frames in the first 8 frames after the seam is '
        + '0.0 px (and 0.0 px before the seam); the picture changes 1.0 times as much per frame just after '
        + 'the seam as just before it; the mean colour moves by 0.0 levels; sharpness after the seam is '
        + '1.0 of what it was before.',
      )
      for (const [ratio, expectedLabel] of [[2.5, '2.5x'], [3, '3.0x']] as const) {
        const degraded = applyVerdictGates({
          verdict: {
            verdict: 'accept',
            action_status: 'done',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            tracked: [],
            extras: [],
            reveals: [],
            issues: [],
            retry_guidance: '',
          },
          endQuality: { sharpness: 30, colour_distance: 0, detail_ratio: ratio },
          policy: GATE_POLICIES.loose,
        })
        expect(degraded.gated_by).toBe('degradation')
        expect(degraded.issues).toContain(
          `The clip ends with ${expectedLabel} the detail of the first image: noise or corrupted texture`,
        )
      }

      // 5. repair_check + editRequestText wrapper
      expect(editPrompts).toEqual([editRequestText('Sharpen the mug edge.')])
      expect(r2.fullState.renders[1]?.clips[0]?.attempts[1]?.repair).toMatchObject({
        error: null,
        used: true,
      })
      const repairCalls = byKind('repair_check')
      expect(repairCalls).toHaveLength(1)
      expect(repairCalls[0]!.messages[0]?.content).toBe(pyRepairCheck)
      expect(repairCalls[0]!.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
      const repairParts = getUserParts(repairCalls[0]!)
      expect(repairParts.map(p => (p.type === 'text' ? p.text : '<image>'))).toEqual([
        'Image 1, the original frame:',
        '<image>',
        'Image 2, the repaired frame:',
        '<image>',
        'Image 3, the first image of the video:',
        '<image>',
        'The repair that was asked for:\nSharpen the mug edge.',
      ])

      // 6. examine — native multi-image passthrough (1 start + 4 sampled frames = 5 images)
      const examReqs = byKind('examine')
      expect(examReqs).toHaveLength(3)
      const expectedExamineDurations = ['10.0', '12.0', '12.0']
      for (let i = 0; i < examReqs.length; i++) {
        const req = examReqs[i]!
        expect(req.messages[0]?.content).toBe(pyExaminer)
        expect(req.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
        const parts = getUserParts(req)
        expect(parts[0]).toEqual({ type: 'text', text: 'The image the clip started from:' })
        expect(parts[1]?.type).toBe('image_url')
        expect(parts[2]).toEqual({ type: 'text', text: 'Frames of the generated clip, in time order:' })
        const imageParts = parts.filter(p => p.type === 'image_url')
        expect(imageParts).toHaveLength(1 + 4)
        const timeLabels = parts
          .filter((p): p is { type: 'text'; text: string } => p.type === 'text' && /^t = \d+\.\d s$/.test(p.text))
          .map(p => p.text)
        expect(timeLabels).toHaveLength(4)
        expect(timeLabels[0]).toBe('t = 0.0 s')
        const rawJson = (parts[parts.length - 1] as { type: 'text'; text: string }).text
        expect(rawJson).toContain(`"duration_sec": ${expectedExamineDurations[i]!}, `)
        expect(rawJson).toContain('"description_it_was_generated_from": ')
        const payload = getUserJsonPayload(req)
        expect(Object.keys(payload).sort()).toEqual([
          'action',
          'description_it_was_generated_from',
          'duration_sec',
          'history',
          'inventory',
          'references',
          'world',
        ])
      }

      // 7. FastVideo SegmentRequest exact wire parity
      expect(stack.fastvideoRequests).toHaveLength(3)
      const expectedFastvideo = [
        { durationSec: 10, attempt: 1, numFrames: 241, seed: 1000 },
        { durationSec: 12, attempt: 1, numFrames: 289, seed: 1000 },
        { durationSec: 12, attempt: 2, numFrames: 289, seed: 2000 },
      ]
      for (let i = 0; i < expectedFastvideo.length; i++) {
        const exp = expectedFastvideo[i]!
        const body = stack.fastvideoRequests[i]!.body
        expect(body['model']).toBe('fastpan2')
        expect(body['width']).toBe(1248)
        expect(body['height']).toBe(704)
        expect(body['num_frames']).toBe(4 * Math.ceil((exp.durationSec * 24) / 4) + 1)
        expect(body['num_frames']).toBe(exp.numFrames)
        expect(body['seed']).toBe(1000 + 1000 * (exp.attempt - 1))
        expect(body['seed']).toBe(exp.seed)
        expect('task' in body).toBe(false)
        expect(body['task']).toBeUndefined()
        expect('negative_prompt' in body).toBe(false)
        expect(body['num_inference_steps']).toBe(8)
        expect(body['guidance_scale']).toBe(1)
        const imageRefs = body['image_reference'] as Array<{ image_url: string }>
        expect(imageRefs).toHaveLength(1)
        expect(imageRefs[0]!.image_url).toMatch(/^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/]+=*$/)
      }
    } finally {
      await stack.dispose()
    }
  })

  it('Level 1: packs multi-image calls (examine, transition, repair_check) with verbatim contact-sheet transport notes when imagePacking.mode === contact-sheet', async () => {
    let seamCalls = 0
    const fakeEditor: ImageEditor = {
      async edit() {
        return initialImagePng
      },
    }

    const stack = await bootHarnessStack({
      gateMode: 'strict',
      imagePackingMode: 'contact-sheet',
      imageEditor: fakeEditor,
      videoForRequest: () => cleanMp4,
      kimiResponder: (req) => {
        const kind = classifyKimiCall(req)
        if (kind === 'build_world') return makeBuilderPayload()
        if (kind === 'write_segment') return { segment_prompt: 'Move toward the counter.', duration_sec: 8 }
        if (kind === 'write_caption') return makeSampleCaption(8, 'Move toward the counter')
        if (kind === 'transition') {
          seamCalls++
          return seamCalls === 1
            ? {
              score: 2,
              problems: [{ kind: 'cut', severity: 'major', at_s: 0.1, evidence: 'jump' }],
              keyframe: { usable: false, problems: ['blur'], edit_instruction: 'Fix blur.' },
              summary: 'Jump.',
            }
            : { score: 5, problems: [], keyframe: { usable: true, problems: [], edit_instruction: '' }, summary: 'Clean.' }
        }
        if (kind === 'repair_check') {
          const check: Record<string, unknown> = { accept: true, preserves_content: true, fixed: true, problems: [] }
          return check
        }
        if (kind === 'examine') {
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [],
            ledger: [],
            what_happened: 'Moved.',
            end_state: 'At counter.',
            scene_state: 'Clean.',
            issues: [],
            retry_guidance: '',
          }
        }
        throw new Error(`Unexpected kind ${kind}`)
      },
    })

    try {
      const worldRes = await httpJson(`${stack.baseUrl}/tool/worlds`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          description: 'A quiet kitchen with an oak countertop and a ceramic mug.',
          initial_image_base64: initialImagePng.toString('base64'),
          config: { max_retries: 1, examine_frames: 4 },
        }),
      })
      const worldId = (worldRes.body as { world_id: string }).world_id
      await waitForWorldReady(stack.baseUrl, worldId)
      await renderAndWait(stack.baseUrl, worldId, 'Step forward once.')
      await renderAndWait(stack.baseUrl, worldId, 'Look at the ceramic mug.')

      // Single-image calls pass through untouched with zero contact-sheet notes.
      for (const kind of ['build_world', 'write_segment', 'write_caption']) {
        const calls = stack.endpoint.calls.filter(c => classifyKimiCall(c.request) === kind)
        expect(calls.length).toBeGreaterThan(0)
        for (const { request } of calls) {
          const parts = getUserParts(request)
          expect(parts.filter(p => p.type === 'image_url')).toHaveLength(1)
          expect(
            parts.some(p => p.type === 'text' && p.text.includes('Visual transport note:')),
          ).toBe(false)
        }
      }

      // Multi-image calls collapse to exactly 1 lossless PNG contact sheet with verbatim placeholders & transport note.
      const multiImageExpected: ReadonlyArray<{ kind: string; expectedPanels: number }> = [
        { kind: 'examine', expectedPanels: 5 }, // 1 start + 4 sampled frames
        { kind: 'repair_check', expectedPanels: 3 }, // original + repaired + first
        { kind: 'transition', expectedPanels: 17 }, // 6 before + 0 + 10 after (40-frame clip has offsets 1..36)
      ]

      for (const { kind, expectedPanels } of multiImageExpected) {
        const calls = stack.endpoint.calls.filter(c => classifyKimiCall(c.request) === kind)
        expect(calls.length, `expected at least one ${kind} call`).toBeGreaterThan(0)
        for (const { request } of calls) {
          const parts = getUserParts(request)
          const imageParts = parts.filter(
            (p): p is Extract<ChatContentPart, { type: 'image_url' }> => p.type === 'image_url',
          )
          const textParts = parts
            .filter((p): p is { type: 'text'; text: string } => p.type === 'text')
            .map(p => p.text)

          expect(imageParts).toHaveLength(1)
          const dataUrl = imageParts[0]!.image_url.url
          expect(dataUrl.startsWith('data:image/png;base64,')).toBe(true)

          const decoded = decodePng(Buffer.from(dataUrl.slice('data:image/png;base64,'.length), 'base64'))
          expect(decoded.width).toBeGreaterThan(0)
          expect(decoded.height).toBeGreaterThan(0)
          expect(decoded.hasNonOpaqueAlpha).toBe(false)

          for (let n = 1; n <= expectedPanels; n++) {
            expect(textParts).toContain(
              `[Original image ${n}: see the panel labeled Image ${n} in the contact sheet.]`,
            )
          }
          expect(textParts).toContain(
            `Visual transport note: the following single PNG contains all ${expectedPanels} original images, in numbered panels. Each panel retains the original RGB pixels without resizing. Treat the panels as separate original images in their numbered order when answering the original request.`,
          )
        }
      }
    } finally {
      await stack.dispose()
    }
  })

  it('Level 1: enforces CLIP_SECONDS duration snapping, 4*ceil(s*24/4)+1 frame counts, and pan2 negative_prompt stamping only when configured', async () => {
    const expectedFrames = [193, 241, 289, 337, 385, 433, 481]
    expect(CLIP_SECONDS.map(sec => framesFor(sec, 24))).toEqual(expectedFrames)
    expect(clipSecondsFor(9, 20)).toBe(8)
    expect(clipSecondsFor(11, 20)).toBe(10)
    expect(clipSecondsFor(25, 20)).toBe(20)

    const stack = await bootHarnessStack({
      gateMode: 'loose',
      imagePackingMode: 'native',
      modelId: 'pan2',
      negativePromptPath: TS_NEGATIVE_PROMPT_PATH,
      videoForRequest: () => cleanMp4,
      kimiResponder: (req) => {
        const kind = classifyKimiCall(req)
        if (kind === 'build_world') return makeBuilderPayload()
        if (kind === 'write_segment') return { segment_prompt: 'Look across the countertop.', duration_sec: 10 }
        if (kind === 'write_caption') return makeSampleCaption(10, 'Look across the countertop')
        if (kind === 'examine') {
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [],
            ledger: [],
            what_happened: 'Looked across the counter.',
            end_state: 'Counter in view.',
            scene_state: 'Clean.',
            issues: [],
            retry_guidance: '',
          }
        }
        throw new Error(`Unexpected kind ${kind}`)
      },
    })

    try {
      const worldRes = await httpJson(`${stack.baseUrl}/tool/worlds`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          description: 'A quiet kitchen with an oak countertop and a ceramic mug.',
          initial_image_base64: initialImagePng.toString('base64'),
          config: { max_retries: 0, examine_frames: 4 },
        }),
      })
      const worldId = (worldRes.body as { world_id: string }).world_id
      await waitForWorldReady(stack.baseUrl, worldId)
      await renderAndWait(stack.baseUrl, worldId, 'Look across the countertop.')

      expect(stack.fastvideoRequests).toHaveLength(1)
      const body = stack.fastvideoRequests[0]!.body
      expect(body['model']).toBe('pan2')
      expect('task' in body).toBe(false)
      expect(body['num_frames']).toBe(241)
      expect(typeof body['negative_prompt']).toBe('string')
      const negJson = JSON.parse(body['negative_prompt'] as string) as {
        events: Array<{ time_range_sec: string }>
      }
      expect(negJson.events[0]!.time_range_sec).toBe('0 to 10')
    } finally {
      await stack.dispose()
    }
  })

  // =========================================================================
  // LEVEL 2: DETERMINISTIC OFFLINE REPLAY PARITY (`loose` vs `strict`)
  // =========================================================================

  /**
   * Shared scripted 4-action episode replayed identically under BOTH `loose` and `strict` modes:
   * - Action 1: fixed-scene permanence drift only (`white tile backsplash` changed).
   * - Action 2: bad seam only (`score: 2`, major `cut`).
   * - Action 3: broken `visual_quality: 2` on all attempts.
   * - Action 4: unearned reveal (`brass key`) on all attempts.
   */
  function makeLevel2ScriptResponder(): KimiResponder {
    return (req) => {
      const kind = classifyKimiCall(req)
      if (kind === 'build_world') return makeBuilderPayload()

      if (kind === 'write_segment') {
        const payload = getUserJsonPayload(req)
        const action = asString(payload['action'])
        return { segment_prompt: `First-person clip: ${action}`, duration_sec: 8 }
      }

      if (kind === 'write_caption') {
        const payload = getUserJsonPayload(req)
        return makeSampleCaption(8, asString(payload['segment_prompt'], 'Action'))
      }

      if (kind === 'transition') {
        // Default clean seam; Action 2's broken seam is injected by wrapSeamForAction2.
        return {
          score: 5,
          problems: [],
          keyframe: { usable: true, problems: [], edit_instruction: '' },
          summary: 'Clean seam.',
        }
      }

      if (kind === 'examine') {
        const payload = getUserJsonPayload(req)
        const action = asString(payload['action'])

        // Action 1: fixed-scene drift only (object consistent, scores good).
        if (action.includes('Step closer to the counter')) {
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 3, plausibility: 4, visual_quality: 4 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [
              {
                item: 'white tile backsplash',
                kind: 'scene',
                status: 'changed',
                severity: 'minor', // normalizeTracked upgrades scene violations to major!
                before: 'white square tiles',
                after: 'beige plaster wall',
                evidence: 'wall tiles turned into plaster mid-clip',
              },
              {
                item: 'ceramic mug',
                kind: 'object',
                status: 'consistent',
                before: 'white ceramic mug',
                after: 'white ceramic mug',
                evidence: 'same position and colour',
              },
            ],
            ledger: [{ name: 'ceramic mug', kind: 'object', appearance: 'white glazed ceramic mug', state: 'on counter' }],
            camera: { position: 'close to the counter', facing: 'the countertop' },
            what_happened: 'Stepped closer to the counter.',
            end_state: 'Standing close to the counter.',
            scene_state: 'Countertop and mug in view.',
            issues: [],
            retry_guidance: '',
          }
        }

        // Action 2: clean examiner verdict (seam judge injects the bad seam on this action).
        if (action.includes('Turn toward the ceramic mug')) {
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [
              {
                item: 'ceramic mug',
                kind: 'object',
                status: 'consistent',
                before: 'white ceramic mug',
                after: 'white ceramic mug',
                evidence: 'mug remains steady',
              },
            ],
            ledger: [{ name: 'ceramic mug', kind: 'object', appearance: 'white glazed ceramic mug', state: 'centered' }],
            camera: { position: 'close to the counter', facing: 'the ceramic mug' },
            what_happened: 'Turned smoothly toward the ceramic mug.',
            end_state: 'Facing the ceramic mug.',
            scene_state: 'Mug centered on counter.',
            issues: [],
            retry_guidance: '',
          }
        }

        // Action 3: broken visual_quality (< 3) on every attempt.
        if (action.includes('Pick up the ceramic mug')) {
          return {
            verdict: 'retry',
            scores: { prompt_adherence: 4, continuity: 4, plausibility: 4, visual_quality: 2 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [
              {
                item: 'ceramic mug',
                kind: 'object',
                status: 'moved_as_described',
                before: 'on counter',
                after: 'held in right hand',
                evidence: 'hand lifted the mug',
              },
            ],
            ledger: [{ name: 'ceramic mug', kind: 'object', appearance: 'white glazed ceramic mug', state: 'in right hand' }],
            camera: { position: 'at the counter', facing: 'the lifted mug' },
            what_happened: 'Picked up the ceramic mug, though the frame warped.',
            end_state: 'Holding the ceramic mug.',
            scene_state: 'Countertop bare where the mug sat.',
            issues: ['severe warping around the ceramic mug handle'],
            retry_guidance: 'Keep the mug handle crisp and unwarped.',
          }
        }

        // Action 4: unearned reveal ('brass key') on every attempt.
        if (action.includes('Lower the hand beside the counter')) {
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            action_status: 'done',
            extras: [],
            reveals: [
              {
                name: 'brass key',
                earned: false,
                when: 't = 3.0 s',
                evidence: 'drawer opened on its own showing the brass key',
              },
            ],
            tracked: [],
            ledger: [{ name: 'brass key', kind: 'object', appearance: 'small brass key', state: 'visible' }],
            camera: { position: 'looking inside drawer', facing: 'the brass key' },
            what_happened: 'Lowered hand and the hidden brass key appeared.',
            end_state: 'Brass key visible.',
            scene_state: 'Leaked hidden item.',
            issues: [],
            retry_guidance: '',
          }
        }

        throw new Error(`Unexpected action in Level 2 script: ${action}`)
      }

      throw new Error(`Unexpected kind ${kind}`)
    }
  }

  function wrapSeamForAction2(baseResponder: KimiResponder): KimiResponder {
    let currentAction = ''
    return (req, idx) => {
      const kind = classifyKimiCall(req)
      if (kind === 'write_segment') {
        currentAction = asString(getUserJsonPayload(req)['action'])
      }
      if (kind === 'transition' && currentAction.includes('Turn toward the ceramic mug')) {
        return {
          score: 2,
          problems: [{ kind: 'cut', severity: 'major', at_s: 0.0, evidence: 'hard jump across the seam' }],
          keyframe: { usable: true, problems: [], edit_instruction: '' },
          summary: 'Hard jump at seam.',
        }
      }
      return baseResponder(req, idx)
    }
  }

  it('Level 2: replays 4-action episode in loose mode (M2 default) through full HTTP /tool/* stack and stitches exact frame count', async () => {
    const stack = await bootHarnessStack({
      gateMode: 'loose',
      imagePackingMode: 'contact-sheet',
      videoForRequest: () => cleanMp4,
      kimiResponder: wrapSeamForAction2(makeLevel2ScriptResponder()),
    })

    try {
      expect(stack.ctx.get('panKeyframeRepair')).toBeUndefined()
      expect(stack.ctx.panConsistencyCheck.policy.mode).toBe('loose')

      // Create world via HTTP POST /tool/worlds
      const created = await httpJson(`${stack.baseUrl}/tool/worlds`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          description: 'A kitchen with an oak countertop, a white ceramic mug, and a small brass key.',
          initial_image_base64: initialImagePng.toString('base64'),
          config: { max_retries: 1, examine_frames: 4 },
        }),
      })
      expect(created.status).toBe(202)
      const worldId = (created.body as { world_id: string; status: string }).world_id
      expect((await waitForWorldReady(stack.baseUrl, worldId)).status).toBe('ready')

      // Action 1 (fixed-scene drift only): accepted on attempt 1 in loose mode while recording permanence + strict_verdict!
      const a1 = await renderAndWait(stack.baseUrl, worldId, 'Step closer to the counter.')
      expect(a1.view.renders[0]?.status).toBe('done')
      expect(a1.fullState.renders[0]?.clips[0]?.attempts).toHaveLength(1)
      const a1Verdict = a1.fullState.renders[0]!.clips[0]!.attempts[0]!.verdict as Record<string, unknown>
      expect(a1Verdict['verdict']).toBe('accept')
      expect(a1Verdict['strict_verdict']).toBe('retry')
      expect(a1Verdict['strict_gated_by']).toBe('permanence')
      expect((a1Verdict['permanence'] as Record<string, unknown>)['major']).toBe(1)
      expect((a1Verdict['scores'] as Record<string, unknown>)['permanence']).toBe(2)

      // Action 2 (bad seam only): accepted on attempt 1 in loose mode while recording transition + scores.transition + start_quality!
      const a2 = await renderAndWait(stack.baseUrl, worldId, 'Turn toward the ceramic mug.')
      expect(a2.view.renders[1]?.status).toBe('done')
      expect(a2.fullState.renders[1]?.clips[0]?.attempts).toHaveLength(1)
      const a2Attempt = a2.fullState.renders[1]!.clips[0]!.attempts[0]!
      expect(a2Attempt.start_quality).toBeDefined()
      const a2Verdict = a2Attempt.verdict as Record<string, unknown>
      expect(a2Verdict['verdict']).toBe('accept')
      expect((a2Verdict['transition'] as Record<string, unknown>)['score']).toBe(2)
      expect((a2Verdict['scores'] as Record<string, unknown>)['transition']).toBe(2)

      // Action 3 (broken visual_quality < 3): retries with gated_by === 'loose'; kept after rejection with notes === []!
      const a3 = await renderAndWait(stack.baseUrl, worldId, 'Pick up the ceramic mug.')
      expect(a3.view.renders[2]?.status).toBe('done')
      expect(a3.fullState.renders[2]?.clips[0]?.attempts).toHaveLength(2)
      const a3Verdict = a3.fullState.renders[2]!.clips[0]!.attempts[0]!.verdict as Record<string, unknown>
      expect(a3Verdict['verdict']).toBe('retry')
      expect(a3Verdict['gated_by']).toBe('loose')
      expect((a3Verdict['issues'] as string[]).some(s => s.startsWith('Loose gate:'))).toBe(true)
      expect(a3.view.renders[2]?.quality).toEqual({
        rejected_attempts: 2,
        kept_after_rejection: true,
        notes: [],
      })

      // Snapshot memory before Action 4 (unearned reveal).
      const refsBeforeA4 = structuredClone(a3.fullState.references)
      const cameraBeforeA4 = structuredClone(a3.fullState.camera)

      // Action 4 (unearned reveal on all attempts): fails without mutating memory and returns NOT_RENDERED!
      const a4 = await renderAndWait(stack.baseUrl, worldId, 'Lower the hand beside the counter.')
      expect(a4.view.renders[3]?.status).toBe('failed')
      expect(a4.view.renders[3]?.error).toBe(NOT_RENDERED)
      expect(a4.view.renders[3]?.video).toBeNull()
      expect(a4.view.clips_made).toBe(3)
      expect(a4.fullState.references).toEqual(refsBeforeA4)
      expect(a4.fullState.camera).toEqual(cameraBeforeA4)

      // Agent view leaks zero hidden object names or examiner words.
      const serializedView = JSON.stringify(a4.view)
      expect(serializedView).not.toContain('brass key')
      expect(serializedView).not.toContain('white tile backsplash')
      expect(serializedView).not.toContain('severe warping')

      // POST /tool/worlds/:id/finish stitches final.mp4 with exact frame count: 40 + 39 + 39 = 118!
      const finished = await httpJson(
        `${stack.baseUrl}/tool/worlds/${worldId}/finish`,
        { method: 'POST' },
      )
      expect(finished.status).toBe(200)
      expect(finished.body).toEqual({ world_id: worldId, final_video: 'final.mp4' })

      const videoRes = await fetch(`${stack.baseUrl}/tool/worlds/${worldId}/files/final.mp4`)
      expect(videoRes.status).toBe(200)
      expect(videoRes.headers.get('content-type')).toBe('video/mp4')
      const finalMp4Bytes = Buffer.from(await videoRes.arrayBuffer())
      const decodedFinalPath = join(stack.worldsRoot, worldId, 'final.mp4')
      expect(finalMp4Bytes.byteLength).toBeGreaterThan(0)
      const decodedFrames = await stack.ctx.panRender.decodeVideoFrames(decodedFinalPath)
      expect(decodedFrames).toHaveLength(CLIP_FRAME_COUNT + (CLIP_FRAME_COUNT - 1) * 2)
    } finally {
      await stack.dispose()
    }
  })

  it('Level 2: replays the exact same 4-action episode in strict mode, retrying permanence & seam and surfacing NOTE_FOR without leaks', async () => {
    const stack = await bootHarnessStack({
      gateMode: 'strict',
      imagePackingMode: 'contact-sheet',
      videoForRequest: () => cleanMp4,
      kimiResponder: wrapSeamForAction2(makeLevel2ScriptResponder()),
    })

    try {
      expect(stack.ctx.panConsistencyCheck.policy.mode).toBe('strict')

      const created = await httpJson(`${stack.baseUrl}/tool/worlds`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          description: 'A kitchen with an oak countertop, a white ceramic mug, and a small brass key.',
          initial_image_base64: initialImagePng.toString('base64'),
          config: { max_retries: 1, examine_frames: 4 },
        }),
      })
      const worldId = (created.body as { world_id: string }).world_id
      expect((await waitForWorldReady(stack.baseUrl, worldId)).status).toBe('ready')

      // Action 1: retries on permanence -> kept after rejection with NOTE_FOR.permanence!
      const a1 = await renderAndWait(stack.baseUrl, worldId, 'Step closer to the counter.')
      expect(a1.view.renders[0]?.status).toBe('done')
      expect(a1.fullState.renders[0]?.clips[0]?.attempts).toHaveLength(2)
      const a1Verdict = a1.fullState.renders[0]!.clips[0]!.attempts[0]!.verdict as Record<string, unknown>
      expect(a1Verdict['verdict']).toBe('retry')
      expect(a1Verdict['gated_by']).toBe('permanence')
      expect(a1.view.renders[0]?.quality).toEqual({
        rejected_attempts: 2,
        kept_after_rejection: true,
        notes: [NOTE_FOR.permanence],
      })

      // Action 2: retries on transition (seam) -> kept after rejection with NOTE_FOR.transition!
      const a2 = await renderAndWait(stack.baseUrl, worldId, 'Turn toward the ceramic mug.')
      expect(a2.view.renders[1]?.status).toBe('done')
      expect(a2.fullState.renders[1]?.clips[0]?.attempts).toHaveLength(2)
      const a2Verdict = a2.fullState.renders[1]!.clips[0]!.attempts[0]!.verdict as Record<string, unknown>
      expect(a2Verdict['verdict']).toBe('retry')
      expect(a2Verdict['gated_by']).toBe('transition')
      expect(a2.view.renders[1]?.quality).toEqual({
        rejected_attempts: 2,
        kept_after_rejection: true,
        notes: [NOTE_FOR.transition],
      })

      // Action 3: retries on examiner verdict='retry' (2 attempts).
      const a3 = await renderAndWait(stack.baseUrl, worldId, 'Pick up the ceramic mug.')
      expect(a3.view.renders[2]?.status).toBe('done')
      expect(a3.fullState.renders[2]?.clips[0]?.attempts).toHaveLength(2)

      // Action 4: fails on unearned reveal without mutating memory.
      const refsBeforeA4 = structuredClone(a3.fullState.references)
      const a4 = await renderAndWait(stack.baseUrl, worldId, 'Lower the hand beside the counter.')
      expect(a4.view.renders[3]?.status).toBe('failed')
      expect(a4.view.renders[3]?.error).toBe(NOT_RENDERED)
      expect(a4.fullState.references).toEqual(refsBeforeA4)
      const a4Verdict = a4.fullState.renders[3]!.clips[0]!.attempts[0]!.verdict as Record<string, unknown>
      expect(a4Verdict['gated_by']).toBe('reveal')

      // Agent view leaks zero hidden object names or examiner issues.
      const serializedView = JSON.stringify(a4.view)
      expect(serializedView).not.toContain('brass key')
      expect(serializedView).not.toContain('white tile backsplash')
      expect(serializedView).not.toContain('hard jump across the seam')
      expect(serializedView).not.toContain('severe warping')

      // Finish stitches exact 118 frames.
      const finished = await httpJson(
        `${stack.baseUrl}/tool/worlds/${worldId}/finish`,
        { method: 'POST' },
      )
      expect(finished.status).toBe(200)
      const decodedFrames = await stack.ctx.panRender.decodeVideoFrames(
        join(stack.worldsRoot, worldId, 'final.mp4'),
      )
      expect(decodedFrames).toHaveLength(CLIP_FRAME_COUNT + (CLIP_FRAME_COUNT - 1) * 2)
    } finally {
      await stack.dispose()
    }
  })

  it('Level 2: test-only normalizeLegacyVerdict adapter bridges loose <-> task for historical Python parity diffs (L19)', () => {
    // Production GATE_POLICIES strictly owns only `loose` and `strict` (zero `task`).
    expect(Object.keys(GATE_POLICIES).sort()).toEqual(['loose', 'strict'])

    const tsVerdict: ConsistencyVerdict = applyVerdictGates({
      verdict: {
        verdict: 'accept',
        action_status: 'done',
        scores: { prompt_adherence: 4, continuity: 4, plausibility: 4, visual_quality: 2 },
        tracked: [
          { item: 'ceramic mug', kind: 'object', status: 'consistent', before: 'mug', after: 'mug', evidence: 'ok' },
        ],
        extras: [],
        reveals: [],
        issues: ['blurry handle'],
      },
      policy: GATE_POLICIES.loose,
    })

    expect(tsVerdict.verdict).toBe('retry')
    expect(tsVerdict.gated_by).toBe('loose')
    expect(tsVerdict.issues).toContain('Loose gate: visual_quality 2/5: the clip is broken')

    const legacyView = normalizeLegacyVerdict(tsVerdict, 'to-legacy')
    expect(legacyView['gated_by']).toBe('task')
    expect(legacyView['issues']).toEqual([
      'blurry handle',
      'Task gate: visual_quality 2/5: the clip is broken',
    ])

    // Round-trip back from legacy Python `task` verdict matches TS `loose` verdict byte-for-byte.
    expect(normalizeLegacyVerdict(legacyView, 'from-legacy')).toEqual(tsVerdict)
  })

  it('Level 2: M2 start_quality (index > 1) and end_quality Degradation Gate (>= 2.5) run cleanly when @pan/keyframe-repair is disabled', async () => {
    let videoCall = 0
    const stack = await bootHarnessStack({
      gateMode: 'loose',
      imagePackingMode: 'contact-sheet',
      // Deliberately omit imageEditor so PanKeyframeRepairService is NOT mounted (M2 default).
      videoForRequest: () => {
        videoCall++
        // Call 1 (Action 1, attempt 1): clean
        // Call 2 (Action 2, attempt 1): degraded -> triggers Degradation Gate retry!
        // Call 3 (Action 2, attempt 2): clean -> accepted on retry!
        // Call 4 (Action 3, attempt 1): degraded
        // Call 5 (Action 3, attempt 2): degraded -> kept after rejection with NOTE_FOR.degradation!
        // Call 6 (Action 4, attempt 1): clean (starts from Action 3's degraded last_frame -> start_quality >= RESTORE_RATIO!)
        if (videoCall === 2 || videoCall === 4 || videoCall === 5) {
          return degradedMp4
        }
        return cleanMp4
      },
      kimiResponder: (req) => {
        const kind = classifyKimiCall(req)
        if (kind === 'build_world') return makeBuilderPayload()
        if (kind === 'write_segment') return { segment_prompt: 'Steady view of the countertop.', duration_sec: 8 }
        if (kind === 'write_caption') return makeSampleCaption(8, 'Steady view of the countertop')
        if (kind === 'transition') {
          return { score: 5, problems: [], keyframe: { usable: true, problems: [], edit_instruction: '' }, summary: 'Clean.' }
        }
        if (kind === 'examine') {
          return {
            verdict: 'accept',
            scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
            action_status: 'done',
            extras: [],
            reveals: [],
            tracked: [],
            ledger: [],
            what_happened: 'Held steady view.',
            end_state: 'Countertop visible.',
            scene_state: 'Intact.',
            issues: [],
            retry_guidance: '',
          }
        }
        throw new Error(`Unexpected kind ${kind}`)
      },
    })

    try {
      expect(stack.ctx.get('panKeyframeRepair')).toBeUndefined()

      const created = await httpJson(`${stack.baseUrl}/tool/worlds`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          description: 'A kitchen with an oak countertop and a white ceramic mug.',
          initial_image_base64: initialImagePng.toString('base64'),
          config: { max_retries: 1, examine_frames: 4 },
        }),
      })
      const worldId = (created.body as { world_id: string }).world_id
      await waitForWorldReady(stack.baseUrl, worldId)

      // Action 1 (index = 1): start_quality omitted, end_quality recorded with detail_ratio < 2.5.
      const a1 = await renderAndWait(stack.baseUrl, worldId, 'Look at the oak countertop.')
      const a1Attempt = a1.fullState.renders[0]!.clips[0]!.attempts[0]!
      expect(a1Attempt.start_quality).toBeUndefined()
      expect(a1Attempt.end_quality).toBeDefined()
      expect(a1Attempt.end_quality!.detail_ratio).toBeLessThan(DEGRADED_RATIO)
      expect(a1.fullState.renders[0]!.clips[0]!.attempts).toHaveLength(1)

      // Action 2 (index = 2): start_quality recorded; attempt 1 triggers Degradation Gate >= 2.5; attempt 2 recovers.
      const a2 = await renderAndWait(stack.baseUrl, worldId, 'Shift one step left along the counter.')
      const a2Attempts = a2.fullState.renders[1]!.clips[0]!.attempts
      expect(a2Attempts).toHaveLength(2)
      expect(a2Attempts[0]!.start_quality).toBeDefined()
      expect(a2Attempts[0]!.end_quality!.detail_ratio).toBeGreaterThanOrEqual(DEGRADED_RATIO)
      expect((a2Attempts[0]!.verdict as Record<string, unknown>)['verdict']).toBe('retry')
      expect((a2Attempts[0]!.verdict as Record<string, unknown>)['gated_by']).toBe('degradation')
      expect((a2Attempts[1]!.verdict as Record<string, unknown>)['verdict']).toBe('accept')
      expect(a2.view.renders[1]?.quality).toEqual({
        rejected_attempts: 1,
        kept_after_rejection: false,
        notes: [],
      })

      // Action 3 (index = 3): degraded on both attempts -> kept after rejection with NOTE_FOR.degradation!
      const a3 = await renderAndWait(stack.baseUrl, worldId, 'Shift one step right along the counter.')
      expect(a3.fullState.renders[2]!.clips[0]!.attempts).toHaveLength(2)
      expect(a3.view.renders[2]?.quality).toEqual({
        rejected_attempts: 2,
        kept_after_rejection: true,
        notes: [NOTE_FOR.degradation],
      })

      // Action 4 (index = 4): starts from Action 3's degraded last_frame (start_quality >= RESTORE_RATIO);
      // cleanly skips repair because @pan/keyframe-repair is disabled in M2 and completes normally!
      const a4 = await renderAndWait(stack.baseUrl, worldId, 'Step back slightly from the counter.')
      expect(a4.view.renders[3]?.status).toBe('done')
      const a4Attempt = a4.fullState.renders[3]!.clips[0]!.attempts[0]!
      expect(a4Attempt.start_quality!.detail_ratio).toBeGreaterThanOrEqual(RESTORE_RATIO)
      expect(a4Attempt.repair).toMatchObject({
        used: false,
        error: 'no image editor is available',
      })
    } finally {
      await stack.dispose()
    }
  })

  it('Level 2: enforces action gate (major extras and action_status=not_shown) identically across loose and strict modes', () => {
    const majorExtraInput = {
      verdict: 'accept',
      action_status: 'done',
      scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
      tracked: [],
      extras: [{ what: 'opened the closed drawer unasked', severity: 'major', when: 't = 2.0 s' }],
      reveals: [],
      issues: [],
      retry_guidance: '',
    }

    for (const mode of ['loose', 'strict'] as const) {
      const gated = applyVerdictGates({ verdict: majorExtraInput, policy: GATE_POLICIES[mode] })
      expect(gated.verdict).toBe('retry')
      expect(gated.gated_by).toBe('action')
      expect(gated.issues).toContain('The clip does more than was asked: opened the closed drawer unasked')
    }

    const notShownInput = {
      verdict: 'accept',
      action_status: 'not_shown',
      scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
      tracked: [],
      extras: [],
      reveals: [],
      issues: [],
      retry_guidance: '',
    }

    const strictNotShown = applyVerdictGates({ verdict: notShownInput, policy: GATE_POLICIES.strict })
    expect(strictNotShown.verdict).toBe('retry')
    expect(strictNotShown.gated_by).toBe('action')
    expect(strictNotShown.issues).toContain('The action that was asked for is not shown')

    const looseNotShown = applyVerdictGates({ verdict: notShownInput, policy: GATE_POLICIES.loose })
    expect(looseNotShown.verdict).toBe('retry')
    expect(looseNotShown.gated_by).toBe('loose')
    expect(looseNotShown.issues).toContain('Loose gate: action_status is not_shown')
  })
})
