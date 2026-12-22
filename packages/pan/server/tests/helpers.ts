/**
 * Shared Cordis test harness, fake LLM endpoint, synthetic `@dv/ffmpeg` FastVideo mock,
 * and fixture builders for `@pan/server` unit and HTTP route tests.
 *
 * Uses `os.tmpdir()` exclusively with deterministic cleanup and zero Python subprocesses.
 */
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import WebServer from '@deepseek-ai/dsh-host-webserver'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import PanConsistencyCheckService, { type GateMode } from '@pan/consistency-check'
import PanKimiTransportService, {
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type LlmEndpoint,
} from '@pan/kimi-transport'
import PanPromptWriterService, {
  compactCaptionJson,
  wrapPlainPromptAsCaption,
} from '@pan/prompt-writer'
import PanRenderService, { encodeRgbToJpeg, type RgbFrame } from '@pan/render'
import PanWorldStateService, { parseWorldConfig } from '@pan/world-state'
import PanServerService, {
  WorldHarnessInstance,
  type HarnessServices,
  type WorldManager,
} from '../src/index.ts'

export const FFMPEG_PATH = process.env.DV_FFMPEG || 'ffmpeg'
export const FFPROBE_PATH = process.env.DV_FFPROBE || 'ffprobe'

export const FRAMES = 17
export const DEFAULT_WIDTH = 48
export const DEFAULT_HEIGHT = 32
export const DEFAULT_BASE_SEED = 1000

export const GOOD_SEAM = JSON.stringify({
  score: 5,
  problems: [],
  keyframe: { usable: true, problems: [], edit_instruction: '' },
  summary: 'clean',
})

export const BUILDER_REPLY = JSON.stringify({
  scene: 'a small room seen from a desk',
  layout: 'the desk is against the north wall; behind the person is a shelf unit; a door is to the right',
  camera: { position: 'standing at the desk', facing: 'north, at the desk' },
  inventory: {
    fixed_scene: ['a desk with two drawers against the north wall'],
    objects: [
      { name: 'mug', where: 'on the desk', count: 1, appearance: 'a white mug', off_screen: false },
      { name: 'toolbox', where: 'in the bottom drawer', count: 1, appearance: 'a red metal toolbox', off_screen: true },
    ],
    areas: [
      {
        name: 'the bottom drawer',
        where: 'under the desk top, right side',
        appearance: 'a plain wooden drawer',
        contains: ['toolbox'],
      },
    ],
  },
  placements: [{ object: 'toolbox', place: 'the bottom drawer', reason: 'tools are kept in drawers' }],
})

export const LEAK = [
  {
    name: 'toolbox',
    earned: false,
    when: '5 s',
    evidence: 'the drawer swings open and the toolbox shows',
  },
]

export function writerReply(prompt: string, seconds: number | string = 12): string {
  return JSON.stringify({ segment_prompt: prompt, duration_sec: seconds, notes: 'n' })
}

export function captionReply(): string {
  return JSON.stringify({ caption: compactCaptionJson(wrapPlainPromptAsCaption('a caption', 12.0)) })
}

export function trackedItems(...statuses: string[]): Array<Record<string, unknown>> {
  return statuses.map((status, index) => ({
    item: `item${index}`,
    kind: 'object',
    status,
    before: 'as before',
    after: 'different',
    severity: 'major',
  }))
}

export interface ExaminedOptions {
  verdict?: string
  action_status?: string
  extras?: unknown[]
  tracked?: unknown[]
  reveals?: unknown[]
  issues?: string[]
  scores?: Record<string, number>
  [key: string]: unknown
}

export function examinedReply(options: ExaminedOptions = {}): string {
  const {
    verdict = 'accept',
    action_status = 'done',
    extras = [],
    tracked = trackedItems('consistent'),
    issues = verdict === 'retry' ? ['something is wrong'] : [],
    scores = { prompt_adherence: 4, continuity: 4, plausibility: 4, visual_quality: 4 },
    ...rest
  } = options
  return JSON.stringify({
    verdict,
    scores,
    action_status,
    extras,
    camera: { position: 'standing at the desk', facing: 'down at the open bottom drawer' },
    tracked,
    ledger: [
      {
        item: 'toolbox',
        state: 'in the open bottom drawer',
        appearance: 'a red metal toolbox with a black handle',
      },
    ],
    what_happened: 'the person opens the bottom drawer',
    end_state: 'the drawer is open',
    scene_state: 'the toolbox is in the open drawer',
    issues,
    retry_guidance: verdict === 'retry' ? 'show only the drawer opening' : '',
    ...rest,
  })
}

export type QueuedReply =
  | string
  | ((request: ChatCompletionRequest, signal?: AbortSignal) => string | Promise<string>)

export class QueuedLlmEndpoint implements LlmEndpoint {
  readonly model = 'moonshotai/Kimi-K3'
  readonly calls: ChatCompletionRequest[] = []
  private readonly queue: QueuedReply[]

  constructor(replies: readonly QueuedReply[] = []) {
    this.queue = [...replies]
  }

  push(...replies: QueuedReply[]): void {
    this.queue.push(...replies)
  }

  async complete(request: ChatCompletionRequest, signal?: AbortSignal): Promise<ChatCompletionResponse> {
    this.calls.push(request)
    const next = this.queue.shift()
    if (next === undefined) {
      throw new Error(`QueuedLlmEndpoint ran out of replies after ${this.calls.length} calls.`)
    }
    const content = typeof next === 'function' ? await next(request, signal) : next
    return {
      content,
      reasoning: '',
      tool_calls: [],
      finish_reason: 'stop',
      usage: { total_tokens: 1 },
    }
  }
}

/** Extract the parsed JSON payload from the final text part of every call whose system prompt includes `marker`. */
export function extractPayloads(
  calls: readonly ChatCompletionRequest[],
  marker: string,
): Array<Record<string, unknown>> {
  const out: Array<Record<string, unknown>> = []
  for (const call of calls) {
    const system = call.messages[0]
    const user = call.messages[1]
    if (!system || !user || typeof system.content !== 'string' || !system.content.includes(marker)) {
      continue
    }
    if (Array.isArray(user.content)) {
      const textParts = user.content.filter(
        (part): part is { type: 'text'; text: string } => part.type === 'text',
      )
      const last = textParts[textParts.length - 1]
      if (last !== undefined) {
        out.push(JSON.parse(last.text) as Record<string, unknown>)
      }
    } else if (typeof user.content === 'string') {
      out.push(JSON.parse(user.content) as Record<string, unknown>)
    }
  }
  return out
}

export function solidFrame(width: number, height: number, shade: number): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  data.fill(shade & 0xff)
  return { width, height, data }
}

export async function encodeSolidJpeg(
  ffmpeg: DvFfmpeg,
  width = DEFAULT_WIDTH,
  height = DEFAULT_HEIGHT,
  shade = 90,
): Promise<Buffer> {
  return await encodeRgbToJpeg(ffmpeg, solidFrame(width, height, shade), 88)
}

export async function encodeSolidMp4(
  ffmpeg: DvFfmpeg,
  width: number,
  height: number,
  frameCount: number,
  shade: number,
  fps: number,
): Promise<Buffer> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-server-synth-mp4-'))
  try {
    const rawPath = join(dir, 'in.raw')
    const frameBytes = width * height * 3
    const raw = Buffer.alloc(frameBytes * frameCount, shade & 0xff)
    await writeFile(rawPath, raw)
    const rate = String(Math.max(1, Math.round(fps)))
    const result = await ffmpeg.run({
      argv: [
        'ffmpeg', '-y', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', `${width}x${height}`, '-r', rate,
        '-i', '{{in:0}}',
        '-c:v', 'libx264', '-crf', '18', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p',
        '{{out:clip.mp4}}',
      ],
      inputs: [rawPath],
      outputs: ['clip.mp4'],
      dir,
    })
    return await readFile(result.outputs[0]!)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

export function decodeDataUrlBytes(dataUrl: string): Buffer {
  const comma = dataUrl.indexOf(',')
  if (comma === -1) {
    throw new Error(`Expected data URL, got: ${dataUrl.slice(0, 60)}`)
  }
  return Buffer.from(dataUrl.slice(comma + 1), 'base64')
}

export interface RecordedGenerationCall {
  prompt: string
  seed: number | undefined
  num_frames: number
  width: number
  height: number
  image_reference: Array<{ image_url: string }> | undefined
  rawBody: Record<string, unknown>
}

export interface Deferred<T = void> {
  readonly promise: Promise<T>
  resolve: (value: T) => void
  reject: (err: unknown) => void
}

export function createDeferred<T = void>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (err: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

export interface TestHarnessOptions {
  replies?: readonly QueuedReply[]
  gateMode?: GateMode
  fps?: number
  longestSeconds?: number
  baseSeed?: number
  operatorToken?: string
  pollIntervalMs?: number
  maxWaitSeconds?: number
  maxActionChars?: number
  onGenerate?: (body: Record<string, unknown>, callNumber: number) => void | Promise<void>
}

export interface TestHarness {
  readonly root: Context
  readonly tempDir: string
  readonly worldsRoot: string
  readonly ffmpeg: DvFfmpeg
  readonly llm: QueuedLlmEndpoint
  readonly generationCalls: RecordedGenerationCall[]
  readonly services: HarnessServices
  readonly manager: WorldManager
  readonly server: PanServerService
  readonly webServer: WebServer
  readonly baseUrl: string
  createWorldInstance(options?: {
    worldId?: string
    maxRetries?: number
    examineFrames?: number
    promptVersion?: string
  }): Promise<{
    world: WorldHarnessInstance
    worldDir: string
    initialImagePath: string
  }>
  makeInitialImageBytes(shade?: number): Promise<Buffer>
  dispose(): Promise<void>
}

function buildTestModelFacts(longestSeconds: number, fps: number): ModelFactsConfig {
  const maxSec = Math.max(1, Math.round(longestSeconds))
  const numFramesByDurationSec: Record<string, number> = {}
  for (let sec = 1; sec <= maxSec; sec++) {
    numFramesByDurationSec[String(sec)] = sec * fps + 1
  }
  return {
    modelId: 'fastpan2-test',
    frameSizes: { '16:9': { '48x32': [DEFAULT_WIDTH, DEFAULT_HEIGHT] } },
    numFramesByDurationSec,
    maxReferences: 1,
    referenceMediaTypes: { image: { maxCount: 1 } },
  }
}

/**
 * Boot a full Cordis test stack mounting `DvFfmpeg`, mock-fetch `DvFastvideoGeneration`,
 * `PanWorldStateService`, `PanKimiTransportService`, `PanPromptWriterService`, `PanRenderService`,
 * `PanConsistencyCheckService`, `WebServer` (`127.0.0.1:0`), and `PanServerService`.
 */
export async function createTestHarness(options: TestHarnessOptions = {}): Promise<TestHarness> {
  const tempDir = mkdtempSync(join(tmpdir(), 'pan-server-test-'))
  const worldsRoot = join(tempDir, 'worlds')
  const fps = options.fps ?? 8
  const longestSeconds = options.longestSeconds ?? 20
  const baseSeed = options.baseSeed ?? DEFAULT_BASE_SEED
  const gateMode = options.gateMode ?? 'strict'

  const root = new Context()
  const llm = new QueuedLlmEndpoint(options.replies ?? [])
  const generationCalls: RecordedGenerationCall[] = []
  const mp4Cache = new Map<number, Buffer>()

  const ffmpeg = new DvFfmpeg(root, {
    ffmpegPath: FFMPEG_PATH,
    ffprobePath: FFPROBE_PATH,
    outputLimitBytes: 1_048_576,
  })

  const modelFacts = buildTestModelFacts(longestSeconds, fps)
  new DvFastvideoGeneration(
    root,
    {
      baseUrl: 'http://fastvideo.invalid',
      modelFacts,
      fps,
      baseSeed,
      negativePromptPath: null,
    },
    async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url
      if (url.endsWith('/v1/model_info')) {
        return Response.json({ served_model_name: modelFacts.modelId })
      }
      const bodyText = typeof init?.body === 'string' ? init.body : '{}'
      const rawBody = JSON.parse(bodyText) as Record<string, unknown>
      const callNumber = generationCalls.length + 1
      generationCalls.push({
        prompt: typeof rawBody['prompt'] === 'string' ? rawBody['prompt'] : '',
        seed: typeof rawBody['seed'] === 'number' ? rawBody['seed'] : undefined,
        num_frames: Number(rawBody['num_frames'] ?? 0),
        width: Number(rawBody['width'] ?? 0),
        height: Number(rawBody['height'] ?? 0),
        image_reference: Array.isArray(rawBody['image_reference'])
          ? (rawBody['image_reference'] as Array<{ image_url: string }>)
          : undefined,
        rawBody,
      })
      if (options.onGenerate) {
        await options.onGenerate(rawBody, callNumber)
      }
      const shade = (40 * callNumber) & 0xff
      let mp4 = mp4Cache.get(shade)
      if (mp4 === undefined) {
        mp4 = await encodeSolidMp4(ffmpeg, DEFAULT_WIDTH, DEFAULT_HEIGHT, FRAMES, shade, fps)
        mp4Cache.set(shade, mp4)
      }
      return new Response(new Uint8Array(mp4), {
        status: 200,
        headers: { 'content-type': 'video/mp4', 'x-inference-time-s': '0.1' },
      })
    },
  )

  const worldState = new PanWorldStateService(root, { worldsRoot })
  const kimiTransport = new PanKimiTransportService(
    root,
    {
      endpoint: { kind: 'openai-compatible', baseUrl: 'http://unused', model: llm.model },
      imagePacking: { mode: 'native' },
    },
    { endpoint: llm },
  )
  const promptWriter = new PanPromptWriterService(root, {})
  const render = new PanRenderService(root)
  const consistencyCheck = new PanConsistencyCheckService(root, { gateMode })

  await root.plugin(WebServer, { host: '127.0.0.1', port: 0 })
  await root.plugin(PanServerService, {
    operatorToken: options.operatorToken ?? '',
    pollIntervalMs: options.pollIntervalMs ?? 20,
    ...(options.maxWaitSeconds !== undefined ? { maxWaitSeconds: options.maxWaitSeconds } : {}),
    ...(options.maxActionChars !== undefined ? { maxActionChars: options.maxActionChars } : {}),
  })

  const server = root.panServer
  const webServer = root.webServer
  const services: HarnessServices = {
    worldState,
    kimiTransport,
    promptWriter,
    render,
    consistencyCheck,
    getKeyframeRepair: () => root.get('panKeyframeRepair'),
  }

  let initialJpegCache: Buffer | undefined
  const makeInitialImageBytes = async (shade = 90): Promise<Buffer> => {
    if (shade === 90 && initialJpegCache !== undefined) {
      return initialJpegCache
    }
    const bytes = await encodeSolidJpeg(ffmpeg, DEFAULT_WIDTH, DEFAULT_HEIGHT, shade)
    if (shade === 90) {
      initialJpegCache = bytes
    }
    return bytes
  }

  const createWorldInstance: TestHarness['createWorldInstance'] = async (instanceOpts = {}) => {
    const worldId = instanceOpts.worldId ?? 'w1'
    const worldDir = join(tempDir, 'world')
    const inputsDir = join(worldDir, 'inputs')
    await mkdir(inputsDir, { recursive: true })
    const initialImagePath = join(inputsDir, 'initial_image.jpg')
    const jpeg = await makeInitialImageBytes(90)
    writeFileSync(initialImagePath, jpeg)

    const config = parseWorldConfig({
      max_retries: instanceOpts.maxRetries ?? 1,
      examine_frames: instanceOpts.examineFrames ?? 4,
      prompt_version: instanceOpts.promptVersion ?? 'w1',
    })
    const prompts = promptWriter.loadPrompts(config.prompt_version)
    const session = kimiTransport.createSession({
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
      services,
    })
    return { world, worldDir, initialImagePath }
  }

  const dispose = async (): Promise<void> => {
    await server.waitForIdle()
    await root.fiber.dispose()
    rmSync(tempDir, { recursive: true, force: true })
  }

  return {
    root,
    tempDir,
    worldsRoot,
    ffmpeg,
    llm,
    generationCalls,
    services,
    manager: server.manager,
    server,
    webServer,
    baseUrl: `http://${webServer.host}:${webServer.port}`,
    createWorldInstance,
    makeInitialImageBytes,
    dispose,
  }
}

export function readFileBytes(filePath: string): Buffer {
  return readFileSync(filePath)
}
