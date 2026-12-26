/** PAN2 / FastPAN2 additive options and negative-caption duration stamping in `@dv/fastvideo-generation-client`. */
import { createHash } from 'node:crypto'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Context } from '@deepseek-ai/cordis'
import { afterEach, describe, expect, it } from 'vitest'
import DvFastvideoGeneration, {
  loadNegativeCaption,
  renderNegativeDuration,
  type Config,
  type ModelFactsConfig,
  type SegmentRequest,
} from '../src/index.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const SHIPPED_NEGATIVE_PATH = join(HERE, '..', 'assets', 'pan2_negative_prompt.json')
const REFERENCE_NEGATIVE_PATH =
  '/mnt/weka/shrd/wm/matt/fastpan-world-gym/dreamverse/src/apps/dreamverse/dreamverse/prompts/pan2_negative_prompt.json'
const EXPECTED_NEGATIVE_SHA256 = 'ce60ed8b636fa866556ffd41b77e3f55bed6245dc248d6d4e3ee667b802f8d89'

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
  const dir = mkdtempSync(join(tmpdir(), 'dv-fv-pan2-'))
  tempDirs.push(dir)
  return dir
}

function makeClient(
  config: Partial<Config>,
  onBody: (body: Record<string, unknown>) => void,
): DvFastvideoGeneration {
  const root = new Context()
  roots.push(root)
  const fetcher: typeof globalThis.fetch = async (_input, init) => {
    const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
    onBody(body)
    return new Response(Buffer.from('MP4DATA'), {
      status: 200,
      headers: { 'content-type': 'video/mp4' },
    })
  }
  return new DvFastvideoGeneration(root, {
    baseUrl: 'http://fastvideo.invalid',
    modelFacts: PAN2_FACTS,
    ...config,
  }, fetcher)
}

function baseSegment(updates: Partial<SegmentRequest> = {}): SegmentRequest {
  return {
    prompt: '{"events":[]}',
    frameWidth: 1248,
    frameHeight: 704,
    numFrames: 481,
    references: [{ mimeType: 'image/png', bytes: Buffer.from([0x89, 0x50, 0x4e, 0x47]) }],
    ...updates,
  }
}

describe('negative caption loading and duration stamping', () => {
  it('loads a negative caption file as compact one-line JSON and rejects malformed or non-object JSON', () => {
    const dir = makeTempDir()
    const validPath = join(dir, 'neg.json')
    writeFileSync(validPath, JSON.stringify({ video_style: 'blur, café', events: [{ time_range_sec: '0 to 10' }] }, null, 2), 'utf-8')
    const compact = loadNegativeCaption(validPath)
    expect(compact).not.toContain('\n')
    expect(compact).toBe('{"video_style":"blur, café","events":[{"time_range_sec":"0 to 10"}]}')

    const brokenPath = join(dir, 'broken.json')
    writeFileSync(brokenPath, '{', 'utf-8')
    expect(() => loadNegativeCaption(brokenPath)).toThrow('not valid JSON')

    const arrayPath = join(dir, 'list.json')
    writeFileSync(arrayPath, '[1, 2]', 'utf-8')
    expect(() => loadNegativeCaption(arrayPath)).toThrow('JSON object')
  })

  it('stamps every time_range_sec recursively with (numFrames - 1) / fps in general g-format', () => {
    const template = loadNegativeCaption(SHIPPED_NEGATIVE_PATH)
    const rendered20 = JSON.parse(renderNegativeDuration(template, 481, 24)) as Record<string, unknown>
    const orig = JSON.parse(template) as Record<string, unknown>

    const events = rendered20.events as Array<Record<string, unknown>>
    const ev0 = events[0]!
    expect(ev0.time_range_sec).toBe('0 to 20')
    expect((ev0.camera_motion as Array<Record<string, unknown>>)[0]!.time_range_sec).toBe('0 to 20')
    expect((ev0.contained_actions as Array<Record<string, unknown>>)[0]!.time_range_sec).toBe('0 to 20')

    // Only the three time_range_sec fields change.
    ev0.time_range_sec = '0 to 10'
    ;(ev0.camera_motion as Array<Record<string, unknown>>)[0]!.time_range_sec = '0 to 10'
    ;(ev0.contained_actions as Array<Record<string, unknown>>)[0]!.time_range_sec = '0 to 10'
    expect(rendered20).toEqual(orig)

    // Check 8s and fractional durations.
    const rendered8 = JSON.parse(renderNegativeDuration(template, 193, 24)) as { events: Array<{ time_range_sec: string }> }
    expect(rendered8.events[0]!.time_range_sec).toBe('0 to 8')
    const renderedFrac = JSON.parse(renderNegativeDuration(template, 149, 24)) as { events: Array<{ time_range_sec: string }> }
    expect(renderedFrac.events[0]!.time_range_sec).toBe('0 to 6.16667')
  })

  it('leaves empty, plain-text, or non-object negative prompts untouched', () => {
    expect(renderNegativeDuration('', 481, 24)).toBe('')
    expect(renderNegativeDuration('blur, noise', 481, 24)).toBe('blur, noise')
    expect(renderNegativeDuration('[1, 2]', 481, 24)).toBe('[1, 2]')
  })

  it('ships pan2_negative_prompt.json byte-for-byte identical to the reference asset', () => {
    const shippedBytes = readFileSync(SHIPPED_NEGATIVE_PATH)
    const shippedHash = createHash('sha256').update(shippedBytes).digest('hex')
    expect(shippedHash).toBe(EXPECTED_NEGATIVE_SHA256)

    const referenceBytes = readFileSync(REFERENCE_NEGATIVE_PATH)
    const referenceHash = createHash('sha256').update(referenceBytes).digest('hex')
    expect(shippedHash).toBe(referenceHash)
    expect(shippedBytes.equals(referenceBytes)).toBe(true)
  })
})

describe('DvFastvideoGeneration PAN2 config defaults and wire payload', () => {
  it('exposes defaults and omits sampling/negative keys from wire body when unset', async () => {
    const bodies: Record<string, unknown>[] = []
    const client = makeClient({}, body => bodies.push(body))

    expect(client.defaults).toEqual({
      fps: 24,
      baseSeed: 1000,
      negativePromptTemplate: null,
    })

    await client.generateSegment(baseSegment({ seed: 1000 }))
    expect(bodies).toHaveLength(1)
    expect(bodies[0]).not.toHaveProperty('num_inference_steps')
    expect(bodies[0]).not.toHaveProperty('guidance_scale')
    expect(bodies[0]).not.toHaveProperty('negative_prompt')
    expect(bodies[0]).not.toHaveProperty('task')
    expect(bodies[0]).toMatchObject({ model: 'fastpan2', seed: 1000, width: 1248, height: 704, num_frames: 481 })
  })

  it('sends num_inference_steps, guidance_scale, and duration-stamped negative_prompt when configured', async () => {
    const bodies: Record<string, unknown>[] = []
    const client = makeClient({
      fps: 24,
      baseSeed: 2000,
      numInferenceSteps: 50,
      guidanceScale: 3.0,
      negativePromptPath: SHIPPED_NEGATIVE_PATH,
    }, body => bodies.push(body))

    expect(client.defaults).toMatchObject({
      fps: 24,
      baseSeed: 2000,
      numInferenceSteps: 50,
      guidanceScale: 3.0,
    })
    expect(client.defaults.negativePromptTemplate).not.toBeNull()

    await client.generateSegment(baseSegment({ numFrames: 241 }))
    expect(bodies[0]).toMatchObject({
      num_inference_steps: 50,
      guidance_scale: 3.0,
    })
    const stamped = JSON.parse(String(bodies[0]!.negative_prompt)) as { events: Array<{ time_range_sec: string }> }
    expect(stamped.events[0]!.time_range_sec).toBe('0 to 10')

    // Per-request overrides take precedence over config defaults.
    await client.generateSegment(baseSegment({
      numFrames: 193,
      numInferenceSteps: 8,
      guidanceScale: 1.0,
      negativePrompt: 'custom negative',
    }))
    expect(bodies[1]).toMatchObject({
      num_inference_steps: 8,
      guidance_scale: 1.0,
      negative_prompt: 'custom negative',
    })
  })

  it('disables negative_prompt when negativePromptPath is "none" or null, while honoring explicit request.negativePrompt', async () => {
    const bodies: Record<string, unknown>[] = []
    const client = makeClient({
      numInferenceSteps: 8,
      guidanceScale: 1.0,
      negativePromptPath: 'none',
    }, body => bodies.push(body))

    expect(client.defaults.negativePromptTemplate).toBeNull()
    await client.generateSegment(baseSegment())
    expect(bodies[0]).toMatchObject({ num_inference_steps: 8, guidance_scale: 1.0 })
    expect(bodies[0]).not.toHaveProperty('negative_prompt')

    await client.generateSegment(baseSegment({ negativePrompt: 'explicit' }))
    expect(bodies[1]).toMatchObject({ negative_prompt: 'explicit' })
  })

  it('validates M2 fastpan2 and full pan2 configurations via DvFastvideoGeneration.Config schema', () => {
    const m2 = DvFastvideoGeneration.Config({
      baseUrl: 'http://127.0.0.1:8029',
      modelFacts: PAN2_FACTS,
      numInferenceSteps: 8,
      guidanceScale: 1.0,
      negativePromptPath: null,
    })
    expect(m2).toMatchObject({
      fps: 24,
      baseSeed: 1000,
      numInferenceSteps: 8,
      guidanceScale: 1.0,
      negativePromptPath: null,
    })
    expect(m2.task ?? null).toBeNull()

    const pan2 = DvFastvideoGeneration.Config({
      baseUrl: 'http://127.0.0.1:8029',
      modelFacts: { ...PAN2_FACTS, modelId: 'pan2' },
      numInferenceSteps: 50,
      guidanceScale: 3.0,
      negativePromptPath: SHIPPED_NEGATIVE_PATH,
    })
    expect(pan2).toMatchObject({
      fps: 24,
      baseSeed: 1000,
      numInferenceSteps: 50,
      guidanceScale: 3.0,
      negativePromptPath: SHIPPED_NEGATIVE_PATH,
    })
  })
})
