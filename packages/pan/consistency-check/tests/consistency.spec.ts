/**
 * Permanence tests ported from `test_consistency.py` (all 7 tests).
 * Uses `os.tmpdir()` with `afterEach` cleanup (L12) and zero Python subprocesses (L21).
 */
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import {
  TracedKimiClient,
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type LlmEndpoint,
} from '@pan/kimi-transport'
import PanRenderService, { encodeRgbToPng, sampleIndices, type RgbFrame } from '@pan/render'
import { afterEach, describe, expect, it } from 'vitest'
import PanConsistencyCheckService, {
  consistencyMetric,
  fixGuidance,
  normalizeTracked,
  permanenceScore,
  summarizePermanence,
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
  const dir = mkdtempSync(join(tmpdir(), 'pan-consistency-test-'))
  tempDirs.push(dir)
  return dir
}

function item(
  name: string,
  status = 'consistent',
  kind = 'object',
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  return { item: name, kind, status, before: 'b', after: 'a', ...extra }
}

function solidFrame(width: number, height: number, value: number): RgbFrame {
  const data = new Uint8Array(width * height * 3)
  data.fill(value)
  return { width, height, data }
}

class MockEndpoint implements LlmEndpoint {
  readonly model = 'moonshotai/Kimi-K3'
  readonly calls: ChatCompletionRequest[] = []
  private readonly replies: string[]

  constructor(replies: string[]) {
    this.replies = [...replies]
  }

  async complete(request: ChatCompletionRequest): Promise<ChatCompletionResponse> {
    this.calls.push(request)
    const content = this.replies.shift()
    if (content === undefined) {
      throw new Error('MockEndpoint ran out of replies.')
    }
    return {
      content,
      reasoning: '',
      tool_calls: [],
      finish_reason: 'stop',
      usage: { total_tokens: 1 },
    }
  }
}

describe('permanence consistency (ported from test_consistency.py)', () => {
  it('1. repairs statuses, kinds, and severities and drops unnamed items', () => {
    const tracked = normalizeTracked([
      item('pot', 'vanished'),
      item('packet', 'appeared'),
      item('hob', 'changed', 'scene', { severity: 'minor' }),
      item('pan', 'changed', 'object', { severity: 'minor' }),
      { item: 'tap', status: 'same', kind: 'furniture' },
      { item: '', status: 'changed' },
      'nonsense',
    ])

    expect(tracked.map(entry => entry.item)).toEqual(['pot', 'packet', 'hob', 'pan', 'tap'])
    expect(tracked[0]?.severity).toBe('major')
    expect(tracked[1]?.severity).toBe('minor')
    // Fixed scene violations are always overruled to major; minor object violations stay minor.
    expect(tracked[2]?.severity).toBe('major')
    expect(tracked[3]?.severity).toBe('minor')
    expect(tracked[4]?.status).toBe('consistent')
    expect(tracked[4]?.kind).toBe('object')
    expect('severity' in tracked[4]!).toBe(false)
    expect(normalizeTracked(null)).toEqual([])
  })

  it('2. counts violations overall and by kind', () => {
    const tracked = normalizeTracked([
      item('pot'),
      item('pan', 'moved_as_described'),
      item('cup', 'vanished'),
      item('sink', 'consistent', 'scene'),
      item('hob', 'changed', 'scene'),
    ])

    const metric = consistencyMetric(tracked)

    expect([metric.tracked, metric.consistent, metric.violations, metric.major]).toEqual([5, 3, 2, 2])
    expect(metric.ratio).toBe(0.6)
    expect(metric.object_ratio).toBe(0.667)
    expect(metric.scene_ratio).toBe(0.5)
    expect(metric.violation_items.map(entry => entry.item)).toEqual(['cup', 'hob'])
    expect(consistencyMetric([]).ratio).toBeNull()
  })

  it('3. steps permanence score down with major violations and the broken share', () => {
    const score = (statuses: string[], severities?: string[]): number | null => {
      const items = statuses.map((s, n) =>
        item(`i${n}`, s, 'object', severities && s !== 'consistent' ? { severity: severities[n] } : {}),
      )
      return permanenceScore(consistencyMetric(normalizeTracked(items)))
    }

    expect(score(['consistent', 'consistent'])).toBe(5)
    expect(score([...Array<string>(9).fill('consistent'), 'appeared'])).toBe(4) // 1 minor violation in 10 items
    expect(score([...Array<string>(9).fill('consistent'), 'changed'])).toBe(3) // 1 major violation in 10 items
    expect(score(['consistent', 'changed', 'vanished'])).toBe(1)
    expect(permanenceScore(consistencyMetric([]))).toBeNull()
  })

  it('4. restates each broken item as it stood before in fixGuidance', () => {
    const metric = consistencyMetric(
      normalizeTracked([item('hob', 'changed', 'scene', { before: 'two burners', after: 'four burners' })]),
    )

    const text = fixGuidance(metric)

    expect(text).toContain('hob (changed)')
    expect(text).toContain('two burners')
    expect(text).toContain('four burners')
  })

  it('5. summarizes and pools the kept chunks', () => {
    const good = consistencyMetric(normalizeTracked([item('a'), item('b')]))
    const bad = consistencyMetric(normalizeTracked([item('a'), item('b', 'vanished')]))

    const summary = summarizePermanence([good, bad, null])

    expect(summary.chunks_scored).toBe(2)
    expect(summary.tracked).toBe(4)
    expect(summary.violations).toBe(1)
    expect(summary.pooled_ratio).toBe(0.75)
    expect(summary.mean_ratio).toBe(0.75)
    expect(summary.min_ratio).toBe(0.5)
    expect(summarizePermanence([]).pooled_ratio).toBeNull()
  })

  it('6. samples examination frames evenly including the last and encodes valid JPEGs', async () => {
    const root = new Context()
    roots.push(root)
    new DvFfmpeg(root, {
      ffmpegPath: FFMPEG_PATH,
      ffprobePath: FFPROBE_PATH,
      outputLimitBytes: 1_048_576,
    })
    new DvFastvideoGeneration(root, {
      baseUrl: 'http://127.0.0.1:9',
      modelFacts: PAN2_FACTS,
      discoverOutputCapabilities: false,
      task: null,
    })
    const render = new PanRenderService(root)

    const frames = Array.from({ length: 49 }, (_, n) => solidFrame(48, 32, 10 + n))
    const indices = sampleIndices(frames.length, 3)
    const sampled = await Promise.all(
      indices.map(async idx => ({
        seconds: Math.round((idx / 24) * 10) / 10,
        jpeg: await render.encodeRgbToJpeg(frames[idx]!),
      })),
    )

    expect(sampled.map(s => s.seconds)).toEqual([0.0, 1.0, 2.0])
    expect(sampled.every(s => s.jpeg[0] === 0xff && s.jpeg[1] === 0xd8)).toBe(true)
  })

  it('7. scores examiner tracked items across attempts, preserves problem_at_s, and aggregates permanence', async () => {
    const dir = makeTempDir()
    const root = new Context()
    roots.push(root)
    const ffmpeg = new DvFfmpeg(root, {
      ffmpegPath: FFMPEG_PATH,
      ffprobePath: FFPROBE_PATH,
      outputLimitBytes: 1_048_576,
    })
    new DvFastvideoGeneration(root, {
      baseUrl: 'http://127.0.0.1:9',
      modelFacts: PAN2_FACTS,
      discoverOutputCapabilities: false,
      task: null,
    })
    const render = new PanRenderService(root)
    const checker = new PanConsistencyCheckService(root, { gateMode: 'strict' })

    const startImagePath = join(dir, 'first.png')
    writeFileSync(startImagePath, await encodeRgbToPng(ffmpeg, solidFrame(48, 32, 90)))
    const sampleJpeg = await render.encodeRgbToJpeg(solidFrame(48, 32, 100))

    const reply1 = JSON.stringify({
      verdict: 'accept',
      action_status: 'done',
      scores: { prompt_adherence: 4, continuity: 4, plausibility: 4, visual_quality: 4 },
      tracked: [
        item('pot'),
        item('hob', 'changed', 'scene', { severity: 'major', problem_at_s: 21.8 }),
      ],
      summary: 'The hob drifts.',
    })
    const reply2 = JSON.stringify({
      verdict: 'accept',
      action_status: 'done',
      scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
      tracked: [item('pot'), item('hob')],
      summary: 'Fine.',
    })

    const endpoint = new MockEndpoint([reply1, reply2])
    const session = new TracedKimiClient({
      role: 'examiner',
      traceDir: join(dir, 'traces'),
      endpoint,
      imagePacking: { mode: 'native' },
    })

    const baseParams = {
      action: 'make pasta',
      durationSec: 12,
      segmentPrompt: 'Make pasta on the hob.',
      worldView: { scene: 'kitchen', layout: 'hob ahead', camera: { position: 'at hob', facing: 'north' } },
      inventory: null,
      references: [],
      history: [],
      historyClips: 4,
      index: 1,
      startImagePath,
      sampledFrames: [{ seconds: 0.0, jpeg: sampleJpeg }],
      examinerPrompt: 'Examine this clip.',
    }

    const v1 = await checker.examineAttempt(session, { ...baseParams, attempt: 1 })
    const v2 = await checker.examineAttempt(session, { ...baseParams, attempt: 2 })

    expect(v1.permanence.ratio).toBe(0.5)
    expect(v1.scores?.permanence).toBe(2)
    expect(v1.tracked[1]?.problem_at_s).toBe(21.8)
    expect(v1.verdict).toBe('retry')
    expect(v1.gated_by).toBe('permanence')

    expect(v2.scores?.permanence).toBe(5)
    expect(v2.verdict).toBe('accept')

    const summary = summarizePermanence([v1.permanence, v2.permanence])
    expect(summary.pooled_ratio).toBe(0.75)
    expect(summary.min_ratio).toBe(0.5)

    // Verify Level 1 Python json.dumps wire parity (": ", ", ", and float duration_sec: 12.0) (D1-examine)
    const userContent = endpoint.calls[0]?.messages[1]?.content
    expect(Array.isArray(userContent)).toBe(true)
    const textParts = (userContent as Array<{ type: string; text?: string }>)
      .filter(part => part.type === 'text' && typeof part.text === 'string')
      .map(part => part.text ?? '')
    expect(textParts).toContain('t = 0.0 s')
    const jsonPayloadText = textParts[textParts.length - 1] ?? ''
    expect(jsonPayloadText).toContain('"action": "make pasta", "duration_sec": 12.0, ')
    expect(jsonPayloadText).toContain('"world": {"scene": "kitchen", "layout": "hob ahead", ')
    expect(jsonPayloadText).toContain('"inventory": null, "references": [], "history": []')
  })
})
