import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { pythonJsonDumps, type AskJsonParams, type TracedKimiSession } from '@pan/kimi-transport'
import { afterEach, describe, expect, it } from 'vitest'
import * as promptWriterModule from '../src/index.ts'
import {
  availableWorldVersions,
  CAPTION_REFERENCES_RULE,
  CLIP_SECONDS,
  clipSecondsFor,
  DEFAULT_PROMPTS_DIR,
  framesFor,
  loadCaptionPolicyPrompt,
  loadWorldPrompts,
  PanPromptWriterService,
  wrapPlainPromptAsCaption,
} from '../src/index.ts'

const REFERENCE_PROMPTS_DIR =
  '/mnt/weka/shrd/wm/matt/fastpan-world-gym/dreamverse/src/apps/dreamverse/dreamverse/prompts'

const SHIPPED_PROMPT_FILES = [
  'world/builder_w1.md',
  'world/writer_w1.md',
  'world/examiner_w1.md',
  'world/transition_w1.md',
  'world/repair_check_w1.md',
  'world/restore_w1.md',
  'pan2_caption_reference_policy.md',
] as const

const tempDirs: string[] = []

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-prompt-writer-parity-'))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    await rm(dir, { recursive: true, force: true })
  }
})

function sha256File(filePath: string): string {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

function makeFakeSession(replies: Record<string, unknown>[]): {
  session: TracedKimiSession
  calls: AskJsonParams[]
} {
  const queue = [...replies]
  const calls: AskJsonParams[] = []
  const session: TracedKimiSession = {
    async chat() {
      throw new Error('chat() not expected')
    },
    async askJson(params: AskJsonParams) {
      calls.push(params)
      const next = queue.shift()
      if (!next) {
        throw new Error('No canned reply remaining')
      }
      return next
    },
  }
  return { session, calls }
}

describe('prompts byte-for-byte parity & PanPromptWriterService', () => {
  it('matches SHA-256 byte-for-byte for all 7 reference prompt files (L6)', () => {
    for (const relPath of SHIPPED_PROMPT_FILES) {
      const localPath = join(DEFAULT_PROMPTS_DIR, relPath)
      const refPath = join(REFERENCE_PROMPTS_DIR, relPath)

      expect(existsSync(localPath), `Missing local prompt ${relPath}`).toBe(true)
      expect(existsSync(refPath), `Missing reference prompt ${relPath}`).toBe(true)
      expect(sha256File(localPath), `SHA-256 mismatch for ${relPath}`).toBe(sha256File(refPath))
    }
  })

  it('contains zero negative-caption files or helpers in @pan/prompt-writer (L18)', () => {
    expect(existsSync(join(DEFAULT_PROMPTS_DIR, 'pan2_negative_prompt.json'))).toBe(false)
    expect('loadNegativeCaption' in promptWriterModule).toBe(false)
    expect('renderNegativeDuration' in promptWriterModule).toBe(false)
  })

  it('loads all w1 world prompts, contains zero forbidden scene words, and rejects unknown versions', () => {
    const prompts = loadWorldPrompts('w1')

    expect(availableWorldVersions()).toContain('w1')
    expect(Object.keys(prompts).sort()).toEqual([
      'builder',
      'examiner',
      'repair_check',
      'restore',
      'transition',
      'writer',
    ])

    const combined = Object.values(prompts).join(' ').toLowerCase()
    for (const forbidden of ['hob', 'burner', 'kitchen', 'pasta', 'sink', 'stove', 'boil', 'tile', 'worktop', 'packet']) {
      expect(combined, `Forbidden scene word found: ${forbidden}`).not.toContain(forbidden)
    }

    expect(
      prompts.writer.includes('you do not know its goal') ||
        prompts.examiner.includes("you do not know the agent's goal"),
    ).toBe(true)

    expect(() => loadWorldPrompts('w999')).toThrow(/Unknown world prompt version/)
  })

  it('loads the PAN 2 caption reference policy prompt', () => {
    const policy = loadCaptionPolicyPrompt()

    expect(policy.startsWith('# Video prompt rewriter')).toBe(true)
    expect(policy).toContain('`refined_prompt`')
    expect(policy).toContain('1,480 production-encoder-token soft limit')
  })

  it('snaps clip durations from 8..20 in steps of 2 and computes PAN 2 4k+1 frames', () => {
    expect(CLIP_SECONDS).toEqual([8, 10, 12, 14, 16, 18, 20])
    expect([5, 8, 9, 11, 13, 19, 25, 99].map(v => clipSecondsFor(v, 20))).toEqual([
      8, 8, 8, 10, 12, 18, 20, 20,
    ])
    expect(clipSecondsFor('not a number', 20)).toBe(12)
    expect(clipSecondsFor(null, 20)).toBe(12)
    expect(clipSecondsFor(undefined, 20)).toBe(12)
    expect(clipSecondsFor('', 20)).toBe(12)
    expect(clipSecondsFor('   ', 20)).toBe(12)
    expect(clipSecondsFor(true, 20)).toBe(12)
    expect(clipSecondsFor(false, 20)).toBe(12)
    expect(clipSecondsFor(Number.NaN, 20)).toBe(12)
    expect(clipSecondsFor('14', 20)).toBe(14)
    expect(clipSecondsFor(20, 12)).toBe(12)
    expect(clipSecondsFor(20, 4)).toBe(8)

    expect([8, 10, 20].map(s => framesFor(s, 24))).toEqual([193, 241, 481])
    expect(framesFor(8.5, 24)).toBe(4 * 51 + 1)
  })

  it('buildWorld sends exact Python parts, defaults areas to [], and rejects missing inventory', async () => {
    const dir = await makeTempDir()
    const imagePath = join(dir, 'initial.jpg')
    await writeFile(imagePath, Buffer.from([0xff, 0xd8, 0xff, 0xd9]))

    const ctx = new Context()
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: null })
    const prompts = service.loadPrompts('w1')

    const { session, calls } = makeFakeSession([
      {
        scene: 'a small room seen from a desk',
        layout: 'desk on north wall',
        camera: { position: 'standing at the desk', facing: 'north, at the desk' },
        inventory: {
          fixed_scene: ['a desk with two drawers against the north wall'],
          objects: [{ name: 'mug', where: 'on the desk', count: 1, appearance: 'a white mug', off_screen: false }],
        },
        placements: [{ object: 'toolbox', place: 'bottom drawer', reason: 'natural' }],
      },
    ])

    const built = await service.buildWorld(session, {
      description: 'A small room with a toolbox.',
      initialImagePath: imagePath,
      prompts,
      thinking: 'high',
    })

    expect(calls).toHaveLength(1)
    expect(calls[0]!.kind).toBe('build_world')
    expect(calls[0]!.system).toBe(prompts.builder)
    expect(calls[0]!.thinking).toBe('high')
    expect(calls[0]!.meta).toEqual({})
    expect(calls[0]!.parts[0]).toEqual({ type: 'text', text: 'This is the first image: the view at the start.' })
    expect(calls[0]!.parts[1]!.type).toBe('image_url')
    expect(calls[0]!.parts[2]).toEqual({
      type: 'text',
      text: '{"description": "A small room with a toolbox."}',
    })
    expect(built.inventory.areas).toEqual([])
    expect(built.camera).toEqual({ position: 'standing at the desk', facing: 'north, at the desk' })

    const badSession = makeFakeSession([{ scene: 'missing inventory' }])
    await expect(
      service.buildWorld(badSession.session, {
        description: 'A room.',
        initialImagePath: imagePath,
        prompts,
        thinking: 'high',
      }),
    ).rejects.toThrow('The world builder returned no inventory.')
  })

  it('writeSegment sends exact parts, slices history, tracks attempt number, and validates segment_prompt', async () => {
    const dir = await makeTempDir()
    const imagePath = join(dir, 'start.jpg')
    await writeFile(imagePath, Buffer.from([0xff, 0xd8, 0xff, 0xd9]))

    const ctx = new Context()
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: null })
    const prompts = service.loadPrompts('w1')

    const history = [
      { index: 1, action: 'a1', prompt: 'p1', what_happened: 'w1', end_state: 'e1', scene_state: 's1' },
      { index: 2, action: 'a2', prompt: 'p2', what_happened: 'w2', end_state: 'e2', scene_state: 's2' },
      { index: 3, action: 'a3', prompt: 'p3', what_happened: 'w3', end_state: 'e3', scene_state: 's3' },
    ]
    const retry = { attempt: 1, segment_prompt: 'bad attempt', issues: ['did too much'] }

    const { session, calls } = makeFakeSession([
      { segment_prompt: 'The person opens the bottom drawer.', duration_sec: 12, notes: 'clean' },
    ])

    const written = await service.writeSegment(session, {
      action: 'open the bottom drawer',
      worldView: { scene: 'room', layout: 'desk north', camera: { position: 'at desk', facing: 'north' } },
      inventory: { fixed_scene: ['desk'], objects: [], areas: [] },
      references: [],
      history,
      historyClips: 2,
      retry,
      index: 4,
      startImagePath: imagePath,
      prompts,
    })

    expect(written).toEqual({
      segment_prompt: 'The person opens the bottom drawer.',
      duration_sec: 12,
      notes: 'clean',
    })
    expect(calls[0]!.kind).toBe('write_segment')
    expect(calls[0]!.meta).toEqual({ segment: 4, attempt: 2 })
    expect(calls[0]!.parts[0]).toEqual({
      type: 'text',
      text: 'The starting image for this clip (the last frame of the previous clip, or the first image):',
    })
    const sentText = (calls[0]!.parts[2] as { type: 'text'; text: string }).text
    expect(sentText).toBe(
      pythonJsonDumps({
        action: 'open the bottom drawer',
        world: { scene: 'room', layout: 'desk north', camera: { position: 'at desk', facing: 'north' } },
        inventory: { fixed_scene: ['desk'], objects: [], areas: [] },
        references: [],
        history: history.slice(-2),
        previous_attempt: retry,
      }),
    )
    expect(sentText).toContain('": "')
    expect(sentText).toContain('", "')
    const sentPayload = JSON.parse(sentText) as Record<string, unknown>
    expect(sentPayload.action).toBe('open the bottom drawer')
    expect(sentPayload.history).toEqual(history.slice(-2))
    expect(sentPayload.previous_attempt).toEqual(retry)

    const blankSession = makeFakeSession([{ segment_prompt: '   ', duration_sec: 12 }])
    await expect(
      service.writeSegment(blankSession.session, {
        action: 'open drawer',
        worldView: { scene: null, layout: null, camera: null },
        inventory: null,
        references: [],
        history: [],
        historyClips: 4,
        retry: null,
        index: 1,
        startImagePath: imagePath,
        prompts,
      }),
    ).rejects.toThrow('The clip writer returned no segment_prompt.')
  })

  it('writeCaption uses CAPTION_REFERENCES_RULE, default policy prompt, and exact user payload', async () => {
    const dir = await makeTempDir()
    const imagePath = join(dir, 'start.jpg')
    await writeFile(imagePath, Buffer.from([0xff, 0xd8, 0xff, 0xd9]))

    const ctx = new Context()
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: null })
    const prompts = service.loadPrompts('w1')
    const caption = wrapPlainPromptAsCaption('The person opens the drawer.', 12)
    const { session, calls } = makeFakeSession([{ refined_prompt: JSON.stringify(caption) }])

    const visibleReferences = [
      { name: 'mug', kind: 'object' as const, appearance: 'white mug', state: 'on the desk', seen: true },
    ]
    const result = await service.writeCaption(session, {
      segmentPrompt: 'The person opens the drawer.',
      durationSec: 12,
      index: 2,
      startImagePath: imagePath,
      history: [{ index: 1, action: 'look', prompt: 'Look at desk.', what_happened: null, end_state: null, scene_state: null }],
      visibleReferences,
      prompts,
    })

    expect(result.info).toEqual({ fallback_used: false, error: null })
    expect(calls[0]!.kind).toBe('write_caption')
    expect(calls[0]!.system).toBe(loadCaptionPolicyPrompt())
    expect(calls[0]!.meta).toEqual({ segment: 2 })
    expect(calls[0]!.parts[0]).toEqual({ type: 'text', text: 'The clip starts from this image:' })
    expect(calls[0]!.parts[1]!.type).toBe('image_url')
    const payloadText = (calls[0]!.parts[2] as { type: 'text'; text: string }).text
    expect(payloadText).toContain('": "')
    expect(payloadText).toContain('", "')
    const payload = JSON.parse(payloadText) as Record<string, unknown>
    expect(payload.segment_prompt).toBe('The person opens the drawer.')
    expect(payload.previous_segment_prompts).toEqual(['Look at desk.'])
    expect(payload.references).toEqual(visibleReferences)
    expect(String(payload.request)).toContain('attached image')
    expect(String(payload.request)).toContain(CAPTION_REFERENCES_RULE)
  })
})
