import { existsSync, readFileSync } from 'node:fs'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { pythonJsonDumps, type AskJsonParams, type TracedKimiSession } from '@pan/kimi-transport'
import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  buildCaptionCorrectionPrompt,
  createBpeTokenCounter,
  HARD_LIMIT,
  loadBpeTokenCounter,
  PanPromptWriterService,
  SOFT_LIMIT,
  VIDEO_TEMPLATE_SYSTEM,
  wrapPlainPromptAsCaption,
  type NormalizedCaption,
  type TokenizerJsonSpec,
} from '../src/index.ts'

const tempDirs: string[] = []

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-prompt-writer-budget-'))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    await rm(dir, { recursive: true, force: true })
  }
})

/**
 * Minimal HuggingFace ByteLevel BPE spec with Qwen chat special tokens and a
 * tiny vocabulary + merges for deterministic pure-TS BPE unit testing.
 */
function buildTestTokenizerSpec(tupleMerges = false): TokenizerJsonSpec {
  const vocab: Record<string, number> = {}
  let nextId = 0
  // Include all printable ASCII + ByteLevel space 'Ġ' (U+0120) and newline 'Ċ' (U+010A).
  for (let code = 33; code <= 126; code++) {
    vocab[String.fromCharCode(code)] = nextId++
  }
  vocab['Ġ'] = nextId++
  vocab['Ċ'] = nextId++
  // Merged tokens
  vocab['th'] = nextId++
  vocab['the'] = nextId++
  vocab['Ġthe'] = nextId++
  vocab['us'] = nextId++
  vocab['er'] = nextId++
  vocab['user'] = nextId++

  const merges: Array<string | [string, string]> = tupleMerges
    ? [
      ['t', 'h'],
      ['th', 'e'],
      ['Ġ', 'the'],
      ['u', 's'],
      ['e', 'r'],
      ['us', 'er'],
    ]
    : ['t h', 'th e', 'Ġ the', 'u s', 'e r', 'us er']

  return {
    model: {
      type: 'BPE',
      vocab,
      merges,
    },
    added_tokens: [
      { id: 1000, content: '<|im_start|>', special: true },
      { id: 1001, content: '<|im_end|>', special: true },
    ],
    normalizer: { type: 'NFC' },
    pre_tokenizer: {
      type: 'Sequence',
      pretokenizers: [
        {
          type: 'Split',
          pattern: {
            Regex:
              "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
          },
        },
        { type: 'ByteLevel' },
      ],
    },
  }
}

function makeFakeSession(replies: Array<Record<string, unknown> | Error>): {
  session: TracedKimiSession
  calls: AskJsonParams[]
} {
  const queue = [...replies]
  const calls: AskJsonParams[] = []
  const session: TracedKimiSession = {
    async chat() {
      throw new Error('chat() should not be called directly in these tests')
    },
    async askJson(params: AskJsonParams) {
      calls.push(params)
      const next = queue.shift()
      if (next === undefined) {
        throw new Error('No canned reply remaining')
      }
      if (next instanceof Error) {
        throw next
      }
      return next
    },
  }
  return { session, calls }
}

async function createTempImage(dir: string): Promise<string> {
  const imagePath = join(dir, 'start.jpg')
  await writeFile(imagePath, Buffer.from([0xff, 0xd8, 0xff, 0xd9]))
  return imagePath
}

describe('caption-budget & pure-TS BPE token counter', () => {
  it('uses the reference policy soft and hard limits and system header', () => {
    expect(SOFT_LIMIT).toBe(1480)
    expect(HARD_LIMIT).toBe(1536)
    expect(VIDEO_TEMPLATE_SYSTEM).toBe('You are a helpful assistant. Generate the video with the following instructions.')
  })

  it('crops the Qwen chat template prefix at <|im_start|>user\\n just like caption_tokens.py', () => {
    const counter = createBpeTokenCounter(buildTestTokenizerSpec(false))

    // After `<|im_start|>user\n`, the encoder receives:
    //   user text tokens + `<|im_end|>` (1) + `\n` (1) + `<|im_start|>` (1) + `assistant` (9 chars) + `\n` (1) = +13 suffix tokens
    const countEmpty = counter('')
    const countThe = counter('the') // merged to 1 token
    const countTheThe = counter('the the') // 'the' (1) + 'Ġthe' (1) = 2 tokens
    const countAbc = counter('abc') // 3 unmerged chars = 3 tokens

    expect(countThe - countEmpty).toBe(1)
    expect(countTheThe - countEmpty).toBe(2)
    expect(countAbc - countEmpty).toBe(3)
    expect(countEmpty).toBeGreaterThan(0) // includes assistant generation prompt suffix
  })

  it('supports both string merges and HuggingFace >= 0.20 tuple merges identically', () => {
    const fromStrings = createBpeTokenCounter(buildTestTokenizerSpec(false))
    const fromTuples = createBpeTokenCounter(buildTestTokenizerSpec(true))

    const sample = '{"events":[{"event_description":"the user walks"}]}'
    expect(fromTuples(sample)).toBe(fromStrings(sample))
  })

  it('loadBpeTokenCounter returns null cleanly when unconfigured and warns on explicit invalid paths', async () => {
    const dir = await makeTempDir()
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {})
    try {
      expect(loadBpeTokenCounter(null)).toBeNull()
      expect(loadBpeTokenCounter(undefined)).toBeNull()
      expect(loadBpeTokenCounter('')).toBeNull()
      expect(warnSpy).not.toHaveBeenCalled()

      expect(loadBpeTokenCounter(dir)).toBeNull()
      expect(warnSpy).toHaveBeenCalledTimes(1)
      expect(String(warnSpy.mock.calls[0]?.[0])).toContain(dir)
      expect(String(warnSpy.mock.calls[0]?.[0])).toContain('tokenizer.json')

      const missingDir = join(dir, 'does-not-exist')
      expect(loadBpeTokenCounter(missingDir)).toBeNull()
      expect(warnSpy).toHaveBeenCalledTimes(2)
      expect(String(warnSpy.mock.calls[1]?.[0])).toContain(missingDir)

      await writeFile(join(dir, 'tokenizer.json'), '{not valid json', 'utf8')
      expect(loadBpeTokenCounter(dir)).toBeNull()
      expect(warnSpy).toHaveBeenCalledTimes(3)
      expect(String(warnSpy.mock.calls[2]?.[0])).toContain('SyntaxError')
    } finally {
      warnSpy.mockRestore()
    }
  })

  it('honors chat_template.jinja <think>\\n generation prompt and |trim whitespace control', async () => {
    const dir = await makeTempDir()
    const spec = buildTestTokenizerSpec(false)
    spec.added_tokens = [
      ...(spec.added_tokens ?? []),
      { id: 1002, content: '<think>', special: false },
    ]
    const jinja = [
      '{%- macro render_content(content) %}{{- content }}{%- endmacro %}',
      '{%- for message in messages %}',
      '{%- set content = render_content(message.content)|trim %}',
      "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}",
      '{%- endfor %}',
      '{%- if add_generation_prompt %}',
      "{{- '<|im_start|>assistant\\n' }}",
      "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}",
      "{%- else %}{{- '<think>\\n' }}{%- endif %}",
      '{%- endif %}',
    ].join('\n')

    await writeFile(join(dir, 'tokenizer.json'), JSON.stringify(spec), 'utf8')
    await writeFile(join(dir, 'chat_template.jinja'), jinja, 'utf8')

    const withThink = loadBpeTokenCounter(dir)
    expect(withThink).not.toBeNull()
    const withoutThink = createBpeTokenCounter(buildTestTokenizerSpec(false))

    // `<think>` + `\n` adds exactly 2 tokens to the generation prompt suffix.
    expect(withThink!('the')).toBe(withoutThink('the') + 2)
    // `|trim` strips leading and trailing whitespace identically to Jinja2.
    expect(withThink!('  the \n')).toBe(withThink!('the'))
    expect(withThink!('   \n  ')).toBe(withThink!(''))
  })

  it('loadBpeTokenCounter loads <dir>/tokenizer.json and nested <dir>/tokenizer/tokenizer.json', async () => {
    const directDir = await makeTempDir()
    await writeFile(join(directDir, 'tokenizer.json'), JSON.stringify(buildTestTokenizerSpec(true)), 'utf8')
    const directCounter = loadBpeTokenCounter(directDir)
    expect(directCounter).not.toBeNull()

    const nestedRoot = await makeTempDir()
    await mkdir(join(nestedRoot, 'tokenizer'), { recursive: true })
    await writeFile(
      join(nestedRoot, 'tokenizer', 'tokenizer.json'),
      JSON.stringify(buildTestTokenizerSpec(false)),
      'utf8',
    )
    const nestedCounter = loadBpeTokenCounter(nestedRoot)
    expect(nestedCounter).not.toBeNull()

    expect(directCounter!('the user')).toBe(nestedCounter!('the user'))
  })

  it('skips correction rounds when the first draft is within SOFT_LIMIT', async () => {
    const dir = await makeTempDir()
    const imagePath = await createTempImage(dir)
    const ctx = new Context()
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: () => 1200 })
    const prompts = service.loadPrompts('w1')
    const validCaption = wrapPlainPromptAsCaption('The person opens the drawer.', 12)
    const { session, calls } = makeFakeSession([{ refined_prompt: JSON.stringify(validCaption) }])

    const result = await service.writeCaption(session, {
      segmentPrompt: 'The person opens the drawer.',
      durationSec: 12,
      index: 1,
      startImagePath: imagePath,
      history: [],
      visibleReferences: [],
      prompts,
    })

    expect(calls).toHaveLength(1)
    expect(calls[0]!.kind).toBe('write_caption')
    expect(result.info).toEqual({
      fallback_used: false,
      error: null,
      tokens: 1200,
      tokens_first_draft: 1200,
      token_corrections: 0,
    })
  })

  it('sends an over-budget caption back to the writer with verbatim P4 correction prompt and measured count', async () => {
    const dir = await makeTempDir()
    const imagePath = await createTempImage(dir)
    const ctx = new Context()
    const counts = [1600, 1400]
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: () => counts.shift()! })
    const prompts = service.loadPrompts('w1')
    const firstCaption = wrapPlainPromptAsCaption('Long first draft.', 12)
    const secondCaption = wrapPlainPromptAsCaption('Shorter revised draft.', 12)
    const { session, calls } = makeFakeSession([
      { refined_prompt: JSON.stringify(firstCaption) },
      { refined_prompt: JSON.stringify(secondCaption) },
    ])

    const result = await service.writeCaption(session, {
      segmentPrompt: 'The person opens the drawer.',
      durationSec: 12,
      index: 2,
      startImagePath: imagePath,
      history: [],
      visibleReferences: [],
      prompts,
    })

    expect(calls).toHaveLength(2)
    expect(calls[0]!.kind).toBe('write_caption')
    expect(calls[1]!.kind).toBe('write_caption_correction')
    expect(calls[1]!.meta).toEqual({ segment: 2, tokens: 1600 })
    expect(calls[1]!.history).toHaveLength(2)
    expect(calls[1]!.history![0]!.role).toBe('assistant')
    expect(calls[1]!.history![0]!.content).toBe(pythonJsonDumps({ refined_prompt: JSON.stringify(firstCaption) }))
    expect(calls[1]!.history![1]!).toEqual({
      role: 'user',
      content: buildCaptionCorrectionPrompt(1600, SOFT_LIMIT, HARD_LIMIT),
    })
    expect(result.info).toEqual({
      fallback_used: false,
      error: null,
      tokens: 1400,
      tokens_first_draft: 1600,
      token_corrections: 1,
    })
    expect(result.captionJson).toContain('Shorter revised draft.')
  })

  it('accepts a caption between SOFT_LIMIT and HARD_LIMIT after 2 correction rounds without fallback', async () => {
    const dir = await makeTempDir()
    const imagePath = await createTempImage(dir)
    const ctx = new Context()
    const counts = [1600, 1520, 1500]
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: () => counts.shift()! })
    const prompts = { ...service.loadPrompts('w1'), caption: 'Custom caption system without refined key.' }
    const caption = wrapPlainPromptAsCaption('Trimmed caption.', 10)
    const { session, calls } = makeFakeSession([{ caption }, { caption }, { caption }])

    const result = await service.writeCaption(session, {
      segmentPrompt: 'The person opens the drawer.',
      durationSec: 10,
      index: 1,
      startImagePath: imagePath,
      history: [],
      visibleReferences: [],
      prompts,
    })

    expect(calls).toHaveLength(3)
    // Non-policy system prompt wraps the assistant history turn in `{"caption": ...}` with Python json.dumps spacing.
    expect(calls[1]!.history![0]!.content).toBe(pythonJsonDumps({ caption }))
    expect(result.info).toEqual({
      fallback_used: false,
      error: null,
      tokens: 1500,
      tokens_first_draft: 1600,
      token_corrections: 2,
    })
  })

  it('falls back to wrapPlainPromptAsCaption when caption stays over HARD_LIMIT after 2 corrections', async () => {
    const dir = await makeTempDir()
    const imagePath = await createTempImage(dir)
    const ctx = new Context()
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: () => 1600 })
    const prompts = service.loadPrompts('w1')
    const caption = wrapPlainPromptAsCaption('Still way too long.', 12)
    const { session, calls } = makeFakeSession([
      { refined_prompt: JSON.stringify(caption) },
      { refined_prompt: JSON.stringify(caption) },
      { refined_prompt: JSON.stringify(caption) },
    ])

    const result = await service.writeCaption(session, {
      segmentPrompt: 'Fallback action text.',
      durationSec: 12,
      index: 1,
      startImagePath: imagePath,
      history: [],
      visibleReferences: [],
      prompts,
    })

    expect(calls).toHaveLength(3)
    expect(result.info.fallback_used).toBe(true)
    expect(result.info.error).toContain('capacity')
    expect(result.info.error).toContain('1536')
    expect(result.info.tokens).toBe(1600)
    expect(result.info.tokens_first_draft).toBe(1600)
    expect((JSON.parse(result.captionJson) as NormalizedCaption).init_frame_visual_description).toBe('Fallback action text.')
  })

  it('falls back to wrapPlainPromptAsCaption when provider returns invalid caption fields or unusable JSON', async () => {
    const dir = await makeTempDir()
    const imagePath = await createTempImage(dir)
    const ctx = new Context()
    const service = new PanPromptWriterService(ctx, {}, { tokenCounter: null })
    const prompts = service.loadPrompts('w1')

    const badSchema = makeFakeSession([{ caption: { video_style: 'only this' } }])
    const res1 = await service.writeCaption(badSchema.session, {
      segmentPrompt: 'Plain fallback 1.',
      durationSec: 8,
      index: 1,
      startImagePath: imagePath,
      history: [],
      visibleReferences: [],
      prompts,
    })
    expect(res1.info.fallback_used).toBe(true)
    expect(res1.info.error).toContain('lighting')
    expect((JSON.parse(res1.captionJson) as NormalizedCaption).events[0]?.time_range_sec).toBe('0 to 8')

    const badJson = makeFakeSession([new Error('Kimi returned no usable JSON for write_caption: invalid JSON')])
    const res2 = await service.writeCaption(badJson.session, {
      segmentPrompt: 'Plain fallback 2.',
      durationSec: 10,
      index: 1,
      startImagePath: imagePath,
      history: [],
      visibleReferences: [],
      prompts,
    })
    expect(res2.info.fallback_used).toBe(true)
    expect(res2.info.error).toContain('no usable JSON')
    expect((JSON.parse(res2.captionJson) as NormalizedCaption).init_frame_visual_description).toBe('Plain fallback 2.')
  })

  const realTokenizerDir = '/mnt/weka/shrd/wm/matt/fastpan-world-gym/models/fastpan-checkpoint-1800/tokenizer'
  const realNegativePromptPath =
    '/mnt/weka/shrd/wm/matt/fastpan-world-gym/dreamverse/src/apps/dreamverse/dreamverse/prompts/pan2_negative_prompt.json'

  if (existsSync(join(realTokenizerDir, 'tokenizer.json')) && existsSync(realNegativePromptPath)) {
    it('matches Python CaptionTokenCounter on the real PAN2 Qwen3.5 tokenizer with 0-token diff', () => {
      const counter = loadBpeTokenCounter(realTokenizerDir)
      expect(counter).not.toBeNull()

      const negativePrompt = readFileSync(realNegativePromptPath, 'utf8')
      const minimalCaption = JSON.stringify({
        video_style: 'Realistic footage',
        events: [
          {
            event_index: 0,
            time_range_sec: '0 to 8',
            event_description: 'A person opens a wooden drawer and picks up a red mug.',
          },
        ],
      })
      const multiEventCaption = JSON.stringify({
        video_style: 'Realistic first-person handheld footage, continuous shot.',
        lighting: 'Warm kitchen ceiling light with soft daylight from a side window.',
        perspective_view: 'First-person eye-level view looking down at the countertop.',
        subjects_lifecycle: [
          { subject_id: '<|Subject1|>', display_name: 'hands', subject_attribute: 'adult hands with rolled-up sleeves' },
          { subject_id: '<|Subject2|>', display_name: 'mug', subject_attribute: 'matte red ceramic mug' },
        ],
        init_frame_visual_description:
          'A wooden kitchen counter with a matte red ceramic mug on the left and a closed wooden drawer below.',
        events: [
          {
            event_index: 0,
            time_range_sec: '0 to 6',
            event_description:
              'The person reaches down, pulls open the wooden drawer, and inspects the utensils inside.',
            camera_motion: [{ time_range_sec: '0 to 6', camera_motion: ['tilt_down'] }],
            contained_actions: [{ time_range_sec: '1 to 5', action: 'pull wooden drawer open' }],
          },
          {
            event_index: 1,
            time_range_sec: '6 to 12',
            event_description: 'The person closes the drawer gently and lifts the red ceramic mug from the counter.',
            camera_motion: [{ time_range_sec: '6 to 12', camera_motion: ['tilt_up'] }],
            contained_actions: [{ time_range_sec: '7 to 11', action: 'pick up red mug' }],
          },
        ],
        quality: { video_quality: 'High resolution, sharp detail.', text_logos_overlays: null, artifacts: null },
      })
      const unicodeCaption = JSON.stringify({
        video_style: 'Realistic café footage — 4K, 24fps, résumé & 日本語',
        events: [
          {
            event_index: 0,
            time_range_sec: '0 to 8',
            event_description: 'A barista pours steamed milk into a porcelain cup.',
          },
        ],
      })
      const longCaption = JSON.stringify({
        video_style: 'Realistic footage',
        init_frame_visual_description: Array.from(
          { length: 140 },
          (_, i) => `Detailed wooden shelf item number ${i} with brass handle and matte finish.`,
        ).join(' '),
        events: [
          {
            event_index: 0,
            time_range_sec: '0 to 20',
            event_description: 'Slow continuous pan across the long workbench.',
          },
        ],
      })

      expect(counter!('x')).toBe(8)
      expect(counter!('')).toBe(7)
      expect(counter!('   \n  ')).toBe(7)
      expect(counter!('  hello world \n')).toBe(9)
      expect(counter!(minimalCaption)).toBe(49)
      expect(counter!(multiEventCaption)).toBe(312)
      expect(counter!(unicodeCaption)).toBe(63)
      expect(counter!(negativePrompt)).toBe(1465)
      expect(counter!(longCaption)).toBe(2181)
    })
  }
})
