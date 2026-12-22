import { describe, expect, it } from 'vitest'
import {
  buildCaptionUserPayload,
  CAMERA_MOTIONS,
  CAPTION_KEYS,
  CaptionError,
  compactCaptionJson,
  extractCaptionObject,
  formatTimeRange,
  looksLikeCaption,
  normalizeCaption,
  parseTimeRange,
  QUALITY_KEYS,
  segmentDurationSec,
  wrapPlainPromptAsCaption,
} from '../src/index.ts'

function makeCaption(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    video_style: 'Calm footage.',
    lighting: 'Soft daylight.',
    perspective_view: 'Eye level.',
    subjects_lifecycle: [],
    init_frame_visual_description: 'A quiet street.',
    events: [
      {
        event_index: 0,
        time_range_sec: '0 to 5',
        event_description: 'A cyclist rides past.',
        camera_motion: [{ time_range_sec: '0 to 5', camera_motion: ['static'] }],
        contained_actions: [],
      },
    ],
    quality: {
      video_quality: 'Sharp.',
      text_logos_overlays: null,
      artifacts: null,
    },
    ...overrides,
  }
}

describe('pan2-caption', () => {
  it('exposes canonical CAPTION_KEYS, QUALITY_KEYS, and CAMERA_MOTIONS', () => {
    expect(CAPTION_KEYS).toEqual([
      'video_style',
      'lighting',
      'perspective_view',
      'subjects_lifecycle',
      'init_frame_visual_description',
      'events',
      'quality',
    ])
    expect(QUALITY_KEYS).toEqual(['video_quality', 'text_logos_overlays', 'artifacts'])
    expect(CAMERA_MOTIONS).toContain('static')
    expect(CAMERA_MOTIONS).toContain('pan_left')
    expect(CAMERA_MOTIONS).toContain('unstable')
    expect(CAMERA_MOTIONS).toHaveLength(14)
  })

  it('orders keys canonically and reindexes events', () => {
    const caption = makeCaption({
      events: [
        { event_index: 7, time_range_sec: '0 to 2', event_description: 'First.' },
        { event_index: 3, time_range_sec: '2 to 5', event_description: 'Second.' },
      ],
    })
    const shuffled: Record<string, unknown> = {}
    for (const key of Object.keys(caption).reverse()) {
      shuffled[key] = caption[key]
    }

    const normalized = normalizeCaption(shuffled, 5.0)

    expect(Object.keys(normalized)).toEqual([...CAPTION_KEYS])
    expect(normalized.events.map(e => e.event_index)).toEqual([0, 1])
    expect(normalized.events.map(e => e.time_range_sec)).toEqual(['0 to 2', '2 to 5'])
  })

  it('snaps the last event end to the clip length when close', () => {
    const caption = makeCaption({
      events: [
        { time_range_sec: '0 to 2', event_description: 'First.' },
        { time_range_sec: '2 to 4.8', event_description: 'Second.' },
      ],
    })

    const normalized = normalizeCaption(caption, 5.0)

    expect(normalized.events.map(e => e.time_range_sec)).toEqual(['0 to 2', '2 to 5'])
  })

  it('splits the clip evenly when event spans do not tile from 0', () => {
    const caption = makeCaption({
      events: [
        { time_range_sec: '1 to 3', event_description: 'First.' },
        { time_range_sec: '5 to 6', event_description: 'Second.' },
      ],
    })

    const normalized = normalizeCaption(caption, 6.0)

    expect(normalized.events.map(e => e.time_range_sec)).toEqual(['0 to 3', '3 to 6'])
  })

  it('clamps nested camera_motion and contained_actions ranges into their event span', () => {
    const caption = makeCaption({
      events: [
        {
          time_range_sec: '0 to 5',
          event_description: 'Walk.',
          camera_motion: [{ time_range_sec: '0 to 9', camera_motion: ['pan_left'] }],
          contained_actions: [{ time_range_sec: 'bad', action: '<|Subject1|> walks' }],
        },
      ],
    })

    const event = normalizeCaption(caption, 5.0).events[0]!

    expect(event.camera_motion).toEqual([{ time_range_sec: '0 to 5', camera_motion: ['pan_left'] }])
    expect(event.contained_actions).toEqual([{ time_range_sec: '0 to 5', action: '<|Subject1|> walks' }])
  })

  it('repairs malformed subject IDs and drops incomplete or non-object subjects', () => {
    const caption = makeCaption({
      subjects_lifecycle: [
        { subject_id: 'cat', display_name: 'Cat', subject_attribute: 'Tabby.' },
        { subject_id: '<|Subject9|>', display_name: 'Dog', subject_attribute: 'Brown.' },
        { subject_id: '<|Subject3|>', display_name: 'No attribute' },
        'not an object',
      ],
    })

    const subjects = normalizeCaption(caption, 5.0).subjects_lifecycle

    expect(subjects.map(s => s.subject_id)).toEqual(['<|Subject1|>', '<|Subject9|>'])
    expect(subjects.map(s => s.display_name)).toEqual(['Cat', 'Dog'])
  })

  it('fills missing camera_motion and quality defaults', () => {
    const caption = makeCaption({ quality: null })
    delete (caption.events as Record<string, unknown>[])[0]!.camera_motion

    const normalized = normalizeCaption(caption, 5.0)

    expect(normalized.events[0]!.camera_motion).toEqual([
      { time_range_sec: '0 to 5', camera_motion: ['static'] },
    ])
    expect(Object.keys(normalized.quality)).toEqual(['video_quality', 'text_logos_overlays', 'artifacts'])
    expect(normalized.quality.text_logos_overlays).toBeNull()
    expect(normalized.quality.artifacts).toBeNull()
    expect(normalized.quality.video_quality.length).toBeGreaterThan(0)
  })

  it('preserves non-empty string or array artifacts and normalizes empty artifacts to null', () => {
    const withString = normalizeCaption(
      makeCaption({ quality: { video_quality: 'Clean.', artifacts: 'slight grain' } }),
      5.0,
    )
    expect(withString.quality.artifacts).toBe('slight grain')

    const withArray = normalizeCaption(
      makeCaption({ quality: { video_quality: 'Clean.', artifacts: ['flicker'] } }),
      5.0,
    )
    expect(withArray.quality.artifacts).toEqual(['flicker'])

    const withEmpty = normalizeCaption(
      makeCaption({ quality: { video_quality: 'Clean.', artifacts: [] } }),
      5.0,
    )
    expect(withEmpty.quality.artifacts).toBeNull()
  })

  it.each(['video_style', 'lighting', 'perspective_view', 'init_frame_visual_description'])(
    'rejects a caption missing descriptive field %s',
    (missing) => {
      const caption = Object.fromEntries(Object.entries(makeCaption()).filter(([key]) => key !== missing))

      expect(() => normalizeCaption(caption, 5.0)).toThrow(CaptionError)
      expect(() => normalizeCaption(caption, 5.0)).toThrow(new RegExp(missing))
    },
  )

  it.each([null, [], ['text'], [{ time_range_sec: '0 to 5' }]])(
    'rejects missing, empty, or malformed events (%j)',
    (events) => {
      expect(() => normalizeCaption(makeCaption({ events }), 5.0)).toThrow(CaptionError)
    },
  )

  it('rejects non-object captions and non-positive durations', () => {
    expect(() => normalizeCaption(['not', 'a', 'caption'], 5.0)).toThrow(CaptionError)
    expect(() => normalizeCaption(makeCaption(), 0)).toThrow(CaptionError)
    expect(() => normalizeCaption(makeCaption(), -2)).toThrow(CaptionError)
    expect(() => normalizeCaption(makeCaption(), Number.NaN)).toThrow(CaptionError)
  })

  it('wrapPlainPromptAsCaption builds a valid fixed-point caption and rejects blank prompts', () => {
    const wrapped = wrapPlainPromptAsCaption('A fox trots through snow.', 5.0)

    expect(normalizeCaption(wrapped, 5.0)).toEqual(wrapped)
    expect(wrapped.events[0]!.event_description).toBe('A fox trots through snow.')
    expect(wrapped.events[0]!.time_range_sec).toBe('0 to 5')
    expect(() => wrapPlainPromptAsCaption('   ', 5.0)).toThrow(CaptionError)
  })

  it('compactCaptionJson emits one-line tight JSON preserving UTF-8 unicode', () => {
    const caption = wrapPlainPromptAsCaption('Un café à Paris.', 5.0)

    const text = compactCaptionJson(caption)

    expect(text).not.toContain('\n')
    expect(text).toBe(JSON.stringify(caption))
    expect(text).toContain('café')
    expect(looksLikeCaption(text)).toBe(true)
  })

  it('looksLikeCaption accepts only serialized caption JSON objects', () => {
    expect(looksLikeCaption(compactCaptionJson(makeCaption()))).toBe(true)
    expect(looksLikeCaption(`  ${JSON.stringify(makeCaption(), null, 2)}`)).toBe(true)
    expect(looksLikeCaption('A fox trots through snow.')).toBe(false)
    expect(looksLikeCaption('{"prompt": "a fox"}')).toBe(false)
    expect(looksLikeCaption('{not json')).toBe(false)
    expect(looksLikeCaption('[1, 2]')).toBe(false)
  })

  it('extractCaptionObject unwraps refined_prompt (string or object), caption wrapper, and bare captions', () => {
    const caption = { video_style: 'x' }

    expect(extractCaptionObject({ refined_prompt: JSON.stringify(caption) })).toEqual(caption)
    expect(extractCaptionObject({ refined_prompt: caption })).toBe(caption)
    expect(extractCaptionObject({ caption })).toBe(caption)
    expect(extractCaptionObject(caption)).toBe(caption)
    expect(() => extractCaptionObject({ refined_prompt: '{' })).toThrow(CaptionError)
    expect(() => extractCaptionObject({ refined_prompt: '{' })).toThrow(/refined_prompt/)
  })

  it('buildCaptionUserPayload carries established references when present and omits when absent', () => {
    const references = [
      { name: 'pot', kind: 'object' as const, appearance: 'steel pot', state: 'on the shelf', seen: false },
    ]

    const withRefs = buildCaptionUserPayload({
      prompt: 'take the pot',
      durationSec: 20,
      segmentIdx: 2,
      references,
    })
    const withoutRefs = buildCaptionUserPayload({
      prompt: 'take the pot',
      durationSec: 20,
      segmentIdx: 2,
    })

    expect(withRefs.references).toEqual(references)
    expect(String(withRefs.request)).toContain('exactly as listed')
    expect('references' in withoutRefs).toBe(false)
  })

  it('buildCaptionUserPayload leaves answer JSON format instructions to the system prompt', () => {
    const payload = buildCaptionUserPayload({
      prompt: 'pan the pot',
      durationSec: 20,
      segmentIdx: 2,
    })

    expect(String(payload.request)).not.toContain('valid JSON')
  })

  it('buildCaptionUserPayload describes a continuation and trims previous prompts', () => {
    const payload = buildCaptionUserPayload({
      prompt: '  The cat steps through.  ',
      durationSec: 5.0,
      segmentIdx: 3,
      previousPrompts: ['The cat sits.', ' ', 'The cat pushes the door.'],
      continuesPreviousSegment: true,
    })

    expect(payload.segment_prompt).toBe('The cat steps through.')
    expect(payload.previous_segment_prompts).toEqual(['The cat sits.', 'The cat pushes the door.'])
    expect(String(payload.request)).toContain('segment 3')
    expect(String(payload.request)).toContain('5 seconds')
    expect(String(payload.request)).toContain('last frame of the previous segment')
  })

  it('buildCaptionUserPayload for a first segment without start image omits story and formats fractional seconds', () => {
    const payload = buildCaptionUserPayload({
      prompt: 'A cat.',
      durationSec: 6.2,
      segmentIdx: 1,
    })

    expect('previous_segment_prompts' in payload).toBe(false)
    expect(String(payload.request)).toContain('6.2 seconds')
    expect(String(payload.request)).toContain('starts from nothing')
  })

  it('buildCaptionUserPayload with hasStartImage instructs describing the attached image', () => {
    const payload = buildCaptionUserPayload({
      prompt: 'Open the drawer.',
      durationSec: 12,
      segmentIdx: 1,
      hasStartImage: true,
    })

    expect(String(payload.request)).toContain('attached image')
    expect(String(payload.request)).toContain('init_frame_visual_description')
  })

  it('buildCaptionUserPayload allows a caller to supply a custom references rule', () => {
    const references = [
      { name: 'pot', kind: 'object' as const, appearance: 'steel pot', state: 'in view', seen: true },
    ]

    const payload = buildCaptionUserPayload({
      prompt: 'take the pot',
      durationSec: 12,
      segmentIdx: 2,
      references,
      referencesRule: 'Only what is in view.',
    })

    expect(String(payload.request).endsWith('Only what is in view.')).toBe(true)
    expect(String(payload.request)).not.toContain('exactly as listed')
  })

  it('parses and formats time ranges and computes segmentDurationSec accurately', () => {
    expect(parseTimeRange('0 to 2.5')).toEqual([0.0, 2.5])
    expect(parseTimeRange('3 to 3')).toBeNull()
    expect(parseTimeRange('5 to 2')).toBeNull()
    expect(parseTimeRange('two to five')).toBeNull()
    expect(parseTimeRange(null)).toBeNull()
    expect(formatTimeRange(0, 5.0)).toBe('0 to 5')
    expect(formatTimeRange(2.25, 6.2)).toBe('2.3 to 6.2')
    expect(segmentDurationSec(121, 24)).toBe(5.0)
    expect(segmentDurationSec(149, 24)).toBeCloseTo(6.1666, 3)
  })
})
