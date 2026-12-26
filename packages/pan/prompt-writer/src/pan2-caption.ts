/**
 * PAN 2 structured positive captions for the world-model harness.
 *
 * Ported from `pan2_caption.py` (strictly excluding negative-caption helpers,
 * which are owned exclusively by `@dv/fastvideo-generation-client` per L18).
 */
import type { ReferencePayloadItem } from '@pan/world-state'

export const CAPTION_KEYS = [
  'video_style',
  'lighting',
  'perspective_view',
  'subjects_lifecycle',
  'init_frame_visual_description',
  'events',
  'quality',
] as const

export const QUALITY_KEYS = ['video_quality', 'text_logos_overlays', 'artifacts'] as const

/** Camera-motion tokens used by PAN 2's captions. */
export const CAMERA_MOTIONS = [
  'static',
  'pan_left',
  'pan_right',
  'tilt_up',
  'tilt_down',
  'dolly_forward',
  'dolly_backward',
  'dolly_up',
  'dolly_down',
  'track_left',
  'track_right',
  'zoom_in',
  'zoom_out',
  'unstable',
] as const

const TIME_RANGE_RE = /^\s*(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s*$/
const SUBJECT_ID_RE = /^<\|Subject\d+\|>$/
const DEFAULT_VIDEO_QUALITY = 'High resolution, sharp detail, natural color and stable exposure.'

/** Raised when a provider response cannot be normalized into a valid PAN 2 caption. */
export class CaptionError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'CaptionError'
    Object.setPrototypeOf(this, new.target.prototype)
  }
}

export interface CaptionSubject {
  subject_id: string
  display_name: string
  subject_attribute: string
}

export interface CaptionCameraMotion {
  time_range_sec: string
  camera_motion: string[]
}

export interface CaptionAction {
  time_range_sec: string
  action: string
}

export interface CaptionEvent {
  event_index: number
  time_range_sec: string
  event_description: string
  camera_motion: CaptionCameraMotion[]
  contained_actions: CaptionAction[]
}

export interface CaptionQuality {
  video_quality: string
  text_logos_overlays: string | null
  artifacts: string | unknown[] | null
}

export interface NormalizedCaption extends Record<string, unknown> {
  video_style: string
  lighting: string
  perspective_view: string
  subjects_lifecycle: CaptionSubject[]
  init_frame_visual_description: string
  events: CaptionEvent[]
  quality: CaptionQuality
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** Clip length PAN 2 renders for `numFrames` (`4k + 1`) frames at `fps`. */
export function segmentDurationSec(numFrames: number, fps: number): number {
  return (Math.trunc(numFrames) - 1) / fps
}

function formatSeconds(value: number): string {
  const rounded = Math.round(value * 10) / 10
  const normalized = Object.is(rounded, -0) ? 0 : rounded
  return String(normalized)
}

export function formatTimeRange(start: number, end: number): string {
  return `${formatSeconds(start)} to ${formatSeconds(end)}`
}

export function parseTimeRange(text: unknown): [number, number] | null {
  if (typeof text !== 'string') {
    return null
  }
  const match = TIME_RANGE_RE.exec(text)
  if (match === null) {
    return null
  }
  const start = Number(match[1])
  const end = Number(match[2])
  return end > start ? [start, end] : null
}

/** Serialize a caption as compact one-line UTF-8 JSON matching PAN 2's prompt format. */
export function compactCaptionJson(caption: Record<string, unknown>): string {
  return JSON.stringify(caption)
}

function requireText(value: unknown, fieldName: string): string {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new CaptionError(`Caption field \`${fieldName}\` must be a non-empty string.`)
  }
  return value.trim()
}

function optionalText(value: unknown): string | null {
  return typeof value === 'string' && value.trim().length > 0 ? value.trim() : null
}

function normalizeSubjects(raw: unknown): CaptionSubject[] {
  const subjects: CaptionSubject[] = []
  if (!Array.isArray(raw)) {
    return subjects
  }
  for (const item of raw) {
    if (!isPlainRecord(item)) {
      continue
    }
    const displayName = optionalText(item.display_name)
    const attribute = optionalText(item.subject_attribute)
    if (displayName === null || attribute === null) {
      continue
    }
    const rawId = item.subject_id
    const subjectId =
      typeof rawId === 'string' && SUBJECT_ID_RE.test(rawId)
        ? rawId
        : `<|Subject${subjects.length + 1}|>`
    subjects.push({
      subject_id: subjectId,
      display_name: displayName,
      subject_attribute: attribute,
    })
  }
  return subjects
}

function eventSpans(events: readonly Record<string, unknown>[], durationSec: number): Array<[number, number]> {
  const parsed = events.map(event => parseTimeRange(event.time_range_sec))
  if (parsed.every((span): span is [number, number] => span !== null)) {
    const first = parsed[0]
    const last = parsed[parsed.length - 1]
    if (first !== undefined && last !== undefined) {
      const startsAtZero = first[0] === 0
      let contiguous = true
      for (let i = 0; i < parsed.length - 1; i++) {
        const cur = parsed[i]
        const next = parsed[i + 1]
        if (cur === undefined || next === undefined || cur[1] !== next[0]) {
          contiguous = false
          break
        }
      }
      const nearEnd = Math.abs(last[1] - durationSec) <= Math.max(0.5, 0.1 * durationSec)
      if (startsAtZero && contiguous && nearEnd && last[0] < durationSec) {
        return [...parsed.slice(0, -1), [last[0], durationSec]]
      }
    }
  }
  const step = durationSec / events.length
  return events.map((_, i) => [i * step, i === events.length - 1 ? durationSec : (i + 1) * step])
}

function clampRange(raw: unknown, span: [number, number]): string {
  const parsed = parseTimeRange(raw)
  if (parsed === null) {
    return formatTimeRange(span[0], span[1])
  }
  const start = Math.max(parsed[0], span[0])
  const end = Math.min(parsed[1], span[1])
  return end > start ? formatTimeRange(start, end) : formatTimeRange(span[0], span[1])
}

function normalizeEvents(raw: unknown, durationSec: number): CaptionEvent[] {
  if (!Array.isArray(raw) || raw.length === 0 || !raw.every(isPlainRecord)) {
    throw new CaptionError('Caption field `events` must be a non-empty list of objects.')
  }
  const spans = eventSpans(raw, durationSec)
  const events: CaptionEvent[] = []
  for (let index = 0; index < raw.length; index++) {
    const item = raw[index]
    const span = spans[index]
    if (item === undefined || span === undefined) continue
    const motions: CaptionCameraMotion[] = []
    const rawMotions = Array.isArray(item.camera_motion) ? item.camera_motion : []
    for (const motion of rawMotions) {
      if (!isPlainRecord(motion)) {
        continue
      }
      const names = motion.camera_motion
      if (Array.isArray(names) && names.length > 0 && names.every((name): name is string => typeof name === 'string')) {
        motions.push({
          time_range_sec: clampRange(motion.time_range_sec, span),
          camera_motion: names,
        })
      }
    }
    if (motions.length === 0) {
      motions.push({
        time_range_sec: formatTimeRange(span[0], span[1]),
        camera_motion: ['static'],
      })
    }

    const actions: CaptionAction[] = []
    const rawActions = Array.isArray(item.contained_actions) ? item.contained_actions : []
    for (const action of rawActions) {
      if (!isPlainRecord(action)) {
        continue
      }
      const text = optionalText(action.action)
      if (text !== null) {
        actions.push({
          time_range_sec: clampRange(action.time_range_sec, span),
          action: text,
        })
      }
    }

    events.push({
      event_index: index,
      time_range_sec: formatTimeRange(span[0], span[1]),
      event_description: requireText(item.event_description, `events[${index}].event_description`),
      camera_motion: motions,
      contained_actions: actions,
    })
  }
  return events
}

function normalizeQuality(raw: unknown): CaptionQuality {
  const source = isPlainRecord(raw) ? raw : {}
  const rawArtifacts = source.artifacts
  const artifacts =
    (typeof rawArtifacts === 'string' && rawArtifacts.length > 0) ||
    (Array.isArray(rawArtifacts) && rawArtifacts.length > 0)
      ? rawArtifacts
      : null

  return {
    video_quality: optionalText(source.video_quality) ?? DEFAULT_VIDEO_QUALITY,
    text_logos_overlays: optionalText(source.text_logos_overlays),
    artifacts,
  }
}

/**
 * Return `caption` in PAN 2's canonical 7-key shape for a clip of `durationSec`
 * seconds. Repairs key order, event indices, and event time ranges without
 * rewriting descriptive text.
 */
export function normalizeCaption(caption: unknown, durationSec: number): NormalizedCaption {
  if (!isPlainRecord(caption)) {
    throw new CaptionError('A PAN 2 caption must be a JSON object.')
  }
  if (typeof durationSec !== 'number' || !Number.isFinite(durationSec) || durationSec <= 0) {
    throw new CaptionError('Clip duration must be positive.')
  }
  return {
    video_style: requireText(caption.video_style, 'video_style'),
    lighting: requireText(caption.lighting, 'lighting'),
    perspective_view: requireText(caption.perspective_view, 'perspective_view'),
    subjects_lifecycle: normalizeSubjects(caption.subjects_lifecycle),
    init_frame_visual_description: requireText(
      caption.init_frame_visual_description,
      'init_frame_visual_description',
    ),
    events: normalizeEvents(caption.events, durationSec),
    quality: normalizeQuality(caption.quality),
  }
}

/** Build a minimal valid PAN 2 caption when no usable provider caption is available. */
export function wrapPlainPromptAsCaption(prompt: string, durationSec: number): NormalizedCaption {
  const text = requireText(prompt, 'prompt')
  const span = formatTimeRange(0, durationSec)
  return {
    video_style: 'Realistic footage, captured in one continuous shot.',
    lighting: 'Natural lighting that fits the scene.',
    perspective_view: 'Steady camera framing the scene described below.',
    subjects_lifecycle: [],
    init_frame_visual_description: text,
    events: [
      {
        event_index: 0,
        time_range_sec: span,
        event_description: text,
        camera_motion: [
          {
            time_range_sec: span,
            camera_motion: ['static'],
          },
        ],
        contained_actions: [],
      },
    ],
    quality: {
      video_quality: DEFAULT_VIDEO_QUALITY,
      text_logos_overlays: null,
      artifacts: null,
    },
  }
}

/** Whether `prompt` is already a serialized PAN 2 caption JSON object. */
export function looksLikeCaption(prompt: string): boolean {
  const text = prompt.trimStart()
  if (!text.startsWith('{')) {
    return false
  }
  try {
    const parsed: unknown = JSON.parse(text)
    return isPlainRecord(parsed) && 'events' in parsed && 'init_frame_visual_description' in parsed
  } catch {
    return false
  }
}

export interface BuildCaptionUserPayloadParams {
  prompt: string
  durationSec: number
  segmentIdx: number
  previousPrompts?: readonly string[]
  continuesPreviousSegment?: boolean
  hasStartImage?: boolean
  references?: readonly ReferencePayloadItem[] | readonly Record<string, unknown>[] | null
  referencesRule?: string | null
}

/** Build the captioner's user JSON payload verbatim to Python's `build_caption_user_payload`. */
export function buildCaptionUserPayload(params: BuildCaptionUserPayloadParams): Record<string, unknown> {
  const story = (params.previousPrompts ?? [])
    .filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
    .map(item => item.trim())

  const formattedDuration = formatSeconds(params.durationSec)
  const request: string[] = [
    `Write the PAN 2 caption for segment ${params.segmentIdx} of a video story.`,
    `The clip lasts ${formattedDuration} seconds: event time ranges must start at 0, follow each ` +
      `other without gaps and end at ${formattedDuration}.`,
  ]

  if (params.hasStartImage) {
    request.push(
      'The first frame of the clip is the attached image. Describe exactly what that image shows in ' +
        'init_frame_visual_description (the subjects and where they are, the background, the light), ' +
        'keep the same subjects, setting and lighting, and start the first event from that frame.',
    )
  } else if (params.continuesPreviousSegment) {
    request.push(
      'The clip starts from the last frame of the previous segment, so describe that frame ' +
        "(the previous segment's ending) in init_frame_visual_description and keep subjects, " +
        'setting and lighting consistent.',
    )
  } else {
    request.push('The clip starts from nothing: describe the opening frame in init_frame_visual_description.')
  }

  const hasReferences = Array.isArray(params.references) && params.references.length > 0
  if (hasReferences) {
    request.push(
      params.referencesRule ||
        '`references` lists what the story has established, each with its appearance and state. Describe ' +
          'every one of them exactly as listed, in the subjects and in the events, and bring one marked ' +
          'not seen into view with the appearance given.',
    )
  }

  const payload: Record<string, unknown> = {
    request: request.join(' '),
    segment_prompt: params.prompt.trim(),
  }
  if (story.length > 0) {
    payload.previous_segment_prompts = story
  }
  if (hasReferences) {
    payload.references = params.references
  }
  return payload
}

/**
 * Unwrap a parsed provider response into its caption object:
 * `{"caption": {...}}`, `{"refined_prompt": "<json>"}`, or the bare caption.
 */
export function extractCaptionObject(parsed: unknown): unknown {
  if (isPlainRecord(parsed) && isPlainRecord(parsed.caption)) {
    return parsed.caption
  }
  if (isPlainRecord(parsed) && 'refined_prompt' in parsed) {
    let inner = parsed.refined_prompt
    if (typeof inner === 'string') {
      try {
        inner = JSON.parse(inner) as unknown
      } catch {
        throw new CaptionError('refined_prompt is not a JSON string.')
      }
    }
    return inner
  }
  return parsed
}
