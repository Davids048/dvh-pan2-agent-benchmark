import type {
  AgentQuality,
  AgentView,
  RenderQuality,
  ThinkingLevel,
  WorldConfig,
  WorldState,
  WorldStatus,
} from './types.ts'

export const NOTE_FOR: Readonly<Record<'action' | 'permanence' | 'transition' | 'degradation', string>> = {
  action: 'The clip may not show the action in full.',
  permanence: 'Some things in the scene may look different from earlier clips.',
  transition: 'The start of the clip may not join the previous clip smoothly.',
  degradation: 'The picture may be of lower quality than earlier clips.',
}

export const NOT_RENDERED = 'The system could not render this action. Try a different or simpler action.'

export const STATUS_MESSAGES: Readonly<Record<WorldStatus, string>> = {
  queued: 'The world is being created.',
  setting_up: 'The world is being set up.',
  ready: 'The world is ready for an action.',
  rendering: 'A clip is being made.',
  failed: 'The world could not be set up.',
}

const THINKING_LEVELS: ReadonlySet<string> = new Set<ThinkingLevel>(['off', 'low', 'high', 'max'])

const DEFAULT_WORLD_CONFIG: WorldConfig = {
  max_retries: 2,
  prompt_version: 'w1',
  examine_frames: 8,
  thinking: 'low',
  builder_thinking: 'high',
  history_clips: 4,
}

function parseIntInRange(value: unknown, fallback: number, min: number, max: number, errorMessage: string): number {
  const resolved = value === undefined || value === null ? fallback : value
  if (typeof resolved !== 'number' || !Number.isInteger(resolved) || resolved < min || resolved > max) {
    throw new RangeError(errorMessage)
  }
  return resolved
}

function parseThinking(value: unknown, fallback: ThinkingLevel, fieldName: string): ThinkingLevel {
  const resolved = value === undefined || value === null ? fallback : value
  if (typeof resolved !== 'string' || !THINKING_LEVELS.has(resolved)) {
    throw new RangeError(`${fieldName} must be one of off, low, high, max`)
  }
  return resolved as ThinkingLevel
}

/**
 * Parse and validate per-world configuration overrides against the harness bounds.
 */
export function parseWorldConfig(raw?: Record<string, unknown> | null): WorldConfig {
  const input = raw ?? {}
  const maxRetries = parseIntInRange(
    input['max_retries'],
    DEFAULT_WORLD_CONFIG.max_retries,
    0,
    4,
    'max_retries must be between 0 and 4',
  )
  const examineFrames = parseIntInRange(
    input['examine_frames'],
    DEFAULT_WORLD_CONFIG.examine_frames,
    2,
    16,
    'examine_frames must be between 2 and 16',
  )
  const historyClips = parseIntInRange(
    input['history_clips'],
    DEFAULT_WORLD_CONFIG.history_clips,
    1,
    12,
    'history_clips must be between 1 and 12',
  )
  const rawPromptVersion = input['prompt_version']
  const promptVersion =
    rawPromptVersion === undefined || rawPromptVersion === null
      ? DEFAULT_WORLD_CONFIG.prompt_version
      : rawPromptVersion
  if (typeof promptVersion !== 'string') {
    throw new TypeError('prompt_version must be a string')
  }
  const thinking = parseThinking(input['thinking'], DEFAULT_WORLD_CONFIG.thinking, 'thinking')
  const builderThinking = parseThinking(
    input['builder_thinking'],
    DEFAULT_WORLD_CONFIG.builder_thinking,
    'builder_thinking',
  )

  return {
    max_retries: maxRetries,
    prompt_version: promptVersion,
    examine_frames: examineFrames,
    thinking,
    builder_thinking: builderThinking,
    history_clips: historyClips,
  }
}

function agentQuality(quality: RenderQuality | null | undefined): AgentQuality | null {
  if (quality === null || quality === undefined) return null
  return {
    rejected_attempts: quality.rejected_attempts,
    kept_after_rejection: quality.kept_after_rejection,
    notes: [...quality.notes],
  }
}

/**
 * The world as the agent may see it: what was rendered and how it went, never the memory behind it.
 */
export function agentView(state: WorldState): AgentView {
  const renders = state.renders.map(render => ({
    render_id: render.render_id,
    status: render.status,
    action: render.action,
    action_state: render.action_state ?? null,
    duration_sec: render.duration_sec ?? null,
    video: render.video ?? null,
    quality: agentQuality(render.quality),
    error: render.agent_error ?? null,
  }))
  const done = renders.filter(render => render.status === 'done')
  const secondsMade = done.reduce((total, render) => total + (render.duration_sec ?? 0), 0)
  return {
    world_id: state.world_id,
    status: state.status,
    message: STATUS_MESSAGES[state.status],
    renders,
    clips_made: done.length,
    seconds_made: secondsMade,
    final_video: state.final_video ?? null,
    error: state.error ? 'The world could not be set up.' : null,
  }
}

/**
 * Files an agent may download: the kept clip and last frame of each finished render, plus the final stitched video.
 * Rejected attempts, state files, and traces are excluded.
 */
export function publicFiles(state: WorldState): Set<string> {
  const files = new Set<string>()
  for (const render of state.renders) {
    if (render.status !== 'done') continue
    if (render.video) files.add(render.video)
    if (render.last_frame) files.add(render.last_frame)
  }
  if (state.final_video) {
    files.add(state.final_video)
  }
  return files
}
