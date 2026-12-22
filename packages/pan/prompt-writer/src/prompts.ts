/**
 * Prompt loading, duration snapping, and verbatim harness prompt templates for
 * `@pan/prompt-writer`.
 */
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const DEFAULT_PROMPTS_DIR = resolve(fileURLToPath(new URL('../prompts', import.meta.url)))

export const WORLD_ROLES = ['builder', 'writer', 'examiner'] as const
export const OPTIONAL_WORLD_ROLES = ['caption', 'transition', 'repair_check', 'restore'] as const

/** Allowed clip durations in seconds. PAN 2 renders `4k + 1` frames; these are whole seconds. */
export const CLIP_SECONDS = [8, 10, 12, 14, 16, 18, 20] as const

export const CAPTION_REFERENCES_RULE =
  '`references` lists the objects, features and places in view in this clip, each with its appearance and ' +
  'state. Describe each one that appears exactly as listed. Do not add any object, place, event or action ' +
  'that the segment description does not contain: nothing beyond what it names may appear or happen.'

export interface WorldPromptSet {
  builder: string
  writer: string
  examiner: string
  caption?: string
  transition?: string
  repair_check?: string
  restore?: string
}

function isFile(filePath: string): boolean {
  try {
    return existsSync(filePath) && statSync(filePath).isFile()
  } catch {
    return false
  }
}

/**
 * Load the world harness system prompts for `version`: required `builder`,
 * `writer`, and `examiner`, plus optional `caption`, `transition`,
 * `repair_check`, and `restore`.
 */
export function loadWorldPrompts(version: string, promptsDir = DEFAULT_PROMPTS_DIR): WorldPromptSet {
  const worldDir = join(promptsDir, 'world')
  const required: Record<(typeof WORLD_ROLES)[number], string> = {
    builder: '',
    writer: '',
    examiner: '',
  }

  for (const role of WORLD_ROLES) {
    const filePath = join(worldDir, `${role}_${version}.md`)
    if (!isFile(filePath)) {
      throw new Error(`Unknown world prompt version '${version}': ${filePath} does not exist.`)
    }
    required[role] = readFileSync(filePath, 'utf8').trim()
  }

  const prompts: WorldPromptSet = {
    builder: required.builder,
    writer: required.writer,
    examiner: required.examiner,
  }

  for (const role of OPTIONAL_WORLD_ROLES) {
    const filePath = join(worldDir, `${role}_${version}.md`)
    if (isFile(filePath)) {
      prompts[role] = readFileSync(filePath, 'utf8').trim()
    }
  }

  return prompts
}

/** Return sorted world prompt versions whose required role files all exist. */
export function availableWorldVersions(promptsDir = DEFAULT_PROMPTS_DIR): string[] {
  const worldDir = join(promptsDir, 'world')
  if (!existsSync(worldDir)) {
    return []
  }

  const entries = readdirSync(worldDir).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))
  const versions: string[] = []
  for (const entry of entries) {
    if (!entry.startsWith('builder_') || !entry.endsWith('.md')) {
      continue
    }
    const version = entry.slice('builder_'.length, -'.md'.length)
    if (WORLD_ROLES.every(role => isFile(join(worldDir, `${role}_${version}.md`)))) {
      versions.push(version)
    }
  }
  return versions
}

/** Load the default PAN 2 caption reference policy system prompt. */
export function loadCaptionPolicyPrompt(promptsDir = DEFAULT_PROMPTS_DIR): string {
  const filePath = join(promptsDir, 'pan2_caption_reference_policy.md')
  return readFileSync(filePath, 'utf8').trim()
}

/**
 * Return the allowed clip length nearest to `requested` seconds, capped at
 * `longestSec` (falling back to `[8]` if `longestSec < 8`). Non-numeric, NaN,
 * boolean, null, or blank string inputs default to `12.0`; ties prefer shorter.
 */
export function clipSecondsFor(requested: unknown, longestSec: number): number {
  const filtered = CLIP_SECONDS.filter(seconds => seconds <= longestSec)
  const allowed: readonly number[] = filtered.length > 0 ? filtered : [CLIP_SECONDS[0]]

  let value = 12.0
  if (typeof requested === 'number') {
    if (Number.isFinite(requested)) {
      value = requested
    }
  } else if (typeof requested === 'string' && requested.trim().length > 0) {
    const parsed = Number(requested)
    if (Number.isFinite(parsed)) {
      value = parsed
    }
  }

  let best = allowed[0]
  if (best === undefined) {
    throw new Error('allowed durations must not be empty')
  }
  let bestDiff = Math.abs(best - value)
  for (let i = 1; i < allowed.length; i++) {
    const candidate = allowed[i]
    if (candidate === undefined) continue
    const diff = Math.abs(candidate - value)
    if (diff < bestDiff || (diff === bestDiff && candidate < best)) {
      best = candidate
      bestDiff = diff
    }
  }
  return best
}

/** PAN 2's frame count for a clip of `seconds` at `fps`: `4 * ceil(s * fps / 4) + 1`. */
export function framesFor(seconds: number, fps: number): number {
  return 4 * Math.ceil((seconds * fps) / 4) + 1
}

/** Verbatim caption token-budget correction prompt (P4). */
export function buildCaptionCorrectionPrompt(tokens: number, softLimit: number, hardLimit: number): string {
  return (
    `The caller measured your caption at ${tokens} production-encoder tokens. The soft limit is ` +
    `${softLimit} and the hard capacity ${hardLimit}. Correct the supplied caption in the same ` +
    'response format, changing only what is necessary: remove redundancy and optional decoration ' +
    'before compressing essential action, connecting movement or its consequence, and recheck the ' +
    'schema and the timing after any change.'
  )
}
