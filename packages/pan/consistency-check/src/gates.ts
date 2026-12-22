/**
 * Fixed-order consistency gate pipeline, action/reveal normalization, attempt scoring,
 * and attempt ranking for `@pan/consistency-check`.
 *
 * Implements the exact mandatory L6 + L19 execution order across `loose` and `strict` policies.
 *
 * @module @pan/consistency-check/gates
 */
import { formatPyFloat } from '@pan/kimi-transport'
import type { KeyframeMetrics } from '@pan/render'
import type { ActionState } from '@pan/world-state'
import type { GatePolicy } from './gate-policies.ts'
import {
  consistencyMetric,
  fixGuidance,
  normalizeTracked,
  permanenceScore,
  type PermanenceMetric,
  type TrackedItem,
} from './permanence.ts'
import { isSeamAccepted, seamGuidance, type SeamAnalysis } from './transitions.ts'

export const SCORE_KEYS = [
  'prompt_adherence',
  'continuity',
  'plausibility',
  'visual_quality',
  'permanence',
] as const

export const ACTION_STATES: readonly ActionState[] = ['done', 'partial', 'not_shown'] as const

export type VerdictDecision = 'accept' | 'retry'
export type GateReason = 'permanence' | 'loose' | 'action' | 'reveal' | 'transition' | 'degradation'

export interface ExtraItem {
  what: string
  severity: 'minor' | 'major'
  when: string | null
}

export interface RevealItem {
  name: string
  earned: boolean
  when: string | null
  evidence: string
}

export interface ConsistencyVerdict extends Record<string, unknown> {
  verdict: VerdictDecision
  scores?: Record<string, number>
  action_status: ActionState | null
  extras: ExtraItem[]
  reveals: RevealItem[]
  tracked: TrackedItem[]
  permanence: PermanenceMetric
  gated_by?: GateReason
  strict_verdict?: VerdictDecision
  strict_gated_by?: string | null
  issues?: string[]
  retry_guidance?: string
  transition?: SeamAnalysis
}

export interface ApplyVerdictGatesParams {
  verdict: Record<string, unknown>
  policy: GatePolicy
  transition?: SeamAnalysis
  endQuality?: KeyframeMetrics
}

export interface RankedAttempt {
  verdict: ConsistencyVerdict
  score: number
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function plain(value: unknown): string {
  return typeof value === 'string' ? value.trim().split(/\s+/).filter(Boolean).join(' ') : ''
}

function existingIssues(verdict: Record<string, unknown>): string[] {
  return Array.isArray(verdict.issues) ? [...(verdict.issues as string[])] : []
}

function existingGuidance(verdict: Record<string, unknown>): string {
  return typeof verdict.retry_guidance === 'string' ? verdict.retry_guidance : ''
}

function numericScores(verdict: Record<string, unknown>): Record<string, number> {
  if (!isPlainObject(verdict.scores)) return {}
  const out: Record<string, number> = {}
  for (const [k, v] of Object.entries(verdict.scores)) {
    if (typeof v === 'number' && Number.isFinite(v)) {
      out[k] = v
    }
  }
  return out
}

function isActionState(value: string): value is ActionState {
  return value === 'done' || value === 'partial' || value === 'not_shown'
}

/**
 * Repair the examiner's `action_status`, `extras`, and `reveals` fields in-place:
 * an unknown `action_status` is left `null`, missing extra severities default to `minor`,
 * and any reveal not explicitly vouched as `true`/`'true'`/`'yes'` is treated as unearned.
 */
export function normalizeActionReport(verdict: Record<string, unknown>): void {
  const rawStatus = typeof verdict.action_status === 'string' ? verdict.action_status : ''
  const status = rawStatus.trim().toLowerCase().replace(/ /g, '_')
  verdict.action_status = isActionState(status) ? status : null

  const extras: ExtraItem[] = []
  const rawExtras: unknown[] = Array.isArray(verdict.extras) ? verdict.extras : []
  for (const entry of rawExtras) {
    const raw: unknown = typeof entry === 'string' ? { what: entry } : entry
    if (!isPlainObject(raw)) continue
    const what = plain(raw.what)
    if (!what) continue
    const sev = typeof raw.severity === 'string' ? raw.severity.trim().toLowerCase() : ''
    extras.push({
      what,
      severity: sev === 'minor' || sev === 'major' ? sev : 'minor',
      when: plain(raw.when) || null,
    })
  }
  verdict.extras = extras

  const reveals: RevealItem[] = []
  const rawReveals: unknown[] = Array.isArray(verdict.reveals) ? verdict.reveals : []
  for (const entry of rawReveals) {
    const raw: unknown = typeof entry === 'string' ? { name: entry } : entry
    if (!isPlainObject(raw)) continue
    const name = plain(raw.name)
    if (!name) continue
    let earned: unknown = raw.earned
    if (typeof earned === 'string') {
      const normalized = earned.trim().toLowerCase()
      earned = normalized === 'true' || normalized === 'yes'
    }
    reveals.push({
      name,
      earned: earned === true,
      when: plain(raw.when) || null,
      evidence: plain(raw.evidence),
    })
  }
  verdict.reveals = reveals
}

/** Return the names of out-of-view items shown by a clip that the action did not earn. */
export function unearnedReveals(verdict: Pick<ConsistencyVerdict, 'reveals'> | Record<string, unknown>): string[] {
  const reveals = Array.isArray(verdict.reveals) ? verdict.reveals : []
  const hidden: string[] = []
  for (const reveal of reveals) {
    if (isPlainObject(reveal) && !reveal.earned && typeof reveal.name === 'string') {
      hidden.push(reveal.name)
    }
  }
  return hidden
}

function applyPermanence(verdict: ConsistencyVerdict, minAcceptScore: number): void {
  const tracked = normalizeTracked(verdict.tracked)
  const metric = consistencyMetric(tracked)
  verdict.tracked = tracked
  verdict.permanence = metric
  const score = permanenceScore(metric)
  if (score === null) return

  const scores = numericScores(verdict)
  scores.permanence = score
  verdict.scores = scores

  if (score < minAcceptScore && verdict.verdict === 'accept') {
    const broken = metric.violation_items.map(item => `${item.item} (${item.status})`).join(', ')
    verdict.verdict = 'retry'
    verdict.gated_by = 'permanence'
    verdict.issues = [...existingIssues(verdict), `Permanence ${score}/5: ${broken}`]
    const guidance = `${existingGuidance(verdict)} ${fixGuidance(metric)}`.trim()
    verdict.retry_guidance = guidance
  }
}

function applyLooseThresholds(verdict: ConsistencyVerdict, policy: GatePolicy): void {
  verdict.strict_verdict = verdict.verdict
  verdict.strict_gated_by = typeof verdict.gated_by === 'string' ? verdict.gated_by : null
  delete verdict.gated_by

  const thresholds = policy.looseThresholds
  if (thresholds === null) return

  const scores = isPlainObject(verdict.scores) ? verdict.scores : {}
  const getScore = (key: string): number => {
    const value = scores[key]
    return typeof value === 'number' && Number.isFinite(value) ? value : 0
  }

  const problems: string[] = []
  if (verdict.action_status === null || !thresholds.allowedActionStates.includes(verdict.action_status)) {
    problems.push(`action_status is ${String(verdict.action_status)}`)
  }
  if (getScore('prompt_adherence') < thresholds.minPromptAdherence) {
    problems.push(`prompt_adherence ${getScore('prompt_adherence').toFixed(0)}/5`)
  }
  if (getScore('plausibility') < thresholds.minPlausibility) {
    problems.push(`plausibility ${getScore('plausibility').toFixed(0)}/5: the clip is broken`)
  }
  if (getScore('visual_quality') < thresholds.minVisualQuality) {
    problems.push(`visual_quality ${getScore('visual_quality').toFixed(0)}/5: the clip is broken`)
  }
  if (thresholds.retryOnNonMinorObjectVanishedOrAppeared) {
    const lost = verdict.tracked
      .filter(
        item =>
          item.kind === 'object'
          && (item.status === 'vanished' || item.status === 'appeared')
          && item.severity !== 'minor',
      )
      .map(item => item.item)
    if (lost.length > 0) {
      problems.push('objects vanished or appeared without cause: ' + lost.join('; '))
    }
  }

  verdict.verdict = problems.length > 0 ? 'retry' : 'accept'
  if (problems.length > 0) {
    verdict.gated_by = 'loose'
    verdict.issues = [...existingIssues(verdict), 'Loose gate: ' + problems.join('; ')]
  }
}

function applyActionAndReveal(verdict: ConsistencyVerdict, policy: GatePolicy): void {
  const problems: string[] = []
  if (verdict.verdict === 'accept' && policy.action.retryOnNotShown && verdict.action_status === 'not_shown') {
    problems.push('The action that was asked for is not shown')
  }
  const majors = verdict.extras.filter(extra => extra.severity === 'major').map(extra => extra.what)
  if (verdict.verdict === 'accept' && policy.action.retryOnMajorExtras && majors.length > 0) {
    problems.push('The clip does more than was asked: ' + majors.join('; '))
  }
  const hidden = unearnedReveals(verdict)
  // policy.reveal.retryOnUnearnedReveal is unconditionally `true` across all gate policies.
  if (hidden.length > 0) {
    problems.push(
      'The clip shows something out of view that the action does not bring into view: ' + hidden.join('; '),
    )
  }
  if (problems.length === 0) return

  verdict.verdict = 'retry'
  verdict.gated_by = hidden.length > 0 ? 'reveal' : (verdict.gated_by || 'action')
  verdict.issues = [...existingIssues(verdict), ...problems]
  let guidance =
    'Show the asked action done in full and nothing else: no other object handled, nothing started or '
    + 'finished that was not asked.'
  if (hidden.length > 0) {
    guidance +=
      ' Places that are closed stay closed, and everything the memory marks as not seen stays out of the '
      + 'description unless the action itself brings it into view.'
  }
  verdict.retry_guidance = `${existingGuidance(verdict)} ${guidance}`.trim()
}

function applyTransition(
  verdict: ConsistencyVerdict,
  transition: SeamAnalysis,
  policy: GatePolicy,
): void {
  verdict.transition = transition
  if (transition.score !== null) {
    const scores = numericScores(verdict)
    scores.transition = transition.score
    verdict.scores = scores
  }
  if (
    policy.seam.retryOnFailure
    && !isSeamAccepted(transition, policy.seam.minAcceptScore)
    && verdict.verdict === 'accept'
  ) {
    const broken =
      transition.problems.map(p => `${p.kind} (${p.severity})`).join('; ') || 'scored low'
    const scoreText = transition.score === null ? 'None' : String(transition.score)
    verdict.verdict = 'retry'
    verdict.gated_by = verdict.gated_by || 'transition'
    verdict.issues = [...existingIssues(verdict), `Seam ${scoreText}/5: ${broken}`]
    verdict.retry_guidance = `${existingGuidance(verdict)} ${seamGuidance(transition)}`.trim()
  }
}

function applyDegradation(
  verdict: ConsistencyVerdict,
  endQuality: KeyframeMetrics,
  policy: GatePolicy,
): void {
  if (
    policy.degradation.retryOnFailure
    && endQuality.detail_ratio >= policy.degradation.maxDetailRatio
    && verdict.verdict === 'accept'
  ) {
    verdict.verdict = 'retry'
    verdict.gated_by = verdict.gated_by || 'degradation'
    verdict.issues = [
      ...existingIssues(verdict),
      `The clip ends with ${formatPyFloat(endQuality.detail_ratio)}x the detail of the first image: noise or corrupted texture`,
    ]
    verdict.retry_guidance =
      `${existingGuidance(verdict)} The clip ended in noise and warped texture. `
      + 'Keep the picture clean and steady, with slow movement and no fast change of view.'
    verdict.retry_guidance = verdict.retry_guidance.trim()
  }
}

/**
 * Execute all consistency gates in the mandatory fixed L6 + L19 order:
 * 1. Normalize `verdict` (`accept` | `retry`).
 * 2. Normalize action report (`action_status`, `extras`, `reveals`).
 * 3. ALWAYS run `applyPermanence` identically in both `loose` and `strict` modes.
 * 4. If `policy.recomputeVerdictFromThresholds` (`loose`), snapshot `strict_verdict` /
 *    `strict_gated_by`, clear `gated_by`, and recompute from `looseThresholds`.
 * 5. ALWAYS run Action & Reveal gates (`action`, `reveal`).
 * 6. If `transition` provided, attach seam record/score; retry only when `policy.seam.retryOnFailure`.
 * 7. If `endQuality` provided, apply degradation gate (`detail_ratio >= maxDetailRatio`).
 */
export function applyVerdictGates(params: ApplyVerdictGatesParams): ConsistencyVerdict {
  const out = { ...params.verdict } as ConsistencyVerdict

  // 1. Normalize verdict decision
  const rawVerdict = typeof params.verdict.verdict === 'string' ? params.verdict.verdict : ''
  out.verdict = rawVerdict.trim().toLowerCase() === 'accept' ? 'accept' : 'retry'

  // 2. Normalize action report
  normalizeActionReport(out)

  // 3. ALWAYS run permanence identically in both loose and strict modes (L6)
  applyPermanence(out, params.policy.permanence.minAcceptScore)

  // 4. Loose-mode threshold recomputation (preserving strict_verdict & strict_gated_by)
  if (params.policy.recomputeVerdictFromThresholds) {
    applyLooseThresholds(out, params.policy)
  }

  // 5. ALWAYS run Action & Reveal gates
  applyActionAndReveal(out, params.policy)

  // 6. Seam transition gate
  if (params.transition !== undefined) {
    applyTransition(out, params.transition, params.policy)
  }

  // 7. Ending-frame degradation gate
  if (params.endQuality !== undefined) {
    applyDegradation(out, params.endQuality, params.policy)
  }

  return out
}

/**
 * Sum the five examiner score keys (`SCORE_KEYS`), explicitly excluding `transition`.
 * Matches `RolloutDirector._score`.
 */
export function scoreVerdict(verdict: Pick<ConsistencyVerdict, 'scores'> | Record<string, unknown>): number {
  const scores = isPlainObject(verdict.scores) ? verdict.scores : {}
  let total = 0
  for (const key of SCORE_KEYS) {
    const value = scores[key]
    if (typeof value === 'number' && Number.isFinite(value)) {
      total += value
    }
  }
  return total
}

/**
 * Compare two attempts for best-attempt selection (`> 0` means `a` beats `b`, `< 0` means `b` beats `a`).
 *
 * Matches `WorldHarness._rank`:
 * 1. An attempt with zero unearned reveals ALWAYS beats one with unearned reveals, regardless of score.
 * 2. An accepted attempt beats a retry attempt.
 * 3. Higher `score` wins.
 */
export function compareAttempts(a: RankedAttempt, b: RankedAttempt): number {
  const noRevealA = unearnedReveals(a.verdict).length === 0 ? 1 : 0
  const noRevealB = unearnedReveals(b.verdict).length === 0 ? 1 : 0
  if (noRevealA !== noRevealB) return noRevealA - noRevealB

  const acceptA = a.verdict.verdict === 'accept' ? 1 : 0
  const acceptB = b.verdict.verdict === 'accept' ? 1 : 0
  if (acceptA !== acceptB) return acceptA - acceptB

  return a.score - b.score
}
