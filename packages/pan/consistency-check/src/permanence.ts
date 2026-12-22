/**
 * Object and scene permanence: normalization of examiner tracked items, violation metrics,
 * 1-5 permanence score, writer retry guidance, and multi-chunk summarization.
 *
 * Exact port of `consistency.py`.
 *
 * @module @pan/consistency-check/permanence
 */

export const KINDS = ['object', 'scene'] as const
export const STATUSES = ['consistent', 'moved_as_described', 'changed', 'vanished', 'appeared'] as const
export const VIOLATIONS: ReadonlySet<string> = new Set(['changed', 'vanished', 'appeared'])
export const SEVERITIES = ['minor', 'major'] as const

/** A clip is accepted on permanence only at this score or above (no major violation and at most 15% of items broken). */
export const ACCEPT_MIN_SCORE = 4

export type TrackedKind = (typeof KINDS)[number]
export type TrackedStatus = (typeof STATUSES)[number]
export type TrackedSeverity = (typeof SEVERITIES)[number]

export interface TrackedItem {
  item: string
  kind: TrackedKind
  status: TrackedStatus
  before: string
  after: string
  when: string | null
  evidence: string
  severity?: TrackedSeverity
  first_seen_s?: number
  problem_at_s?: number
}

export interface PermanenceMetric {
  tracked: number
  consistent: number
  violations: number
  major: number
  ratio: number | null
  object_ratio: number | null
  scene_ratio: number | null
  violation_items: TrackedItem[]
}

export interface PermanenceSummary {
  chunks_scored: number
  tracked: number
  violations: number
  major: number
  pooled_ratio: number | null
  mean_ratio: number | null
  min_ratio: number | null
}

function roundDecimals(value: number, decimals: number): number {
  const scale = 10 ** decimals
  const rounded = Math.round(value * scale) / scale
  return rounded === 0 ? 0 : rounded
}

function text(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

function seconds(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? roundDecimals(value, 1) : null
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function isTrackedStatus(value: string): value is TrackedStatus {
  return (STATUSES as readonly string[]).includes(value)
}

/**
 * Normalize tracked items from a model's answer, repairing unknown statuses/kinds/severities
 * and dropping unnamed items.
 *
 * A violation without a severity is `major` when the item changed or vanished and `minor`
 * when it appeared. A fixed feature of the scene (`kind === 'scene'`) that changed, vanished,
 * or appeared is always `major`, whatever severity the model gave.
 */
export function normalizeTracked(items: unknown): TrackedItem[] {
  if (!Array.isArray(items)) return []
  const tracked: TrackedItem[] = []

  for (const raw of items) {
    if (!isPlainObject(raw)) continue
    const itemName = text(raw.item)
    if (!itemName) continue

    const rawStatus = text(raw.status).toLowerCase().replace(/ /g, '_')
    let status: TrackedStatus
    if (isTrackedStatus(rawStatus)) {
      status = rawStatus
    } else if (rawStatus === 'same' || rawStatus === 'ok' || rawStatus === 'unchanged' || rawStatus === 'present') {
      status = 'consistent'
    } else {
      status = 'changed'
    }

    const rawKind = text(raw.kind).toLowerCase()
    const kind: TrackedKind = rawKind === 'object' || rawKind === 'scene' ? rawKind : 'object'

    const rawSeverity = text(raw.severity).toLowerCase()
    let severity: TrackedSeverity = rawSeverity === 'minor' || rawSeverity === 'major'
      ? rawSeverity
      : status === 'appeared'
        ? 'minor'
        : 'major'
    if (kind === 'scene' && VIOLATIONS.has(status)) {
      severity = 'major'
    }

    const entry: TrackedItem = {
      item: itemName,
      kind,
      status,
      before: text(raw.before),
      after: text(raw.after),
      when: text(raw.when) || null,
      evidence: text(raw.evidence),
    }

    if (VIOLATIONS.has(status)) {
      entry.severity = severity
    }

    const firstSeen = seconds(raw.first_seen_s)
    if (firstSeen !== null) {
      entry.first_seen_s = firstSeen
    }
    const problemAt = seconds(raw.problem_at_s)
    if (problemAt !== null) {
      entry.problem_at_s = problemAt
    }

    tracked.push(entry)
  }

  return tracked
}

function consistentRatio(items: readonly TrackedItem[]): number | null {
  if (items.length === 0) return null
  let ok = 0
  for (const item of items) {
    if (!VIOLATIONS.has(item.status)) ok++
  }
  return roundDecimals(ok / items.length, 3)
}

/** Count how many tracked items stayed consistent, overall and by kind, and which ones broke. */
export function consistencyMetric(tracked: readonly TrackedItem[]): PermanenceMetric {
  const broken = tracked.filter(item => VIOLATIONS.has(item.status))
  const major = broken.reduce((sum, item) => sum + (item.severity === 'major' ? 1 : 0), 0)
  return {
    tracked: tracked.length,
    consistent: tracked.length - broken.length,
    violations: broken.length,
    major,
    ratio: consistentRatio(tracked),
    object_ratio: consistentRatio(tracked.filter(item => item.kind === 'object')),
    scene_ratio: consistentRatio(tracked.filter(item => item.kind === 'scene')),
    violation_items: broken,
  }
}

/** Map a `PermanenceMetric` to a 1-5 integer score, or `null` when nothing was tracked. */
export function permanenceScore(metric: PermanenceMetric): number | null {
  const ratio = metric.ratio
  if (ratio === null) return null
  if (metric.violations === 0) return 5
  if (metric.major === 0 && ratio >= 0.85) return 4
  if (metric.major <= 1 && ratio >= 0.7) return 3
  return ratio >= 0.5 ? 2 : 1
}

/** Retry guidance for the writer after a clip broke permanence: each broken item as it stood before. */
export function fixGuidance(metric: PermanenceMetric): string {
  const parts: string[] = []
  for (const item of metric.violation_items) {
    const before = item.before ? ` Describe it as ${item.before}.` : ''
    const after = item.after ? ` Do not let it become: ${item.after}.` : ''
    parts.push(`${item.item} (${item.status}).${before}${after}`)
  }
  return parts.join(' ')
}

/** Summarize permanence across kept chunks: pooled counts, mean ratio, and worst chunk ratio. */
export function summarizePermanence(
  perChunk: readonly (PermanenceMetric | null | undefined)[],
): PermanenceSummary {
  const scored = perChunk.filter((metric): metric is PermanenceMetric => Boolean(metric && metric.tracked))
  const tracked = scored.reduce((sum, metric) => sum + metric.tracked, 0)
  const violations = scored.reduce((sum, metric) => sum + metric.violations, 0)
  const major = scored.reduce((sum, metric) => sum + metric.major, 0)
  const ratios = scored.map(metric => metric.ratio).filter((r): r is number => r !== null)

  return {
    chunks_scored: scored.length,
    tracked,
    violations,
    major,
    pooled_ratio: tracked > 0 ? roundDecimals(1 - violations / tracked, 3) : null,
    mean_ratio: ratios.length > 0 ? roundDecimals(ratios.reduce((a, b) => a + b, 0) / ratios.length, 3) : null,
    min_ratio: ratios.length > 0 ? Math.min(...ratios) : null,
  }
}
