/**
 * Self-documenting consistency gate policies owned exclusively by `@pan/consistency-check`.
 *
 * The operational semantics of `loose` vs `strict` live directly in `GATE_POLICIES` right
 * beside the gate executor (`gates.ts`), so code and documentation stay coupled in one place.
 *
 * @module @pan/consistency-check/gate-policies
 */
import { DEGRADED_RATIO } from '@pan/render'
import type { ActionState } from '@pan/world-state'
import { ACCEPT_MIN_SCORE } from './permanence.ts'
import { SEAM_ACCEPT_MIN_SCORE } from './transitions.ts'

/**
 * Consistency gate modes owned exclusively by `@pan/consistency-check`.
 *
 * - `loose`: retries only when the requested action fails (`action_status` not in `done|partial`),
 *   the clip is broken (`prompt_adherence < 4`, `plausibility < 3`, `visual_quality < 3`), a
 *   non-minor object vanishes/appears, a major extra or unearned reveal occurs, or the ending
 *   frame degrades (`detail_ratio >= 2.5`). Fixed-scene drift, continuity/permanence scores,
 *   and seam scores are still measured and recorded (including `strict_verdict` / `strict_gated_by`
 *   and permanence retry feedback) without triggering a retry on their own.
 * - `strict`: preserves the examiner's accept/retry verdict and enforces every gate — permanence
 *   (`score >= 4`, zero major violations), action, reveal, seam transition (`score >= 4`, zero
 *   major seam problems), and frame degradation (`detail_ratio >= 2.5`).
 */
export type GateMode = 'loose' | 'strict'

export interface LooseThresholdPolicy {
  readonly allowedActionStates: readonly ActionState[]
  readonly minPromptAdherence: number
  readonly minPlausibility: number
  readonly minVisualQuality: number
  readonly retryOnNonMinorObjectVanishedOrAppeared: boolean
}

export interface GatePolicy {
  readonly mode: GateMode
  readonly description: string
  /** Whether the examiner's verdict (after permanence recording) is recomputed from `looseThresholds`. */
  readonly recomputeVerdictFromThresholds: boolean
  readonly permanence: {
    readonly minAcceptScore: number
    /**
     * When true (`strict`), permanence failure forces retry;
     * when false (`loose`), permanence is recorded before loose threshold recomputation.
     */
    readonly retryOnFailure: boolean
  }
  readonly looseThresholds: LooseThresholdPolicy | null
  readonly action: {
    readonly retryOnNotShown: boolean
    readonly retryOnMajorExtras: boolean
  }
  readonly reveal: {
    /** Unearned reveals ALWAYS force retry and prevent keeping the clip in every mode. */
    readonly retryOnUnearnedReveal: true
    readonly rejectClipWhenAllAttemptsLeak: true
  }
  readonly seam: {
    readonly minAcceptScore: number
    /** When true (`strict`), an unaccepted seam flips `accept` -> `retry`; when false (`loose`), seam is record-only. */
    readonly retryOnFailure: boolean
  }
  readonly degradation: {
    readonly maxDetailRatio: number
    readonly retryOnFailure: boolean
  }
}

export const GATE_POLICIES: Readonly<Record<GateMode, GatePolicy>> = {
  loose: {
    mode: 'loose',
    description:
      'Retry only for action completion, clip breakage, non-minor object vanish/appear, major extras, unearned reveals, or severe frame degradation; record permanence and seam metrics without retrying on them.',
    recomputeVerdictFromThresholds: true,
    permanence: { minAcceptScore: ACCEPT_MIN_SCORE, retryOnFailure: false },
    looseThresholds: {
      allowedActionStates: ['done', 'partial'],
      minPromptAdherence: 4,
      minPlausibility: 3,
      minVisualQuality: 3,
      retryOnNonMinorObjectVanishedOrAppeared: true,
    },
    action: { retryOnNotShown: true, retryOnMajorExtras: true },
    reveal: { retryOnUnearnedReveal: true, rejectClipWhenAllAttemptsLeak: true },
    seam: { minAcceptScore: SEAM_ACCEPT_MIN_SCORE, retryOnFailure: false },
    degradation: { maxDetailRatio: DEGRADED_RATIO, retryOnFailure: true },
  },
  strict: {
    mode: 'strict',
    description:
      'Keep the examiner verdict and retry on any permanence, action, reveal, seam transition, or frame degradation failure.',
    recomputeVerdictFromThresholds: false,
    permanence: { minAcceptScore: ACCEPT_MIN_SCORE, retryOnFailure: true },
    looseThresholds: null,
    action: { retryOnNotShown: true, retryOnMajorExtras: true },
    reveal: { retryOnUnearnedReveal: true, rejectClipWhenAllAttemptsLeak: true },
    seam: { minAcceptScore: SEAM_ACCEPT_MIN_SCORE, retryOnFailure: true },
    degradation: { maxDetailRatio: DEGRADED_RATIO, retryOnFailure: true },
  },
} as const
