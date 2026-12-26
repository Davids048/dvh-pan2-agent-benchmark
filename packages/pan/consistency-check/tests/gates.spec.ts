/**
 * Consistency gate pipeline, `GATE_POLICIES` (`loose` vs `strict`), L6 execution order,
 * unearned reveal dominance, attempt scoring/ranking, and L19 naming invariant tests.
 */
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Context } from '@deepseek-ai/cordis'
import DvFastvideoGeneration, { type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import PanRenderService from '@pan/render'
import { afterEach, describe, expect, it } from 'vitest'
import PanConsistencyCheckService, {
  applyVerdictGates,
  compareAttempts,
  GATE_POLICIES,
  normalizeSeamAnalysis,
  SCORE_KEYS,
  scoreVerdict,
  unearnedReveals,
  type ConsistencyVerdict,
  type SeamAnalysis,
} from '../src/index.ts'

const SRC_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', 'src')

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

afterEach(async () => {
  await Promise.all(roots.splice(0).map(root => root.fiber.dispose()))
})

function baseVerdict(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    verdict: 'accept',
    scores: {
      prompt_adherence: 4,
      continuity: 4,
      plausibility: 4,
      visual_quality: 4,
    },
    action_status: 'done',
    extras: [],
    reveals: [],
    tracked: [{ item: 'mug', kind: 'object', status: 'consistent', before: 'white mug', after: 'white mug' }],
    issues: [],
    retry_guidance: '',
    ...overrides,
  }
}

function brokenSeam(): SeamAnalysis {
  return normalizeSeamAnalysis({
    score: 2,
    problems: [{ kind: 'cut', severity: 'major', at_s: 0.5, evidence: 'camera cut to new angle' }],
    keyframe: { usable: true, problems: [], edit_instruction: '' },
    summary: 'Hard cut after seam.',
  })
}

describe('GATE_POLICIES & verdict gate pipeline (L6 + L19)', () => {
  it('1. exposes self-documenting loose and strict policies with exact operational fields', () => {
    expect(Object.keys(GATE_POLICIES).sort()).toEqual(['loose', 'strict'])

    expect(GATE_POLICIES.loose.mode).toBe('loose')
    expect(GATE_POLICIES.loose.recomputeVerdictFromThresholds).toBe(true)
    expect(GATE_POLICIES.loose.permanence).toEqual({ minAcceptScore: 4, retryOnFailure: false })
    expect(GATE_POLICIES.loose.looseThresholds).toEqual({
      allowedActionStates: ['done', 'partial'],
      minPromptAdherence: 4,
      minPlausibility: 3,
      minVisualQuality: 3,
      retryOnNonMinorObjectVanishedOrAppeared: true,
    })
    expect(GATE_POLICIES.loose.seam).toEqual({ minAcceptScore: 4, retryOnFailure: false })
    expect(GATE_POLICIES.loose.degradation).toEqual({ maxDetailRatio: 2.5, retryOnFailure: true })

    expect(GATE_POLICIES.strict.mode).toBe('strict')
    expect(GATE_POLICIES.strict.recomputeVerdictFromThresholds).toBe(false)
    expect(GATE_POLICIES.strict.permanence).toEqual({ minAcceptScore: 4, retryOnFailure: true })
    expect(GATE_POLICIES.strict.looseThresholds).toBeNull()
    expect(GATE_POLICIES.strict.seam).toEqual({ minAcceptScore: 4, retryOnFailure: true })
    expect(GATE_POLICIES.strict.degradation).toEqual({ maxDetailRatio: 2.5, retryOnFailure: true })
  })

  it('2. never uses "task" as a gate mode or gated_by value anywhere in src/ (L19)', () => {
    const files = readdirSync(SRC_DIR).filter(name => name.endsWith('.ts'))
    expect(files.length).toBeGreaterThan(0)
    for (const file of files) {
      const content = readFileSync(join(SRC_DIR, file), 'utf8')
      expect(content).not.toMatch(/['"]task['"]/)
      expect(content).not.toMatch(/Task gate/i)
    }
  })

  it('3. L6 mandatory order: runs permanence BEFORE loose threshold recomputation and preserves strict_verdict, strict_gated_by, issues, and retry_guidance', () => {
    const raw = baseVerdict({
      tracked: [
        {
          item: 'hob',
          kind: 'scene',
          status: 'changed',
          severity: 'minor', // overruled to major for fixed scene
          before: 'two burners',
          after: 'four burners',
        },
      ],
    })

    const out = applyVerdictGates({ verdict: raw, policy: GATE_POLICIES.loose })

    // Permanence ran first and populated strict snapshot + permanence feedback
    expect(out.scores?.permanence).toBe(1)
    expect(out.permanence.major).toBe(1)
    expect(out.strict_verdict).toBe('retry')
    expect(out.strict_gated_by).toBe('permanence')
    expect(out.issues).toEqual(['Permanence 1/5: hob (changed)'])
    expect(out.retry_guidance).toContain('hob (changed). Describe it as two burners. Do not let it become: four burners.')

    // Loose gate accepted fixed-scene drift and cleared gated_by
    expect(out.verdict).toBe('accept')
    expect(out.gated_by).toBeUndefined()
  })

  it('4. loose mode ignores object appearance changes and fixed-scene drift, and accepts partial action', () => {
    const raw = baseVerdict({
      verdict: 'retry', // examiner wanted retry, but loose thresholds are met
      action_status: 'partial',
      tracked: [
        { item: 'mug', kind: 'object', status: 'changed', severity: 'major', before: 'white', after: 'blue' },
        { item: 'wall', kind: 'scene', status: 'changed', before: 'cream', after: 'grey' },
      ],
    })

    const out = applyVerdictGates({ verdict: raw, policy: GATE_POLICIES.loose })

    expect(out.verdict).toBe('accept')
    expect(out.strict_verdict).toBe('retry')
    expect(out.gated_by).toBeUndefined()
  })

  it('5. loose mode retries when action_status is not_shown or unknown (null)', () => {
    const notShown = applyVerdictGates({
      verdict: baseVerdict({ action_status: 'not_shown' }),
      policy: GATE_POLICIES.loose,
    })
    expect(notShown.verdict).toBe('retry')
    expect(notShown.gated_by).toBe('loose')
    expect(notShown.issues?.some(i => i.startsWith('Loose gate:') && i.includes('action_status is not_shown'))).toBe(true)

    const unknownStatus = applyVerdictGates({
      verdict: baseVerdict({ action_status: 'maybe' }),
      policy: GATE_POLICIES.loose,
    })
    expect(unknownStatus.action_status).toBeNull()
    expect(unknownStatus.verdict).toBe('retry')
    expect(unknownStatus.gated_by).toBe('loose')
    expect(unknownStatus.issues?.some(i => i.includes('action_status is null'))).toBe(true)
  })

  it('6. loose mode retries on broken prompt_adherence (<4), plausibility (<3), or visual_quality (<3)', () => {
    const broken = applyVerdictGates({
      verdict: baseVerdict({
        scores: { prompt_adherence: 3, continuity: 1, plausibility: 2, visual_quality: 2 },
      }),
      policy: GATE_POLICIES.loose,
    })

    expect(broken.verdict).toBe('retry')
    expect(broken.gated_by).toBe('loose')
    const looseIssue = broken.issues?.find(i => i.startsWith('Loose gate:'))
    expect(looseIssue).toContain('prompt_adherence 3/5')
    expect(looseIssue).toContain('plausibility 2/5: the clip is broken')
    expect(looseIssue).toContain('visual_quality 2/5: the clip is broken')
  })

  it('7. loose mode retries on non-minor vanished/appeared object, but allows minor appeared object', () => {
    const vanished = applyVerdictGates({
      verdict: baseVerdict({
        tracked: [{ item: 'mug', kind: 'object', status: 'vanished', before: 'on desk', after: 'gone' }],
      }),
      policy: GATE_POLICIES.loose,
    })
    expect(vanished.verdict).toBe('retry')
    expect(vanished.gated_by).toBe('loose')
    expect(vanished.issues?.some(i => i.includes('objects vanished or appeared without cause: mug'))).toBe(true)
    // Permanence guidance from Step 3 is preserved alongside loose gate issue!
    expect(vanished.retry_guidance).toContain('mug (vanished)')

    const minorAppeared = applyVerdictGates({
      verdict: baseVerdict({
        tracked: [{ item: 'spoon', kind: 'object', status: 'appeared' }], // default severity for appeared is minor
      }),
      policy: GATE_POLICIES.loose,
    })
    expect(minorAppeared.verdict).toBe('accept')
    expect(minorAppeared.gated_by).toBeUndefined()
  })

  it('8. strict mode preserves examiner retry verdict and retries on permanence failure', () => {
    const examinerRetry = applyVerdictGates({
      verdict: baseVerdict({ verdict: 'retry' }),
      policy: GATE_POLICIES.strict,
    })
    expect(examinerRetry.verdict).toBe('retry')
    expect(examinerRetry.strict_verdict).toBeUndefined()

    const permFail = applyVerdictGates({
      verdict: baseVerdict({
        tracked: [{ item: 'hob', kind: 'scene', status: 'changed', before: '2 burners', after: '4 burners' }],
      }),
      policy: GATE_POLICIES.strict,
    })
    expect(permFail.verdict).toBe('retry')
    expect(permFail.gated_by).toBe('permanence')
    expect(permFail.issues).toEqual(['Permanence 1/5: hob (changed)'])
    expect(permFail.retry_guidance).toContain('hob (changed)')
  })

  it('9. action gate retries on major extras in both loose and strict modes, while allowing minor extras', () => {
    const withMajor = baseVerdict({
      extras: [{ what: 'opened the fridge too', severity: 'major', when: '5 s' }],
    })
    for (const mode of ['loose', 'strict'] as const) {
      const out = applyVerdictGates({ verdict: withMajor, policy: GATE_POLICIES[mode] })
      expect(out.verdict).toBe('retry')
      expect(out.gated_by).toBe('action')
      expect(out.issues?.some(i => i === 'The clip does more than was asked: opened the fridge too')).toBe(true)
      expect(out.retry_guidance).toContain('Show the asked action done in full and nothing else')
    }

    const withMinor = baseVerdict({
      extras: [{ what: 'glances briefly left' }], // default severity is minor
    })
    const outMinor = applyVerdictGates({ verdict: withMinor, policy: GATE_POLICIES.strict })
    expect(outMinor.verdict).toBe('accept')
    expect(outMinor.extras[0]?.severity).toBe('minor')
  })

  it('10. unearned reveal overrides even an already-retrying verdict and forces gated_by = "reveal"; earned reveals pass', () => {
    const leakOnRetry = baseVerdict({
      verdict: 'retry',
      reveals: [{ name: 'toolbox', earned: false, when: '5 s', evidence: 'drawer swung open' }],
    })
    for (const mode of ['loose', 'strict'] as const) {
      const out = applyVerdictGates({ verdict: leakOnRetry, policy: GATE_POLICIES[mode] })
      expect(out.verdict).toBe('retry')
      expect(out.gated_by).toBe('reveal')
      expect(out.issues?.some(i => i.includes('does not bring into view: toolbox'))).toBe(true)
      expect(out.retry_guidance).toContain('Places that are closed stay closed')
      expect(unearnedReveals(out)).toEqual(['toolbox'])
    }

    const earned = applyVerdictGates({
      verdict: baseVerdict({
        reveals: [
          { name: 'toolbox', earned: true, when: '6 s', evidence: 'opened drawer' },
          { name: 'wrench', earned: 'yes', when: '7 s', evidence: 'inside drawer' },
        ],
      }),
      policy: GATE_POLICIES.strict,
    })
    expect(earned.verdict).toBe('accept')
    expect(unearnedReveals(earned)).toEqual([])
  })

  it('11. seam gate records transition in both modes, retries in strict, and does NOT retry in loose', () => {
    const seam = brokenSeam()

    const strictOut = applyVerdictGates({
      verdict: baseVerdict(),
      policy: GATE_POLICIES.strict,
      transition: seam,
    })
    expect(strictOut.transition).toBe(seam)
    expect(strictOut.scores?.transition).toBe(2)
    expect(strictOut.verdict).toBe('retry')
    expect(strictOut.gated_by).toBe('transition')
    expect(strictOut.issues).toContain('Seam 2/5: cut (major)')
    expect(strictOut.retry_guidance).toContain('The seam with the earlier clip broke (cut at 0.5 s: camera cut to new angle)')

    const looseOut = applyVerdictGates({
      verdict: baseVerdict(),
      policy: GATE_POLICIES.loose,
      transition: seam,
    })
    expect(looseOut.transition).toBe(seam)
    expect(looseOut.scores?.transition).toBe(2)
    expect(looseOut.verdict).toBe('accept')
    expect(looseOut.gated_by).toBeUndefined()
  })

  it('12. degradation gate retries in both loose and strict when detail_ratio >= 2.5 and passes below 2.5', () => {
    for (const mode of ['loose', 'strict'] as const) {
      const degraded = applyVerdictGates({
        verdict: baseVerdict(),
        policy: GATE_POLICIES[mode],
        endQuality: { sharpness: 400, colour_distance: 4.2, detail_ratio: 2.5 },
      })
      expect(degraded.verdict).toBe('retry')
      expect(degraded.gated_by).toBe('degradation')
      expect(degraded.issues).toContain(
        'The clip ends with 2.5x the detail of the first image: noise or corrupted texture',
      )
      expect(degraded.retry_guidance).toContain(
        'The clip ended in noise and warped texture. Keep the picture clean and steady, with slow movement and no fast change of view.',
      )

      const wholeDegraded = applyVerdictGates({
        verdict: baseVerdict(),
        policy: GATE_POLICIES[mode],
        endQuality: { sharpness: 600, colour_distance: 5.0, detail_ratio: 3 },
      })
      expect(wholeDegraded.verdict).toBe('retry')
      expect(wholeDegraded.gated_by).toBe('degradation')
      expect(wholeDegraded.issues).toContain(
        'The clip ends with 3.0x the detail of the first image: noise or corrupted texture',
      )

      const clean = applyVerdictGates({
        verdict: baseVerdict(),
        policy: GATE_POLICIES[mode],
        endQuality: { sharpness: 200, colour_distance: 1.0, detail_ratio: 2.49 },
      })
      expect(clean.verdict).toBe('accept')
    }
  })

  it('13. scoreVerdict sums SCORE_KEYS and explicitly excludes transition score', () => {
    expect(SCORE_KEYS).toEqual([
      'prompt_adherence',
      'continuity',
      'plausibility',
      'visual_quality',
      'permanence',
    ])

    const v = applyVerdictGates({
      verdict: baseVerdict({
        scores: { prompt_adherence: 4, continuity: 3, plausibility: 5, visual_quality: 4 },
      }),
      policy: GATE_POLICIES.loose,
      transition: brokenSeam(), // sets scores.transition = 2
    })

    // 4 + 3 + 5 + 4 + 5 (permanence) = 21; transition (2) is excluded
    expect(v.scores?.transition).toBe(2)
    expect(scoreVerdict(v)).toBe(21)
  })

  it('14. compareAttempts ranks clean attempts above leaking attempts regardless of score, then accepted above retry, then higher score', () => {
    const leakingHigh: ConsistencyVerdict = applyVerdictGates({
      verdict: baseVerdict({
        scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
        reveals: [{ name: 'toolbox', earned: false }],
      }),
      policy: GATE_POLICIES.strict,
    })
    const cleanLowRetry: ConsistencyVerdict = applyVerdictGates({
      verdict: baseVerdict({
        verdict: 'retry',
        scores: { prompt_adherence: 2, continuity: 2, plausibility: 2, visual_quality: 2 },
      }),
      policy: GATE_POLICIES.strict,
    })
    const cleanAcceptedLow: ConsistencyVerdict = applyVerdictGates({
      verdict: baseVerdict({
        scores: { prompt_adherence: 4, continuity: 4, plausibility: 4, visual_quality: 4 },
      }),
      policy: GATE_POLICIES.strict,
    })
    const cleanAcceptedHigh: ConsistencyVerdict = applyVerdictGates({
      verdict: baseVerdict({
        scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
      }),
      policy: GATE_POLICIES.strict,
    })

    expect(compareAttempts({ verdict: cleanLowRetry, score: 8 }, { verdict: leakingHigh, score: 25 })).toBeGreaterThan(0)
    expect(compareAttempts({ verdict: cleanAcceptedLow, score: 21 }, { verdict: cleanLowRetry, score: 24 })).toBeGreaterThan(0)
    expect(compareAttempts({ verdict: cleanAcceptedHigh, score: 25 }, { verdict: cleanAcceptedLow, score: 21 })).toBeGreaterThan(0)
    expect(compareAttempts({ verdict: cleanAcceptedLow, score: 21 }, { verdict: cleanAcceptedLow, score: 21 })).toBe(0)
  })

  it('15. PanConsistencyCheckService boots with loose default and supports strict via Cordis Config', () => {
    const rootLoose = new Context()
    roots.push(rootLoose)
    new DvFfmpeg(rootLoose, { ffmpegPath: 'ffmpeg', ffprobePath: 'ffprobe', outputLimitBytes: 1_048_576 })
    new DvFastvideoGeneration(rootLoose, {
      baseUrl: 'http://127.0.0.1:9',
      modelFacts: PAN2_FACTS,
      discoverOutputCapabilities: false,
      task: null,
    })
    new PanRenderService(rootLoose)
    const defaultCfg = PanConsistencyCheckService.Config(undefined)
    const svcLoose = new PanConsistencyCheckService(rootLoose, defaultCfg)
    expect(svcLoose.policy).toBe(GATE_POLICIES.loose)

    const rootStrict = new Context()
    roots.push(rootStrict)
    new DvFfmpeg(rootStrict, { ffmpegPath: 'ffmpeg', ffprobePath: 'ffprobe', outputLimitBytes: 1_048_576 })
    new DvFastvideoGeneration(rootStrict, {
      baseUrl: 'http://127.0.0.1:9',
      modelFacts: PAN2_FACTS,
      discoverOutputCapabilities: false,
      task: null,
    })
    new PanRenderService(rootStrict)
    const strictCfg = PanConsistencyCheckService.Config({ gateMode: 'strict' })
    const svcStrict = new PanConsistencyCheckService(rootStrict, strictCfg)
    expect(svcStrict.policy).toBe(GATE_POLICIES.strict)
  })
})
