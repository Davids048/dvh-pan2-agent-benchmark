/**
 * Cordis bundle manifest, live boot isolation, and static architectural invariant tests
 * for the standalone PAN2 world-model harness bundle (`@pan/bundle`).
 */
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { Context, FiberState } from '@deepseek-ai/cordis'
import Include, { entryListSchema } from '@deepseek-ai/cordis-plugin-include'
import Loader from '@deepseek-ai/cordis-plugin-loader'
import TimerService from '@deepseek-ai/cordis-plugin-timer'
import WebServer from '@deepseek-ai/dsh-host-webserver'
import LocalSubprocessRuntime from '@deepseek-ai/dsh-subprocess-local'
import DvFastvideoGeneration, { deriveModelFacts, type ModelFactsConfig } from '@dv/fastvideo-generation-client'
import DvFfmpeg from '@dv/ffmpeg'
import PanConsistencyCheckService from '@pan/consistency-check'
import PanKeyframeRepairService from '@pan/keyframe-repair'
import PanKimiTransportService from '@pan/kimi-transport'
import PanPromptWriterService from '@pan/prompt-writer'
import PanRenderService from '@pan/render'
import PanServerService from '@pan/server'
import PanWorldStateService from '@pan/world-state'
import * as yaml from 'js-yaml'
import { describe, expect, it, vi } from 'vitest'

interface PatchRow {
  id?: string
  name?: string
  config?: Record<string, unknown>
  disabled?: unknown
}

interface JsExprNode {
  __jsExpr: string
}

const BUNDLE_ROOT = fileURLToPath(new URL('..', import.meta.url))
const REPO_ROOT = resolve(BUNDLE_ROOT, '../../..')
const PAN_ROOT = resolve(REPO_ROOT, 'packages/pan')

function packageName(specifier: string): string {
  return specifier.startsWith('@')
    ? specifier.split('/').slice(0, 2).join('/')
    : specifier.split('/')[0]!
}

function loadBundleManifest(): {
  manifest: { dependencies?: Record<string, string>; dsh?: { bundle?: { patch?: string } } }
  rows: PatchRow[]
} {
  const manifest = JSON.parse(readFileSync(resolve(BUNDLE_ROOT, 'package.json'), 'utf8')) as {
    dependencies?: Record<string, string>
    dsh?: { bundle?: { patch?: string } }
  }
  const patchPath = resolve(BUNDLE_ROOT, manifest.dsh!.bundle!.patch!)
  const patches = yaml.load(readFileSync(patchPath, 'utf8'), { schema: entryListSchema }) as Array<{
    insert?: PatchRow[]
  }>
  expect(patches).toHaveLength(1)
  return { manifest, rows: patches[0]?.insert ?? [] }
}

function isJsExpr(value: unknown): value is JsExprNode {
  return typeof value === 'object' && value !== null && '__jsExpr' in value && typeof (value as JsExprNode).__jsExpr === 'string'
}

function collectFiles(dir: string, predicate: (fullPath: string) => boolean): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) {
      if (entry.name === 'node_modules' || entry.name === 'lib') continue
      out.push(...collectFiles(full, predicate))
    } else if (predicate(full)) {
      out.push(full)
    }
  }
  return out
}

/** Strip line and block comments from TypeScript source so guards inspect executable code without doc-comment false positives. */
function stripComments(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:\\])\/\/[^\n]*/g, '$1')
}

describe('@pan/bundle manifest and Cordis isolation', () => {
  it('declares the exact 12 standalone rows with every package listed in package.json dependencies', () => {
    const { manifest, rows } = loadBundleManifest()
    expect(manifest.dsh?.bundle?.patch).toBe('./cordis.patch.yml')

    expect(rows.map(row => [row.id, row.name])).toEqual([
      ['timer', '@deepseek-ai/cordis-plugin-timer'],
      ['subprocess', '@deepseek-ai/dsh-subprocess-local'],
      ['web-server', '@deepseek-ai/dsh-host-webserver'],
      ['dv-ffmpeg', '@dv/ffmpeg'],
      ['dv-fastvideo-generation', '@dv/fastvideo-generation-client'],
      ['pan-world-state', '@pan/world-state'],
      ['pan-kimi-transport', '@pan/kimi-transport'],
      ['pan-prompt-writer', '@pan/prompt-writer'],
      ['pan-render', '@pan/render'],
      ['pan-keyframe-repair', '@pan/keyframe-repair'],
      ['pan-consistency-check', '@pan/consistency-check'],
      ['pan-server', '@pan/server'],
    ])

    const declaredPackages = [...new Set(
      rows
        .map(row => row.name)
        .filter((name): name is string => name !== undefined)
        .map(packageName),
    )].sort()

    expect(Object.keys(manifest.dependencies ?? {}).sort()).toEqual(declaredPackages)
  })

  it('enforces Reflection Blockers #1 & #2 on dv-fastvideo-generation (task=null, contiguous 8..20 numFramesByDurationSec)', () => {
    const { rows } = loadBundleManifest()
    const fvRow = rows.find(row => row.id === 'dv-fastvideo-generation')
    expect(fvRow).toBeDefined()

    const config = fvRow!.config!
    // Reflection Blocker #1: FastVideo rejects non-null `task` for fastpan2/pan2.
    expect(config['task']).toBeNull()
    expect(config['fps']).toBe(24)
    expect(config['baseSeed']).toBe(1000)
    expect(config['numInferenceSteps']).toBe(8)
    expect(config['guidanceScale']).toBe(1.0)
    expect(config['negativePromptPath']).toBeNull()

    // Reflection Blocker #2: all 13 contiguous integer seconds 8..20 (193..481) so deriveModelFacts succeeds.
    const modelFacts = config['modelFacts'] as ModelFactsConfig
    expect(modelFacts.modelId).toBe('fastpan2')
    expect(modelFacts.frameSizes).toEqual({ '16:9': { '704p': [1248, 704] } })

    const expectedFrames: Record<string, number> = {}
    for (let sec = 8; sec <= 20; sec++) {
      expectedFrames[String(sec)] = 4 * Math.ceil((sec * 24) / 4) + 1
    }
    expect(Object.keys(modelFacts.numFramesByDurationSec)).toHaveLength(13)
    expect(modelFacts.numFramesByDurationSec).toEqual(expectedFrames)
    expect(modelFacts.numFramesByDurationSec['8']).toBe(193)
    expect(modelFacts.numFramesByDurationSec['20']).toBe(481)

    const derived = deriveModelFacts(modelFacts)
    expect(derived.modelId).toBe('fastpan2')
    expect(derived.minDurationSec).toBe(8)
    expect(derived.maxDurationSec).toBe(20)
    expect(derived.maxReferences).toBe(1)
  })

  it('enforces L16 (zero excluded plugins) and L12/L17-L20 single-owner config boundaries in cordis.patch.yml', () => {
    const { rows } = loadBundleManifest()

    // L16: zero canvas, UI, skill, coding-agent, or extra video provider rows.
    const forbiddenSubstrings = [
      'canvas',
      'dv-ui-',
      'ui-',
      'skill',
      'dsh-agent',
      'dsh-tool',
      'dsh-session',
      'dsh-sandbox',
      'asset-pool',
      'inspector',
      'project',
      'comfyui',
      'uniserve',
      'vllm-omni',
      'sglang',
      'openrouter',
      'reactor',
    ]
    for (const row of rows) {
      const combined = `${row.id ?? ''} ${row.name ?? ''}`.toLowerCase()
      for (const forbidden of forbiddenSubstrings) {
        expect(combined).not.toContain(forbidden)
      }
    }

    // L18: pan-render holds zero video model config.
    const panRenderRow = rows.find(row => row.id === 'pan-render')
    expect(panRenderRow?.config).toBeUndefined()

    // L17: pan-keyframe-repair is disabled by default in M2.
    const repairRow = rows.find(row => row.id === 'pan-keyframe-repair')
    expect(repairRow?.disabled).toBe(true)

    // L19: pan-consistency-check defaults to loose mode (never 'task').
    const consistencyRow = rows.find(row => row.id === 'pan-consistency-check')
    expect(consistencyRow?.config).toEqual({ gateMode: 'loose' })

    // L20: pan-kimi-transport separates endpoint from independent imagePacking knob.
    const kimiRow = rows.find(row => row.id === 'pan-kimi-transport')
    const kimiConfig = kimiRow?.config as Record<string, Record<string, unknown>>
    expect(kimiConfig['endpoint']?.['kind']).toBe('comet-gateway')
    const gatewayFileNode = kimiConfig['endpoint']?.['gatewayFile']
    expect(isJsExpr(gatewayFileNode)).toBe(true)
    const gatewayFileExpr = (gatewayFileNode as JsExprNode).__jsExpr
    expect(gatewayFileExpr).toContain('PAN_KIMI_GATEWAY_FILE')
    expect(gatewayFileExpr).toContain('/mnt/weka/shrd/public/teams/comet/prod/gateway.json')
    expect(kimiConfig['imagePacking']?.['mode']).toBe('contact-sheet')

    // L12: default worldsRoot (when PAN_WORLDS_ROOT is unset) stays outside /mnt/weka/home/junda.su.
    const worldStateRow = rows.find(row => row.id === 'pan-world-state')
    const worldsRootNode = worldStateRow?.config?.['worldsRoot']
    expect(isJsExpr(worldsRootNode)).toBe(true)
    const expr = (worldsRootNode as JsExprNode).__jsExpr
    expect(expr).toContain('PAN_WORLDS_ROOT')
    expect(expr).not.toContain('/mnt/weka/home/junda.su')
    expect(expr).toContain('/tmp/')
  })

  it('boots live Cordis root from cordis.patch.yml with exact 11 active services, zero excluded services, and serves /readyz + /tool/world-spec', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'pan-bundle-boot-'))
    const worldsRoot = join(dir, 'worlds')
    const ffmpegPath = process.env['DV_FFMPEG'] || 'ffmpeg'
    const ffprobePath = process.env['DV_FFPROBE'] || 'ffprobe'

    vi.stubEnv('PAN_PORT', '0')
    vi.stubEnv('PAN_WORLDS_ROOT', worldsRoot)
    vi.stubEnv('DV_FFMPEG', ffmpegPath)
    vi.stubEnv('DV_FFPROBE', ffprobePath)
    vi.stubEnv('PAN_ENDPOINT_FILE', '')

    const pluginMap = new Map<string, unknown>([
      ['@deepseek-ai/cordis-plugin-timer', TimerService],
      ['@deepseek-ai/dsh-subprocess-local', LocalSubprocessRuntime],
      ['@deepseek-ai/dsh-host-webserver', WebServer],
      ['@dv/ffmpeg', DvFfmpeg],
      ['@dv/fastvideo-generation-client', DvFastvideoGeneration],
      ['@pan/world-state', PanWorldStateService],
      ['@pan/kimi-transport', PanKimiTransportService],
      ['@pan/prompt-writer', PanPromptWriterService],
      ['@pan/render', PanRenderService],
      ['@pan/keyframe-repair', PanKeyframeRepairService],
      ['@pan/consistency-check', PanConsistencyCheckService],
      ['@pan/server', PanServerService],
    ])

    const ctx = new Context()
    ctx.baseUrl = `${pathToFileURL(dir).href}/`
    const bootErrors: string[] = []
    const origError = ctx.logger.error.bind(ctx.logger)
    ctx.logger.error = ((...args: unknown[]) => {
      bootErrors.push(args.map(a => a instanceof Error ? `${a.name}: ${a.message}` : String(a)).join(' '))
      origError(...(args as [unknown]))
    }) as typeof ctx.logger.error
    try {
      const { rows } = loadBundleManifest()
      writeFileSync(join(dir, 'cordis.yml'), yaml.dump(rows, { schema: entryListSchema }))

      await ctx.plugin(Loader)
      ctx.loader.builtins.include = Include
      ctx.loader.internal = {
        version: 'v2',
        async import(specifier: string) {
          if (!pluginMap.has(specifier)) {
            throw new Error(`Unexpected Loader import: ${specifier}`)
          }
          return pluginMap.get(specifier)
        },
      } as unknown as NonNullable<typeof ctx.loader.internal>
      await ctx.loader.create({
        name: 'cordis:include',
        config: { path: pathToFileURL(join(dir, 'cordis.yml')).href },
      })
      await ctx.loader.await()
      const nonActive = [...ctx.registry.values()]
        .flatMap(runtime => [...runtime.fibers])
        .filter(fiber => fiber.state !== FiberState.ACTIVE)
        .map(fiber => ({ name: fiber.runtime?.name, state: fiber.state }))
      expect(bootErrors).toEqual([])
      expect(nonActive).toEqual([])

      // All 11 active services are mounted and ready.
      expect(ctx.get('timer')).toBeDefined()
      expect(ctx.get('subprocess')).toBeDefined()
      expect(ctx.get('webServer')).toBeDefined()
      expect(ctx.get('dvFfmpeg')).toBeDefined()
      expect(ctx.get('dvFastvideoGeneration')).toBeDefined()
      expect(ctx.get('panWorldState')).toBeDefined()
      expect(ctx.get('panKimiTransport')).toBeDefined()
      expect(ctx.get('panPromptWriter')).toBeDefined()
      expect(ctx.get('panRender')).toBeDefined()
      expect(ctx.get('panConsistencyCheck')).toBeDefined()
      expect(ctx.get('panServer')).toBeDefined()

      // Disabled M2 service is NOT mounted.
      expect(ctx.get('panKeyframeRepair')).toBeUndefined()

      // Zero excluded Dreamverse / coding-agent services exist on ctx.
      const excludedServices = [
        'dvCanvas',
        'dvAssetPool',
        'dvProject',
        'dvInspector',
        'dvModels',
        'dvTimeline',
        'dvShotRender',
        'skills',
        'agent',
        'tools',
        'sessions',
      ]
      const getService = ctx.get.bind(ctx) as (name: string) => unknown
      for (const name of excludedServices) {
        expect(getService(name)).toBeUndefined()
      }

      // Configured M2 defaults took effect through !!js evaluation.
      expect(ctx.panWorldState.worldsRoot).toBe(worldsRoot)
      expect(ctx.panConsistencyCheck.policy.mode).toBe('loose')
      expect(ctx.panKimiTransport.imagePacking.mode).toBe('contact-sheet')
      expect(ctx.dvFastvideoGeneration.facts.modelId).toBe('fastpan2')

      // Live HTTP /readyz and /tool/world-spec endpoints answer cleanly.
      const baseUrl = `http://${ctx.webServer.host}:${ctx.webServer.port}`
      const readyRes = await fetch(`${baseUrl}/readyz`)
      expect(readyRes.status).toBe(200)
      expect(await readyRes.json()).toEqual({ status: 'ready' })

      const specRes = await fetch(`${baseUrl}/tool/world-spec`)
      expect(specRes.status).toBe(200)
      const specBody = (await specRes.json()) as {
        tools: Array<{ function?: { name?: string } }>
        prompt_versions: string[]
      }
      expect(specBody.tools).toHaveLength(4)
      expect(specBody.tools.map(t => t.function?.name)).toEqual([
        'setup_world',
        'render_action',
        'get_world',
        'finish_world',
      ])
      expect(specBody.prompt_versions).toEqual(['w1'])
    } finally {
      await ctx.fiber.dispose()
      vi.unstubAllEnvs()
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('enforces static architectural invariants across packages/pan (L15, L18, L19, L20, L21)', () => {
    const allPanSrcFiles = collectFiles(PAN_ROOT, file => file.includes('/src/') && file.endsWith('.ts'))
    expect(allPanSrcFiles.length).toBeGreaterThanOrEqual(20)

    // L19: Zero 'task' gate mode names or 'Task gate:' strings in packages/pan/consistency-check/src/.
    const consistencyFiles = allPanSrcFiles.filter(file => file.includes('/consistency-check/src/'))
    expect(consistencyFiles.length).toBeGreaterThan(0)
    for (const file of consistencyFiles) {
      const code = stripComments(readFileSync(file, 'utf8'))
      expect(code, `L19 violation in ${file}`).not.toMatch(/['"]task['"]/)
      expect(code, `L19 violation in ${file}`).not.toContain('Task gate:')
    }

    // L20: Zero image-packing / contact-sheet references in packages/pan/kimi-transport/src/endpoint.ts.
    const endpointSrc = readFileSync(resolve(PAN_ROOT, 'kimi-transport/src/endpoint.ts'), 'utf8')
    expect(endpointSrc).not.toMatch(/image-packing|packRequestImages|contact-sheet/i)

    // L21: Zero Python subprocess spawns anywhere in packages/pan/*/src/
    // (streaming ffmpeg pipes in packages/pan/render/src/media.ts are the only allowed child_process use).
    for (const file of allPanSrcFiles) {
      const code = stripComments(readFileSync(file, 'utf8'))
      expect(code, `L21 Python violation in ${file}`).not.toMatch(
        /(?:['"`](?:[^'"`]*\/)?python3?(?:\.exe)?['"`]|\bpython3?\s+|\bpyav\b)/,
      )
      if (!file.endsWith('/render/src/media.ts')) {
        expect(code, `L21 unexpected child_process in ${file}`).not.toContain('child_process')
      }
    }

    // L18: Zero negative prompt assets/helpers anywhere in packages/pan/, and zero video model
    // config keys in packages/pan/render/src/ or packages/pan/server/src/.
    const allPanNonTestFiles = collectFiles(
      PAN_ROOT,
      file => !file.includes('/tests/') && (file.endsWith('.ts') || file.endsWith('.md') || file.endsWith('.json')),
    )
    for (const file of allPanNonTestFiles) {
      expect(file, `L18 negative prompt asset leaked into packages/pan: ${file}`).not.toContain('pan2_negative_prompt')
      if (file.endsWith('.ts')) {
        const code = stripComments(readFileSync(file, 'utf8'))
        expect(code, `L18 violation in ${file}`).not.toMatch(/pan2_negative_prompt|loadNegativeCaption|renderNegativeDuration/)
      }
    }
    const renderAndServerFiles = allPanSrcFiles.filter(
      file => file.includes('/render/src/') || file.includes('/server/src/'),
    )
    for (const file of renderAndServerFiles) {
      const code = stripComments(readFileSync(file, 'utf8'))
      expect(code, `L18 video model config leaked into ${file}`).not.toMatch(
        /\b(?:numInferenceSteps|guidanceScale|negativePromptPath|modelFacts)\b/,
      )
    }

    // L15: Zero excluded agent-under-eval / offline-judge / audit prompts inside packages/pan/.
    const promptFiles = collectFiles(resolve(PAN_ROOT, 'prompt-writer/prompts'), () => true)
    const excludedPrompts = [
      '2-agent-setup.md',
      '8-agent-actor.md',
      'offline-self-review.md',
      'offline-judge.md',
      'offline-judge-checklist.md',
      'offline-consistency-audit.md',
      'offline-transition-audit.md',
    ]
    for (const file of promptFiles) {
      for (const excluded of excludedPrompts) {
        expect(file).not.toContain(excluded)
      }
    }
  })
})
