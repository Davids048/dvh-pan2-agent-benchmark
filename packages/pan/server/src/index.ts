/**
 * `@pan/server`: Cordis service mounting the PAN2 world-model harness HTTP API
 * (`/readyz` and `/tool/*`) on `@deepseek-ai/dsh-host-webserver` and coordinating
 * world setup, action renders, cancellation, and video stitching.
 *
 * @module @pan/server
 */
import { mkdir, rename, rm, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { Service, type Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-host-webserver'
import z from '@deepseek-ai/schemastery'
import type {} from '@pan/consistency-check'
import type {} from '@pan/keyframe-repair'
import type {} from '@pan/kimi-transport'
import type {} from '@pan/prompt-writer'
import type {} from '@pan/render'
import type { WorldState, WorldSummary } from '@pan/world-state'
import { WorldManager } from './orchestrator.ts'
import {
  DEFAULT_MAX_ACTION_CHARS,
  DEFAULT_MAX_WAIT_SECONDS,
  DEFAULT_POLL_INTERVAL_MS,
  registerPanRoutes,
} from './routes.ts'

export * from './orchestrator.ts'
export * from './routes.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** PAN2 world-model harness server service (`/readyz` and `/tool/*`). */
    panServer: PanServerService
  }
}

export interface Config {
  /** Secret header value enabling `GET /tool/worlds/:id?full=1`; when unset/empty, full=1 always returns 403. */
  operatorToken?: string
  /** Optional path to write readiness metadata JSON on boot (e.g. `jobs/<id>/endpoint.json`). */
  endpointFile?: string | null
  /** Maximum wait seconds on `GET /tool/worlds/:id?wait=N` (default 280). */
  maxWaitSeconds?: number
  /** Maximum characters accepted for an action (default 600). */
  maxActionChars?: number
  /** Poll interval in milliseconds for `GET /tool/worlds/:id?wait=N` (default 2000). */
  pollIntervalMs?: number
}

export const Config: z<Config> = z.object({
  operatorToken: z.string().default(''),
  endpointFile: z.union([z.string(), z.const(null)]).default(null),
  maxWaitSeconds: z.natural().min(1).default(DEFAULT_MAX_WAIT_SECONDS),
  maxActionChars: z.natural().min(1).default(DEFAULT_MAX_ACTION_CHARS),
  pollIntervalMs: z.natural().min(1).default(DEFAULT_POLL_INTERVAL_MS),
})

async function writeEndpointMetadataAtomic(endpointFile: string, host: string, port: number): Promise<void> {
  await mkdir(dirname(endpointFile), { recursive: true })
  const tmpPath = `${endpointFile}.${process.pid}.tmp`
  const payload = `${JSON.stringify({ host, port, url: `http://${host}:${port}` }, null, 2)}\n`
  try {
    await writeFile(tmpPath, payload, 'utf8')
    await rename(tmpPath, endpointFile)
  } catch (err) {
    await rm(tmpPath, { force: true }).catch(() => undefined)
    throw err
  }
}

/**
 * Cordis service hosting the PAN2 world-model harness routes and `WorldManager`.
 *
 * `panKeyframeRepair` is deliberately omitted from `static inject` because vendored Cordis treats
 * every entry in `static inject` as required; it is resolved dynamically via `this.ctx.get('panKeyframeRepair')`.
 */
export class PanServerService extends Service {
  static inject = [
    'webServer',
    'panWorldState',
    'panKimiTransport',
    'panPromptWriter',
    'panRender',
    'panConsistencyCheck',
  ]
  static Config = Config

  readonly manager: WorldManager
  private readonly serviceConfig: Config

  constructor(ctx: Context, config: Config = {}) {
    super(ctx, 'panServer')
    this.serviceConfig = config
    this.manager = new WorldManager({
      worldState: ctx.panWorldState,
      kimiTransport: ctx.panKimiTransport,
      promptWriter: ctx.panPromptWriter,
      render: ctx.panRender,
      consistencyCheck: ctx.panConsistencyCheck,
      getKeyframeRepair: () => this.ctx.get('panKeyframeRepair'),
    })
  }

  async [Service.init](): Promise<void> {
    this.ctx.effect(
      () => registerPanRoutes(this.ctx.webServer, {
        manager: this.manager,
        availablePromptVersions: () => this.ctx.panPromptWriter.availableVersions(),
        operatorToken: this.serviceConfig.operatorToken ?? '',
        maxWaitSeconds: this.serviceConfig.maxWaitSeconds ?? DEFAULT_MAX_WAIT_SECONDS,
        maxActionChars: this.serviceConfig.maxActionChars ?? DEFAULT_MAX_ACTION_CHARS,
        pollIntervalMs: this.serviceConfig.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS,
      }),
      'panServer.routes',
    )

    const endpointFile = this.serviceConfig.endpointFile?.trim()
    if (endpointFile) {
      await writeEndpointMetadataAtomic(endpointFile, this.ctx.webServer.host, this.ctx.webServer.port)
    }
  }

  async createWorld(
    description: string,
    imageBytes: Buffer,
    config?: Record<string, unknown> | null,
  ): Promise<string> {
    return await this.manager.create(description, imageBytes, config)
  }

  async listWorlds(): Promise<WorldSummary[]> {
    return await this.manager.list()
  }

  async getWorld(worldId: string): Promise<WorldState | null> {
    return await this.manager.get(worldId)
  }

  startRender(worldId: string, action: string): string {
    return this.manager.render(worldId, action)
  }

  async finishWorld(worldId: string): Promise<string | null> {
    return await this.manager.finish(worldId)
  }

  cancelRender(worldId: string): boolean {
    return this.manager.cancel(worldId)
  }

  async waitForIdle(worldId?: string): Promise<void> {
    await this.manager.waitForIdle(worldId)
  }
}

export default PanServerService
