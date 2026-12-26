/**
 * HTTP route handlers for `/readyz` and `/tool/*`, registered on `@deepseek-ai/dsh-host-webserver`.
 *
 * Preserves exact status codes, JSON shapes (`detail` on errors), constant-time `x-operator-token`
 * authentication for `full=1`, long-polling semantics on `GET /tool/worlds/:id?wait=N`, and
 * public-only path-traversal-safe file streaming from `routes/world_tool.py`.
 *
 * @module @pan/server/routes
 */
import { timingSafeEqual } from 'node:crypto'
import { createReadStream } from 'node:fs'
import { stat } from 'node:fs/promises'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { extname, isAbsolute, relative, resolve, sep } from 'node:path'
import type { WebServer } from '@deepseek-ai/dsh-host-webserver'
import {
  agentView,
  intentIn,
  intentMessage,
  placeIn,
  placeMessage,
  publicFiles,
  WORLD_TOOL_SPECS,
  type WorldState,
} from '@pan/world-state'
import { DirectorError, UnknownWorldError, type WorldManager } from './orchestrator.ts'

export const DEFAULT_MAX_WAIT_SECONDS = 280
export const DEFAULT_MAX_ACTION_CHARS = 600
export const DEFAULT_POLL_INTERVAL_MS = 2000
const MAX_REQUEST_BODY_BYTES = 50 * 1024 * 1024

const TERMINAL_RENDER_STATUSES = new Set<string>(['done', 'failed', 'cancelled'])

export interface PanRouteOptions {
  readonly manager: WorldManager
  readonly availablePromptVersions: () => string[]
  readonly operatorToken: string
  readonly maxWaitSeconds: number
  readonly maxActionChars: number
  readonly pollIntervalMs: number
}

/** Whether the world is still setting up or rendering (the only states worth long-polling). */
export function inProgress(state: WorldState): boolean {
  if (state.status === 'queued' || state.status === 'setting_up' || state.status === 'rendering') {
    return true
  }
  return state.renders.some(render => !TERMINAL_RENDER_STATUSES.has(render.status))
}

/** Snapshot signature used by `GET /tool/worlds/:id?wait=N` to detect meaningful progress. */
export function waitSignature(state: WorldState): string {
  const top = state.status === 'rendering' ? 'busy' : state.status
  const clips = state.renders.map(render =>
    TERMINAL_RENDER_STATUSES.has(render.status) ? render.status : 'active',
  )
  return JSON.stringify([top, clips])
}

/** Constant-time check for `x-operator-token` against the configured secret. */
export function isOperator(req: IncomingMessage, token: string): boolean {
  if (!token) return false
  const header = req.headers['x-operator-token']
  const provided = Array.isArray(header) ? (header[0] ?? '') : (header ?? '')
  const a = Buffer.from(provided, 'utf8')
  const b = Buffer.from(token, 'utf8')
  if (a.length !== b.length) return false
  return timingSafeEqual(a, b)
}

/** Strict RFC-4648 base64 decoder matching Python `base64.b64decode(s, validate=True)`. */
export function decodeBase64Strict(raw: string): Buffer | null {
  if (raw.length === 0) return Buffer.alloc(0)
  if (raw.length % 4 !== 0) return null
  if (!/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(raw)) {
    return null
  }
  return Buffer.from(raw, 'base64')
}

function sendJson(res: ServerResponse, statusCode: number, body: unknown): void {
  const payload = JSON.stringify(body)
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
  })
  res.end(payload)
}

function sendDetail(res: ServerResponse, statusCode: number, detail: string): void {
  sendJson(res, statusCode, { detail })
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function parseIntQuery(raw: string | null, fallback: number): number | null {
  if (raw === null || raw === '') return fallback
  if (!/^-?\d+$/.test(raw.trim())) return null
  const value = Number.parseInt(raw.trim(), 10)
  return Number.isSafeInteger(value) ? value : null
}

function contentTypeFor(filePath: string): string {
  switch (extname(filePath).toLowerCase()) {
    case '.mp4':
      return 'video/mp4'
    case '.png':
      return 'image/png'
    case '.jpg':
    case '.jpeg':
      return 'image/jpeg'
    default:
      return 'application/octet-stream'
  }
}

function isWithinDirectory(rootDir: string, targetPath: string): boolean {
  const rel = relative(resolve(rootDir), resolve(targetPath))
  return rel.length > 0 && !rel.startsWith('..') && !isAbsolute(rel) && !rel.startsWith(sep)
}

function decodePathSegment(segment: string): string | null {
  try {
    const decoded = decodeURIComponent(segment)
    if (decoded.includes('\0')) return null
    return decoded
  } catch {
    return null
  }
}

async function readJsonBody(req: IncomingMessage): Promise<{ ok: true; value: unknown } | { ok: false; status: number; detail: string }> {
  const chunks: Buffer[] = []
  let totalBytes = 0
  try {
    for await (const chunk of req) {
      const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : (chunk as Buffer)
      totalBytes += buf.length
      if (totalBytes > MAX_REQUEST_BODY_BYTES) {
        return { ok: false, status: 413, detail: 'request body too large' }
      }
      chunks.push(buf)
    }
  } catch {
    return { ok: false, status: 400, detail: 'failed to read request body' }
  }
  const text = Buffer.concat(chunks).toString('utf8')
  try {
    return { ok: true, value: JSON.parse(text) as unknown }
  } catch {
    return { ok: false, status: 422, detail: 'request body must be valid JSON' }
  }
}

function isClientGone(res: ServerResponse): boolean {
  return res.destroyed || res.closed || res.writableEnded
}

function sleepAbortable(ms: number, res: ServerResponse): Promise<void> {
  if (ms <= 0 || isClientGone(res)) return Promise.resolve()
  return new Promise<void>((resolveSleep) => {
    const onClose = (): void => {
      clearTimeout(timer)
      resolveSleep()
    }
    const timer = setTimeout(() => {
      res.off('close', onClose)
      resolveSleep()
    }, ms)
    res.once('close', onClose)
  })
}

async function handleCreateWorld(req: IncomingMessage, res: ServerResponse, options: PanRouteOptions): Promise<void> {
  const parsed = await readJsonBody(req)
  if (!parsed.ok) {
    sendDetail(res, parsed.status, parsed.detail)
    return
  }
  if (!isPlainObject(parsed.value)) {
    sendDetail(res, 422, 'request body must be a JSON object')
    return
  }

  const description = parsed.value['description']
  const imageB64 = parsed.value['initial_image_base64']
  const rawConfig = parsed.value['config']

  if (typeof description !== 'string') {
    sendDetail(res, 422, 'description must be a string')
    return
  }
  if (typeof imageB64 !== 'string') {
    sendDetail(res, 422, 'initial_image_base64 must be a string')
    return
  }
  if (rawConfig !== undefined && rawConfig !== null && !isPlainObject(rawConfig)) {
    sendDetail(res, 422, 'config must be an object or null')
    return
  }

  if (!description.trim()) {
    sendDetail(res, 422, 'description must not be empty')
    return
  }
  const phrase = placeIn(description)
  if (phrase !== null) {
    sendDetail(res, 422, placeMessage(phrase))
    return
  }

  const imageBytes = decodeBase64Strict(imageB64)
  if (imageBytes === null) {
    sendDetail(res, 422, 'initial_image_base64 is not valid base64')
    return
  }
  if (imageBytes.length === 0) {
    sendDetail(res, 422, 'initial_image_base64 is empty')
    return
  }

  try {
    const worldId = await options.manager.create(
      description.trim(),
      imageBytes,
      rawConfig ?? null,
    )
    sendJson(res, 202, { world_id: worldId, status: 'setting_up' })
  } catch (err) {
    sendDetail(res, 422, err instanceof Error ? err.message : String(err))
  }
}

async function handleGetWorld(
  req: IncomingMessage,
  res: ServerResponse,
  url: URL,
  worldId: string,
  options: PanRouteOptions,
): Promise<void> {
  const wait = parseIntQuery(url.searchParams.get('wait'), 0)
  const full = parseIntQuery(url.searchParams.get('full'), 0)
  if (wait === null || full === null) {
    sendDetail(res, 422, 'wait and full query parameters must be integers')
    return
  }
  if (full !== 0 && !isOperator(req, options.operatorToken)) {
    sendDetail(res, 403, 'the full state is for operators')
    return
  }

  let state = await options.manager.get(worldId)
  if (state === null) {
    sendDetail(res, 404, 'unknown world')
    return
  }

  const clampedWaitSec = Math.max(0, Math.min(wait, options.maxWaitSeconds))
  const deadline = Date.now() + clampedWaitSec * 1000
  const before = waitSignature(state)

  while (inProgress(state) && waitSignature(state) === before && !isClientGone(res)) {
    const remainingMs = deadline - Date.now()
    if (remainingMs <= 0) break
    await sleepAbortable(Math.min(options.pollIntervalMs, remainingMs), res)
    if (isClientGone(res)) return
    state = (await options.manager.get(worldId)) ?? state
  }

  if (isClientGone(res)) return
  sendJson(res, 200, full !== 0 ? state : agentView(state))
}

async function handleRenderAction(
  req: IncomingMessage,
  res: ServerResponse,
  worldId: string,
  options: PanRouteOptions,
): Promise<void> {
  if ((await options.manager.get(worldId)) === null) {
    sendDetail(res, 404, 'unknown world')
    return
  }

  const parsed = await readJsonBody(req)
  if (!parsed.ok) {
    sendDetail(res, parsed.status, parsed.detail)
    return
  }
  if (!isPlainObject(parsed.value) || typeof parsed.value['action'] !== 'string') {
    sendDetail(res, 422, 'action must be a string')
    return
  }

  const action = parsed.value['action'].trim().split(/\s+/).filter(Boolean).join(' ')
  if (!action) {
    sendDetail(res, 422, 'action must not be empty')
    return
  }
  if (action.length > options.maxActionChars) {
    sendDetail(res, 422, `action must be at most ${options.maxActionChars} characters`)
    return
  }
  const phrase = intentIn(action)
  if (phrase !== null) {
    sendDetail(res, 422, intentMessage(phrase))
    return
  }

  try {
    const renderId = options.manager.render(worldId, action)
    sendJson(res, 202, { world_id: worldId, render_id: renderId, status: 'queued' })
  } catch (err) {
    if (err instanceof DirectorError) {
      sendDetail(res, 409, err.message)
      return
    }
    if (err instanceof UnknownWorldError) {
      sendDetail(res, 404, 'unknown world')
      return
    }
    throw err
  }
}

async function handleFinishWorld(
  res: ServerResponse,
  worldId: string,
  options: PanRouteOptions,
): Promise<void> {
  if ((await options.manager.get(worldId)) === null) {
    sendDetail(res, 404, 'unknown world')
    return
  }
  try {
    const finalVideo = await options.manager.finish(worldId)
    if (finalVideo === null) {
      sendDetail(res, 409, 'no clip has been made yet')
      return
    }
    sendJson(res, 200, { world_id: worldId, final_video: finalVideo })
  } catch (err) {
    if (err instanceof DirectorError) {
      sendDetail(res, 409, err.message)
      return
    }
    if (err instanceof UnknownWorldError) {
      sendDetail(res, 404, 'unknown world')
      return
    }
    throw err
  }
}

async function handleCancelWorld(
  res: ServerResponse,
  worldId: string,
  options: PanRouteOptions,
): Promise<void> {
  if ((await options.manager.get(worldId)) === null) {
    sendDetail(res, 404, 'unknown world')
    return
  }
  sendJson(res, 200, { world_id: worldId, cancelling: options.manager.cancel(worldId) })
}

async function handleWorldFile(
  res: ServerResponse,
  worldId: string,
  encodedSubpath: string,
  options: PanRouteOptions,
): Promise<void> {
  const state = await options.manager.get(worldId)
  if (state === null) {
    sendDetail(res, 404, 'unknown world')
    return
  }

  const decodedSubpath = decodePathSegment(encodedSubpath)
  if (decodedSubpath === null || !publicFiles(state).has(decodedSubpath)) {
    sendDetail(res, 404, 'no such file')
    return
  }

  const worldRoot = resolve(options.manager.worldsRoot, worldId)
  const targetPath = resolve(worldRoot, decodedSubpath)
  if (!isWithinDirectory(worldRoot, targetPath)) {
    sendDetail(res, 404, 'no such file')
    return
  }

  let fileStat
  try {
    fileStat = await stat(targetPath)
  } catch {
    sendDetail(res, 404, 'no such file')
    return
  }
  if (!fileStat.isFile()) {
    sendDetail(res, 404, 'no such file')
    return
  }

  res.writeHead(200, {
    'content-type': contentTypeFor(targetPath),
    'content-length': fileStat.size,
  })

  await new Promise<void>((resolveStream, rejectStream) => {
    const stream = createReadStream(targetPath)
    stream.on('error', (err) => {
      if (!res.headersSent) {
        sendDetail(res, 500, 'failed to read file')
      } else {
        res.destroy(err)
      }
      rejectStream(err)
    })
    res.on('close', () => {
      stream.destroy()
      resolveStream()
    })
    res.on('finish', () => {
      resolveStream()
    })
    stream.pipe(res)
  })
}

async function dispatchToolRoute(
  req: IncomingMessage,
  res: ServerResponse,
  options: PanRouteOptions,
): Promise<void> {
  const method = (req.method ?? 'GET').toUpperCase()
  const url = new URL(req.url ?? '/', 'http://localhost')
  const pathname = url.pathname

  if (pathname === '/tool/world-spec') {
    if (method !== 'GET') {
      sendDetail(res, 405, 'Method Not Allowed')
      return
    }
    sendJson(res, 200, {
      tools: WORLD_TOOL_SPECS,
      prompt_versions: options.availablePromptVersions(),
    })
    return
  }

  if (pathname === '/tool/worlds') {
    if (method === 'GET') {
      sendJson(res, 200, { worlds: await options.manager.list() })
      return
    }
    if (method === 'POST') {
      await handleCreateWorld(req, res, options)
      return
    }
    sendDetail(res, 405, 'Method Not Allowed')
    return
  }

  const worldsPrefix = '/tool/worlds/'
  if (!pathname.startsWith(worldsPrefix)) {
    sendDetail(res, 404, 'Not Found')
    return
  }

  const tail = pathname.slice(worldsPrefix.length)
  if (!tail) {
    sendDetail(res, 404, 'Not Found')
    return
  }

  const firstSlash = tail.indexOf('/')
  if (firstSlash === -1) {
    const worldId = decodePathSegment(tail)
    if (worldId === null) {
      sendDetail(res, 400, 'invalid world_id')
      return
    }
    if (method !== 'GET') {
      sendDetail(res, 405, 'Method Not Allowed')
      return
    }
    await handleGetWorld(req, res, url, worldId, options)
    return
  }

  const worldId = decodePathSegment(tail.slice(0, firstSlash))
  if (worldId === null) {
    sendDetail(res, 400, 'invalid world_id')
    return
  }
  const rest = tail.slice(firstSlash + 1)

  if (rest === 'renders') {
    if (method !== 'POST') {
      sendDetail(res, 405, 'Method Not Allowed')
      return
    }
    await handleRenderAction(req, res, worldId, options)
    return
  }

  if (rest === 'finish') {
    if (method !== 'POST') {
      sendDetail(res, 405, 'Method Not Allowed')
      return
    }
    await handleFinishWorld(res, worldId, options)
    return
  }

  if (rest === 'cancel') {
    if (method !== 'POST') {
      sendDetail(res, 405, 'Method Not Allowed')
      return
    }
    await handleCancelWorld(res, worldId, options)
    return
  }

  if (rest.startsWith('files/')) {
    if (method !== 'GET') {
      sendDetail(res, 405, 'Method Not Allowed')
      return
    }
    const encodedSubpath = rest.slice('files/'.length)
    await handleWorldFile(res, worldId, encodedSubpath, options)
    return
  }

  sendDetail(res, 404, 'Not Found')
}

/**
 * Register `/readyz` and `/tool/*` on `webServer` and return a single disposer removing both.
 */
export function registerPanRoutes(webServer: WebServer, options: PanRouteOptions): () => void {
  const disposeReadyz = webServer.register({
    kind: 'exact',
    path: '/readyz',
    handler: (req, res) => {
      if ((req.method ?? 'GET').toUpperCase() !== 'GET') {
        sendDetail(res, 405, 'Method Not Allowed')
        return
      }
      sendJson(res, 200, { status: 'ready' })
    },
  })

  const disposeTool = webServer.register({
    kind: 'prefix',
    path: '/tool',
    handler: async (req, res) => {
      await dispatchToolRoute(req, res, options)
    },
  })

  return () => {
    disposeReadyz()
    disposeTool()
  }
}
