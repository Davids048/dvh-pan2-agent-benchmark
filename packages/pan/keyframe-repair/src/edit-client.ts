/**
 * HTTP client for the Qwen-Image-Edit service (`GET /health`, `POST /edit`) and
 * `endpoint.json` resolver for `@pan/keyframe-repair`.
 *
 * @module @pan/keyframe-repair/edit-client
 */
import { readFile } from 'node:fs/promises'

/** Default timeout for image-edit inference requests (600 s, matching `image_edit.py`). */
export const DEFAULT_EDIT_TIMEOUT_MS = 600_000
/** Timeout for `/health` liveness probes (10 s, matching `image_edit.py`). */
export const HEALTH_TIMEOUT_MS = 10_000
/** Default denoising steps sent to `POST /edit`. */
export const DEFAULT_EDIT_STEPS = 40
/** Default RNG seed sent to `POST /edit`. */
export const DEFAULT_EDIT_SEED = 0

/** The editing service is unreachable, returned an error, or returned no image. */
export class ImageEditError extends Error {
  override readonly name = 'ImageEditError'
}

export interface ImageEditOptions {
  steps?: number
  seed?: number
  signal?: AbortSignal
}

export interface ImageEditClientOptions {
  timeoutMs?: number
  fetchImpl?: typeof globalThis.fetch
}

/** Minimal editing contract satisfied by `ImageEditClient` and test doubles. */
export interface ImageEditor {
  edit(images: readonly Buffer[], prompt: string, opts?: ImageEditOptions): Promise<Buffer>
}

function combineSignals(timeoutMs: number, signal?: AbortSignal): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs)
  return signal !== undefined ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/**
 * HTTP client for the external image-editing server (`GET /health`, `POST /edit`).
 */
export class ImageEditClient implements ImageEditor {
  readonly baseUrl: string
  readonly timeoutMs: number
  private readonly fetchImpl: typeof globalThis.fetch

  constructor(baseUrl: string, options?: ImageEditClientOptions) {
    this.baseUrl = baseUrl.replace(/\/+$/, '')
    this.timeoutMs = options?.timeoutMs ?? DEFAULT_EDIT_TIMEOUT_MS
    this.fetchImpl = options?.fetchImpl ?? globalThis.fetch
  }

  /**
   * Probe `GET /health` with a 10 s timeout; returns `true` iff the server responds with `{"status": "ok"}`.
   */
  async healthy(signal?: AbortSignal): Promise<boolean> {
    try {
      const response = await this.fetchImpl(`${this.baseUrl}/health`, {
        method: 'GET',
        signal: combineSignals(HEALTH_TIMEOUT_MS, signal),
      })
      if (!response.ok) return false
      const payload: unknown = await response.json()
      return isRecord(payload) && payload.status === 'ok'
    } catch {
      return false
    }
  }

  /**
   * Send `POST /edit` with base64-encoded images and a repair prompt; returns the decoded PNG bytes.
   */
  async edit(images: readonly Buffer[], prompt: string, opts?: ImageEditOptions): Promise<Buffer> {
    const steps = opts?.steps ?? DEFAULT_EDIT_STEPS
    const seed = opts?.seed ?? DEFAULT_EDIT_SEED
    const body = JSON.stringify({
      images: images.map(image => image.toString('base64')),
      prompt,
      steps,
      seed,
    })

    let payload: unknown
    try {
      const response = await this.fetchImpl(`${this.baseUrl}/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body,
        signal: combineSignals(this.timeoutMs, opts?.signal),
      })
      if (!response.ok) {
        const detail = await response.text().catch(() => '')
        const suffix = detail ? `: ${detail.slice(0, 200)}` : ''
        throw new ImageEditError(`Image edit request failed: HTTP ${response.status}${suffix}`)
      }
      payload = await response.json()
    } catch (error) {
      if (error instanceof ImageEditError) throw error
      const reason = error instanceof Error ? error.message : String(error)
      throw new ImageEditError(`Image edit request failed: ${reason}`, { cause: error })
    }

    const imageB64 = isRecord(payload) && typeof payload.image === 'string' ? payload.image : ''
    if (!imageB64) {
      const snippet = JSON.stringify(payload ?? null).slice(0, 200)
      throw new ImageEditError(`The image editor returned no image: ${snippet}`)
    }
    return Buffer.from(imageB64, 'base64')
  }
}

/**
 * Resolve a live `ImageEditClient` from an `endpoint.json` file (`{ "url": "..." }`) or direct `baseUrl`.
 * Returns `null` if neither is configured, the file is missing/unreadable, or `GET /health` fails.
 */
export async function resolveImageEditClient(
  endpointFile?: string | null,
  baseUrl?: string | null,
  fetchImpl?: typeof globalThis.fetch,
  timeoutMs?: number,
): Promise<ImageEditClient | null> {
  let resolvedUrl: string | null = null
  if (endpointFile) {
    try {
      const raw = await readFile(endpointFile, 'utf8')
      const parsed: unknown = JSON.parse(raw)
      if (isRecord(parsed) && typeof parsed.url === 'string' && parsed.url.trim().length > 0) {
        resolvedUrl = parsed.url.trim()
      }
    } catch {
      return null
    }
  } else if (baseUrl && baseUrl.trim().length > 0) {
    resolvedUrl = baseUrl.trim()
  }

  if (!resolvedUrl) return null

  const client = new ImageEditClient(resolvedUrl, {
    ...(timeoutMs === undefined ? {} : { timeoutMs }),
    ...(fetchImpl === undefined ? {} : { fetchImpl }),
  })
  return (await client.healthy()) ? client : null
}
