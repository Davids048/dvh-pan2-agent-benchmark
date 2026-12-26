/**
 * Pure HTTP LLM transport endpoints (`OpenAICompatibleEndpoint` and
 * `CometGatewayEndpoint`).
 *
 * Strictly decoupled from payload/image transformations: this module only
 * handles gateway discovery, authentication, model aliasing, HTTP timeouts,
 * and transient 503 backoff via Node's built-in `node:http` / `node:https`.
 */
import { readFile } from 'node:fs/promises'
import { request as httpRequest } from 'node:http'
import { request as httpsRequest } from 'node:https'
import type {
  ChatCompletionRequest,
  ChatCompletionResponse,
  ChatToolCall,
  CometGatewayEndpointConfig,
  EndpointConfig,
  LlmEndpoint,
  OpenAICompatibleEndpointConfig,
} from './types.ts'

export const DEFAULT_TIMEOUT_MS = 900_000
export const DEFAULT_UNAVAILABLE_RETRY_MS = 180_000
export const DEFAULT_ACCEPTED_ALIASES: readonly string[] = ['moonshotai/Kimi-K3']
export const DEFAULT_ALLOWED_GATEWAY_PREFIXES: readonly string[] = ['http://fs-mbz-', 'https://']

export interface HttpResponseLike {
  ok: boolean
  status: number
  text(): Promise<string>
}

export type FetchLike = (
  input: string | URL,
  init?: {
    method?: string
    headers?: Record<string, string>
    body?: string
    signal?: AbortSignal
  },
) => Promise<HttpResponseLike>

export type SleepFn = (ms: number, signal?: AbortSignal) => Promise<void>

export interface OpenAIEndpointDeps {
  fetchImpl?: FetchLike
}

export interface CometEndpointDeps {
  fetchImpl?: FetchLike
  sleep?: SleepFn
  now?: () => number
  allowedGatewayPrefixes?: readonly string[]
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function toError(reason: unknown): Error {
  return reason instanceof Error ? reason : new Error(String(reason))
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve()
  if (signal?.aborted) return Promise.reject(toError(signal.reason))
  return new Promise((resolve, reject) => {
    const onAbort = (): void => {
      clearTimeout(timer)
      reject(toError(signal?.reason))
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort)
      resolve()
    }, ms)
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

function combineSignals(timeoutMs: number, signal?: AbortSignal): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs)
  return signal !== undefined ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal
}

function nodeHttpPostJson(
  urlStr: string,
  headers: Record<string, string>,
  body: string,
  timeoutMs: number,
  signal: AbortSignal,
): Promise<HttpResponseLike> {
  const parsed = new URL(urlStr)
  const requestFn =
    parsed.protocol === 'https:'
      ? httpsRequest
      : parsed.protocol === 'http:'
        ? httpRequest
        : null
  if (requestFn === null) {
    return Promise.reject(new Error(`Unsupported HTTP protocol: ${parsed.protocol}`))
  }

  const payload = Buffer.from(body, 'utf8')
  const wireHeaders: Record<string, string> = {
    ...headers,
    'Content-Length': String(payload.byteLength),
  }

  return new Promise<HttpResponseLike>((resolve, reject) => {
    let settled = false
    const finishResolve = (value: HttpResponseLike): void => {
      if (settled) return
      settled = true
      resolve(value)
    }
    const finishReject = (err: Error): void => {
      if (settled) return
      settled = true
      reject(err)
    }

    const req = requestFn(
      parsed,
      {
        method: 'POST',
        headers: wireHeaders,
        timeout: timeoutMs,
        signal,
      },
      (res) => {
        const status = res.statusCode ?? 0
        const chunks: Buffer[] = []
        res.on('data', (chunk: Buffer | string) => {
          chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk)
        })
        res.on('end', () => {
          const textBody = Buffer.concat(chunks).toString('utf8')
          finishResolve({
            ok: status >= 200 && status < 300,
            status,
            text: () => Promise.resolve(textBody),
          })
        })
        res.on('error', finishReject)
      },
    )

    req.on('timeout', () => {
      req.destroy(new Error(`HTTP request timed out after ${timeoutMs}ms: ${urlStr}`))
    })
    req.on('error', finishReject)
    req.end(payload)
  })
}

async function postJson(
  url: string,
  headers: Record<string, string>,
  body: string,
  timeoutMs: number,
  signal: AbortSignal | undefined,
  fetchImpl: FetchLike | undefined,
): Promise<HttpResponseLike> {
  const effectiveSignal = combineSignals(timeoutMs, signal)
  if (fetchImpl !== undefined) {
    return await fetchImpl(url, { method: 'POST', headers, body, signal: effectiveSignal })
  }
  return await nodeHttpPostJson(url, headers, body, timeoutMs, effectiveSignal)
}

function serializeRequestPayload(request: ChatCompletionRequest, model: string): string {
  const payload: Record<string, unknown> = {
    model,
    messages: request.messages,
    temperature: request.temperature,
    max_completion_tokens: request.max_completion_tokens,
    chat_template_kwargs: request.chat_template_kwargs,
  }
  if (request.tools !== undefined && request.tools.length > 0) {
    payload.tools = request.tools
  }
  if (request.response_format !== undefined) {
    payload.response_format = request.response_format
  }
  return JSON.stringify(payload)
}

/** Parse an OpenAI-compatible chat completion JSON payload into `ChatCompletionResponse`. */
export function parseOpenAIChatResponse(raw: unknown): ChatCompletionResponse {
  if (!isRecord(raw) || !Array.isArray(raw.choices) || raw.choices.length === 0) {
    throw new Error('Chat completion response missing choices[0]')
  }
  const choice: unknown = raw.choices[0]
  if (!isRecord(choice) || !isRecord(choice.message)) {
    throw new Error('Chat completion response missing choices[0].message')
  }
  const message = choice.message
  const content = typeof message.content === 'string' ? message.content : ''
  const reasoning =
    (typeof message.reasoning_content === 'string' && message.reasoning_content) ||
    (typeof message.reasoning === 'string' && message.reasoning) ||
    ''

  const toolCalls: ChatToolCall[] = []
  if (Array.isArray(message.tool_calls)) {
    for (const call of message.tool_calls) {
      if (!isRecord(call) || !isRecord(call.function)) continue
      toolCalls.push({
        id: typeof call.id === 'string' ? call.id : null,
        name: typeof call.function.name === 'string' ? call.function.name : '',
        arguments: typeof call.function.arguments === 'string' ? call.function.arguments : '',
      })
    }
  }

  const finishReason = typeof choice.finish_reason === 'string' ? choice.finish_reason : null
  const usage = isRecord(raw.usage) ? raw.usage : {}

  return {
    content,
    reasoning,
    tool_calls: toolCalls,
    finish_reason: finishReason,
    usage,
  }
}

/** Direct HTTP endpoint posting to `<baseUrl>/chat/completions`. */
export class OpenAICompatibleEndpoint implements LlmEndpoint {
  readonly model: string
  private readonly url: string
  private readonly apiKey: string
  private readonly timeoutMs: number
  private readonly fetchImpl: FetchLike | undefined

  constructor(config: OpenAICompatibleEndpointConfig, deps: OpenAIEndpointDeps = {}) {
    this.model = config.model
    this.url = `${config.baseUrl.replace(/\/+$/, '')}/chat/completions`
    this.apiKey = config.apiKey && config.apiKey.length > 0 ? config.apiKey : 'EMPTY'
    this.timeoutMs = config.timeoutMs ?? DEFAULT_TIMEOUT_MS
    this.fetchImpl = deps.fetchImpl
  }

  async complete(request: ChatCompletionRequest, signal?: AbortSignal): Promise<ChatCompletionResponse> {
    signal?.throwIfAborted()
    const body = serializeRequestPayload(request, request.model || this.model)
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${this.apiKey}`,
    }
    const response = await postJson(this.url, headers, body, this.timeoutMs, signal, this.fetchImpl)
    const text = await response.text()
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} from ${this.url}: ${text.slice(0, 600)}`)
    }
    let parsed: unknown
    try {
      parsed = JSON.parse(text)
    } catch (err) {
      throw new Error(`Invalid JSON from ${this.url}: ${(err as Error).message}`, { cause: err })
    }
    return parseOpenAIChatResponse(parsed)
  }
}

/**
 * Dynamic Comet gateway endpoint.
 *
 * Reads `gatewayFile` and `apiKeyFile` per call, maps accepted model aliases to
 * `config.model`, and retries HTTP 503 responses containing `serving_set_unavailable`
 * with bounded exponential backoff (`min(30, 5 * 2 ** min(attempt - 1, 3), remaining)` s).
 */
export class CometGatewayEndpoint implements LlmEndpoint {
  readonly model: string
  private readonly gatewayFile: string
  private readonly apiKeyFile: string
  private readonly acceptedModels: ReadonlySet<string>
  private readonly timeoutMs: number
  private readonly unavailableRetryMs: number
  private readonly fetchImpl: FetchLike | undefined
  private readonly sleep: SleepFn
  private readonly now: () => number
  private readonly allowedGatewayPrefixes: readonly string[]

  constructor(config: CometGatewayEndpointConfig, deps: CometEndpointDeps = {}) {
    this.model = config.model
    this.gatewayFile = config.gatewayFile
    this.apiKeyFile = config.apiKeyFile
    const aliases = config.acceptedAliases ?? DEFAULT_ACCEPTED_ALIASES
    this.acceptedModels = new Set([config.model, ...aliases])
    this.timeoutMs = config.timeoutMs ?? DEFAULT_TIMEOUT_MS
    this.unavailableRetryMs = config.unavailableRetryMs ?? DEFAULT_UNAVAILABLE_RETRY_MS
    this.fetchImpl = deps.fetchImpl
    this.sleep = deps.sleep ?? defaultSleep
    this.now = deps.now ?? (() => Date.now())
    this.allowedGatewayPrefixes = deps.allowedGatewayPrefixes ?? DEFAULT_ALLOWED_GATEWAY_PREFIXES
  }

  private async resolveGatewayBaseUrl(): Promise<string> {
    const raw = await readFile(this.gatewayFile, 'utf8')
    const parsed: unknown = JSON.parse(raw)
    if (!isRecord(parsed) || typeof parsed.base_url !== 'string') {
      throw new Error('Unexpected Comet gateway')
    }
    let base = parsed.base_url.replace(/\/+$/, '')
    if (!this.allowedGatewayPrefixes.some(prefix => base.startsWith(prefix))) {
      throw new Error('Unexpected Comet gateway')
    }
    if (base.endsWith('/v1')) {
      base = base.slice(0, -3)
    }
    return base
  }

  async complete(request: ChatCompletionRequest, signal?: AbortSignal): Promise<ChatCompletionResponse> {
    signal?.throwIfAborted()
    if (!this.acceptedModels.has(request.model)) {
      throw new Error(`Gym requires the configured Kimi model (got ${request.model}, expected ${this.model})`)
    }

    const apiKey = (await readFile(this.apiKeyFile, 'utf8')).trim()
    const body = serializeRequestPayload(request, this.model)
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${apiKey}`,
      'Accept-Encoding': 'identity',
    }

    const startedMs = this.now()
    let attempt = 0

    while (true) {
      signal?.throwIfAborted()
      attempt += 1
      const base = await this.resolveGatewayBaseUrl()
      const url = `${base}/v1/chat/completions`
      const response = await postJson(url, headers, body, this.timeoutMs, signal, this.fetchImpl)

      if (response.status === 503) {
        const errorBody = await response.text()
        const retryable = errorBody.includes('serving_set_unavailable')
        const elapsedMs = this.now() - startedMs
        const remainingMs = this.unavailableRetryMs - elapsedMs
        if (retryable && remainingMs > 0) {
          const delaySec = Math.min(30, 5 * (2 ** Math.min(attempt - 1, 3)), remainingMs / 1000)
          await this.sleep(delaySec * 1000, signal)
          continue
        }
        throw new Error(`Comet gateway HTTP 503 from ${url}: ${errorBody.slice(0, 600)}`)
      }

      const text = await response.text()
      if (!response.ok) {
        throw new Error(`Comet gateway HTTP ${response.status} from ${url}: ${text.slice(0, 600)}`)
      }

      let parsed: unknown
      try {
        parsed = JSON.parse(text)
      } catch (err) {
        throw new Error(`Invalid JSON from Comet gateway ${url}: ${(err as Error).message}`, { cause: err })
      }
      return parseOpenAIChatResponse(parsed)
    }
  }
}

/** Instantiate the configured `LlmEndpoint` implementation. */
export function createEndpoint(
  config: EndpointConfig,
  deps: OpenAIEndpointDeps & CometEndpointDeps = {},
): LlmEndpoint {
  if (config.kind === 'comet-gateway') {
    return new CometGatewayEndpoint(config, deps)
  }
  return new OpenAICompatibleEndpoint(config, deps)
}
