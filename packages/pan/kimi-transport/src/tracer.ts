/**
 * JSONL-traced Kimi session and 3-attempt JSON re-ask loop, ported from
 * `kimi_trace.py` and `rollout_director.py::_ask_json`.
 *
 * Traces always record the original pre-packing messages with inline images
 * externalized to `<traceDir>/images/<sha1_16>.jpg`; optional contact-sheet
 * packing runs strictly on the outbound wire request afterwards.
 */
import { createHash } from 'node:crypto'
import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createImageDecoder, packRequestImages } from './image-packing.ts'
import { JSON_RETRY_PROMPT, parseJsonResponse } from './json-parse.ts'
import type {
  AskJsonParams,
  ChatCompletionRequest,
  ChatCompletionResponse,
  ChatMessage,
  ChatTemplateKwargs,
  ImageDecoder,
  ImagePackingConfig,
  KimiChatOptions,
  LlmEndpoint,
  ThinkingLevel,
  TracedKimiSession,
} from './types.ts'

export const DEFAULT_MODEL = 'moonshotai/Kimi-K3'
export const THINKING_LEVELS = ['off', 'low', 'high', 'max'] as const

/** Build an OpenAI text content part. */
export function textPart(text: string): { type: 'text'; text: string } {
  return { type: 'text', text }
}

/**
 * Build an OpenAI `image_url` content part from raw image bytes or a file path
 * as a base64 data URL. Defaults to `image/jpeg` to match `image_part`.
 */
export async function imagePart(
  data: Buffer | string,
  mediaType = 'image/jpeg',
): Promise<{ type: 'image_url'; image_url: { url: string } }> {
  const raw = typeof data === 'string' ? await readFile(data) : data
  return {
    type: 'image_url',
    image_url: { url: `data:${mediaType};base64,${raw.toString('base64')}` },
  }
}

/** Build Kimi K3's `chat_template_kwargs` switch for a thinking level. */
export function chatTemplateKwargs(thinking: string): ChatTemplateKwargs {
  if (thinking === 'off') {
    return { thinking: false }
  }
  if (thinking === 'low' || thinking === 'high' || thinking === 'max') {
    return { thinking: true, thinking_effort: thinking }
  }
  throw new Error(`thinking must be one of ${THINKING_LEVELS.join(', ')}, got ${JSON.stringify(thinking)}`)
}

/** Read all JSONL trace records written by `TracedKimiClient`. */
export async function readTrace(tracePath: string): Promise<Array<Record<string, unknown>>> {
  const text = await readFile(tracePath, 'utf8')
  const records: Array<Record<string, unknown>> = []
  for (const line of text.split(/\r?\n/)) {
    if (line.trim().length > 0) {
      records.push(JSON.parse(line) as Record<string, unknown>)
    }
  }
  return records
}

export interface TracedKimiOptions {
  role: string
  traceDir: string
  endpoint: LlmEndpoint
  defaultThinking?: ThinkingLevel
  temperature?: number
  maxTokens?: number
  model?: string
  imagePacking?: ImagePackingConfig
  decodeImage?: ImageDecoder
}

/**
 * Traced Kimi chat session recording every call to `<traceDir>/<role>.jsonl`.
 */
export class TracedKimiClient implements TracedKimiSession {
  readonly role: string
  readonly model: string
  readonly traceDir: string
  readonly tracePath: string
  readonly imageDir: string
  readonly defaultThinking: ThinkingLevel
  readonly temperature: number
  readonly maxTokens: number

  private readonly endpoint: LlmEndpoint
  private readonly imagePacking: ImagePackingConfig
  private readonly decodeImage: ImageDecoder
  private seq = 0
  private writeQueue: Promise<void> = Promise.resolve()

  constructor(options: TracedKimiOptions) {
    const thinking = options.defaultThinking ?? 'low'
    chatTemplateKwargs(thinking)
    this.role = options.role
    this.model = options.model ?? options.endpoint.model
    this.traceDir = options.traceDir
    this.tracePath = join(options.traceDir, `${options.role}.jsonl`)
    this.imageDir = join(options.traceDir, 'images')
    this.defaultThinking = thinking
    this.temperature = options.temperature ?? 0.6
    this.maxTokens = options.maxTokens ?? 8192
    this.endpoint = options.endpoint
    this.imagePacking = options.imagePacking ?? { mode: 'native' }
    this.decodeImage = options.decodeImage ?? createImageDecoder()
  }

  private async externalizeImages(messages: readonly ChatMessage[]): Promise<unknown[]> {
    await mkdir(this.imageDir, { recursive: true })
    const stored: unknown[] = []

    for (const message of messages) {
      if (!Array.isArray(message.content)) {
        stored.push({ role: message.role, content: message.content })
        continue
      }
      const parts: unknown[] = []
      for (const part of message.content) {
        if (part.type !== 'image_url') {
          parts.push({ ...part })
          continue
        }
        const url = part.image_url.url
        const commaIdx = url.indexOf(',')
        const header = commaIdx >= 0 ? url.slice(0, commaIdx) : url
        const payload = commaIdx >= 0 ? url.slice(commaIdx + 1) : ''
        if (!header.startsWith('data:') || !payload) {
          parts.push({ type: 'image_ref', url })
          continue
        }
        const raw = Buffer.from(payload, 'base64')
        const name = `${createHash('sha1').update(raw).digest('hex').slice(0, 16)}.jpg`
        const imagePath = join(this.imageDir, name)
        try {
          await writeFile(imagePath, raw, { flag: 'wx' })
        } catch (err) {
          if ((err as NodeJS.ErrnoException).code !== 'EEXIST') throw err
        }
        parts.push({ type: 'image_ref', file: `images/${name}`, bytes: raw.length })
      }
      stored.push({ role: message.role, content: parts })
    }

    return stored
  }

  private appendRecord(record: Record<string, unknown>): Promise<void> {
    const line = `${JSON.stringify(record)}\n`
    this.writeQueue = this.writeQueue
      .catch(() => {})
      .then(async () => {
        await mkdir(this.traceDir, { recursive: true })
        await appendFile(this.tracePath, line, 'utf8')
      })
    return this.writeQueue
  }

  async chat(
    messages: ChatMessage[],
    options: KimiChatOptions,
  ): Promise<ChatCompletionResponse & { seq: number }> {
    const seq = ++this.seq
    const thinking = options.thinking ?? this.defaultThinking
    const kwargs = chatTemplateKwargs(thinking)
    const temperature = options.temperature ?? this.temperature
    const maxTokens = options.maxTokens ?? this.maxTokens
    const jsonMode = options.jsonMode ?? false

    const rawRequest: ChatCompletionRequest = {
      model: this.model,
      messages,
      temperature,
      max_completion_tokens: maxTokens,
      chat_template_kwargs: kwargs,
    }
    if (options.tools !== undefined && options.tools.length > 0) {
      rawRequest.tools = options.tools
    }
    if (jsonMode) {
      rawRequest.response_format = { type: 'json_object' }
    }

    const record: Record<string, unknown> = {
      ts: new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
      role: this.role,
      kind: options.kind,
      seq,
      meta: options.meta ?? {},
      request: {
        model: this.model,
        temperature,
        max_completion_tokens: maxTokens,
        chat_template_kwargs: kwargs,
        json_mode: jsonMode,
        tools: options.tools ?? [],
        messages: await this.externalizeImages(messages),
      },
    }

    const startedMs = performance.now()
    try {
      const { request: outbound } = await packRequestImages(rawRequest, this.imagePacking, this.decodeImage)
      const response = await this.endpoint.complete(outbound, options.signal)
      const result: ChatCompletionResponse & { seq: number } = { ...response, seq }
      record.response = {
        content: result.content,
        reasoning: result.reasoning,
        tool_calls: result.tool_calls,
        finish_reason: result.finish_reason,
      }
      record.usage = result.usage
      record.latency_s = Math.round(((performance.now() - startedMs) / 1000) * 100) / 100
      await this.appendRecord(record)
      return result
    } catch (err) {
      record.latency_s = Math.round(((performance.now() - startedMs) / 1000) * 100) / 100
      const name = err instanceof Error ? err.name : typeof err
      const message = err instanceof Error ? err.message : String(err)
      record.error = `${name}: ${message.slice(0, 600)}`
      await this.appendRecord(record)
      throw err
    }
  }

  async askJson(params: AskJsonParams): Promise<Record<string, unknown>> {
    let messages: ChatMessage[] = [
      { role: 'system', content: params.system },
      { role: 'user', content: params.parts },
      ...(params.history ?? []),
    ]
    let lastError = ''

    for (let parseAttempt = 0; parseAttempt < 3; parseAttempt++) {
      const chatOptions: KimiChatOptions = {
        kind: params.kind,
        meta: { ...params.meta, parse_attempt: parseAttempt },
      }
      if (params.thinking !== undefined) chatOptions.thinking = params.thinking
      if (params.signal !== undefined) chatOptions.signal = params.signal

      const result = await this.chat(messages, chatOptions)
      try {
        return parseJsonResponse(result.content)
      } catch (err) {
        lastError = err instanceof Error ? err.message : String(err)
        messages = [
          ...messages,
          { role: 'assistant', content: result.content || '(empty)' },
          { role: 'user', content: JSON_RETRY_PROMPT },
        ]
      }
    }

    throw new Error(`Kimi returned no usable JSON for ${params.kind}: ${lastError}`)
  }
}
