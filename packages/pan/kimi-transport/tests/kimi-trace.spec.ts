/**
 * Port of `dreamverse/tests/test_kimi_trace.py` plus pre-packing trace verification.
 */
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import {
  chatTemplateKwargs,
  encodeRgbPng,
  imagePart,
  readTrace,
  textPart,
  TracedKimiClient,
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type LlmEndpoint,
} from '../src/index.ts'

class MockEndpoint implements LlmEndpoint {
  readonly model = 'moonshotai/Kimi-K3'
  readonly calls: ChatCompletionRequest[] = []
  private readonly response: ChatCompletionResponse
  private readonly error: Error | null

  constructor(options: { response?: Partial<ChatCompletionResponse>; error?: Error } = {}) {
    this.response = {
      content: options.response?.content ?? 'ok',
      reasoning: options.response?.reasoning ?? 'thought',
      tool_calls: options.response?.tool_calls ?? [],
      finish_reason: options.response?.finish_reason ?? 'stop',
      usage: options.response?.usage ?? { prompt_tokens: 10, completion_tokens: 3, total_tokens: 13 },
    }
    this.error = options.error ?? null
  }

  async complete(request: ChatCompletionRequest): Promise<ChatCompletionResponse> {
    this.calls.push(structuredClone(request))
    if (this.error !== null) throw this.error
    return structuredClone(this.response)
  }
}

const tempDirs: string[] = []

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-kimi-trace-test-'))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    await rm(dir, { recursive: true, force: true })
  }
})

describe('TracedKimiClient (ported from test_kimi_trace.py)', () => {
  it('traces a call with request, response, usage, and latency', async () => {
    const tmp = await makeTempDir()
    const traceDir = join(tmp, 'traces')
    const endpoint = new MockEndpoint()
    const kimi = new TracedKimiClient({ role: 'director', traceDir, endpoint })

    const result = await kimi.chat([{ role: 'user', content: 'hi' }], {
      kind: 'plan',
      meta: { segment: 1 },
    })

    expect(result.content).toBe('ok')
    expect(result.reasoning).toBe('thought')
    expect(result.usage.total_tokens).toBe(13)
    expect(result.seq).toBe(1)

    const records = await readTrace(join(traceDir, 'director.jsonl'))
    expect(records).toHaveLength(1)
    const record = records[0]!
    expect(record.role).toBe('director')
    expect(record.kind).toBe('plan')
    expect(record.meta).toEqual({ segment: 1 })
    expect((record.request as Record<string, unknown>).messages).toEqual([{ role: 'user', content: 'hi' }])
    expect((record.response as Record<string, unknown>).content).toBe('ok')
    expect((record.response as Record<string, unknown>).reasoning).toBe('thought')
    expect((record.usage as Record<string, unknown>).prompt_tokens).toBe(10)
    expect(record.latency_s as number).toBeGreaterThanOrEqual(0)
  })

  it('saves inline images beside the trace and replaces them with image_ref', async () => {
    const tmp = await makeTempDir()
    const traceDir = join(tmp, 'traces')
    const endpoint = new MockEndpoint()
    const kimi = new TracedKimiClient({ role: 'director', traceDir, endpoint })
    const jpeg = Buffer.from('\xff\xd8fake-jpeg-bytes', 'latin1')
    const messages = [{ role: 'user' as const, content: [textPart('look'), await imagePart(jpeg)] }]

    await kimi.chat(messages, { kind: 'examine' })

    const [record] = await readTrace(join(traceDir, 'director.jsonl'))
    const reqMessages = (record!.request as { messages: Array<{ content: Array<Record<string, unknown>> }> }).messages
    const ref = reqMessages[0]!.content[1]!
    expect(ref.type).toBe('image_ref')
    expect(ref.bytes).toBe(jpeg.length)
    const saved = await readFile(join(traceDir, ref.file as string))
    expect(saved.equals(jpeg)).toBe(true)

    // The live request still carried the real base64 data URL.
    const sentParts = endpoint.calls[0]!.messages[0]!.content
    expect(Array.isArray(sentParts)).toBe(true)
    const imgPart = (sentParts as Array<{ type: string; image_url?: { url: string } }>)[1]!
    expect(imgPart.image_url?.url).toBe(`data:image/jpeg;base64,${jpeg.toString('base64')}`)
  })

  it('forwards thinking level, tools, and json_mode to the endpoint and trace', async () => {
    const tmp = await makeTempDir()
    const traceDir = join(tmp, 'traces')
    const endpoint = new MockEndpoint()
    const kimi = new TracedKimiClient({ role: 'director', traceDir, endpoint, defaultThinking: 'high' })
    const tools = [{ type: 'function', function: { name: 't', parameters: { type: 'object' } } }]

    await kimi.chat([{ role: 'user', content: 'x' }], { kind: 'turn', tools })
    await kimi.chat([{ role: 'user', content: 'x' }], { kind: 'turn', thinking: 'off', jsonMode: true })

    expect(endpoint.calls).toHaveLength(2)
    const [first, second] = endpoint.calls
    expect(first!.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'high' })
    expect(first!.tools).toEqual(tools)
    expect(second!.chat_template_kwargs).toEqual({ thinking: false })
    expect(second!.response_format).toEqual({ type: 'json_object' })

    const records = await readTrace(join(traceDir, 'director.jsonl'))
    expect((records[0]!.request as Record<string, unknown>).tools).toEqual(tools)
    expect((records[1]!.request as Record<string, unknown>).chat_template_kwargs).toEqual({ thinking: false })
    expect(records.map(r => r.seq)).toEqual([1, 2])
  })

  it('returns and traces tool_calls', async () => {
    const tmp = await makeTempDir()
    const traceDir = join(tmp, 'traces')
    const toolCalls = [{ id: 'c1', name: 'start_video_rollout', arguments: '{"plan": "p"}' }]
    const endpoint = new MockEndpoint({ response: { content: '', tool_calls: toolCalls } })
    const kimi = new TracedKimiClient({ role: 'director', traceDir, endpoint })

    const result = await kimi.chat([{ role: 'user', content: 'go' }], { kind: 'turn' })

    expect(result.tool_calls).toEqual(toolCalls)
    const [record] = await readTrace(join(traceDir, 'director.jsonl'))
    const respCalls = (record!.response as { tool_calls: Array<{ name: string }> }).tool_calls
    expect(respCalls[0]!.name).toBe('start_video_rollout')
  })

  it('traces and re-throws a failed call without a response field', async () => {
    const tmp = await makeTempDir()
    const traceDir = join(tmp, 'traces')
    const endpoint = new MockEndpoint({ error: new Error('connection refused') })
    const kimi = new TracedKimiClient({ role: 'director', traceDir, endpoint })

    await expect(kimi.chat([{ role: 'user', content: 'x' }], { kind: 'plan' })).rejects.toThrow('connection refused')

    const [record] = await readTrace(join(traceDir, 'director.jsonl'))
    expect(String(record!.error)).toContain('connection refused')
    expect('response' in record!).toBe(false)
  })

  it('validates thinking levels', () => {
    expect(chatTemplateKwargs('off')).toEqual({ thinking: false })
    expect(chatTemplateKwargs('max')).toEqual({ thinking: true, thinking_effort: 'max' })
    expect(() => chatTemplateKwargs('extreme')).toThrow(/thinking/)
  })

  it('records pre-packing messages in JSONL trace while dispatching contact-sheet packed request', async () => {
    const tmp = await makeTempDir()
    const traceDir = join(tmp, 'traces')
    const endpoint = new MockEndpoint()
    const kimi = new TracedKimiClient({
      role: 'director',
      traceDir,
      endpoint,
      imagePacking: { mode: 'contact-sheet' },
    })

    const png1 = encodeRgbPng(8, 8, new Uint8Array(8 * 8 * 3).fill(10))
    const png2 = encodeRgbPng(8, 8, new Uint8Array(8 * 8 * 3).fill(200))
    await kimi.chat(
      [{ role: 'user', content: [textPart('compare'), await imagePart(png1), await imagePart(png2)] }],
      { kind: 'examine' },
    )

    // Trace holds the two original pre-packing image_refs.
    const [record] = await readTrace(join(traceDir, 'director.jsonl'))
    const tracedParts = (record!.request as { messages: Array<{ content: Array<Record<string, unknown>> }> }).messages[0]!.content
    expect(tracedParts.filter(p => p.type === 'image_ref')).toHaveLength(2)

    // Outbound wire request carries exactly one contact-sheet PNG image_url.
    const sentParts = endpoint.calls[0]!.messages[0]!.content as Array<{ type: string; image_url?: { url: string } }>
    const sentImages = sentParts.filter(p => p.type === 'image_url')
    expect(sentImages).toHaveLength(1)
    expect(sentImages[0]!.image_url!.url.startsWith('data:image/png;base64,')).toBe(true)
  })
})
