/**
 * Unit tests for decoupled HTTP endpoints (`OpenAICompatibleEndpoint`,
 * `CometGatewayEndpoint`), JSON extraction (`parseJsonResponse`), 3-try
 * `askJson` re-ask loop, and `PanKimiTransportService` Cordis lifecycle.
 */
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { afterEach, describe, expect, it } from 'vitest'
import {
  CometGatewayEndpoint,
  JSON_RETRY_PROMPT,
  OpenAICompatibleEndpoint,
  PanKimiTransportService,
  parseJsonResponse,
  textPart,
  TracedKimiClient,
  type ChatCompletionRequest,
  type ChatCompletionResponse,
  type FetchLike,
  type LlmEndpoint,
} from '../src/index.ts'

const tempDirs: string[] = []

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-kimi-endpoint-test-'))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    await rm(dir, { recursive: true, force: true })
  }
})

function sampleRequest(model = 'moonshotai/Kimi-K3'): ChatCompletionRequest {
  return {
    model,
    messages: [{ role: 'user', content: 'hello' }],
    temperature: 0.6,
    max_completion_tokens: 8192,
    chat_template_kwargs: { thinking: true, thinking_effort: 'low' },
  }
}

function jsonResponse(status: number, body: unknown): { ok: boolean; status: number; text: () => Promise<string> } {
  const raw = typeof body === 'string' ? body : JSON.stringify(body)
  return {
    ok: status >= 200 && status < 300,
    status,
    text: async () => raw,
  }
}

function okChatPayload(content = 'hello back'): Record<string, unknown> {
  return {
    choices: [
      {
        message: { content, reasoning_content: 'step 1' },
        finish_reason: 'stop',
      },
    ],
    usage: { prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 },
  }
}

describe('HTTP endpoints (strictly decoupled from image packing)', () => {
  it('OpenAICompatibleEndpoint posts JSON to <baseUrl>/chat/completions with Bearer auth', async () => {
    const seen: Array<{ url: string; headers: Record<string, string>; body: Record<string, unknown> }> = []
    const fetchImpl: FetchLike = async (input, init) => {
      seen.push({
        url: String(input),
        headers: init?.headers ?? {},
        body: JSON.parse(init?.body ?? '{}') as Record<string, unknown>,
      })
      return jsonResponse(200, okChatPayload('ok-openai'))
    }

    const endpoint = new OpenAICompatibleEndpoint(
      {
        kind: 'openai-compatible',
        baseUrl: 'http://127.0.0.1:30000/v1/',
        apiKey: 'secret-token',
        model: 'moonshotai/Kimi-K3',
      },
      { fetchImpl },
    )

    const result = await endpoint.complete(sampleRequest())
    expect(result.content).toBe('ok-openai')
    expect(result.reasoning).toBe('step 1')
    expect(result.finish_reason).toBe('stop')
    expect(result.usage).toEqual({ prompt_tokens: 5, completion_tokens: 2, total_tokens: 7 })
    expect(seen).toHaveLength(1)
    expect(seen[0]!.url).toBe('http://127.0.0.1:30000/v1/chat/completions')
    expect(seen[0]!.headers.Authorization).toBe('Bearer secret-token')
    expect(seen[0]!.body.chat_template_kwargs).toEqual({ thinking: true, thinking_effort: 'low' })
  })

  it('OpenAICompatibleEndpoint works over real node:http loopback with no external HTTP dependencies', async () => {
    let seenAuth = ''
    let seenBody: Record<string, unknown> = {}
    const server = createServer((req, res) => {
      seenAuth = req.headers.authorization ?? ''
      const chunks: Buffer[] = []
      req.on('data', (chunk: Buffer) => chunks.push(chunk))
      req.on('end', () => {
        seenBody = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>
        res.writeHead(200, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify(okChatPayload('ok-real-http')))
      })
    })
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () =>{  resolve() }))
    try {
      const { port } = server.address() as AddressInfo
      const endpoint = new OpenAICompatibleEndpoint({
        kind: 'openai-compatible',
        baseUrl: `http://127.0.0.1:${port}/v1`,
        apiKey: 'loopback-key',
        model: 'moonshotai/Kimi-K3',
        timeoutMs: 10_000,
      })
      const result = await endpoint.complete(sampleRequest())
      expect(result.content).toBe('ok-real-http')
      expect(seenAuth).toBe('Bearer loopback-key')
      expect(seenBody.model).toBe('moonshotai/Kimi-K3')
    } finally {
      await new Promise<void>(resolve => server.close(() =>{  resolve() }))
    }
  })

  it('CometGatewayEndpoint resolves dynamic gateway.json/keyFile, strips /v1, and maps model alias', async () => {
    const tmp = await makeTempDir()
    const gatewayFile = join(tmp, 'gateway.json')
    const apiKeyFile = join(tmp, 'comet_key')
    await writeFile(gatewayFile, JSON.stringify({ base_url: 'http://fs-mbz-gw-01:8080/v1/' }))
    await writeFile(apiKeyFile, 'comet-secret-key\n')

    const seen: Array<{ url: string; headers: Record<string, string>; body: Record<string, unknown> }> = []
    const fetchImpl: FetchLike = async (input, init) => {
      seen.push({
        url: String(input),
        headers: init?.headers ?? {},
        body: JSON.parse(init?.body ?? '{}') as Record<string, unknown>,
      })
      return jsonResponse(200, okChatPayload('ok-comet'))
    }

    const endpoint = new CometGatewayEndpoint(
      {
        kind: 'comet-gateway',
        gatewayFile,
        apiKeyFile,
        model: 'kimi-k3.1-pro',
      },
      { fetchImpl },
    )

    // Legacy alias `moonshotai/Kimi-K3` is accepted and mapped to `kimi-k3.1-pro`.
    const res = await endpoint.complete(sampleRequest('moonshotai/Kimi-K3'))
    expect(res.content).toBe('ok-comet')
    expect(seen).toHaveLength(1)
    expect(seen[0]!.url).toBe('http://fs-mbz-gw-01:8080/v1/chat/completions')
    expect(seen[0]!.headers.Authorization).toBe('Bearer comet-secret-key')
    expect(seen[0]!.body.model).toBe('kimi-k3.1-pro')

    // Unrecognized model alias is rejected before any HTTP call.
    await expect(endpoint.complete(sampleRequest('other-model'))).rejects.toThrow(
      /Gym requires the configured Kimi model/,
    )
    expect(seen).toHaveLength(1)

    // Disallowed gateway prefix is rejected.
    await writeFile(gatewayFile, JSON.stringify({ base_url: 'http://evil.internal:8080/v1' }))
    await expect(endpoint.complete(sampleRequest('kimi-k3.1-pro'))).rejects.toThrow(/Unexpected Comet gateway/)
  })

  it('CometGatewayEndpoint retries HTTP 503 serving_set_unavailable with exact backoff [5, 10, 20, 30] s and re-reads gateway.json', async () => {
    const tmp = await makeTempDir()
    const gatewayFile = join(tmp, 'gateway.json')
    const apiKeyFile = join(tmp, 'comet_key')
    await writeFile(gatewayFile, JSON.stringify({ base_url: 'http://fs-mbz-a:8000/v1' }))
    await writeFile(apiKeyFile, 'k')

    let nowMs = 1_000_000
    const sleepsMs: number[] = []
    const urlsHit: string[] = []
    let attempt = 0

    const fetchImpl: FetchLike = async (input) => {
      attempt += 1
      urlsHit.push(String(input))
      if (attempt === 2) {
        // Simulate gateway failover mid-retry.
        await writeFile(gatewayFile, JSON.stringify({ base_url: 'https://comet-b.example/v1' }))
      }
      if (attempt <= 4) {
        return jsonResponse(503, '{"error":{"code":"serving_set_unavailable"}}')
      }
      return jsonResponse(200, okChatPayload('recovered'))
    }

    const endpoint = new CometGatewayEndpoint(
      {
        kind: 'comet-gateway',
        gatewayFile,
        apiKeyFile,
        model: 'kimi-k3.1-pro',
        unavailableRetryMs: 180_000,
      },
      {
        fetchImpl,
        now: () => nowMs,
        sleep: async (ms) => {
          sleepsMs.push(ms)
          nowMs += ms
        },
      },
    )

    const result = await endpoint.complete(sampleRequest('kimi-k3.1-pro'))
    expect(result.content).toBe('recovered')
    expect(sleepsMs).toEqual([5_000, 10_000, 20_000, 30_000])
    expect(urlsHit[0]).toBe('http://fs-mbz-a:8000/v1/chat/completions')
    expect(urlsHit[2]).toBe('https://comet-b.example/v1/chat/completions')
  })

  it('CometGatewayEndpoint passes through non-retryable 503 immediately and respects bounded retry window', async () => {
    const tmp = await makeTempDir()
    const gatewayFile = join(tmp, 'gateway.json')
    const apiKeyFile = join(tmp, 'comet_key')
    await writeFile(gatewayFile, JSON.stringify({ base_url: 'https://comet.example/v1' }))
    await writeFile(apiKeyFile, 'k')

    let calls = 0
    const nonRetryableEndpoint = new CometGatewayEndpoint(
      { kind: 'comet-gateway', gatewayFile, apiKeyFile, model: 'kimi-k3.1-pro' },
      {
        fetchImpl: async () => {
          calls += 1
          return jsonResponse(503, '{"error":{"message":"upstream maintenance"}}')
        },
        sleep: async () => {
          throw new Error('should not sleep on non-retryable 503')
        },
      },
    )
    await expect(nonRetryableEndpoint.complete(sampleRequest('kimi-k3.1-pro'))).rejects.toThrow(/HTTP 503/)
    expect(calls).toBe(1)

    // Bounded window caps the final sleep to remaining time and stops once elapsed >= unavailableRetryMs.
    let nowMs = 0
    const sleepsMs: number[] = []
    const boundedEndpoint = new CometGatewayEndpoint(
      { kind: 'comet-gateway', gatewayFile, apiKeyFile, model: 'kimi-k3.1-pro', unavailableRetryMs: 12_000 },
      {
        fetchImpl: async () => jsonResponse(503, 'serving_set_unavailable'),
        now: () => nowMs,
        sleep: async (ms) => {
          sleepsMs.push(ms)
          nowMs += ms
        },
      },
    )
    await expect(boundedEndpoint.complete(sampleRequest('kimi-k3.1-pro'))).rejects.toThrow(/serving_set_unavailable/)
    // Attempt 1: delay min(30, 5, 12) = 5s (now=5s); Attempt 2: delay min(30, 10, 7) = 7s (now=12s); Attempt 3: remaining=0 -> throw.
    expect(sleepsMs).toEqual([5_000, 7_000])
  })
})

describe('parseJsonResponse and TracedKimiClient.askJson', () => {
  it('parses bare JSON, fenced JSON blocks, and prose-embedded JSON objects', () => {
    expect(parseJsonResponse('{"a": 1, "b": "ok"}')).toEqual({ a: 1, b: 'ok' })
    expect(parseJsonResponse('Here is your result:\n```json\n{"scene": "kitchen"}\n```\nDone.')).toEqual({
      scene: 'kitchen',
    })
    expect(parseJsonResponse('Ignore {bad and parse {"nested": {"text": "brace } inside string"}, "n": 2} trailing')).toEqual({
      nested: { text: 'brace } inside string' },
      n: 2,
    })
  })

  it('rejects empty responses, JSON arrays, and prose with no JSON object', () => {
    expect(() => parseJsonResponse('   ')).toThrow('Assistant response is empty.')
    expect(() => parseJsonResponse('[1, 2, 3]')).toThrow('No JSON object found in assistant response.')
    expect(() => parseJsonResponse('No braces here at all.')).toThrow('No JSON object found in assistant response.')
  })

  it('askJson retries up to 3 attempts appending assistant reply and verbatim JSON_RETRY_PROMPT', async () => {
    const tmp = await makeTempDir()
    const replies = ['not json at all', '', '{"accepted": true}']
    const calls: ChatCompletionRequest[] = []
    const endpoint: LlmEndpoint = {
      model: 'moonshotai/Kimi-K3',
      async complete(request): Promise<ChatCompletionResponse> {
        calls.push(structuredClone(request))
        const content = replies.shift() ?? ''
        return { content, reasoning: '', tool_calls: [], finish_reason: 'stop', usage: {} }
      },
    }

    const session = new TracedKimiClient({ role: 'director', traceDir: join(tmp, 'traces'), endpoint })
    const parsed = await session.askJson({
      kind: 'write',
      system: 'Return JSON only.',
      parts: [textPart('Do the task.')],
      meta: { clip: 1 },
    })

    expect(parsed).toEqual({ accepted: true })
    expect(calls).toHaveLength(3)
    const thirdMessages = calls[2]!.messages
    expect(thirdMessages).toEqual([
      { role: 'system', content: 'Return JSON only.' },
      { role: 'user', content: [{ type: 'text', text: 'Do the task.' }] },
      { role: 'assistant', content: 'not json at all' },
      { role: 'user', content: JSON_RETRY_PROMPT },
      { role: 'assistant', content: '(empty)' },
      { role: 'user', content: JSON_RETRY_PROMPT },
    ])
    expect(JSON_RETRY_PROMPT).toBe(
      'That was not valid JSON. Reply with the JSON object only, in the format from the instructions, with no prose and no markdown fences.',
    )
  })

  it('askJson throws after 3 consecutive invalid JSON responses', async () => {
    const tmp = await makeTempDir()
    const endpoint: LlmEndpoint = {
      model: 'moonshotai/Kimi-K3',
      async complete(): Promise<ChatCompletionResponse> {
        return { content: 'still prose', reasoning: '', tool_calls: [], finish_reason: 'stop', usage: {} }
      },
    }
    const session = new TracedKimiClient({ role: 'director', traceDir: join(tmp, 'traces'), endpoint })
    await expect(
      session.askJson({ kind: 'build', system: 'sys', parts: [textPart('u')], meta: {} }),
    ).rejects.toThrow('Kimi returned no usable JSON for build: No JSON object found in assistant response.')
  })

  it('PanKimiTransportService registers via ctx.plugin with Schemastery Config and separates endpoint & imagePacking', async () => {
    const tmp = await makeTempDir()
    const ctx = new Context()
    const fiber = ctx.plugin(PanKimiTransportService, {
      endpoint: {
        kind: 'comet-gateway',
        gatewayFile: join(tmp, 'gateway.json'),
        apiKeyFile: join(tmp, 'api_key'),
        model: 'kimi-k3.1-pro',
      },
      imagePacking: {
        mode: 'contact-sheet',
        auditRoot: null,
      },
    })
    await fiber.await()

    try {
      expect(ctx.panKimiTransport).toBeInstanceOf(PanKimiTransportService)
      expect(ctx.panKimiTransport.endpoint.model).toBe('kimi-k3.1-pro')
      expect(ctx.panKimiTransport.imagePacking.mode).toBe('contact-sheet')
      expect(ctx.panKimiTransport.imagePacking.maxImages).toBe(32)
      expect(ctx.panKimiTransport.imagePacking.maxPixels).toBe(48_000_000)
    } finally {
      await fiber.dispose()
    }
  })

  it('PanKimiTransportService mounts in Cordis without dvFfmpeg and creates working traced sessions', async () => {
    const tmp = await makeTempDir()
    const ctx = new Context()
    const fetchImpl: FetchLike = async () => jsonResponse(200, okChatPayload('{"ok":true}'))

    const service = new PanKimiTransportService(
      ctx,
      {
        endpoint: {
          kind: 'openai-compatible',
          baseUrl: 'http://127.0.0.1:30000/v1',
          model: 'moonshotai/Kimi-K3',
        },
        imagePacking: { mode: 'native' },
      },
      { fetchImpl },
    )
    ctx.set('panKimiTransport', service)

    expect(ctx.panKimiTransport).toBeInstanceOf(PanKimiTransportService)
    const session = ctx.panKimiTransport.createSession({
      role: 'director',
      traceDir: join(tmp, 'traces'),
      defaultThinking: 'low',
    })
    const parsed = await session.askJson({
      kind: 'smoke',
      system: 'sys',
      parts: [textPart('ping')],
      meta: {},
    })
    expect(parsed).toEqual({ ok: true })
  })
})
