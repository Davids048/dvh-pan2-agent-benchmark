/**
 * `@pan/kimi-transport`: Cordis service providing decoupled Kimi LLM endpoints
 * (`OpenAICompatibleEndpoint`, `CometGatewayEndpoint`), independent tunable
 * multi-image packing (`native` | `contact-sheet`), JSONL tracing, and 3-try
 * JSON extraction/re-ask for the PAN2 world-model harness.
 *
 * @module @pan/kimi-transport
 */
import { Service, type Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import '@dv/ffmpeg'
import {
  createEndpoint,
  DEFAULT_ACCEPTED_ALIASES,
  DEFAULT_TIMEOUT_MS,
  DEFAULT_UNAVAILABLE_RETRY_MS,
  type CometEndpointDeps,
  type OpenAIEndpointDeps,
} from './endpoint.ts'
import {
  createImageDecoder,
  DEFAULT_MAX_IMAGES,
  DEFAULT_MAX_PIXELS,
} from './image-packing.ts'
import { DEFAULT_MODEL, TracedKimiClient } from './tracer.ts'
import type {
  EndpointConfig,
  ImageDecoder,
  ImagePackingConfig,
  LlmEndpoint,
  ThinkingLevel,
  TracedKimiSession,
} from './types.ts'

export * from './endpoint.ts'
export * from './image-packing.ts'
export * from './json-parse.ts'
export * from './png.ts'
export * from './python-json.ts'
export * from './tracer.ts'
export type * from './types.ts'

declare module '@deepseek-ai/cordis' {
  interface Context {
    /** Decoupled Kimi transport service (HTTP endpoint + tunable image packing + JSONL trace). */
    panKimiTransport: PanKimiTransportService
  }
}

export interface Config {
  /** Pure HTTP endpoint configuration (Comet gateway or OpenAI-compatible server). */
  endpoint: EndpointConfig
  /** Independent multi-image packing configuration (`native` or `contact-sheet`). */
  imagePacking: ImagePackingConfig
  /** Default sampling temperature for sessions (default 0.6). */
  temperature?: number
  /** Default max completion tokens for sessions (default 8192). */
  maxTokens?: number
}

const openAiEndpointSchema = z.object({
  kind: z.const('openai-compatible').required(),
  baseUrl: z.string().required(),
  apiKey: z.string().default('EMPTY'),
  model: z.string().default(DEFAULT_MODEL),
  timeoutMs: z.natural().min(1).default(DEFAULT_TIMEOUT_MS),
})

const cometEndpointSchema = z.object({
  kind: z.const('comet-gateway').required(),
  gatewayFile: z.string().required(),
  apiKeyFile: z.string().required(),
  model: z.string().default('kimi-k3.1-pro'),
  acceptedAliases: z.array(z.string()).default([...DEFAULT_ACCEPTED_ALIASES]),
  timeoutMs: z.natural().min(1).default(DEFAULT_TIMEOUT_MS),
  unavailableRetryMs: z.natural().min(0).default(DEFAULT_UNAVAILABLE_RETRY_MS),
})

const imagePackingSchema: z<ImagePackingConfig> = z.object({
  mode: z.union([z.const('native'), z.const('contact-sheet')]).default('contact-sheet'),
  auditRoot: z.union([z.string(), z.const(null)]).default(null),
  maxImages: z.natural().min(1).default(DEFAULT_MAX_IMAGES),
  maxPixels: z.natural().min(1).default(DEFAULT_MAX_PIXELS),
})

export const Config: z<Config> = z.object({
  endpoint: z.union([cometEndpointSchema, openAiEndpointSchema]).required(),
  imagePacking: imagePackingSchema.default({
    mode: 'contact-sheet',
    auditRoot: null,
    maxImages: DEFAULT_MAX_IMAGES,
    maxPixels: DEFAULT_MAX_PIXELS,
  }),
  temperature: z.number().default(0.6),
  maxTokens: z.natural().min(1).default(8192),
})

export interface CreateSessionOptions {
  role: string
  traceDir: string
  defaultThinking: ThinkingLevel
  temperature?: number
  maxTokens?: number
}

export interface PanKimiTransportDeps extends OpenAIEndpointDeps, CometEndpointDeps {
  endpoint?: LlmEndpoint
  decodeImage?: ImageDecoder
}

/** Cordis service combining a configured `LlmEndpoint` with the independent `imagePacking` knob. */
export class PanKimiTransportService extends Service {
  static Config = Config

  readonly endpoint: LlmEndpoint
  readonly imagePacking: ImagePackingConfig
  private readonly defaultTemperature: number
  private readonly defaultMaxTokens: number
  private readonly decodeImageOverride: ImageDecoder | undefined

  constructor(
    ctx: Context,
    config: Config,
    deps: PanKimiTransportDeps = {},
  ) {
    super(ctx, 'panKimiTransport')
    this.endpoint = deps.endpoint ?? createEndpoint(config.endpoint, deps)
    this.imagePacking = config.imagePacking
    this.defaultTemperature = config.temperature ?? 0.6
    this.defaultMaxTokens = config.maxTokens ?? 8192
    this.decodeImageOverride = deps.decodeImage
  }

  /**
   * Create a traced Kimi session backed by this service's endpoint and image-packing config.
   * Uses `ctx.get('dvFfmpeg')` dynamically when decoding JPEG inputs so tests without ffmpeg
   * still work cleanly for PNGs and mock calls.
   */
  createSession(options: CreateSessionOptions): TracedKimiSession {
    const decodeImage: ImageDecoder =
      this.decodeImageOverride ??
      ((bytes, mimeType) => createImageDecoder(this.ctx.get('dvFfmpeg'))(bytes, mimeType))

    return new TracedKimiClient({
      role: options.role,
      traceDir: options.traceDir,
      endpoint: this.endpoint,
      defaultThinking: options.defaultThinking,
      temperature: options.temperature ?? this.defaultTemperature,
      maxTokens: options.maxTokens ?? this.defaultMaxTokens,
      imagePacking: this.imagePacking,
      decodeImage,
    })
  }
}

export default PanKimiTransportService
