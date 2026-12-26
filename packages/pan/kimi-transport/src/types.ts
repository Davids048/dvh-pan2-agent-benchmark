/**
 * Shared types for `@pan/kimi-transport`.
 *
 * Keeps the HTTP LLM endpoint layer (`LlmEndpoint`, `EndpointConfig`) strictly
 * separated from the tunable multi-image packing transform (`ImagePackingConfig`).
 */

export type ThinkingLevel = 'off' | 'low' | 'high' | 'max'

export type ChatContentPart =
  | { type: 'text'; text: string }
  | { type: 'image_url'; image_url: { url: string; detail?: string } }

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string | ChatContentPart[]
}

export type ChatTemplateKwargs =
  | { thinking: false }
  | { thinking: true; thinking_effort: 'low' | 'high' | 'max' }

export interface ChatCompletionRequest {
  model: string
  messages: ChatMessage[]
  temperature: number
  max_completion_tokens: number
  chat_template_kwargs: ChatTemplateKwargs
  tools?: readonly Record<string, unknown>[]
  response_format?: { type: 'json_object' }
}

export interface ChatToolCall {
  id: string | null
  name: string
  arguments: string
}

export interface ChatCompletionResponse {
  content: string
  reasoning: string
  tool_calls: ChatToolCall[]
  finish_reason: string | null
  usage: Record<string, unknown>
}

export interface LlmEndpoint {
  readonly model: string
  complete(request: ChatCompletionRequest, signal?: AbortSignal): Promise<ChatCompletionResponse>
}

export interface OpenAICompatibleEndpointConfig {
  kind: 'openai-compatible'
  baseUrl: string
  apiKey?: string
  model: string
  timeoutMs?: number
}

export interface CometGatewayEndpointConfig {
  kind: 'comet-gateway'
  gatewayFile: string
  apiKeyFile: string
  model: string
  acceptedAliases?: string[]
  timeoutMs?: number
  unavailableRetryMs?: number
}

export type EndpointConfig = OpenAICompatibleEndpointConfig | CometGatewayEndpointConfig

export type ImagePackingMode = 'native' | 'contact-sheet'

export interface ImagePackingConfig {
  mode: ImagePackingMode
  auditRoot?: string | null
  maxImages?: number
  maxPixels?: number
}

export interface DecodedRgbImage {
  width: number
  height: number
  rgb: Uint8Array
  hasNonOpaqueAlpha: boolean
}

export type ImageDecoder = (bytes: Buffer, mimeType: string) => Promise<DecodedRgbImage>

export interface PackedImagesResult {
  request: ChatCompletionRequest
  auditRecord: Record<string, unknown> | null
}

export interface KimiChatOptions {
  kind: string
  thinking?: ThinkingLevel
  jsonMode?: boolean
  temperature?: number
  maxTokens?: number
  tools?: readonly Record<string, unknown>[]
  meta?: Record<string, unknown>
  signal?: AbortSignal
}

export interface AskJsonParams {
  kind: string
  system: string
  parts: ChatContentPart[]
  meta: Record<string, unknown>
  history?: ChatMessage[]
  thinking?: ThinkingLevel
  signal?: AbortSignal
}

export interface TracedKimiSession {
  chat(messages: ChatMessage[], options: KimiChatOptions): Promise<ChatCompletionResponse & { seq: number }>
  askJson(params: AskJsonParams): Promise<Record<string, unknown>>
}
