/**
 * Pure-TypeScript HuggingFace ByteLevel BPE `tokenizer.json` token counter for
 * PAN 2's Qwen chat template (zero Python subprocesses, per L21).
 */
import { existsSync, readFileSync, statSync } from 'node:fs'
import { dirname, join } from 'node:path'

export const SOFT_LIMIT = 1480
export const HARD_LIMIT = 1536
export const VIDEO_TEMPLATE_SYSTEM = 'You are a helpful assistant. Generate the video with the following instructions.'

export type TokenCounter = (captionJson: string) => number

const USER_HEADER_MARKER = '<|im_start|>user\n'

/**
 * Qwen2/Qwen3/Qwen3.5 GPT-4-style pre-tokenization pattern converted to JS
 * Unicode regex syntax (expanding PCRE `(?i:'s|...)`).
 */
const DEFAULT_QWEN_SPLIT_RE = new RegExp(
  "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])" +
  '|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+',
  'gu',
)

/** Standard GPT-2 / HuggingFace ByteLevel byte-to-unicode bijection table. */
function buildBytesToUnicode(): readonly string[] {
  const bytes: number[] = []
  for (let b = 33; b <= 126; b++) bytes.push(b)
  for (let b = 161; b <= 172; b++) bytes.push(b)
  for (let b = 174; b <= 255; b++) bytes.push(b)

  const table = new Array<string>(256)
  const seen = new Set<number>(bytes)
  for (const b of bytes) {
    table[b] = String.fromCharCode(b)
  }
  let extra = 0
  for (let b = 0; b < 256; b++) {
    if (!seen.has(b)) {
      table[b] = String.fromCharCode(256 + extra)
      extra++
    }
  }
  return table
}

const BYTE_TO_CHAR = buildBytesToUnicode()

interface AddedTokenSpec {
  id: number
  content: string
  special?: boolean
}

interface PreTokenizerNode {
  type?: string
  pattern?: { Regex?: string; String?: string }
  pretokenizers?: PreTokenizerNode[]
}

export interface TokenizerJsonSpec {
  model: {
    type?: string
    vocab: Record<string, number>
    merges?: ReadonlyArray<string | readonly [string, string]>
    unk_token?: string | null
  }
  added_tokens?: readonly AddedTokenSpec[]
  normalizer?: { type?: string } | null
  pre_tokenizer?: PreTokenizerNode | null
}

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function extractSplitRegex(node: PreTokenizerNode | null | undefined): RegExp {
  if (!node) {
    return DEFAULT_QWEN_SPLIT_RE
  }
  if (node.type === 'Split' && typeof node.pattern?.Regex === 'string') {
    const raw = node.pattern.Regex
    // Convert leading PCRE inline case-insensitive group used by Qwen/Tiktoken.
    const jsPattern = raw.replace(
      /\(\?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d\)/g,
      "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    )
    try {
      return new RegExp(jsPattern, 'gu')
    } catch {
      return DEFAULT_QWEN_SPLIT_RE
    }
  }
  if (node.type === 'Sequence' && Array.isArray(node.pretokenizers)) {
    for (const child of node.pretokenizers) {
      if (child.type === 'Split' && typeof child.pattern?.Regex === 'string') {
        return extractSplitRegex(child)
      }
    }
  }
  return DEFAULT_QWEN_SPLIT_RE
}

export interface VideoChatTemplateOptions {
  /**
   * Suffix appended after `<|im_start|>assistant\n` for `add_generation_prompt=True`
   * (e.g. `'<think>\n'` for Qwen3.5's thinking chat template).
   */
  generationPromptSuffix?: string
  /** Whether message content is trimmed like Jinja2's `|trim` filter. */
  trimContent?: boolean
}

export interface CreateBpeTokenCounterOptions extends VideoChatTemplateOptions {
  /** Raw Jinja chat template text (e.g. from `chat_template.jinja`) for auto-detection. */
  chatTemplate?: string | null
}

function detectChatTemplateOptions(
  spec: TokenizerJsonSpec,
  chatTemplate?: string | null,
): Required<VideoChatTemplateOptions> {
  if (typeof chatTemplate === 'string' && chatTemplate.length > 0) {
    const genIdx = chatTemplate.lastIndexOf('add_generation_prompt')
    const genSection = genIdx >= 0 ? chatTemplate.slice(genIdx) : chatTemplate
    const hasThinkSuffix =
      genSection.includes("'<think>\\n'") ||
      genSection.includes('"<think>\\n"') ||
      genSection.includes('<|im_start|>assistant\\n<think>\\n') ||
      genSection.includes('<think>\n')
    const trimContent = /\|\s*trim\b/.test(chatTemplate)
    return {
      generationPromptSuffix: hasThinkSuffix ? '<think>\n' : '',
      trimContent,
    }
  }
  const hasThinkToken = (spec.added_tokens ?? []).some(token => token.content === '<think>')
  return {
    generationPromptSuffix: hasThinkToken ? '<think>\n' : '',
    trimContent: hasThinkToken,
  }
}

function formatVideoChatTemplate(text: string, options: Required<VideoChatTemplateOptions>): string {
  const systemContent = options.trimContent ? VIDEO_TEMPLATE_SYSTEM.trim() : VIDEO_TEMPLATE_SYSTEM
  const userContent = options.trimContent ? text.trim() : text
  return (
    `<|im_start|>system\n${systemContent}<|im_end|>\n` +
    `<|im_start|>user\n${userContent}<|im_end|>\n` +
    `<|im_start|>assistant\n${options.generationPromptSuffix}`
  )
}

function findSubarrayEnd(haystack: readonly number[], needle: readonly number[]): number {
  if (needle.length === 0 || needle.length > haystack.length) {
    return -1
  }
  outer: for (let i = 0; i <= haystack.length - needle.length; i++) {
    for (let j = 0; j < needle.length; j++) {
      if (haystack[i + j] !== needle[j]) {
        continue outer
      }
    }
    return i + needle.length
  }
  return -1
}

/**
 * Pure-TS ByteLevel BPE tokenizer loaded from a HuggingFace `tokenizer.json`
 * object, supporting both string (`"a b"`) and tuple (`["a", "b"]`) merge lists.
 */
export class ByteLevelBpeTokenizer {
  private readonly vocab: Map<string, number>
  private readonly mergeRanks: Map<string, number>
  private readonly addedTokenIds: Map<string, number>
  private readonly addedTokenSplitRe: RegExp | null
  private readonly splitRe: RegExp
  private readonly useNfc: boolean
  private readonly unkId: number
  private readonly bpeCache = new Map<string, readonly string[]>()

  constructor(spec: TokenizerJsonSpec) {
    this.vocab = new Map(Object.entries(spec.model.vocab))
    this.mergeRanks = new Map()
    const merges = spec.model.merges ?? []
    for (let rank = 0; rank < merges.length; rank++) {
      const entry = merges[rank]
      if (typeof entry === 'string') {
        const spaceIdx = entry.indexOf(' ')
        if (spaceIdx > 0) {
          const left = entry.slice(0, spaceIdx)
          const right = entry.slice(spaceIdx + 1)
          this.mergeRanks.set(`${left}\0${right}`, rank)
        }
      } else if (Array.isArray(entry)) {
        this.mergeRanks.set(`${entry[0]}\0${entry[1]}`, rank)
      }
    }

    this.addedTokenIds = new Map()
    const addedContents: string[] = []
    for (const token of spec.added_tokens ?? []) {
      if (typeof token.content === 'string' && token.content.length > 0 && typeof token.id === 'number') {
        this.addedTokenIds.set(token.content, token.id)
        addedContents.push(token.content)
      }
    }
    if (addedContents.length > 0) {
      // Longest first so multi-character added tokens match before shorter prefixes.
      addedContents.sort((a, b) => b.length - a.length)
      this.addedTokenSplitRe = new RegExp(`(${addedContents.map(escapeRegExp).join('|')})`, 'g')
    } else {
      this.addedTokenSplitRe = null
    }

    this.splitRe = extractSplitRegex(spec.pre_tokenizer)
    this.useNfc = spec.normalizer?.type === 'NFC'
    const unkToken = spec.model.unk_token
    this.unkId = typeof unkToken === 'string' ? (this.vocab.get(unkToken) ?? 0) : 0
  }

  private bpe(token: string): readonly string[] {
    const cached = this.bpeCache.get(token)
    if (cached !== undefined) {
      return cached
    }

    let word = Array.from(token)
    if (word.length <= 1) {
      return word
    }

    while (word.length > 1) {
      let bestRank = Infinity
      let bestLeft = ''
      let bestRight = ''
      for (let i = 0; i < word.length - 1; i++) {
        const left = word[i]
        const right = word[i + 1]
        if (left === undefined || right === undefined) continue
        const rank = this.mergeRanks.get(`${left}\0${right}`)
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank
          bestLeft = left
          bestRight = right
        }
      }
      if (!Number.isFinite(bestRank)) {
        break
      }

      const next: string[] = []
      let i = 0
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestLeft && word[i + 1] === bestRight) {
          next.push(bestLeft + bestRight)
          i += 2
        } else {
          const current = word[i]
          if (current !== undefined) next.push(current)
          i += 1
        }
      }
      word = next
    }

    if (this.bpeCache.size >= 16_384) {
      this.bpeCache.clear()
    }
    this.bpeCache.set(token, word)
    return word
  }

  private encodeSegment(segment: string, out: number[]): void {
    const normalized = this.useNfc ? segment.normalize('NFC') : segment
    if (normalized.length === 0) {
      return
    }
    const regex = new RegExp(this.splitRe.source, this.splitRe.flags)
    let matchedAny = false
    for (const match of normalized.matchAll(regex)) {
      const piece = match[0]
      if (piece.length === 0) continue
      matchedAny = true
      const bytes = Buffer.from(piece, 'utf8')
      let mapped = ''
      for (const byte of bytes) {
        mapped += BYTE_TO_CHAR[byte] ?? ''
      }
      for (const symbol of this.bpe(mapped)) {
        out.push(this.vocab.get(symbol) ?? this.unkId)
      }
    }
    if (!matchedAny) {
      const bytes = Buffer.from(normalized, 'utf8')
      let mapped = ''
      for (const byte of bytes) {
        mapped += BYTE_TO_CHAR[byte] ?? ''
      }
      for (const symbol of this.bpe(mapped)) {
        out.push(this.vocab.get(symbol) ?? this.unkId)
      }
    }
  }

  encode(text: string): number[] {
    const ids: number[] = []
    if (this.addedTokenSplitRe === null) {
      this.encodeSegment(text, ids)
      return ids
    }
    const parts = text.split(this.addedTokenSplitRe)
    for (const part of parts) {
      if (part.length === 0) continue
      const addedId = this.addedTokenIds.get(part)
      if (addedId !== undefined) {
        ids.push(addedId)
      } else {
        this.encodeSegment(part, ids)
      }
    }
    return ids
  }
}

/**
 * Create a PAN 2 caption token counter from a parsed HuggingFace `tokenizer.json`
 * spec, applying Qwen's chat template and cropping at `<|im_start|>user\n`.
 */
export function createBpeTokenCounter(
  spec: TokenizerJsonSpec,
  options?: CreateBpeTokenCounterOptions,
): TokenCounter {
  const detected = detectChatTemplateOptions(spec, options?.chatTemplate)
  const resolved: Required<VideoChatTemplateOptions> = {
    generationPromptSuffix: options?.generationPromptSuffix ?? detected.generationPromptSuffix,
    trimContent: options?.trimContent ?? detected.trimContent,
  }
  const tokenizer = new ByteLevelBpeTokenizer(spec)
  const probe = tokenizer.encode(formatVideoChatTemplate('x', resolved))
  const marker = tokenizer.encode(USER_HEADER_MARKER)
  const crop = findSubarrayEnd(probe, marker)
  if (crop < 0) {
    throw new Error('Could not locate `<|im_start|>user\\n` marker in tokenized chat template.')
  }
  return (captionJson: string) => tokenizer.encode(formatVideoChatTemplate(captionJson, resolved)).length - crop
}

function resolveTokenizerJsonPath(tokenizerDir: string): string | null {
  const direct = join(tokenizerDir, 'tokenizer.json')
  if (existsSync(direct) && statSync(direct).isFile()) {
    return direct
  }
  const nested = join(tokenizerDir, 'tokenizer', 'tokenizer.json')
  if (existsSync(nested) && statSync(nested).isFile()) {
    return nested
  }
  return null
}

function loadSiblingChatTemplate(tokenizerJsonPath: string): string | null {
  const dir = dirname(tokenizerJsonPath)
  const jinjaPath = join(dir, 'chat_template.jinja')
  if (existsSync(jinjaPath) && statSync(jinjaPath).isFile()) {
    return readFileSync(jinjaPath, 'utf8')
  }
  const configPath = join(dir, 'tokenizer_config.json')
  if (existsSync(configPath) && statSync(configPath).isFile()) {
    try {
      const parsed = JSON.parse(readFileSync(configPath, 'utf8')) as { chat_template?: unknown }
      if (typeof parsed.chat_template === 'string' && parsed.chat_template.length > 0) {
        return parsed.chat_template
      }
    } catch {
      // Ignore malformed optional tokenizer_config.json; fall back to added_tokens detection.
    }
  }
  return null
}

/**
 * Load a pure-TS ByteLevel BPE token counter from `<tokenizerDir>/tokenizer.json`
 * (or `<tokenizerDir>/tokenizer/tokenizer.json`), returning `null` cleanly (with
 * a diagnostic warning) if an explicit path is missing, unreadable, or malformed.
 */
export function loadBpeTokenCounter(tokenizerDir?: string | null): TokenCounter | null {
  if (!tokenizerDir) {
    return null
  }
  try {
    const filePath = resolveTokenizerJsonPath(tokenizerDir)
    if (filePath === null) {
      throw new Error('tokenizer.json not found in directory or tokenizer/ subdirectory')
    }
    const parsed = JSON.parse(readFileSync(filePath, 'utf8')) as unknown
    const model =
      typeof parsed === 'object' && parsed !== null && 'model' in parsed
        ? (parsed as { model?: unknown }).model
        : undefined
    const vocab =
      typeof model === 'object' && model !== null && 'vocab' in model
        ? (model as { vocab?: unknown }).vocab
        : undefined
    if (typeof vocab !== 'object' || vocab === null) {
      throw new Error('Invalid tokenizer.json: missing model.vocab object')
    }
    const chatTemplate = loadSiblingChatTemplate(filePath)
    return createBpeTokenCounter(parsed as TokenizerJsonSpec, { chatTemplate })
  } catch (error) {
    const errName = error instanceof Error ? error.name : typeof error
    const errMsg = error instanceof Error ? error.message : String(error)
    console.warn(
      `Caption token counter unavailable for "${tokenizerDir}" (${errName}: ${errMsg}); the token budget is not checked.`,
    )
    return null
  }
}
