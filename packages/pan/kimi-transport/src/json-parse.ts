/**
 * JSON extraction and retry prompt matching `_parse_json_response`
 * (`prompt_enhancer.py`) and `_ask_json` (`rollout_director.py`).
 */

/** Verbatim invalid-JSON re-ask prompt sent by `askJson` on parse failure. */
export const JSON_RETRY_PROMPT =
  'That was not valid JSON. Reply with the JSON object only, in the format from the instructions, with no prose and no markdown fences.'

function isJsonObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function tryParseObject(text: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(text)
    return isJsonObject(parsed) ? parsed : null
  } catch {
    return null
  }
}

/**
 * Find the end index (inclusive) of a balanced `{...}` span starting at `start`,
 * respecting JSON string literals and backslash escapes. Returns -1 when unbalanced.
 */
function findBalancedObjectEnd(text: string, start: number): number {
  let depth = 0
  let inString = false
  let escaped = false
  for (let i = start; i < text.length; i++) {
    const ch = text[i]
    if (inString) {
      if (escaped) {
        escaped = false
      } else if (ch === '\\') {
        escaped = true
      } else if (ch === '"') {
        inString = false
      }
      continue
    }
    if (ch === '"') {
      inString = true
    } else if (ch === '{') {
      depth++
    } else if (ch === '}') {
      depth--
      if (depth === 0) return i
    }
  }
  return -1
}

/**
 * Parse a JSON object from an assistant reply:
 * 1. Bare JSON object
 * 2. Fenced ```` ```json ... ``` ```` (or ```` ``` ... ``` ````) block
 * 3. First decodable `{...}` JSON object embedded in prose
 */
export function parseJsonResponse(content: string): Record<string, unknown> {
  const text = content.trim()
  if (!text) {
    throw new Error('Assistant response is empty.')
  }

  const direct = tryParseObject(text)
  if (direct !== null) return direct

  const fencePattern = /```(?:json)?\s*([\s\S]*?)```/gi
  for (const match of text.matchAll(fencePattern)) {
    const block = (match[1] ?? '').trim()
    if (!block) continue
    const parsed = tryParseObject(block)
    if (parsed !== null) return parsed
  }

  for (let idx = 0; idx < text.length; idx++) {
    if (text[idx] !== '{') continue
    const end = findBalancedObjectEnd(text, idx)
    if (end === -1) continue
    const parsed = tryParseObject(text.slice(idx, end + 1))
    if (parsed !== null) return parsed
  }

  throw new Error('No JSON object found in assistant response.')
}
