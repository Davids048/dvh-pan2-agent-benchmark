/**
 * Negative caption template loading and duration stamping for PAN 2 models.
 * Owned solely by `@dv/fastvideo-generation-client` so all video model settings and negative-prompt
 * serialization live in one place.
 *
 * @module @dv/fastvideo-generation-client/negative-caption
 */
import { readFileSync } from 'node:fs'

/** Format a finite number like Python's `{value:g}` (6 significant digits, stripped trailing zeros). */
function formatGeneralG(value: number): string {
  if (!Number.isFinite(value)) return String(value)
  if (value === 0) return '0'
  const exp = Math.floor(Math.log10(Math.abs(value)))
  if (exp < -4 || exp >= 6) {
    const [mantissa, exponent] = value.toExponential(5).split('e') as [string, string]
    const cleanMantissa = mantissa.replace(/\.?0+$/, '')
    const sign = exponent[0] ?? '+'
    const digits = exponent.slice(1).padStart(2, '0')
    return `${cleanMantissa}e${sign}${digits}`
  }
  const fixed = value.toPrecision(6)
  return fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/**
 * Read a negative caption JSON file (such as `pan2_negative_prompt.json`) as compact one-line JSON.
 * @param filePath - path to a JSON file containing a top-level JSON object.
 * @returns compact single-line JSON string with `,` and `:` separators and unescaped Unicode.
 * @throws Error when the file cannot be read, is not valid JSON, or does not hold a JSON object.
 */
export function loadNegativeCaption(filePath: string): string {
  const raw = readFileSync(filePath, 'utf-8')
  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch (error) {
    throw new Error(`Negative prompt file is not valid JSON: ${filePath}`, { cause: error })
  }
  if (!isPlainObject(parsed)) {
    throw new Error(`Negative prompt file must hold a JSON object: ${filePath}`)
  }
  return JSON.stringify(parsed)
}

/**
 * Stamp the clip duration `(numFrames - 1) / fps` into every `time_range_sec` key of a negative caption JSON object.
 * Text that is not a JSON object (such as an empty string or plain text negative prompt) is returned unchanged.
 * @param negative - negative prompt string or serialized JSON template.
 * @param numFrames - rendered clip frame count (`4k + 1`).
 * @param fps - frames per second of the served video model.
 * @returns compact single-line JSON with updated `time_range_sec` values, or `negative` unchanged if not a JSON object.
 */
export function renderNegativeDuration(negative: string, numFrames: number, fps: number): string {
  let parsed: unknown
  try {
    parsed = JSON.parse(negative)
  } catch {
    return negative
  }
  if (!isPlainObject(parsed)) return negative
  const durationSec = (Math.trunc(numFrames) - 1) / fps
  const span = `0 to ${formatGeneralG(durationSec)}`

  const visit = (node: unknown): unknown => {
    if (isPlainObject(node)) {
      const out: Record<string, unknown> = {}
      for (const [key, value] of Object.entries(node)) {
        out[key] = key === 'time_range_sec' ? span : visit(value)
      }
      return out
    }
    if (Array.isArray(node)) {
      return node.map(visit)
    }
    return node
  }

  return JSON.stringify(visit(parsed))
}
