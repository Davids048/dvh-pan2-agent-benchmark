/**
 * Python `json.dumps(..., ensure_ascii=False)` wire-parity serializer and
 * Python-style float formatting helpers for Kimi user-message payloads.
 */

export interface PyFloatValue {
  readonly __pyFloat: true
  readonly value: number
}

/** Tag a JS number so `pythonJsonDumps` emits Python `float` syntax (e.g. `12.0`). */
export function pyFloat(value: number): PyFloatValue {
  return { __pyFloat: true, value }
}

function isPyFloatValue(value: unknown): value is PyFloatValue {
  return (
    typeof value === 'object' &&
    value !== null &&
    !Array.isArray(value) &&
    (value as Partial<PyFloatValue>).__pyFloat === true &&
    typeof (value as Partial<PyFloatValue>).value === 'number'
  )
}

/**
 * Format a JS number the way Python formats `float` (`str(float(x))`):
 * `-0` -> `'-0.0'`, whole finite integers -> `'12.0'`, fractional values -> `'18.9'`.
 */
export function formatPyFloat(value: number): string {
  if (!Number.isFinite(value)) {
    return String(value)
  }
  if (Object.is(value, -0)) {
    return '-0.0'
  }
  const text = String(value)
  return Number.isInteger(value) && !text.includes('e') && !text.includes('E') ? `${text}.0` : text
}

function serializeValue(value: unknown, seen: Set<object>): string {
  if (value === null || value === undefined) {
    return 'null'
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false'
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new RangeError(`Cannot serialize non-finite number to JSON: ${String(value)}`)
    }
    return String(value)
  }
  if (typeof value === 'string') {
    return JSON.stringify(value)
  }
  if (isPyFloatValue(value)) {
    if (!Number.isFinite(value.value)) {
      throw new RangeError(`Cannot serialize non-finite pyFloat to JSON: ${String(value.value)}`)
    }
    return formatPyFloat(value.value)
  }
  if (typeof value !== 'object') {
    throw new TypeError(`Cannot serialize value of type ${typeof value} to JSON`)
  }

  const maybeToJson = value as { toJSON?: unknown }
  if (typeof maybeToJson.toJSON === 'function') {
    return serializeValue((maybeToJson.toJSON as () => unknown)(), seen)
  }

  if (seen.has(value)) {
    throw new TypeError('Converting circular structure to JSON')
  }
  seen.add(value)
  try {
    if (Array.isArray(value)) {
      const items: string[] = []
      for (let i = 0; i < value.length; i++) {
        const element: unknown = value[i]
        if (element === undefined || typeof element === 'function' || typeof element === 'symbol') {
          items.push('null')
        } else {
          items.push(serializeValue(element, seen))
        }
      }
      return `[${items.join(', ')}]`
    }

    const entries: string[] = []
    for (const [key, entryValue] of Object.entries(value)) {
      if (entryValue === undefined || typeof entryValue === 'function' || typeof entryValue === 'symbol') {
        continue
      }
      entries.push(`${JSON.stringify(key)}: ${serializeValue(entryValue, seen)}`)
    }
    return `{${entries.join(', ')}}`
  } finally {
    seen.delete(value)
  }
}

/**
 * Serialize `value` byte-for-byte identically to Python's
 * `json.dumps(value, ensure_ascii=False)` (default `", "` and `": "` separators,
 * raw UTF-8 strings, and `.0` suffix for values wrapped with `pyFloat(...)`).
 */
export function pythonJsonDumps(value: unknown): string {
  return serializeValue(value, new Set<object>())
}
