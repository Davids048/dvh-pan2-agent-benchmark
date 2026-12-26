import { describe, expect, it } from 'vitest'
import { formatPyFloat, pyFloat, pythonJsonDumps } from '../src/index.ts'

describe('python-json helpers (pythonJsonDumps, pyFloat, formatPyFloat)', () => {
  it('formats Python floats cleanly including whole integers and -0.0', () => {
    expect(formatPyFloat(0)).toBe('0.0')
    expect(formatPyFloat(-0)).toBe('-0.0')
    expect(formatPyFloat(12)).toBe('12.0')
    expect(formatPyFloat(-5)).toBe('-5.0')
    expect(formatPyFloat(18.9)).toBe('18.9')
    expect(formatPyFloat(1.181)).toBe('1.181')
    expect(formatPyFloat(1e21)).toBe('1e+21')
  })

  it('matches Python json.dumps default separators (", ", ": ") and preserves UTF-8 Unicode', () => {
    expect(pythonJsonDumps({ description: 'A kitchen with a cooking pot.' })).toBe(
      '{"description": "A kitchen with a cooking pot."}',
    )
    expect(
      pythonJsonDumps({
        text: 'café — 你好 😀',
        escaped: 'line1\n"quoted"\\slash\t\u000b',
        flags: [true, false, null],
      }),
    ).toBe('{"text": "café — 你好 😀", "escaped": "line1\\n\\"quoted\\"\\\\slash\\t\\u000b", "flags": [true, false, null]}')
  })

  it('serializes pyFloat values with Python float formatting inside nested structures', () => {
    const payload = {
      action: 'Reach for the cooking pot.',
      duration_sec: pyFloat(12),
      jerk_px: pyFloat(18.9),
      neg_zero: pyFloat(-0),
      count: 3,
      nested: [pyFloat(0), { ratio: pyFloat(1), tags: [] }, {}],
    }
    expect(pythonJsonDumps(payload)).toBe(
      '{"action": "Reach for the cooking pot.", "duration_sec": 12.0, "jerk_px": 18.9, "neg_zero": -0.0, "count": 3, "nested": [0.0, {"ratio": 1.0, "tags": []}, {}]}',
    )
  })

  it('handles undefined properties, undefined array slots, shared DAG references, and errors', () => {
    const shared = { ok: true }
    const sparse: Array<number | undefined> = [1, undefined, 3]
    const withHole = [1, , 3]

    expect(pythonJsonDumps({ a: 1, skip: undefined, b: shared, c: shared })).toBe(
      '{"a": 1, "b": {"ok": true}, "c": {"ok": true}}',
    )
    expect(pythonJsonDumps(sparse)).toBe('[1, null, 3]')
    expect(pythonJsonDumps(withHole)).toBe('[1, null, 3]')
    expect(pythonJsonDumps(null)).toBe('null')
    expect(pythonJsonDumps(undefined)).toBe('null')

    expect(() => pythonJsonDumps(Number.NaN)).toThrow(RangeError)
    expect(() => pythonJsonDumps(Number.POSITIVE_INFINITY)).toThrow(RangeError)
    expect(() => pythonJsonDumps(pyFloat(Number.NaN))).toThrow(RangeError)

    const cyclic: Record<string, unknown> = {}
    cyclic.self = cyclic
    expect(() => pythonJsonDumps(cyclic)).toThrow(TypeError)
  })
})
