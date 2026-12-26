import type { ReferencePayloadItem } from './types.ts'

const STOP_WORDS = new Set([
  'a', 'an', 'the', 'of', 'on', 'in', 'at', 'with', 'and', 'to', 'its', 'some', 'small', 'large', 'big',
])

interface RegistryEntry {
  name: string
  kind: 'scene' | 'object' | 'area'
  appearance: string
  state: string
  count?: number | null
  source: 'photo' | 'plan' | 'observed'
  off_screen: boolean
  seen: boolean
  first_seen: number | null
  last_seen: number | null
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function normalizeText(value: unknown): string {
  return typeof value === 'string' ? value.trim().split(/\s+/).filter(Boolean).join(' ') : ''
}

function tokens(name: string): Set<string> {
  const result = new Set<string>()
  const matches = name.toLowerCase().match(/[a-z0-9]+/g)
  if (!matches) return result
  for (const word of matches) {
    if (!STOP_WORDS.has(word)) result.add(word)
  }
  return result
}

function stem(word: string): string {
  return word.length > 3 && word.endsWith('s') ? word.slice(0, -1) : word
}

/**
 * Whether two names plausibly mean one thing: equal, one inside the other, or sharing at least half their content words.
 */
export function sameItem(a: string, b: string): boolean {
  const ta = tokens(a)
  const tb = tokens(b)
  if (ta.size === 0 || tb.size === 0) {
    return a.trim().toLowerCase() === b.trim().toLowerCase()
  }
  let intersection = 0
  for (const word of ta) {
    if (tb.has(word)) intersection += 1
  }
  if (intersection === ta.size || intersection === tb.size) {
    return true
  }
  const union = ta.size + tb.size - intersection
  return intersection / union >= 0.5
}

/**
 * Objects, areas, and fixed features by canonical name, in the order they were first recorded.
 */
export class ReferenceRegistry {
  private readonly items: RegistryEntry[] = []

  private find(name: string): RegistryEntry | undefined {
    return this.items.find(entry => sameItem(entry.name, name))
  }

  /**
   * Seed from a builder inventory (`fixed_scene`, `objects`, and `areas`).
   * Off-screen objects and areas stay marked unseen (`source: 'plan'`) until first observed.
   */
  seed(inventory: unknown): void {
    if (!isRecord(inventory)) return

    const fixedScene = Array.isArray(inventory['fixed_scene']) ? inventory['fixed_scene'] : []
    for (const phrase of fixedScene) {
      const text = normalizeText(phrase)
      if (text && !this.find(text)) {
        this.items.push({
          name: text,
          kind: 'scene',
          appearance: text,
          state: 'as in the first image',
          source: 'photo',
          off_screen: false,
          seen: true,
          first_seen: 0,
          last_seen: 0,
        })
      }
    }

    const objects = Array.isArray(inventory['objects']) ? inventory['objects'] : []
    for (const raw of objects) {
      if (!isRecord(raw)) continue
      const name = normalizeText(raw['name'])
      if (!name || this.find(name)) continue
      const offScreen = Boolean(raw['off_screen'])
      const appearance = normalizeText(raw['appearance']) || name
      const rawCount = raw['count']
      const count = typeof rawCount === 'number' && Number.isInteger(rawCount) ? rawCount : null
      this.items.push({
        name,
        kind: 'object',
        appearance,
        state: normalizeText(raw['where']) || 'in the scene',
        count,
        source: offScreen ? 'plan' : 'photo',
        off_screen: offScreen,
        seen: !offScreen,
        first_seen: offScreen ? null : 0,
        last_seen: offScreen ? null : 0,
      })
    }

    const areas = Array.isArray(inventory['areas']) ? inventory['areas'] : []
    for (const raw of areas) {
      if (!isRecord(raw)) continue
      const name = normalizeText(raw['name'])
      if (!name || this.find(name)) continue
      this.items.push({
        name,
        kind: 'area',
        appearance: normalizeText(raw['appearance']) || name,
        state: normalizeText(raw['where']) || 'out of view',
        source: 'plan',
        off_screen: true,
        seen: false,
        first_seen: null,
        last_seen: null,
      })
    }
  }

  /**
   * Merge one clip's ledger (`item`, `state`, `appearance`). Entries omitted by the ledger stay as they were.
   */
  update(ledger: unknown, chunk: number): void {
    if (!Array.isArray(ledger)) return
    for (const item of ledger as unknown[]) {
      const raw: unknown = typeof item === 'string' ? { item } : item
      if (!isRecord(raw)) continue
      const name = normalizeText(raw['item'])
      if (!name) continue
      const state = normalizeText(raw['state'])
      const appearance = normalizeText(raw['appearance'])
      const entry = this.find(name)
      if (!entry) {
        this.items.push({
          name,
          kind: 'object',
          appearance: appearance || name,
          state: state || 'in the scene',
          source: 'observed',
          off_screen: false,
          seen: true,
          first_seen: chunk,
          last_seen: chunk,
        })
        continue
      }
      if (state) entry.state = state
      entry.last_seen = chunk
      if (entry.source === 'plan') {
        entry.source = 'observed'
        entry.seen = true
        entry.off_screen = false
        entry.first_seen = chunk
        if (appearance) entry.appearance = appearance
      }
    }
  }

  /**
   * `payload()` filtered to everything already seen plus unseen items explicitly named by `description`.
   */
  visibleIn(description: string): ReferencePayloadItem[] {
    const words = new Set<string>()
    for (const word of tokens(description)) {
      words.add(stem(word))
    }
    const all = this.payload()
    const kept: ReferencePayloadItem[] = []
    for (let i = 0; i < this.items.length; i += 1) {
      const entry = this.items[i]
      const shown = all[i]
      if (!entry || !shown) continue
      if (entry.seen) {
        kept.push(shown)
        continue
      }
      const nameWords = new Set<string>()
      for (const word of tokens(entry.name)) {
        nameWords.add(stem(word))
      }
      if (nameWords.size === 0) continue
      let matched = 0
      for (const word of nameWords) {
        if (words.has(word)) matched += 1
      }
      const threshold = nameWords.size <= 2 ? 1.0 : 0.6
      if (matched / nameWords.size >= threshold) {
        kept.push(shown)
      }
    }
    return kept
  }

  /**
   * Canonical list of references passed to the writer, examiner, and caption writer.
   */
  payload(): ReferencePayloadItem[] {
    return this.items.map((entry) => {
      const item: ReferencePayloadItem = {
        name: entry.name,
        kind: entry.kind,
        appearance: entry.appearance,
        state: entry.state,
        seen: entry.seen,
      }
      if (entry.count) {
        item.count = entry.count
      }
      return item
    })
  }
}
