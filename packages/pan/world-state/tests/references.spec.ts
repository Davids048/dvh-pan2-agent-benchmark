import { describe, expect, it } from 'vitest'
import { ReferenceRegistry, sameItem } from '../src/references.ts'

const INVENTORY = {
  fixed_scene: ['a wooden counter along the back wall', 'a steel sink with one tap'],
  objects: [
    { name: 'frying pan', where: 'in the sink', count: 1, appearance: 'black non-stick pan', off_screen: false },
    {
      name: 'large cooking pot',
      where: 'on the shelf above the counter',
      count: 1,
      appearance: 'steel pot with two handles',
      off_screen: true,
    },
    { name: '', where: 'nowhere' },
  ],
}

describe('ReferenceRegistry and sameItem', () => {
  it('matches names for one thing loosely and rejects different things', () => {
    expect(sameItem('pasta packet', 'packet of pasta')).toBe(true)
    expect(sameItem('the large cooking pot', 'cooking pot')).toBe(true)
    expect(sameItem('pot', 'large steel pot')).toBe(true)
    expect(sameItem('frying pan', 'cooking pot')).toBe(false)
    expect(sameItem('blue utensil holder', 'yellow basket')).toBe(false)
  })

  it('falls back to trimmed lowercase equality when either name has only stop words', () => {
    expect(sameItem('  the  ', 'THE')).toBe(true)
    expect(sameItem('the', 'a')).toBe(false)
    expect(sameItem('the', 'pot')).toBe(false)
  })

  it('starts from the inventory with off-screen objects unseen', () => {
    const registry = new ReferenceRegistry()

    registry.seed(INVENTORY)

    const names = Object.fromEntries(registry.payload().map(entry => [entry.name, entry]))
    expect(new Set(Object.keys(names))).toEqual(
      new Set(['a wooden counter along the back wall', 'a steel sink with one tap', 'frying pan', 'large cooking pot']),
    )
    expect(names['frying pan']?.seen).toBe(true)
    expect(names['frying pan']?.appearance).toBe('black non-stick pan')
    expect(names['frying pan']?.count).toBe(1)
    expect(names['large cooking pot']?.seen).toBe(false)
    expect(names['large cooking pot']?.state).toBe('on the shelf above the counter')
    expect(names['a steel sink with one tap']?.kind).toBe('scene')
  })

  it('omits count when falsy, null, boolean, or non-integer', () => {
    const registry = new ReferenceRegistry()
    registry.seed({
      objects: [
        { name: 'zero mugs', count: 0 },
        { name: 'null mug', count: null },
        { name: 'bool mug', count: true },
        { name: 'float mug', count: 2.5 },
        { name: 'two plates', count: 2 },
      ],
    })

    const byName = Object.fromEntries(registry.payload().map(entry => [entry.name, entry]))
    expect('count' in (byName['zero mugs'] ?? {})).toBe(false)
    expect('count' in (byName['null mug'] ?? {})).toBe(false)
    expect('count' in (byName['bool mug'] ?? {})).toBe(false)
    expect('count' in (byName['float mug'] ?? {})).toBe(false)
    expect(byName['two plates']?.count).toBe(2)
  })

  it('locks in the first sight of a planned object and prevents later clips from changing its appearance', () => {
    const registry = new ReferenceRegistry()
    registry.seed(INVENTORY)

    registry.update([{ item: 'the cooking pot', state: 'in both hands', appearance: 'tall black pot, silver rim' }], 2)
    registry.update([{ item: 'cooking pot', state: 'on the left burner', appearance: 'squat grey pot' }], 3)

    const pot = registry.payload().find(entry => entry.name === 'large cooking pot')
    expect(pot?.seen).toBe(true)
    expect(pot?.appearance).toBe('tall black pot, silver rim')
    expect(pot?.state).toBe('on the left burner')
  })

  it('keeps the appearance of an object from the photo and adds newly observed objects', () => {
    const registry = new ReferenceRegistry()
    registry.seed(INVENTORY)

    registry.update(['frying pan', { item: 'pasta packet', state: 'on the counter', appearance: 'yellow bag' }], 4)

    const entries = Object.fromEntries(registry.payload().map(entry => [entry.name, entry]))
    expect(entries['frying pan']?.appearance).toBe('black non-stick pan')
    expect(entries['pasta packet']?.appearance).toBe('yellow bag')
    expect(entries['pasta packet']?.seen).toBe(true)
  })

  it('does not forget items omitted by later ledger reports', () => {
    const registry = new ReferenceRegistry()
    registry.seed(INVENTORY)

    registry.update([{ item: 'frying pan', state: 'on the rack' }], 1)
    registry.update([], 2)
    registry.update(null, 3)

    expect(registry.payload()).toHaveLength(4)
    expect(registry.payload().find(entry => entry.name === 'frying pan')?.state).toBe('on the rack')
  })

  it('keeps an unseen area hidden until first shown and then locks in its look', () => {
    const registry = new ReferenceRegistry()
    registry.seed({
      areas: [
        { name: 'the cupboard under the counter', where: 'below the counter, to the left', appearance: 'two white doors' },
        { name: '', where: 'nowhere' },
      ],
    })

    const initial = registry.payload()
    expect(initial).toHaveLength(1)
    expect([initial[0]?.kind, initial[0]?.seen, initial[0]?.state]).toEqual([
      'area',
      false,
      'below the counter, to the left',
    ])

    registry.update(
      [{ item: 'cupboard under the counter', state: 'open', appearance: 'two cream doors with round knobs' }],
      3,
    )

    const revealed = registry.payload()[0]
    expect([revealed?.seen, revealed?.state, revealed?.appearance]).toEqual([
      true,
      'open',
      'two cream doors with round knobs',
    ])

    registry.update([{ item: 'cupboard under the counter', state: 'closed', appearance: 'two plain white doors' }], 4)

    expect(registry.payload()[0]?.appearance).toBe('two cream doors with round knobs')
  })

  it('shows captions what is in view and unseen things only when the description names them', () => {
    const registry = new ReferenceRegistry()
    registry.seed({
      fixed_scene: ['a wooden desk against the wall'],
      objects: [
        { name: 'mug', where: 'on the desk', appearance: 'white mug' },
        { name: 'package of spaghetti', where: 'in the middle drawer', appearance: 'a clear packet', off_screen: true },
        { name: 'large cooking pot', where: 'in the cabinet', appearance: 'steel pot', off_screen: true },
        {
          name: 'red metal toolbox handle',
          where: 'in the closet',
          appearance: 'red steel handle',
          off_screen: true,
        },
      ],
      areas: [
        { name: 'the middle drawer under the counter', where: 'below the counter', appearance: 'a shallow drawer' },
      ],
    })

    const names = (description: string) => new Set(registry.visibleIn(description).map(entry => entry.name))

    const quiet = names('I walk to the desk and open the bottom drawer.')
    expect(quiet).toEqual(new Set(['a wooden desk against the wall', 'mug']))
    expect(names('I lift the spaghetti package out and set it on the desk.').has('package of spaghetti')).toBe(true)
    expect(names('I take the large pots lid off the cooking pot.').has('large cooking pot')).toBe(true)
    expect(names('I open the cabinet and look at the shelf.').has('large cooking pot')).toBe(false)
    // 3 of 4 content words match (0.75 >= 0.6) -> included; 2 of 4 (0.5 < 0.6) -> excluded
    expect(names('I grab the red metal toolbox.').has('red metal toolbox handle')).toBe(true)
    expect(names('I grab the red metal lid.').has('red metal toolbox handle')).toBe(false)

    registry.update(
      [{ item: 'package of spaghetti', state: 'on the desk', appearance: 'a clear packet of long spaghetti' }],
      2,
    )
    expect(names('I look at the desk.').has('package of spaghetti')).toBe(true)
  })
})
