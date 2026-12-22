import { mkdtemp, readdir, readFile, rm, mkdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Context } from '@deepseek-ai/cordis'
import { afterEach, describe, expect, it } from 'vitest'
import {
  EXAMPLE_ACTION,
  EXAMPLE_DESCRIPTION,
  NOT_RENDERED,
  NOTE_FOR,
  PanWorldStateService,
  STATUS_MESSAGES,
  WORLD_TOOL_SPECS,
  agentView,
  intentIn,
  intentMessage,
  parseWorldConfig,
  placeIn,
  placeMessage,
  publicFiles,
  type WorldState,
} from '../src/index.ts'

function sampleWorldState(overrides: Partial<WorldState> = {}): WorldState {
  return {
    world_id: 'w1',
    status: 'ready',
    created: '2026-12-22T00:00:00Z',
    config: parseWorldConfig(),
    description: 'A small room with a red toolbox.',
    scene: 'a small room seen from a desk',
    layout: 'the desk is against the north wall',
    camera: { position: 'standing at the desk', facing: 'north, at the desk' },
    inventory: {
      fixed_scene: ['a desk with two drawers'],
      objects: [{ name: 'secret toolbox', where: 'in the bottom drawer', count: 1, off_screen: true }],
      areas: [{ name: 'the bottom drawer', where: 'under the desk', appearance: 'plain wood' }],
    },
    placements: [{ object: 'secret toolbox', place: 'the bottom drawer', reason: 'tools go in drawers' }],
    references: [
      { name: 'secret toolbox', kind: 'object', appearance: 'red metal toolbox', state: 'in the bottom drawer', seen: false },
    ],
    renders: [],
    events: [{ t: '2026-12-22T00:00:01Z', message: 'the world is ready' }],
    final_video: null,
    error: null,
    ...overrides,
  }
}

describe('parseWorldConfig', () => {
  it('returns default values when input is omitted or null', () => {
    expect(parseWorldConfig()).toEqual({
      max_retries: 2,
      prompt_version: 'w1',
      examine_frames: 8,
      thinking: 'low',
      builder_thinking: 'high',
      history_clips: 4,
    })
    expect(parseWorldConfig(null)).toEqual(parseWorldConfig({}))
  })

  it('accepts valid overrides and boundary values', () => {
    expect(
      parseWorldConfig({
        max_retries: 0,
        prompt_version: 'w2',
        examine_frames: 2,
        thinking: 'off',
        builder_thinking: 'max',
        history_clips: 1,
      }),
    ).toEqual({
      max_retries: 0,
      prompt_version: 'w2',
      examine_frames: 2,
      thinking: 'off',
      builder_thinking: 'max',
      history_clips: 1,
    })

    expect(
      parseWorldConfig({
        max_retries: 4,
        examine_frames: 16,
        history_clips: 12,
      }),
    ).toMatchObject({ max_retries: 4, examine_frames: 16, history_clips: 12 })
  })

  it('rejects out-of-range numeric bounds with exact messages', () => {
    expect(() => parseWorldConfig({ max_retries: -1 })).toThrow('max_retries must be between 0 and 4')
    expect(() => parseWorldConfig({ max_retries: 5 })).toThrow('max_retries must be between 0 and 4')
    expect(() => parseWorldConfig({ max_retries: 1.5 })).toThrow('max_retries must be between 0 and 4')
    expect(() => parseWorldConfig({ examine_frames: 1 })).toThrow('examine_frames must be between 2 and 16')
    expect(() => parseWorldConfig({ examine_frames: 17 })).toThrow('examine_frames must be between 2 and 16')
    expect(() => parseWorldConfig({ history_clips: 0 })).toThrow('history_clips must be between 1 and 12')
    expect(() => parseWorldConfig({ history_clips: 13 })).toThrow('history_clips must be between 1 and 12')
  })

  it('rejects invalid thinking levels and non-string prompt versions', () => {
    expect(() => parseWorldConfig({ thinking: 'medium' })).toThrow('thinking must be one of off, low, high, max')
    expect(() => parseWorldConfig({ builder_thinking: 'ultra' })).toThrow(
      'builder_thinking must be one of off, low, high, max',
    )
    expect(() => parseWorldConfig({ prompt_version: 123 })).toThrow('prompt_version must be a string')
  })
})

describe('agentView and publicFiles', () => {
  it('filters all world memory, examiner issues, and raw errors out of agentView', () => {
    const state = sampleWorldState({
      renders: [
        {
          render_id: 'render01',
          number: 1,
          action: 'open the bottom drawer',
          status: 'done',
          started: '2026-12-22T00:01:00Z',
          finished: '2026-12-22T00:02:00Z',
          duration_sec: 12,
          action_state: 'done',
          video: 'renders/render01/attempt2/video.mp4',
          last_frame: 'renders/render01/attempt2/last_frame.png',
          quality: {
            rejected_attempts: 1,
            kept_after_rejection: true,
            issues: ['The bottom drawer, which holds the secret toolbox, changed colour'],
            notes: [NOTE_FOR.permanence],
          },
          clips: [{ index: 1, start_image: 'inputs/initial_image.jpg', attempts: [], accepted_attempt: 2 }],
          error: null,
        },
        {
          render_id: 'render02',
          number: 2,
          action: 'look at the desk',
          status: 'failed',
          started: '2026-12-22T00:03:00Z',
          duration_sec: null,
          action_state: null,
          video: null,
          last_frame: null,
          quality: null,
          clips: [],
          error: 'Every attempt shows something out of view: secret toolbox',
          agent_error: NOT_RENDERED,
        },
      ],
    })

    const view = agentView(state)

    expect(new Set(Object.keys(view))).toEqual(
      new Set(['world_id', 'status', 'message', 'renders', 'clips_made', 'seconds_made', 'final_video', 'error']),
    )
    expect(view.message).toBe(STATUS_MESSAGES.ready)
    expect(view.clips_made).toBe(1)
    expect(view.seconds_made).toBe(12)
    expect(view.error).toBeNull()
    expect(new Set(Object.keys(view.renders[0] ?? {}))).toEqual(
      new Set(['render_id', 'status', 'action', 'action_state', 'duration_sec', 'video', 'quality', 'error']),
    )
    expect(view.renders[0]?.quality).toEqual({
      rejected_attempts: 1,
      kept_after_rejection: true,
      notes: [NOTE_FOR.permanence],
    })
    expect(view.renders[1]?.error).toBe(NOT_RENDERED)
    expect(JSON.stringify(view)).not.toContain('secret toolbox')

    // Notes array must be a defensive copy.
    view.renders[0]?.quality?.notes.push('mutated')
    expect(state.renders[0]?.quality?.notes).toEqual([NOTE_FOR.permanence])
  })

  it('replaces any raw world setup error with the fixed failure sentence', () => {
    const failed = sampleWorldState({
      status: 'failed',
      error: 'DirectorError: builder failed while placing secret toolbox',
    })
    const view = agentView(failed)
    expect(view.message).toBe(STATUS_MESSAGES.failed)
    expect(view.error).toBe('The world could not be set up.')
    expect(JSON.stringify(view)).not.toContain('secret toolbox')
  })

  it('exposes only kept videos, last frames of done renders, and final_video via publicFiles', () => {
    const state = sampleWorldState({
      final_video: 'final.mp4',
      renders: [
        {
          render_id: 'render01',
          number: 1,
          action: 'look left',
          status: 'done',
          started: '2026-12-22T00:01:00Z',
          duration_sec: 10,
          action_state: 'done',
          video: 'renders/render01/attempt2/video.mp4',
          last_frame: 'renders/render01/attempt2/last_frame.png',
          quality: null,
          clips: [],
          error: null,
        },
        {
          render_id: 'render02',
          number: 2,
          action: 'look right',
          status: 'generating',
          started: '2026-12-22T00:02:00Z',
          duration_sec: null,
          action_state: null,
          video: 'renders/render02/attempt1/video.mp4',
          last_frame: 'renders/render02/attempt1/last_frame.png',
          quality: null,
          clips: [],
          error: null,
        },
      ],
    })

    const files = publicFiles(state)
    expect(files).toEqual(
      new Set(['renders/render01/attempt2/video.mp4', 'renders/render01/attempt2/last_frame.png', 'final.mp4']),
    )
    expect(files.has('renders/render01/attempt1/video.mp4')).toBe(false)
    expect(files.has('renders/render02/attempt1/video.mp4')).toBe(false)
    expect(files.has('world.json')).toBe(false)
  })
})

describe('placeIn, placeMessage, intentIn, intentMessage, and WORLD_TOOL_SPECS', () => {
  const NAMES_A_PLACE = [
    'A small home kitchen with white cabinets below and above the counter. There is a pantry area and cabinets stocked with dry goods, including packages of dried pasta.',
    'A workshop. The tools are kept in a drawer.',
    'A cellar with a bench.',
    'It also has a pot, stored under the counter.',
    'Cabinets holding dry goods.',
    'A room with a shelf of books.',
    'A garage with a car.',
  ]

  const JUST_WHAT_EXISTS = [
    'A small home kitchen with a wooden countertop, a two-burner gas stove, a stainless steel sink with a faucet, and white cabinets below and above the counter. It also has a cooking pot with a lid, a box of dried penne and a colander. The floor is stone tile and there is a door with a curtain.',
    EXAMPLE_DESCRIPTION,
  ]

  it('detects every description that names a place or ties a thing to one', () => {
    for (const description of NAMES_A_PLACE) {
      expect(placeIn(description), description).not.toBeNull()
    }
    expect(placeIn(NAMES_A_PLACE[0] as string)).toBe('pantry')
  })

  it('allows descriptions that state only what exists', () => {
    for (const description of JUST_WHAT_EXISTS) {
      expect(placeIn(description), description).toBeNull()
    }
  })

  it('formats placeMessage verbatim', () => {
    expect(placeMessage('pantry')).toBe(
      `Describe what exists, not where it is or what it is kept in. "pantry" names a place or ties a thing to one, and the system decides where things are. Say only that a thing exists and what it is like, for example "${EXAMPLE_DESCRIPTION}"`,
    )
  })

  const STATES_AN_INTENTION = [
    'Open the cabinet door under the counter next to the sink and look inside for a cooking pot.',
    'Wait for the water to come to a boil, then stir the cooking spaghetti once more with the fork.',
    'Press and turn the stove control knob for the burner under the pot to light the gas flame on high.',
    'Take a fork from the blue utensil basket and use it to press the spaghetti down into the water.',
    'Look around to find the pasta.',
    'Find the pasta.',
    'I want to check the cupboard.',
    'Turn to look at the cooktop.',
    'Open the drawer because the pasta might be there.',
    'Search the pantry.',
    'Take the lid off the pot, hold it under the faucet, and turn the faucet on so water runs into the pot.',
    'Look down at the counter and around the kitchen for the bag of spaghetti.',
    'Check whether the stove is on.',
    'Peek in the box for a spoon.',
  ]

  const JUST_AN_ACTION = [
    'Walk to the cooktop and open the drawer directly beneath it, then look inside.',
    'Take the lid off the pot, move the pot into the sink, and fill it about two-thirds full with water from the faucet.',
    'Lift the pot of water out of the sink and set it on the larger gas burner of the cooktop.',
    'Take the package of spaghetti from the open drawer, open it, and put a handful into the pot of water on the stove.',
    'Turn your head to the left and look at the wall.',
    'Turn 90 degrees to your left.',
    'Wait 10 seconds.',
    'Wait for 10 seconds.',
    'Wait for a moment.',
    'Hold the pot still for a moment.',
    'Press and turn the stove control knob under the pot.',
    'Reach for the handle.',
    EXAMPLE_ACTION,
  ]

  it('detects actions stating a purpose, reason, or something sought', () => {
    for (const action of STATES_AN_INTENTION) {
      expect(intentIn(action), action).not.toBeNull()
    }
    expect(intentIn('Open the cabinet and look inside for a pot.')).toBe('look inside for')
  })

  it('allows actions describing only movement, direction, duration, and where to look', () => {
    for (const action of JUST_AN_ACTION) {
      expect(intentIn(action), action).toBeNull()
    }
  })

  it('collapses whitespace and truncates long matched phrases to 40 characters', () => {
    const phrase = intentIn('Look   around   the   entire   wide   kitchen   room   surface   for the pot')
    expect(phrase).not.toBeNull()
    expect((phrase ?? '').length).toBeLessThanOrEqual(40)
    expect(phrase).not.toContain('  ')
  })

  it('formats intentMessage verbatim', () => {
    expect(intentMessage('look inside for')).toBe(
      `Describe only what to do with your body and where to look, with no intention at all. "look inside for" states a purpose, a reason or something you are seeking. Say the movement and where to look instead, for example "${EXAMPLE_ACTION}"`,
    )
  })

  it('exports exact WORLD_TOOL_SPECS for all four world tools', () => {
    const names = WORLD_TOOL_SPECS.map(spec => (spec['function'] as { name: string }).name)
    expect(names).toEqual(['setup_world', 'render_action', 'get_world', 'finish_world'])
    const setupDesc = (WORLD_TOOL_SPECS[0]?.['function'] as { description: string }).description
    const renderDesc = (WORLD_TOOL_SPECS[1]?.['function'] as { description: string }).description
    const getParams = (WORLD_TOOL_SPECS[2]?.['function'] as { parameters: { properties: { wait_seconds: { minimum: number; maximum: number } } } }).parameters
    expect(setupDesc).toContain('is refused')
    expect(renderDesc).toContain('no intention at all')
    expect(getParams.properties.wait_seconds.minimum).toBe(0)
    expect(getParams.properties.wait_seconds.maximum).toBe(280)
  })
})

describe('PanWorldStateService', () => {
  const tempDirs: string[] = []
  const contexts: Context[] = []

  afterEach(async () => {
    for (const ctx of contexts.splice(0)) {
      await ctx.fiber.dispose()
    }
    for (const dir of tempDirs.splice(0)) {
      await rm(dir, { recursive: true, force: true })
    }
  })

  async function mountService(): Promise<{ service: PanWorldStateService; root: string }> {
    const root = await mkdtemp(join(tmpdir(), 'pan-world-state-test-'))
    tempDirs.push(root)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(PanWorldStateService, { worldsRoot: root }).await()
    return { service: ctx.panWorldState, root }
  }

  it('creates world directory inputs and prompts_used with trailing newlines', async () => {
    const { service, root } = await mountService()
    const imageBytes = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10])

    const created = await service.createWorldDirectory('w-alpha', 'A small room.', imageBytes, {
      'builder_w1.md': 'Build the world.',
      'pan2_caption_reference_policy.md': 'Already terminated.\n',
    })

    expect(created.worldDir).toBe(join(root, 'w-alpha'))
    expect(created.initialImagePath).toBe(join(root, 'w-alpha', 'inputs', 'initial_image.jpg'))
    expect(await readFile(created.initialImagePath)).toEqual(imageBytes)
    expect(await readFile(join(created.worldDir, 'inputs', 'description.txt'), 'utf8')).toBe('A small room.')
    expect(await readFile(join(created.worldDir, 'prompts_used', 'builder_w1.md'), 'utf8')).toBe('Build the world.\n')
    expect(await readFile(join(created.worldDir, 'prompts_used', 'pan2_caption_reference_policy.md'), 'utf8')).toBe(
      'Already terminated.\n',
    )
  })

  it('rejects path traversal in createWorldDirectory and returns null in readState', async () => {
    const { service } = await mountService()

    await expect(
      service.createWorldDirectory('../escape', 'desc', Buffer.from('x'), {}),
    ).rejects.toThrow('Invalid worldId')
    await expect(
      service.createWorldDirectory('w1', 'desc', Buffer.from('x'), { '../bad.md': 'x' }),
    ).rejects.toThrow('Invalid prompt filename')
    expect(await service.readState('../escape')).toBeNull()
    expect(await service.readState('does-not-exist')).toBeNull()
  })

  it('saves world.json atomically without leaving .tmp files and reads it back', async () => {
    const { service, root } = await mountService()
    const worldDir = join(root, 'w1')
    const initial = sampleWorldState({ world_id: 'w1', status: 'setting_up' })
    const updated = sampleWorldState({ world_id: 'w1', status: 'ready' })

    await service.saveStateAtomic(worldDir, initial)
    await service.saveStateAtomic(worldDir, updated)

    const entries = await readdir(worldDir)
    expect(entries).toEqual(['world.json'])
    expect(await service.readState('w1')).toEqual(updated)
  })

  it('lists persisted worlds sorted lexicographically and ignores directories without world.json', async () => {
    const { service, root } = await mountService()
    const stateB = sampleWorldState({ world_id: '20261222T020000Z-bbbbbb', status: 'ready', renders: [] })
    const stateA = sampleWorldState({
      world_id: '20261222T010000Z-aaaaaa',
      status: 'rendering',
      renders: [
        {
          render_id: 'render01',
          number: 1,
          action: 'look left',
          status: 'done',
          started: '2026-12-22T01:01:00Z',
          duration_sec: 8,
          action_state: 'done',
          video: 'renders/render01/attempt1/video.mp4',
          last_frame: 'renders/render01/attempt1/last_frame.png',
          quality: null,
          clips: [],
          error: null,
        },
      ],
    })

    await service.saveStateAtomic(join(root, stateB.world_id), stateB)
    await service.saveStateAtomic(join(root, stateA.world_id), stateA)
    await mkdir(join(root, 'incomplete-dir'), { recursive: true })

    expect(await service.listWorlds()).toEqual([
      { world_id: stateA.world_id, status: 'rendering', created: stateA.created, renders: 1 },
      { world_id: stateB.world_id, status: 'ready', created: stateB.created, renders: 0 },
    ])
  })

  it('returns an empty list when worldsRoot does not yet exist', async () => {
    const nonexistent = join(tmpdir(), `pan-world-state-missing-${Date.now()}-${Math.random().toString(16).slice(2)}`)
    const ctx = new Context()
    contexts.push(ctx)
    await ctx.plugin(PanWorldStateService, { worldsRoot: nonexistent }).await()

    expect(await ctx.panWorldState.listWorlds()).toEqual([])
  })
})
