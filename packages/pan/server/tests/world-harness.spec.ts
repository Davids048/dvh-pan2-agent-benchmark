/**
 * Ported unit tests from `test_world_harness.py` (all 20 tests) exercising
 * `WorldHarnessInstance`, `WorldManager`, prompt loading, duration snapping,
 * memory/agent isolation, reveal gating, and video stitching.
 */
import { existsSync, readFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import {
  availableWorldVersions,
  CLIP_SECONDS,
  clipSecondsFor,
  framesFor,
  loadWorldPrompts,
} from '@pan/prompt-writer'
import { decodeVideoFrames } from '@pan/render'
import { agentView, NOT_RENDERED } from '@pan/world-state'
import { afterEach, describe, expect, it } from 'vitest'
import { DirectorError } from '../src/index.ts'
import {
  BUILDER_REPLY,
  captionReply,
  createDeferred,
  createTestHarness,
  decodeDataUrlBytes,
  examinedReply,
  extractPayloads,
  FRAMES,
  GOOD_SEAM,
  LEAK,
  readFileBytes,
  trackedItems,
  writerReply,
  type TestHarness,
  type TestHarnessOptions,
} from './helpers.ts'

const activeHarnesses: TestHarness[] = []

afterEach(async () => {
  while (activeHarnesses.length > 0) {
    const harness = activeHarnesses.pop()!
    await harness.dispose()
  }
})

async function setupHarness(options: TestHarnessOptions = {}): Promise<TestHarness> {
  const harness = await createTestHarness({ gateMode: 'strict', ...options })
  activeHarnesses.push(harness)
  return harness
}

describe('WorldHarness & WorldManager (ported from test_world_harness.py — 20 tests)', () => {
  it('1. the world prompts exist and name nothing about a particular scene or goal', () => {
    const prompts = loadWorldPrompts('w1')

    expect(availableWorldVersions()).toContain('w1')
    for (const role of ['builder', 'writer', 'examiner', 'transition', 'repair_check', 'restore'] as const) {
      expect(prompts[role]).toBeTypeOf('string')
      expect(prompts[role]!.length).toBeGreaterThan(0)
    }

    const text = Object.values(prompts)
      .filter((v): v is string => typeof v === 'string')
      .join(' ')
      .toLowerCase()
    for (const word of ['hob', 'burner', 'kitchen', 'pasta', 'sink', 'stove', 'boil', 'tile', 'worktop', 'packet']) {
      expect(text).not.toContain(word)
    }
    expect(
      prompts.writer.includes('you do not know its goal')
      || prompts.examiner.includes("you do not know the agent's goal"),
    ).toBe(true)
    expect(() => loadWorldPrompts('w999')).toThrow(/Unknown world prompt version/)
  })

  it('2. the renderer picks a length from 8 to 20 seconds in steps of two', () => {
    expect(CLIP_SECONDS).toEqual([8, 10, 12, 14, 16, 18, 20])
    expect([5, 8, 9, 11, 13, 19, 25, 99].map(v => clipSecondsFor(v, 20))).toEqual([
      8, 8, 8, 10, 12, 18, 20, 20,
    ])
    expect(clipSecondsFor('not a number', 20)).toBe(12)
    expect(clipSecondsFor(null, 20)).toBe(12)
    expect(clipSecondsFor(20, 12)).toBe(12)
    expect([8, 10, 20].map(s => framesFor(s, 24))).toEqual([193, 241, 481])
    expect(framesFor(8.5, 24)).toBe(4 * 51 + 1)
  })

  it('3. setup builds the memory from the image and the description and never sees a goal', async () => {
    const harness = await setupHarness({ replies: [BUILDER_REPLY] })
    const { world, worldDir, initialImagePath } = await harness.createWorldInstance()

    const state = await world.setup(
      'A small room. It also contains a toolbox, kept somewhere out of sight.',
      initialImagePath,
    )

    expect(state.status).toBe('ready')
    expect(state.error).toBeNull()
    expect(state.camera?.facing).toBe('north, at the desk')

    const refs = Object.fromEntries(world.registry.payload().map(entry => [entry.name, entry]))
    expect(refs['toolbox']?.seen).toBe(false)
    expect(refs['toolbox']?.state).toBe('in the bottom drawer')
    expect(refs['the bottom drawer']?.kind).toBe('area')
    expect(refs['the bottom drawer']?.seen).toBe(false)
    expect(refs['mug']?.seen).toBe(true)

    const sent = extractPayloads(harness.llm.calls, 'set up the world')[0]
    expect(sent).toEqual({
      description: 'A small room. It also contains a toolbox, kept somewhere out of sight.',
    })
    expect(existsSync(join(worldDir, 'world.json'))).toBe(true)
  })

  it('4. a builder that returns no inventory fails the setup', async () => {
    const harness = await setupHarness({ replies: [JSON.stringify({ scene: 'x' })] })
    const { world, initialImagePath } = await harness.createWorldInstance()

    const state = await world.setup('a room', initialImagePath)

    expect(state.status).toBe('failed')
    expect(state.error).toContain('no inventory')
  })

  it('5. one action becomes one clip of the length the writer chose and the memory follows the frames', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person opens the bottom drawer.', 12),
        captionReply(),
        examinedReply(),
      ],
    })
    const { world, worldDir, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room with a toolbox', initialImagePath)
    const render = await world.render('open the bottom drawer')

    expect(render.status).toBe('done')
    expect(render.action_state).toBe('done')
    expect(render.duration_sec).toBe(12)
    // Test world runs at 8 fps: 12 s is 12 * 8 + 1 = 97 frames.
    expect(harness.generationCalls[0]?.num_frames).toBe(97)
    const sentImageBytes = decodeDataUrlBytes(harness.generationCalls[0]!.image_reference![0]!.image_url)
    expect(sentImageBytes.equals(readFileBytes(initialImagePath))).toBe(true)

    const writer = extractPayloads(harness.llm.calls, 'text description for one clip')[0]!
    expect(writer['action']).toBe('open the bottom drawer')
    expect('plan' in writer).toBe(false)
    expect('goal' in writer).toBe(false)
    expect((writer['world'] as { camera: { facing: string } }).camera.facing).toBe('north, at the desk')

    const captionPayload = extractPayloads(harness.llm.calls, 'Video prompt rewriter').find(
      payload => 'request' in payload,
    )!
    expect(String(captionPayload['request'])).toContain('The clip lasts 12 seconds')
    expect(
      (captionPayload['references'] as Array<{ name: string }>).some(item => item.name === 'mug'),
    ).toBe(true)

    const refs = Object.fromEntries(world.registry.payload().map(entry => [entry.name, entry]))
    expect(refs['toolbox']?.seen).toBe(true)
    expect(refs['toolbox']?.appearance).toBe('a red metal toolbox with a black handle')
    expect(world.state.camera?.facing).toBe('down at the open bottom drawer')
    expect(world.history[0]?.action).toBe('open the bottom drawer')
    expect(world.currentFramePath).toBe(join(worldDir, render.last_frame!))
    expect(render.quality).toEqual({
      rejected_attempts: 0,
      kept_after_rejection: false,
      issues: [],
      notes: [],
    })
  })

  it('6. the next action starts from the last frame and the writer is shown what happened', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person opens the drawer.', 10),
        captionReply(),
        examinedReply(),
        writerReply('The person takes the toolbox out.', 14),
        captionReply(),
        GOOD_SEAM,
        examinedReply(),
      ],
    })
    const { world, worldDir, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const first = await world.render('open the bottom drawer')
    const second = await world.render('take the toolbox out of the drawer')

    const secondImageBytes = decodeDataUrlBytes(harness.generationCalls[1]!.image_reference![0]!.image_url)
    expect(secondImageBytes.equals(readFileBytes(join(worldDir, first.last_frame!)))).toBe(true)
    expect(harness.generationCalls.map(c => c.num_frames)).toEqual([81, 113])

    const writer = extractPayloads(harness.llm.calls, 'text description for one clip')[1]!
    const history = writer['history'] as Array<{ what_happened: string }>
    expect(history[0]?.what_happened).toBe('the person opens the bottom drawer')
    expect(second.duration_sec).toBe(14)
    expect(world.kept.map(k => basename(k.videoPath))).toEqual(['video.mp4', 'video.mp4'])
  })

  it('7. a clip that does more than it was asked is redrawn', async () => {
    const extras = [{ what: 'the person also picks up the mug', severity: 'major', when: '6 s' }]
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person opens the drawer and picks up the mug.'),
        captionReply(),
        examinedReply({ extras }),
        writerReply('The person opens the drawer.'),
        captionReply(),
        examinedReply(),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('open the bottom drawer')

    const attempts = render.clips[0]!.attempts
    expect(attempts.map(a => a.verdict?.['verdict'])).toEqual(['retry', 'accept'])
    expect(attempts[0]!.verdict?.['gated_by']).toBe('action')
    const issues = attempts[0]!.verdict?.['issues'] as string[]
    expect(issues[issues.length - 1]).toContain('more than was asked')
    expect(render.quality?.rejected_attempts).toBe(1)
    expect(render.quality?.kept_after_rejection).toBe(false)

    const retryPayload = extractPayloads(harness.llm.calls, 'text description for one clip')[1]!
    const prevAttempt = retryPayload['previous_attempt'] as { segment_prompt: string }
    expect(prevAttempt.segment_prompt.endsWith('picks up the mug.')).toBe(true)
    // Redraw increments seed by seed_offset = 1000
    expect(harness.generationCalls[1]!.seed! - harness.generationCalls[0]!.seed!).toBe(1000)
  })

  it('8. a clip that does not show the action is redrawn and one that stays wrong is kept and flagged', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks around.'),
        captionReply(),
        examinedReply({ action_status: 'not_shown' }),
        writerReply('The person looks around again.'),
        captionReply(),
        examinedReply({ action_status: 'not_shown' }),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('open the bottom drawer')

    expect(render.status).toBe('done')
    expect(render.action_state).toBe('not_shown')
    expect(render.quality?.kept_after_rejection).toBe(true)
    expect(render.quality?.rejected_attempts).toBe(2)
    expect(world.history[0]?.action).toBe('open the bottom drawer')
  })

  it('9. a failed render leaves the world as it was', async () => {
    const harness = await setupHarness({
      replies: [BUILDER_REPLY, 'not json', 'still not json', 'nor this'],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('open the bottom drawer')

    expect(render.status).toBe('failed')
    expect(render.error).toContain('no usable JSON')
    expect(world.state.status).toBe('ready')
    expect(world.kept).toEqual([])
    expect(world.history).toEqual([])
    expect(world.currentFramePath).toBe(initialImagePath)
    expect(harness.generationCalls).toEqual([])
  })

  it('10. an action before the world is ready is refused', async () => {
    const harness = await setupHarness({ replies: [] })
    const { world } = await harness.createWorldInstance()

    await expect(world.render('look left')).rejects.toThrow(DirectorError)
    await expect(world.render('look left')).rejects.toThrow(/not ready/)
  })

  it('11. finish stitches every clip into one video', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('One.'),
        captionReply(),
        examinedReply(),
        writerReply('Two.'),
        captionReply(),
        GOOD_SEAM,
        examinedReply(),
      ],
    })
    const { world, worldDir, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    await world.render('open the bottom drawer')
    await world.render('look at the toolbox')
    const final = await world.finish()

    expect(final).toBe('final.mp4')
    const decoded = await decodeVideoFrames(harness.ffmpeg, join(worldDir, 'final.mp4'))
    expect(decoded).toHaveLength(FRAMES + FRAMES - 1)
  })

  it('12. what the agent sees is the renders and never the memory', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person opens the drawer.', 12),
        captionReply(),
        examinedReply(),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    await world.render('open the bottom drawer')
    const view = agentView(world.state)

    expect(Object.keys(view).sort()).toEqual([
      'clips_made',
      'error',
      'final_video',
      'message',
      'renders',
      'seconds_made',
      'status',
      'world_id',
    ])
    expect(view.status).toBe('ready')
    expect(view.clips_made).toBe(1)
    expect(view.seconds_made).toBe(12)
    expect(Object.keys(view.renders[0]!).sort()).toEqual([
      'action',
      'action_state',
      'duration_sec',
      'error',
      'quality',
      'render_id',
      'status',
      'video',
    ])
    const serialized = JSON.stringify(view)
    expect(serialized).not.toContain('toolbox')
    expect(serialized.replaceAll('open the bottom drawer', '')).not.toContain('drawer')
  })

  it('13. the manager sets a world up in the background and renders one action at a time', async () => {
    const releaseBuilder = createDeferred()
    const releaseWriter = createDeferred()

    const harness = await setupHarness({
      replies: [
        async () => {
          await releaseBuilder.promise
          return BUILDER_REPLY
        },
        async () => {
          await releaseWriter.promise
          return writerReply('The person opens the drawer.', 8)
        },
        captionReply(),
        examinedReply(),
      ],
    })

    const imageBytes = await harness.makeInitialImageBytes(90)
    const worldId = await harness.manager.create('a room with a toolbox', imageBytes, {
      examine_frames: 4,
    })

    // Still setting up: render is refused.
    expect(() => harness.manager.render(worldId, 'look left')).toThrow(DirectorError)
    expect(() => harness.manager.render(worldId, 'look left')).toThrow(/not ready/)

    releaseBuilder.resolve()
    await harness.manager.setupTasks.get(worldId)

    const renderId = harness.manager.render(worldId, 'open the bottom drawer')
    // One action at a time: concurrent second render is refused.
    expect(() => harness.manager.render(worldId, 'look left')).toThrow(DirectorError)
    expect(() => harness.manager.render(worldId, 'look left')).toThrow(/not ready/)

    releaseWriter.resolve()
    await harness.manager.renderTasks.get(worldId)

    const state = (await harness.manager.get(worldId))!
    expect(state.status).toBe('ready')
    expect(renderId).toBe('render01')
    expect(state.renders[0]?.render_id).toBe('render01')
    expect(state.renders[0]?.status).toBe('done')
    expect(state.renders[0]?.duration_sec).toBe(8)

    const listed = await harness.manager.list()
    expect(listed[0]?.renders).toBe(1)
    expect(existsSync(join(harness.worldsRoot, worldId, 'prompts_used', 'builder_w1.md'))).toBe(true)
    expect(readFileSync(join(harness.worldsRoot, worldId, 'inputs', 'description.txt'), 'utf8')).toBe(
      'a room with a toolbox',
    )
    expect(harness.manager.cancel(worldId)).toBe(false)
  })

  it('14. the caption writer is never told about a hidden object the description does not name', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person opens the bottom drawer and looks at the desk.'),
        captionReply(),
        examinedReply(),
        writerReply('The person lifts the red toolbox out of the open drawer.', 10),
        captionReply(),
        GOOD_SEAM,
        examinedReply(),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    await world.render('look at the desk')
    await world.render('lift the toolbox out of the drawer')

    const captionPayloads = extractPayloads(harness.llm.calls, 'Video prompt rewriter').filter(
      payload => 'request' in payload,
    )
    const first = captionPayloads[0]!
    const second = captionPayloads[1]!

    expect(
      (first['references'] as Array<{ name: string }>).some(item => item.name === 'the bottom drawer'),
    ).toBe(true)
    expect(JSON.stringify(first)).not.toContain('toolbox')
    expect(String(first['request'])).not.toContain('not seen into view')
    expect(String(first['request'])).toContain('nothing beyond what it names')
    expect(
      (second['references'] as Array<{ name: string }>).some(item => item.name === 'toolbox'),
    ).toBe(true)
  })

  it('15. the agent is never given the examiners words or a raw error', async () => {
    const words = 'The bottom drawer, which holds the red toolbox, appears open although nothing opened it'
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks at the desk.'),
        captionReply(),
        examinedReply({
          verdict: 'retry',
          issues: [words, 'Permanence 3/5: the bottom drawer (changed)'],
        }),
        writerReply('The person looks at the desk again.'),
        captionReply(),
        examinedReply({ verdict: 'retry', issues: [words] }),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    await world.render('look at the desk')

    const view = agentView(world.state)
    const render = world.state.renders[0]!

    expect(render.quality?.kept_after_rejection).toBe(true)
    expect(render.quality?.issues.join(' ')).toContain(words)
    expect(JSON.stringify(view)).not.toContain('toolbox')
    expect(JSON.stringify(view)).not.toContain('drawer')
    expect(view.renders[0]?.quality).toEqual({
      rejected_attempts: 2,
      kept_after_rejection: true,
      notes: [],
    })
  })

  it('16. a gated clip gets a fixed sentence for the agent and never the gates own text', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks at the desk.'),
        captionReply(),
        examinedReply({ verdict: 'accept', tracked: trackedItems('changed') }),
        writerReply('The person looks at the desk again.'),
        captionReply(),
        examinedReply({ verdict: 'accept', tracked: trackedItems('changed') }),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    await world.render('look at the desk')

    const view = agentView(world.state)
    expect(view.renders[0]?.quality?.notes).toEqual([
      'Some things in the scene may look different from earlier clips.',
    ])
    expect(JSON.stringify(view)).not.toContain('item0')
  })

  it('17. a clip that shows a hidden thing its action does not bring into view is redrawn', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks at the desk.'),
        captionReply(),
        examinedReply({ reveals: LEAK }),
        writerReply('The person looks at the desk, the drawer closed.'),
        captionReply(),
        examinedReply(),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('look at the desk')

    const [first, second] = render.clips[0]!.attempts
    expect(first!.verdict?.['verdict']).toBe('retry')
    expect(first!.verdict?.['gated_by']).toBe('reveal')
    const firstIssues = first!.verdict?.['issues'] as string[]
    expect(firstIssues[firstIssues.length - 1]).toContain('does not bring into view')
    expect(second!.verdict?.['verdict']).toBe('accept')
    expect(render.status).toBe('done')

    const retry = extractPayloads(harness.llm.calls, 'text description for one clip')[1]![
      'previous_attempt'
    ] as { retry_guidance: string }
    expect(retry.retry_guidance).toContain('stay closed')
    expect(retry.retry_guidance).not.toContain('toolbox')
  })

  it('18. a reveal the action earns is allowed', async () => {
    const earned = [
      {
        name: 'toolbox',
        earned: true,
        when: '6 s',
        evidence: 'the action opens the drawer that holds it',
      },
    ]
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person opens the drawer and the toolbox is inside.'),
        captionReply(),
        examinedReply({ reveals: earned }),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('open the bottom drawer')

    expect(render.status).toBe('done')
    expect(render.clips[0]!.attempts[0]!.verdict?.['verdict']).toBe('accept')
    const refs = Object.fromEntries(world.registry.payload().map(e => [e.name, e]))
    expect(refs['toolbox']?.seen).toBe(true)
  })

  it('19. when every attempt shows a hidden thing nothing is kept and the agent is only told it failed', async () => {
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks at the desk.'),
        captionReply(),
        examinedReply({ reveals: LEAK }),
        writerReply('The person looks at the desk once more.'),
        captionReply(),
        examinedReply({ reveals: LEAK }),
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('look at the desk')

    expect(render.status).toBe('failed')
    expect(render.error).toContain('toolbox')
    expect(render.clips[0]!.attempts).toHaveLength(2)
    expect(world.kept).toEqual([])
    expect(world.history).toEqual([])
    expect(world.currentFramePath).toBe(initialImagePath)
    const refs = Object.fromEntries(world.registry.payload().map(e => [e.name, e]))
    expect(refs['toolbox']?.seen).toBe(false)

    const view = agentView(world.state)
    expect(view.renders[0]?.error).toBe(NOT_RENDERED)
    expect(view.renders[0]?.video).toBeNull()
    expect(JSON.stringify(view)).not.toContain('toolbox')
  })

  it('20. an attempt that shows a hidden thing never beats one that does not whatever it scored', async () => {
    const leaking = examinedReply({
      reveals: LEAK,
      scores: { prompt_adherence: 5, continuity: 5, plausibility: 5, visual_quality: 5 },
    })
    const cleanButRejected = examinedReply({
      verdict: 'retry',
      scores: { prompt_adherence: 2, continuity: 2, plausibility: 2, visual_quality: 2 },
    })
    const harness = await setupHarness({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks at the desk.'),
        captionReply(),
        leaking,
        writerReply('The person looks at the desk again.'),
        captionReply(),
        cleanButRejected,
      ],
    })
    const { world, initialImagePath } = await harness.createWorldInstance()

    await world.setup('a room', initialImagePath)
    const render = await world.render('look at the desk')

    expect(render.status).toBe('done')
    expect(render.clips[0]!.accepted_attempt).toBe(2)
    expect(render.quality?.kept_after_rejection).toBe(true)
  })
})
