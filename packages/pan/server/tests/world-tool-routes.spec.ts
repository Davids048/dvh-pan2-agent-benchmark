/**
 * Ported HTTP route & lint tests from `test_world_tool.py` over real `fetch`
 * against `http://127.0.0.1:${webServer.port}` mounted via Cordis `PanServerService`.
 */
import { readFileSync } from 'node:fs'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import type { AddressInfo } from 'node:net'
import { join } from 'node:path'
import type { WebServer } from '@deepseek-ai/dsh-host-webserver'
import { loadWorldPrompts } from '@pan/prompt-writer'
import {
  intentIn,
  placeIn,
  WORLD_TOOL_SPECS,
  type AgentView,
  type WorldState,
} from '@pan/world-state'
import { afterEach, describe, expect, it } from 'vitest'
import { registerPanRoutes } from '../src/routes.ts'
import {
  BUILDER_REPLY,
  captionReply,
  createDeferred,
  createTestHarness,
  examinedReply,
  GOOD_SEAM,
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

async function bootServer(options: TestHarnessOptions = {}): Promise<TestHarness> {
  const harness = await createTestHarness({
    gateMode: 'strict',
    pollIntervalMs: 20,
    ...options,
  })
  activeHarnesses.push(harness)
  return harness
}

async function createWorldBody(
  harness: TestHarness,
  overrides: Record<string, unknown> = {},
): Promise<Record<string, unknown>> {
  const imageBytes = await harness.makeInitialImageBytes(90)
  return {
    description: ' a small room ',
    initial_image_base64: imageBytes.toString('base64'),
    config: { examine_frames: 4, max_retries: 1 },
    ...overrides,
  }
}

async function postJson(
  url: string,
  body: unknown,
  headers: Record<string, string> = {},
): Promise<{ status: number; json: Record<string, unknown> }> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json', ...headers },
    body: JSON.stringify(body),
  })
  return { status: res.status, json: (await res.json()) as Record<string, unknown> }
}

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
] as const

const JUST_AN_ACTION = [
  'Walk to the cooktop and open the drawer directly beneath it, then look inside.',
  'Take the lid off the pot, move the pot into the sink, and fill it about two-thirds full with water from the faucet.',
  'Lift the pot of water out of the sink and set it on the larger gas burner of the cooktop.',
  'Take the package of spaghetti from the open drawer, open it, and put a handful into the pot of water on the stove.',
  'Turn your head to the left and look at the wall.',
  'Turn 90 degrees to your left.',
  'Wait 10 seconds.',
  'Wait for 10 seconds.',
  'Hold the pot still for a moment.',
  'Press and turn the stove control knob under the pot.',
  'Reach for the handle.',
  'Open the cabinet door under the sink and look inside.',
] as const

const NAMES_A_PLACE = [
  'A small home kitchen with white cabinets below and above the counter. There is a pantry area and cabinets stocked with dry goods, including packages of dried pasta.',
  'A workshop. The tools are kept in a drawer.',
  'A cellar with a bench.',
  'It also has a pot, stored under the counter.',
  'Cabinets holding dry goods.',
  'A room with a shelf of books.',
  'A garage with a car.',
] as const

const JUST_WHAT_EXISTS = [
  'A small home kitchen with a wooden countertop, a two-burner gas stove, a stainless steel sink with a faucet, and white cabinets below and above the counter. It also has a cooking pot with a lid, a box of dried penne and a colander. The floor is stone tile and there is a door with a curtain.',
  'A small workshop with a bench and a clamp. It also has a hand drill, a box of screws and a tape measure.',
] as const

describe('PAN server HTTP routes (ported from test_world_tool.py)', () => {
  it('1. GET /readyz reports ready status', async () => {
    const harness = await bootServer()
    const res = await fetch(`${harness.baseUrl}/readyz`)

    expect(res.status).toBe(200)
    expect(await res.json()).toEqual({ status: 'ready' })
  })

  it('2. GET /tool/world-spec lists the four tools and the prompt versions', async () => {
    const harness = await bootServer()
    const res = await fetch(`${harness.baseUrl}/tool/world-spec`)

    expect(res.status).toBe(200)
    const spec = (await res.json()) as {
      tools: Array<{ function: { name: string } }>
      prompt_versions: string[]
    }
    expect(spec.tools.map(t => t.function.name)).toEqual([
      'setup_world',
      'render_action',
      'get_world',
      'finish_world',
    ])
    expect(spec.prompt_versions).toContain('w1')
    expect(spec.tools).toEqual(WORLD_TOOL_SPECS)
  })

  it('3. POST /tool/worlds creates a world from a description and image with 202', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const body = await createWorldBody(harness)

    const { status, json } = await postJson(`${harness.baseUrl}/tool/worlds`, body)

    expect(status).toBe(202)
    expect(json['status']).toBe('setting_up')
    const worldId = String(json['world_id'])
    expect(worldId.length).toBeGreaterThan(0)

    await harness.server.waitForIdle(worldId)
    expect(readFileSync(join(harness.worldsRoot, worldId, 'inputs', 'description.txt'), 'utf8')).toBe(
      'a small room',
    )
    expect(readFileSync(join(harness.worldsRoot, worldId, 'inputs', 'initial_image.jpg')).length).toBeGreaterThan(0)
  })

  it('4. POST /tool/worlds rejects whitespace-only description with 422', async () => {
    const harness = await bootServer()
    const body = await createWorldBody(harness, { description: '   ' })

    const { status, json } = await postJson(`${harness.baseUrl}/tool/worlds`, body)

    expect(status).toBe(422)
    expect(String(json['detail'])).toContain('empty')
    expect(await harness.manager.list()).toEqual([])
  })

  it('5. POST /tool/worlds rejects invalid base64 with 422', async () => {
    const harness = await bootServer()
    const body = await createWorldBody(harness, { initial_image_base64: '!!!' })

    const { status, json } = await postJson(`${harness.baseUrl}/tool/worlds`, body)

    expect(status).toBe(422)
    expect(String(json['detail'])).toContain('base64')
    expect(await harness.manager.list()).toEqual([])
  })

  it('6. POST /tool/worlds rejects empty base64 with 422', async () => {
    const harness = await bootServer()
    const body = await createWorldBody(harness, { initial_image_base64: '' })

    const { status, json } = await postJson(`${harness.baseUrl}/tool/worlds`, body)

    expect(status).toBe(422)
    expect(String(json['detail'])).toContain('empty')
    expect(await harness.manager.list()).toEqual([])
  })

  it('7. POST /tool/worlds rejects unknown prompt_version with 422', async () => {
    const harness = await bootServer()
    const body = await createWorldBody(harness, { config: { prompt_version: 'w999' } })

    const { status, json } = await postJson(`${harness.baseUrl}/tool/worlds`, body)

    expect(status).toBe(422)
    expect(String(json['detail'])).toContain('w999')
  })

  it('8. POST /tool/worlds refuses a description that names a place and accepts what-exists descriptions', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const refusedBody = await createWorldBody(harness, { description: NAMES_A_PLACE[0] })
    const acceptedBody = await createWorldBody(harness, { description: JUST_WHAT_EXISTS[1] })

    const refused = await postJson(`${harness.baseUrl}/tool/worlds`, refusedBody)
    expect(refused.status).toBe(422)
    expect(String(refused.json['detail'])).toContain('decides where things are')

    const accepted = await postJson(`${harness.baseUrl}/tool/worlds`, acceptedBody)
    expect(accepted.status).toBe(202)
    const worldId = String(accepted.json['world_id'])
    await harness.server.waitForIdle(worldId)
    expect(readFileSync(join(harness.worldsRoot, worldId, 'inputs', 'description.txt'), 'utf8')).toBe(
      JUST_WHAT_EXISTS[1],
    )
  })

  it('9. GET /tool/worlds lists persisted world summaries', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const res = await fetch(`${harness.baseUrl}/tool/worlds`)
    expect(res.status).toBe(200)
    const body = (await res.json()) as { worlds: Array<{ world_id: string; status: string; renders: number }> }
    expect(body.worlds).toHaveLength(1)
    expect(body.worlds[0]?.world_id).toBe(worldId)
    expect(body.worlds[0]?.status).toBe('ready')
    expect(body.worlds[0]?.renders).toBe(0)
  })

  it('10. GET /tool/worlds/:id returns 404 for an unknown world', async () => {
    const harness = await bootServer()
    const res = await fetch(`${harness.baseUrl}/tool/worlds/nope`)

    expect(res.status).toBe(404)
  })

  it('11. GET /tool/worlds/:id returns the agents view with clips and never leaks memory', async () => {
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks to the left.', 12),
        captionReply(),
        examinedReply(),
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const queued = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look left',
    })
    expect(queued.status).toBe(202)
    await harness.server.waitForIdle(worldId)

    const res = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}`)
    expect(res.status).toBe(200)
    const view = (await res.json()) as AgentView
    expect(view.renders[0]?.action).toBe('look left')
    expect(view.clips_made).toBe(1)
    const serialized = JSON.stringify(view)
    expect(serialized).not.toContain('toolbox')
    expect(serialized).not.toContain('inventory')
    expect(serialized).not.toContain('references')
  })

  it('12. GET /tool/worlds/:id?full=1 returns 403 when operatorToken is unset or empty', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY], operatorToken: '' })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const noHeader = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?full=1`)
    expect(noHeader.status).toBe(403)

    const emptyHeader = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?full=1`, {
      headers: { 'x-operator-token': '' },
    })
    expect(emptyHeader.status).toBe(403)
  })

  it('13. GET /tool/worlds/:id?full=1 rejects wrong token with 403 and serves full state for valid x-operator-token', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY], operatorToken: 's3cret' })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const missing = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?full=1`)
    expect(missing.status).toBe(403)

    const wrong = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?full=1`, {
      headers: { 'x-operator-token': 'wrong' },
    })
    expect(wrong.status).toBe(403)

    const fullRes = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?full=1`, {
      headers: { 'x-operator-token': 's3cret' },
    })
    expect(fullRes.status).toBe(200)
    const full = (await fullRes.json()) as WorldState
    expect(full.inventory?.objects.some(o => o.name === 'toolbox')).toBe(true)

    // The agent view without full=1 remains filtered.
    const agentRes = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}`)
    expect(JSON.stringify(await agentRes.json())).not.toContain('toolbox')
  })

  it('14. GET /tool/worlds/:id?wait=280 on an idle ready world returns immediately', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const started = performance.now()
    const res = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?wait=280`)
    const elapsedMs = performance.now() - started

    expect(res.status).toBe(200)
    const body = (await res.json()) as AgentView
    expect(body.status).toBe('ready')
    expect(elapsedMs).toBeLessThan(1000)
  })

  it('15. GET /tool/worlds/:id?wait=280 long-polls during an active render and returns early when done', async () => {
    const writerEntered = createDeferred()
    const releaseWriter = createDeferred()
    const harness = await bootServer({
      pollIntervalMs: 20,
      replies: [
        BUILDER_REPLY,
        async () => {
          writerEntered.resolve()
          await releaseWriter.promise
          return writerReply('The person looks left.', 10)
        },
        captionReply(),
        examinedReply(),
      ],
    })

    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const queued = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look left',
    })
    expect(queued.status).toBe(202)
    await writerEntered.promise

    const started = performance.now()
    const pollPromise = fetch(`${harness.baseUrl}/tool/worlds/${worldId}?wait=280`)
    await new Promise(resolve => setTimeout(resolve, 60))
    releaseWriter.resolve()

    const res = await pollPromise
    const elapsedMs = performance.now() - started
    expect(res.status).toBe(200)
    const view = (await res.json()) as AgentView
    expect(view.status).toBe('ready')
    expect(view.renders[0]?.status).toBe('done')
    expect(elapsedMs).toBeGreaterThanOrEqual(50)
    expect(elapsedMs).toBeLessThan(10_000)

    // Subsequent wait on the now-idle world returns immediately without polling.
    const idleStarted = performance.now()
    const idleRes = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}?wait=280`)
    expect(idleRes.status).toBe(200)
    expect(((await idleRes.json()) as AgentView).status).toBe('ready')
    expect(performance.now() - idleStarted).toBeLessThan(500)
  })

  it('16. POST /tool/worlds/:id/renders collapses whitespace and queues render01 with 202', async () => {
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks to the left.', 12),
        captionReply(),
        examinedReply(),
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const ok = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: '  look   to the left ',
    })
    expect(ok.status).toBe(202)
    expect(ok.json).toEqual({ world_id: worldId, render_id: 'render01', status: 'queued' })

    await harness.server.waitForIdle(worldId)
    const state = (await harness.manager.get(worldId))!
    expect(state.renders[0]?.action).toBe('look to the left')
  })

  it('17. POST /tool/worlds/:id/renders returns 404 for unknown world', async () => {
    const harness = await bootServer()
    const res = await postJson(`${harness.baseUrl}/tool/worlds/nope/renders`, { action: 'look left' })

    expect(res.status).toBe(404)
  })

  it('18. POST /tool/worlds/:id/renders returns 422 for empty action', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const res = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, { action: '   ' })
    expect(res.status).toBe(422)
    expect(String(res.json['detail'])).toContain('empty')
  })

  it('19. POST /tool/worlds/:id/renders returns 422 for action longer than 600 chars', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const res = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'x'.repeat(601),
    })
    expect(res.status).toBe(422)
    expect(String(res.json['detail'])).toContain('600')
  })

  it('20. POST /tool/worlds/:id/renders refuses an intention with 422 and accepts a plain action', async () => {
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks in the drawer.', 10),
        captionReply(),
        examinedReply(),
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const refused = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look in the drawer to find the pot',
    })
    expect(refused.status).toBe(422)
    expect(String(refused.json['detail'])).toContain('no intention at all')

    const accepted = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look in the drawer',
    })
    expect(accepted.status).toBe(202)
    await harness.server.waitForIdle(worldId)
    expect((await harness.manager.get(worldId))?.renders[0]?.action).toBe('look in the drawer')
  })

  it('21. POST /tool/worlds/:id/renders returns 409 while setting_up', async () => {
    const releaseBuilder = createDeferred()
    const harness = await bootServer({
      replies: [
        async () => {
          await releaseBuilder.promise
          return BUILDER_REPLY
        },
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])

    const busy = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look left',
    })
    expect(busy.status).toBe(409)

    releaseBuilder.resolve()
    await harness.server.waitForIdle(worldId)
  })

  it('22. POST /tool/worlds/:id/renders returns 409 while rendering', async () => {
    const writerEntered = createDeferred()
    const releaseWriter = createDeferred()
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        async () => {
          writerEntered.resolve()
          await releaseWriter.promise
          return writerReply('The person looks left.', 10)
        },
        captionReply(),
        examinedReply(),
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const first = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look left',
    })
    expect(first.status).toBe(202)
    await writerEntered.promise

    const second = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look right',
    })
    expect(second.status).toBe(409)

    releaseWriter.resolve()
    await harness.server.waitForIdle(worldId)
  })

  it('23. POST /tool/worlds/:id/finish returns 404 for unknown world', async () => {
    const harness = await bootServer()
    const res = await postJson(`${harness.baseUrl}/tool/worlds/nope/finish`, {})

    expect(res.status).toBe(404)
  })

  it('24. POST /tool/worlds/:id/finish returns 409 when no clip has been made yet', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const res = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/finish`, {})
    expect(res.status).toBe(409)
  })

  it('25. POST /tool/worlds/:id/finish returns 409 while setting_up (world not ready)', async () => {
    const releaseSetup = createDeferred()
    const harness = await bootServer({
      replies: [
        async () => {
          await releaseSetup.promise
          return BUILDER_REPLY
        },
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])

    const busyFinish = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/finish`, {})
    expect(busyFinish.status).toBe(409)
    expect(String(busyFinish.json['detail'])).toContain('wait until it is ready')

    releaseSetup.resolve()
    await harness.server.waitForIdle(worldId)
  })

  it('26. POST /tool/worlds/:id/finish returns 409 immediately while rendering and 409 with no clip after cancel', async () => {
    const writerEntered = createDeferred()
    const releaseWriter = createDeferred()
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        async () => {
          writerEntered.resolve()
          await releaseWriter.promise
          return writerReply('The person looks left.', 10)
        },
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, { action: 'look left' })
    await writerEntered.promise

    // Finish called while rendering is rejected immediately with 409 instead of slipping behind or ahead.
    const busyFinish = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/finish`, {})
    expect(busyFinish.status).toBe(409)
    expect(String(busyFinish.json['detail'])).toContain('wait until it is ready')

    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/cancel`, {})
    releaseWriter.resolve()
    await harness.server.waitForIdle(worldId)

    const emptyFinish = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/finish`, {})
    expect(emptyFinish.status).toBe(409)
    expect(String(emptyFinish.json['detail'])).toContain('no clip')
  })

  it('27. POST /tool/worlds/:id/finish stitches clips and returns { world_id, final_video }', async () => {
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        writerReply('The person looks left.', 10),
        captionReply(),
        examinedReply(),
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, { action: 'look left' })
    await harness.server.waitForIdle(worldId)

    const finished = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/finish`, {})
    expect(finished.status).toBe(200)
    expect(finished.json).toEqual({ world_id: worldId, final_video: 'final.mp4' })
  })

  it('28. POST /tool/worlds/:id/cancel returns 404 for unknown world and cancelling: false when idle', async () => {
    const harness = await bootServer({ replies: [BUILDER_REPLY] })
    const notFound = await postJson(`${harness.baseUrl}/tool/worlds/nope/cancel`, {})
    expect(notFound.status).toBe(404)

    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const idleCancel = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/cancel`, {})
    expect(idleCancel.status).toBe(200)
    expect(idleCancel.json).toEqual({ world_id: worldId, cancelling: false })
  })

  it('29. POST /tool/worlds/:id/cancel returns cancelling: true during active render and stops cleanly', async () => {
    const writerEntered = createDeferred()
    const releaseWriter = createDeferred()
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        async () => {
          writerEntered.resolve()
          await releaseWriter.promise
          return writerReply('The person looks left.', 10)
        },
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    const queued = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, {
      action: 'look left',
    })
    expect(queued.status).toBe(202)
    await writerEntered.promise

    const cancelled = await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/cancel`, {})
    expect(cancelled.status).toBe(200)
    expect(cancelled.json).toEqual({ world_id: worldId, cancelling: true })

    releaseWriter.resolve()
    await harness.server.waitForIdle(worldId)

    const state = (await harness.manager.get(worldId))!
    expect(state.status).toBe('ready')
    expect(state.renders[0]?.status).toBe('cancelled')
    expect(harness.generationCalls).toEqual([])
  })

  it('30. GET /tool/worlds/:id/files/* serves only kept clips, last_frame, and final.mp4 — never rejected attempts, memory, traces, or traversal', async () => {
    const examine2Entered = createDeferred()
    const releaseExamine2 = createDeferred()
    const harness = await bootServer({
      replies: [
        BUILDER_REPLY,
        // Render 1: attempt 1 rejected (not_shown), attempt 2 accepted.
        writerReply('The person stands still.', 10),
        captionReply(),
        examinedReply({ action_status: 'not_shown' }),
        writerReply('The person looks left.', 10),
        captionReply(),
        examinedReply(),
        // Render 2: pauses during examining so its attempt1 video exists on disk while in progress.
        writerReply('The person looks right.', 10),
        captionReply(),
        GOOD_SEAM,
        async () => {
          examine2Entered.resolve()
          await releaseExamine2.promise
          return examinedReply()
        },
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, { action: 'look left' })
    await harness.server.waitForIdle(worldId)
    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/finish`, {})

    const worldDir = join(harness.worldsRoot, worldId)

    // Kept video, kept last_frame, and final.mp4 are served with exact bytes.
    const keptVideo = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}/files/renders/render01/attempt2/video.mp4`)
    expect(keptVideo.status).toBe(200)
    expect(keptVideo.headers.get('content-type')).toBe('video/mp4')
    expect(Buffer.from(await keptVideo.arrayBuffer()).equals(
      readFileSync(join(worldDir, 'renders/render01/attempt2/video.mp4')),
    )).toBe(true)

    const keptFrame = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}/files/renders/render01/attempt2/last_frame.png`)
    expect(keptFrame.status).toBe(200)
    expect(keptFrame.headers.get('content-type')).toBe('image/png')
    expect(Buffer.from(await keptFrame.arrayBuffer()).equals(
      readFileSync(join(worldDir, 'renders/render01/attempt2/last_frame.png')),
    )).toBe(true)

    const finalVideo = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}/files/final.mp4`)
    expect(finalVideo.status).toBe(200)
    expect(Buffer.from(await finalVideo.arrayBuffer()).equals(
      readFileSync(join(worldDir, 'final.mp4')),
    )).toBe(true)

    // Rejected attempts, operator files, traces, and path traversal are all refused with 404.
    const forbiddenPaths = [
      'renders/render01/attempt1/video.mp4',
      'renders/render01/attempt1/last_frame.png',
      'world.json',
      'traces/harness.jsonl',
      'renders/render01/attempt2/caption.json',
      'renders/render01/attempt2/verdict.json',
      '../secret',
      '%2e%2e%2fsecret',
      'renders/render01/attempt2/../../../world.json',
      'renders/render01/attempt2/%2e%2e/%2e%2e/%2e%2e/world.json',
    ]
    for (const relPath of forbiddenPaths) {
      const res = await fetch(`${harness.baseUrl}/tool/worlds/${worldId}/files/${relPath}`)
      expect(res.status, `expected 404 for ${relPath}`).toBe(404)
    }

    // A clip that is still being made (video.mp4 exists on disk, render not yet done) is not served.
    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, { action: 'look right' })
    await examine2Entered.promise
    const inProgressVideo = await fetch(
      `${harness.baseUrl}/tool/worlds/${worldId}/files/renders/render02/attempt1/video.mp4`,
    )
    expect(inProgressVideo.status).toBe(404)

    releaseExamine2.resolve()
    await harness.server.waitForIdle(worldId)
  })

  it('36. C3 regression: GET /tool/worlds/:id?wait=280 responds 200 after req stream drains and becomes destroyed', async () => {
    const writerEntered = createDeferred()
    const releaseWriter = createDeferred()
    const harness = await bootServer({
      pollIntervalMs: 20,
      replies: [
        BUILDER_REPLY,
        async () => {
          writerEntered.resolve()
          await releaseWriter.promise
          return writerReply('The person looks left.', 10)
        },
        captionReply(),
        examinedReply(),
      ],
    })
    const created = await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))
    const worldId = String(created.json['world_id'])
    await harness.server.waitForIdle(worldId)

    await postJson(`${harness.baseUrl}/tool/worlds/${worldId}/renders`, { action: 'look left' })
    await writerEntered.promise

    // Mount registerPanRoutes on a raw node:http server that explicitly drains req to `close`
    // (`req.destroyed === true`) before invoking the long-poll handler.
    let toolHandler: ((req: IncomingMessage, res: ServerResponse) => Promise<void> | void) | undefined
    const fakeWebServer = {
      register(entry: { path: string; handler: (req: IncomingMessage, res: ServerResponse) => Promise<void> | void }) {
        if (entry.path === '/tool') {
          toolHandler = entry.handler
        }
        return () => undefined
      },
    } as unknown as WebServer

    registerPanRoutes(fakeWebServer, {
      manager: harness.manager,
      availablePromptVersions: () => ['w1'],
      operatorToken: '',
      maxWaitSeconds: 280,
      maxActionChars: 600,
      pollIntervalMs: 20,
    })

    if (toolHandler === undefined) {
      throw new Error('Expected /tool handler to be registered')
    }
    const activeToolHandler = toolHandler

    let reqWasDestroyedBeforePoll = false
    const rawServer = createServer((req, res) => {
      void (async () => {
        await new Promise<void>((resolveDrain) => {
          if (req.destroyed) {
            resolveDrain()
            return
          }
          req.once('close', () => { resolveDrain() })
          req.resume()
        })
        reqWasDestroyedBeforePoll = req.destroyed
        await activeToolHandler(req, res)
      })()
    })

    await new Promise<void>((resolveListen) => {
      rawServer.listen(0, '127.0.0.1', () =>{  resolveListen() })
    })
    try {
      const port = (rawServer.address() as AddressInfo).port
      const pollPromise = fetch(`http://127.0.0.1:${port}/tool/worlds/${worldId}?wait=280`)
      await new Promise(resolve => setTimeout(resolve, 60))
      releaseWriter.resolve()

      const res = await pollPromise
      expect(reqWasDestroyedBeforePoll).toBe(true)
      expect(res.status).toBe(200)
      const view = (await res.json()) as AgentView
      expect(view.status).toBe('ready')
      expect(view.renders[0]?.status).toBe('done')
    } finally {
      await new Promise<void>(resolveClose => rawServer.close(() =>{  resolveClose() }))
    }
  })

  it('37. C4 regression: GET /tool/worlds/<B>?wait=280 immediately after POST /renders waits even while queued on GPU slot behind World A', async () => {
    const worldAWriterEntered = createDeferred()
    const releaseWorldA = createDeferred()
    const harness = await bootServer({
      pollIntervalMs: 20,
      replies: [
        BUILDER_REPLY,
        BUILDER_REPLY,
        // World A render
        async () => {
          worldAWriterEntered.resolve()
          await releaseWorldA.promise
          return writerReply('World A looks left.', 10)
        },
        captionReply(),
        examinedReply(),
        // World B render (starts only after World A releases the GPU slot)
        writerReply('World B looks right.', 10),
        captionReply(),
        examinedReply(),
      ],
    })

    const worldA = String((await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))).json['world_id'])
    await harness.server.waitForIdle(worldA)
    const worldB = String((await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))).json['world_id'])
    await harness.server.waitForIdle(worldB)

    // World A acquires the GPU slot and blocks inside writeSegment.
    const queuedA = await postJson(`${harness.baseUrl}/tool/worlds/${worldA}/renders`, { action: 'look left' })
    expect(queuedA.status).toBe(202)
    await worldAWriterEntered.promise

    // World B queues behind World A; an immediate long-poll MUST observe rendering/queued and block.
    const queuedB = await postJson(`${harness.baseUrl}/tool/worlds/${worldB}/renders`, { action: 'look right' })
    expect(queuedB.status).toBe(202)

    let pollBResolved = false
    const pollBPromise = fetch(`${harness.baseUrl}/tool/worlds/${worldB}?wait=280`).then(async (res) => {
      pollBResolved = true
      return { status: res.status, view: (await res.json()) as AgentView }
    })

    await new Promise(resolve => setTimeout(resolve, 80))
    expect(pollBResolved).toBe(false)

    releaseWorldA.resolve()
    const { status, view } = await pollBPromise
    expect(status).toBe(200)
    expect(view.status).toBe('ready')
    expect(view.renders[0]?.status).toBe('done')
    await harness.server.waitForIdle()
  })

  it('38. C4 regression: POST /tool/worlds/<B>/finish immediately after POST /renders returns 409 while queued on GPU slot', async () => {
    const worldAWriterEntered = createDeferred()
    const releaseWorldA = createDeferred()
    const harness = await bootServer({
      pollIntervalMs: 20,
      replies: [
        BUILDER_REPLY,
        BUILDER_REPLY,
        async () => {
          worldAWriterEntered.resolve()
          await releaseWorldA.promise
          return writerReply('World A looks left.', 10)
        },
        captionReply(),
        examinedReply(),
        writerReply('World B looks right.', 10),
        captionReply(),
        examinedReply(),
      ],
    })

    const worldA = String((await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))).json['world_id'])
    await harness.server.waitForIdle(worldA)
    const worldB = String((await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))).json['world_id'])
    await harness.server.waitForIdle(worldB)

    await postJson(`${harness.baseUrl}/tool/worlds/${worldA}/renders`, { action: 'look left' })
    await worldAWriterEntered.promise

    const queuedB = await postJson(`${harness.baseUrl}/tool/worlds/${worldB}/renders`, { action: 'look right' })
    expect(queuedB.status).toBe(202)

    // Finish on World B while queued behind World A must immediately reject with 409.
    const finishB = await postJson(`${harness.baseUrl}/tool/worlds/${worldB}/finish`, {})
    expect(finishB.status).toBe(409)
    expect(String(finishB.json['detail'])).toContain('wait until it is ready')

    releaseWorldA.resolve()
    await harness.server.waitForIdle()
    expect((await harness.manager.get(worldB))?.renders[0]?.status).toBe('done')
  })

  it('39. C7b regression: cancelling a render queued on withGpuSlot() stops immediately on slot acquire with zero Kimi write_segment calls', async () => {
    const worldAWriterEntered = createDeferred()
    const releaseWorldA = createDeferred()
    const harness = await bootServer({
      pollIntervalMs: 20,
      replies: [
        BUILDER_REPLY,
        BUILDER_REPLY,
        // Only World A has replies queued — if World B made any write_segment call, the fake endpoint would throw!
        async () => {
          worldAWriterEntered.resolve()
          await releaseWorldA.promise
          return writerReply('World A looks left.', 10)
        },
        captionReply(),
        examinedReply(),
      ],
    })

    const worldA = String((await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))).json['world_id'])
    await harness.server.waitForIdle(worldA)
    const worldB = String((await postJson(`${harness.baseUrl}/tool/worlds`, await createWorldBody(harness))).json['world_id'])
    await harness.server.waitForIdle(worldB)

    await postJson(`${harness.baseUrl}/tool/worlds/${worldA}/renders`, { action: 'look left' })
    await worldAWriterEntered.promise

    const queuedB = await postJson(`${harness.baseUrl}/tool/worlds/${worldB}/renders`, { action: 'open the drawer' })
    expect(queuedB.status).toBe(202)

    const cancelledB = await postJson(`${harness.baseUrl}/tool/worlds/${worldB}/cancel`, {})
    expect(cancelledB.status).toBe(200)
    expect(cancelledB.json).toEqual({ world_id: worldB, cancelling: true })

    releaseWorldA.resolve()
    await harness.server.waitForIdle()

    const stateA = (await harness.manager.get(worldA))!
    const stateB = (await harness.manager.get(worldB))!
    expect(stateA.renders[0]?.status).toBe('done')
    expect(stateB.status).toBe('ready')
    expect(stateB.renders[0]?.status).toBe('cancelled')

    const writerCalls = harness.llm.calls.filter(
      call => typeof call.messages[0]?.content === 'string' && call.messages[0].content.includes('text description for one clip'),
    )
    expect(writerCalls).toHaveLength(1)
  })
})

describe('Intent & place lints and tool-spec/prompt boundaries (ported from test_world_tool.py)', () => {
  it('31. every action stating a purpose, reason, or something sought is caught by intentIn', () => {
    for (const action of STATES_AN_INTENTION) {
      expect(intentIn(action), `expected intentIn to catch: ${action}`).not.toBeNull()
    }
  })

  it('32. every movement-only action is left alone by intentIn', () => {
    for (const action of JUST_AN_ACTION) {
      expect(intentIn(action), `expected intentIn to allow: ${action}`).toBeNull()
    }
  })

  it('33. every description naming a place or tying a thing to one is caught by placeIn', () => {
    for (const description of NAMES_A_PLACE) {
      expect(placeIn(description), `expected placeIn to catch: ${description}`).not.toBeNull()
    }
  })

  it('34. every what-exists description is left alone by placeIn', () => {
    for (const description of JUST_WHAT_EXISTS) {
      expect(placeIn(description), `expected placeIn to allow: ${description}`).toBeNull()
    }
  })

  it('35. tool specs and builder prompt enforce the action-no-intention and harness-decides-places contracts', () => {
    const renderTool = WORLD_TOOL_SPECS.find(
      t => (t['function'] as { name: string }).name === 'render_action',
    ) as { function: { description: string } }
    expect(renderTool.function.description).toContain('no intention at all')

    const setupTool = WORLD_TOOL_SPECS.find(
      t => (t['function'] as { name: string }).name === 'setup_world',
    ) as { function: { description: string } }
    expect(setupTool.function.description).toContain('is refused')

    const builder = loadWorldPrompts('w1').builder.split(/\s+/).join(' ')
    expect(builder).toContain('guess about the world, not information about it')
    expect(builder).toContain('do not take that as its place')
    expect(builder).toContain('one place only')
    expect(builder).not.toContain('If the description names a place, use it')
  })
})
