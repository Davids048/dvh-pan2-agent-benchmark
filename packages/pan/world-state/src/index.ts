import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'
import { Service, type Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import type { WorldState, WorldSummary } from './types.ts'

export * from './lints.ts'
export * from './references.ts'
export type * from './types.ts'
export * from './view.ts'

export const WORLD_STATE_FILE = 'world.json'

declare module '@deepseek-ai/cordis' {
  interface Context {
    panWorldState: PanWorldStateService
  }
}

export interface Config {
  /** Root directory under which world directories (`<worldsRoot>/<world_id>/`) are persisted. */
  worldsRoot: string
}

export const Config: z<Config> = z.object({
  worldsRoot: z.string().required(),
})

function isSafeSegment(name: string): boolean {
  return name.length > 0 && name !== '.' && name !== '..' && !name.includes('/') && !name.includes('\\') && !name.includes('\0')
}

function isWithinRoot(root: string, target: string): boolean {
  const rel = relative(resolve(root), resolve(target))
  return rel.length > 0 && !rel.startsWith('..') && !isAbsolute(rel) && !rel.startsWith(sep)
}

export class PanWorldStateService extends Service {
  static Config = Config

  readonly worldsRoot: string
  private tmpSeq = 0

  constructor(ctx: Context, config: Config) {
    super(ctx, 'panWorldState')
    this.worldsRoot = config.worldsRoot
  }

  /**
   * Atomically persist `world.json` inside `worldDir` by writing a sibling `.tmp` file and renaming it into place.
   */
  async saveStateAtomic(worldDir: string, state: WorldState): Promise<void> {
    await mkdir(worldDir, { recursive: true })
    const targetPath = join(worldDir, WORLD_STATE_FILE)
    const tmpPath = join(worldDir, `${WORLD_STATE_FILE}.${process.pid}-${++this.tmpSeq}.tmp`)
    const serialized = JSON.stringify(state, null, 2)
    try {
      await writeFile(tmpPath, serialized, 'utf8')
      await rename(tmpPath, targetPath)
    } catch (error) {
      await rm(tmpPath, { force: true }).catch(() => undefined)
      throw error
    }
  }

  /**
   * Read `world.json` for `worldId`, or return `null` if the world does not exist.
   */
  async readState(worldId: string): Promise<WorldState | null> {
    if (!isSafeSegment(worldId)) return null
    const worldDir = join(this.worldsRoot, worldId)
    if (!isWithinRoot(this.worldsRoot, worldDir)) return null
    const statePath = join(worldDir, WORLD_STATE_FILE)
    try {
      const text = await readFile(statePath, 'utf8')
      return JSON.parse(text) as WorldState
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return null
      throw error
    }
  }

  /**
   * List summaries of every persisted world under `worldsRoot`, sorted lexicographically by directory name.
   */
  async listWorlds(): Promise<WorldSummary[]> {
    let entries
    try {
      entries = await readdir(this.worldsRoot, { withFileTypes: true })
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return []
      throw error
    }
    const dirNames = entries
      .filter(entry => entry.isDirectory())
      .map(entry => entry.name)
      .sort((a, b) => (a < b ? -1 : a > b ? 1 : 0))

    const summaries: WorldSummary[] = []
    for (const dirName of dirNames) {
      const statePath = join(this.worldsRoot, dirName, WORLD_STATE_FILE)
      let text: string
      try {
        text = await readFile(statePath, 'utf8')
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'ENOENT') continue
        throw error
      }
      const state = JSON.parse(text) as WorldState
      summaries.push({
        world_id: state.world_id,
        status: state.status,
        created: state.created,
        renders: state.renders.length,
      })
    }
    return summaries
  }

  /**
   * Initialize a world directory with `inputs/initial_image.jpg`, `inputs/description.txt`, and `prompts_used/*`.
   */
  async createWorldDirectory(
    worldId: string,
    description: string,
    imageBytes: Buffer,
    promptsUsed: Record<string, string>,
  ): Promise<{ worldDir: string; initialImagePath: string }> {
    if (!isSafeSegment(worldId)) {
      throw new Error(`Invalid worldId: ${worldId}`)
    }
    const worldDir = join(this.worldsRoot, worldId)
    if (!isWithinRoot(this.worldsRoot, worldDir)) {
      throw new Error(`Invalid worldId: ${worldId}`)
    }
    const inputsDir = join(worldDir, 'inputs')
    const promptsDir = join(worldDir, 'prompts_used')
    await mkdir(inputsDir, { recursive: true })
    await mkdir(promptsDir, { recursive: true })

    const initialImagePath = join(inputsDir, 'initial_image.jpg')
    await writeFile(initialImagePath, imageBytes)
    await writeFile(join(inputsDir, 'description.txt'), description, 'utf8')

    for (const [name, text] of Object.entries(promptsUsed)) {
      if (!isSafeSegment(name)) {
        throw new Error(`Invalid prompt filename: ${name}`)
      }
      const content = text.endsWith('\n') ? text : `${text}\n`
      await writeFile(join(promptsDir, name), content, 'utf8')
    }

    return { worldDir, initialImagePath }
  }
}

export default PanWorldStateService
