export type WorldStatus = 'queued' | 'setting_up' | 'ready' | 'rendering' | 'failed'

export type RenderStatus =
  | 'queued'
  | 'writing'
  | 'generating'
  | 'checking the seam'
  | 'examining'
  | 'done'
  | 'failed'
  | 'cancelled'

export type ActionState = 'done' | 'partial' | 'not_shown'

export type ThinkingLevel = 'off' | 'low' | 'high' | 'max'

export interface WorldConfig {
  max_retries: number
  prompt_version: string
  examine_frames: number
  thinking: ThinkingLevel
  builder_thinking: ThinkingLevel
  history_clips: number
}

export interface CameraState {
  position: string
  facing: string
}

export interface InventoryObject {
  name: string
  where?: string
  count?: number | null
  appearance?: string
  off_screen?: boolean
}

export interface InventoryArea {
  name: string
  where?: string
  appearance?: string
  contains?: string[]
}

export interface WorldInventory {
  fixed_scene: string[]
  objects: InventoryObject[]
  areas: InventoryArea[]
}

export interface PlacementRecord {
  object: string
  place: string
  reason?: string
}

export interface ReferencePayloadItem {
  name: string
  kind: 'scene' | 'object' | 'area'
  appearance: string
  state: string
  seen: boolean
  count?: number
}

export interface HistoryEntry {
  index: number
  action: string
  prompt: string
  what_happened: string | null
  end_state: string | null
  scene_state: string | null
}

export interface RenderQuality {
  rejected_attempts: number
  kept_after_rejection: boolean
  /** Operator-only examiner issue excerpts (never exposed via `agentView`). */
  issues: string[]
  /** Agent-facing fixed sentences drawn exclusively from `NOTE_FOR`. */
  notes: string[]
}

export interface AgentQuality {
  rejected_attempts: number
  kept_after_rejection: boolean
  notes: string[]
}

export interface FrameQualityMetrics {
  sharpness: number
  colour_distance: number
  detail_ratio: number
}

export interface AttemptRecord {
  attempt: number
  dir: string
  started: string
  finished?: string
  start_quality?: FrameQualityMetrics
  end_quality?: FrameQualityMetrics
  repair?: Record<string, unknown>
  repaired_start?: string
  segment_prompt?: string
  writer_notes?: unknown
  duration_sec?: number
  num_frames?: number
  caption_file?: string
  caption_chars?: number
  caption?: Record<string, unknown>
  video?: string
  generation_s?: number
  frames_total?: number
  transition?: Record<string, unknown>
  frames?: string[]
  last_frame?: string
  verdict?: Record<string, unknown>
  score?: number
}

export interface ClipSegmentRecord {
  index: number
  start_image: string
  attempts: AttemptRecord[]
  accepted_attempt: number | null
}

export interface RenderRecord {
  render_id: string
  number: number
  action: string
  status: RenderStatus
  started: string
  finished?: string
  duration_sec: number | null
  action_state: ActionState | null
  video: string | null
  last_frame: string | null
  quality: RenderQuality | null
  clips: ClipSegmentRecord[]
  error: string | null
  agent_error?: string | null
}

export interface WorldEvent {
  t: string
  message: string
  [key: string]: unknown
}

export interface WorldState {
  world_id: string
  status: WorldStatus
  created: string
  config: WorldConfig
  description: string | null
  scene: string | null
  layout: string | null
  camera: CameraState | null
  inventory: WorldInventory | null
  placements: PlacementRecord[]
  references: ReferencePayloadItem[]
  renders: RenderRecord[]
  events: WorldEvent[]
  final_video: string | null
  error: string | null
}

export interface AgentRenderView {
  render_id: string
  status: RenderStatus
  action: string
  action_state: ActionState | null
  duration_sec: number | null
  video: string | null
  quality: AgentQuality | null
  error: string | null
}

export interface AgentView {
  world_id: string
  status: WorldStatus
  message: string
  renders: AgentRenderView[]
  clips_made: number
  seconds_made: number
  final_video: string | null
  error: string | null
}

export interface WorldSummary {
  world_id: string
  status: WorldStatus
  created: string
  renders: number
}
