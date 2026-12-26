/**
 * Independent, tunable multi-image packing transform (`native` vs `contact-sheet`).
 *
 * Strictly decoupled from `endpoint.ts` (L20). Pure TypeScript + `@dv/ffmpeg` (L21):
 * - PNG inputs are decoded purely in TypeScript via `decodePng`.
 * - JPEG inputs are sniffed by magic bytes and decoded via `@dv/ffmpeg` using
 *   the sniffed `.jpg` extension (harness `imagePart` tags PNG files such as
 *   `last_frame.png` with `data:image/jpeg;base64,...`).
 * - Contact sheets are encoded losslessly as RGB24 PNGs in pure TypeScript.
 */
import { createHash, randomUUID } from 'node:crypto'
import { appendFile, mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { gzipSync } from 'node:zlib'
import type DvFfmpeg from '@dv/ffmpeg'
import { decodePng, drawBitmapTextRgb, encodeRgbPng, sniffImageFormat } from './png.ts'
import type {
  ChatCompletionRequest,
  ChatContentPart,
  DecodedRgbImage,
  ImageDecoder,
  ImagePackingConfig,
  PackedImagesResult,
} from './types.ts'

export const DEFAULT_MAX_IMAGES = 32
export const DEFAULT_MAX_PIXELS = 48_000_000
export const PANEL_LABEL_HEIGHT = 40

const BASE64_PATTERN = /^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/

const auditWriteQueues = new Map<string, Promise<void>>()

function enqueueAuditAppend(filePath: string, line: string): Promise<void> {
  const prev = auditWriteQueues.get(filePath) ?? Promise.resolve()
  const next = prev
    .catch(() => {})
    .then(async () => {
      await mkdir(dirname(filePath), { recursive: true })
      await appendFile(filePath, line, 'utf8')
    })
  const tracked = next.finally(() => {
    if (auditWriteQueues.get(filePath) === tracked) {
      auditWriteQueues.delete(filePath)
    }
  })
  auditWriteQueues.set(filePath, tracked)
  return next
}

function sha256Hex(raw: Buffer): string {
  return createHash('sha256').update(raw).digest('hex')
}

async function storeAtomic(
  root: string,
  category: string,
  raw: Buffer,
  suffix: string,
): Promise<{ path: string; digest: string }> {
  const digest = sha256Hex(raw)
  const targetDir = join(root, category)
  await mkdir(targetDir, { recursive: true })
  const targetPath = join(targetDir, `${digest}${suffix}`)
  const tempPath = join(targetDir, `${digest}${suffix}.${randomUUID().replace(/-/g, '')}.tmp`)
  await writeFile(tempPath, raw)
  await rename(tempPath, targetPath)
  return { path: targetPath, digest }
}

function gzipDeterministic(raw: Buffer): Buffer {
  const gz = gzipSync(raw, { level: 1 })
  // Zero out the 4-byte gzip mtime field (offset 4..7) for deterministic gzip output.
  if (gz.length >= 8) {
    gz[4] = 0
    gz[5] = 0
    gz[6] = 0
    gz[7] = 0
  }
  return gz
}

function decodeStrictBase64(data: string): Buffer {
  const compact = data.replace(/[\r\n]/g, '')
  if (compact.length === 0 || compact.length % 4 !== 0 || !BASE64_PATTERN.test(compact)) {
    throw new Error('Invalid base64 image data')
  }
  return Buffer.from(compact, 'base64')
}

function extensionFromMime(mimeType: string): string {
  const lower = mimeType.toLowerCase()
  if (lower === 'image/webp') return '.webp'
  if (lower === 'image/gif') return '.gif'
  if (lower === 'image/bmp') return '.bmp'
  return '.img'
}

/**
 * Create a magic-byte-sniffing image decoder.
 *
 * Always sniffs actual bytes (`\x89PNG` vs `\xff\xd8`) instead of trusting the
 * declared `mimeType`, because harness `imagePart` tags PNG files like
 * `last_frame.png` with `data:image/jpeg;base64,...`.
 */
export function createImageDecoder(ffmpeg?: DvFfmpeg): ImageDecoder {
  return async (bytes: Buffer, mimeType: string): Promise<DecodedRgbImage> => {
    const sniffed = sniffImageFormat(bytes)
    if (sniffed === 'png') {
      return decodePng(bytes)
    }

    if (ffmpeg === undefined) {
      throw new Error(
        sniffed === 'jpeg'
          ? 'JPEG image decoding requires the dvFfmpeg service'
          : `Unsupported image format for pure-TS decoder (mime=${mimeType})`,
      )
    }

    const dir = await mkdtemp(join(tmpdir(), 'pan-kimi-img-'))
    try {
      const ext = sniffed === 'jpeg' ? '.jpg' : extensionFromMime(mimeType)
      const inputPath = join(dir, `input${ext}`)
      await writeFile(inputPath, bytes)
      const pixFmt = sniffed === 'jpeg' ? 'rgb24' : 'rgba'
      const [outPath] = (await ffmpeg.run({
        argv: ['ffmpeg', '-y', '-loglevel', 'error', '-i', '{{in:0}}', '-frames:v', '1', '-pix_fmt', pixFmt, '{{out:decoded.png}}'],
        inputs: [inputPath],
        outputs: ['decoded.png'],
        dir,
      })).outputs
      if (outPath === undefined) {
        throw new Error('FFmpeg did not produce a decoded PNG output')
      }
      const pngBytes = await readFile(outPath)
      const decoded = decodePng(pngBytes)
      return sniffed === 'jpeg' ? { ...decoded, hasNonOpaqueAlpha: false } : decoded
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  }
}

interface ImageLocation {
  mi: number
  pi: number
  part: Extract<ChatContentPart, { type: 'image_url' }>
}

interface PanelMapping {
  panel: number
  message_index: number
  part_index: number
  original_file?: string
  sha256: string
  size: [number, number]
  detail: string | null
  rgb_box: [number, number, number, number]
}

function chooseGridLayout(
  images: readonly DecodedRgbImage[],
  totalPixels: number,
  labelHeight: number,
): { cols: number; widths: number[]; heights: number[] } {
  const n = images.length
  const geometry = (columns: number): { widths: number[]; heights: number[] } => {
    const rows = Math.ceil(n / columns)
    const widths: number[] = []
    for (let col = 0; col < columns; col++) {
      let maxW = 0
      for (let i = col; i < n; i += columns) {
        const img = images[i]
        if (img !== undefined && img.width > maxW) maxW = img.width
      }
      widths.push(maxW)
    }
    const heights: number[] = []
    for (let row = 0; row < rows; row++) {
      let maxH = 0
      const end = Math.min(n, (row + 1) * columns)
      for (let i = row * columns; i < end; i++) {
        const img = images[i]
        if (img !== undefined && img.height > maxH) maxH = img.height
      }
      heights.push(maxH + labelHeight)
    }
    return { widths, heights }
  }

  const score = (columns: number): number => {
    const { widths, heights } = geometry(columns)
    const width = widths.reduce((a, b) => a + b, 0)
    const height = heights.reduce((a, b) => a + b, 0)
    const waste = (width * height) / totalPixels
    return Math.abs(Math.log((width / height) / (4 / 3))) + 0.05 * waste
  }

  const maxCols = Math.min(6, n)
  let bestCols = 1
  let bestScore = score(1)
  for (let c = 2; c <= maxCols; c++) {
    const s = score(c)
    if (s < bestScore) {
      bestScore = s
      bestCols = c
    }
  }
  const { widths, heights } = geometry(bestCols)
  return { cols: bestCols, widths, heights }
}

/**
 * Optionally pack multiple inline images in `request` into one numbered lossless
 * RGB24 contact-sheet PNG, matching `single_image_transport.py`.
 *
 * - In `'native'` mode, returns `{ request, auditRecord: null }` unchanged.
 * - In `'contact-sheet'` mode with `<= 1` images, returns unchanged.
 */
export async function packRequestImages(
  request: ChatCompletionRequest,
  options: ImagePackingConfig,
  decodeImage: ImageDecoder,
): Promise<PackedImagesResult> {
  if (options.mode === 'native') {
    return { request, auditRecord: null }
  }

  const locations: ImageLocation[] = []
  for (let mi = 0; mi < request.messages.length; mi++) {
    const message = request.messages[mi]
    if (message === undefined || !Array.isArray(message.content)) continue
    for (let pi = 0; pi < message.content.length; pi++) {
      const part = message.content[pi]
      if (part?.type === 'image_url') {
        locations.push({ mi, pi, part })
      }
    }
  }

  if (locations.length <= 1) {
    return { request, auditRecord: null }
  }

  const maxImages = options.maxImages ?? DEFAULT_MAX_IMAGES
  const maxPixels = options.maxPixels ?? DEFAULT_MAX_PIXELS
  if (locations.length > maxImages) {
    throw new Error('Too many images for the temporary one-image transport')
  }

  const auditRoot = typeof options.auditRoot === 'string' && options.auditRoot.length > 0 ? options.auditRoot : null
  const images: DecodedRgbImage[] = []
  const mapping: PanelMapping[] = []
  let totalPixels = 0

  for (let idx = 0; idx < locations.length; idx++) {
    const loc = locations[idx]
    if (loc === undefined) continue
    const number = idx + 1
    const { mi, pi, part } = loc
    const url = part.image_url.url
    const commaIdx = url.indexOf(',')
    const header = commaIdx >= 0 ? url.slice(0, commaIdx) : ''
    const data = commaIdx >= 0 ? url.slice(commaIdx + 1) : ''

    if (commaIdx < 0 || !header.startsWith('data:image/') || !header.includes(';base64')) {
      throw new Error('Multi-image transport accepts inline image data only')
    }

    const raw = decodeStrictBase64(data)
    const semiIdx = header.indexOf(';')
    const mimeType = header.slice('data:'.length, semiIdx >= 0 ? semiIdx : header.length)
    const decoded = await decodeImage(raw, mimeType)

    totalPixels += decoded.width * decoded.height
    if (totalPixels > maxPixels) {
      throw new Error('Input images exceed the lossless transport pixel bound')
    }
    if (decoded.hasNonOpaqueAlpha) {
      throw new Error('Transparent image input requires explicit background handling')
    }

    images.push(decoded)
    let digest: string
    let originalFile: string | undefined
    if (auditRoot !== null) {
      const stored = await storeAtomic(auditRoot, 'originals', raw, '.image')
      originalFile = stored.path
      digest = stored.digest
    } else {
      digest = sha256Hex(raw)
    }

    const entry: PanelMapping = {
      panel: number,
      message_index: mi,
      part_index: pi,
      sha256: digest,
      size: [decoded.width, decoded.height],
      detail: part.image_url.detail ?? null,
      rgb_box: [0, 0, 0, 0],
    }
    if (originalFile !== undefined) {
      entry.original_file = originalFile
    }
    mapping.push(entry)
  }

  const n = images.length
  const { cols, widths, heights } = chooseGridLayout(images, totalPixels, PANEL_LABEL_HEIGHT)
  const sheetWidth = widths.reduce((a, b) => a + b, 0)
  const sheetHeight = heights.reduce((a, b) => a + b, 0)
  if (sheetWidth * sheetHeight > maxPixels) {
    throw new Error('Contact sheet would exceed the lossless transport pixel bound')
  }

  // White RGB24 background for the numbered contact-sheet canvas.
  const canvas = new Uint8Array(sheetWidth * sheetHeight * 3)
  canvas.fill(255)

  for (let index = 0; index < n; index++) {
    const img = images[index]
    const mapEntry = mapping[index]
    if (img === undefined || mapEntry === undefined) continue
    const col = index % cols
    const row = Math.floor(index / cols)
    let x = 0
    for (let c = 0; c < col; c++) x += widths[c] ?? 0
    let y = 0
    for (let r = 0; r < row; r++) y += heights[r] ?? 0

    drawBitmapTextRgb(canvas, sheetWidth, sheetHeight, x + 8, y + 5, `Image ${index + 1}`, 3, [0, 0, 0])

    const pasteY = y + PANEL_LABEL_HEIGHT
    const rowBytes = img.width * 3
    for (let py = 0; py < img.height; py++) {
      const srcStart = py * rowBytes
      const dstStart = ((pasteY + py) * sheetWidth + x) * 3
      canvas.set(img.rgb.subarray(srcStart, srcStart + rowBytes), dstStart)
    }

    mapEntry.rgb_box = [x, pasteY, x + img.width, pasteY + img.height]
  }

  const sheetPng = encodeRgbPng(sheetWidth, sheetHeight, canvas, 1)
  let sheetDigest: string
  let sheetPath: string | undefined
  if (auditRoot !== null) {
    const stored = await storeAtomic(auditRoot, 'sheets', sheetPng, '.png')
    sheetPath = stored.path
    sheetDigest = stored.digest
  } else {
    sheetDigest = sha256Hex(sheetPng)
  }

  const sheetDataUrl = `data:image/png;base64,${sheetPng.toString('base64')}`
  const finalLoc = locations[locations.length - 1]
  if (finalLoc === undefined) {
    throw new Error('Expected at least one image location')
  }
  const positionNumber = new Map<string, number>()
  for (let idx = 0; idx < locations.length; idx++) {
    const loc = locations[idx]
    if (loc === undefined) continue
    positionNumber.set(`${loc.mi}:${loc.pi}`, idx + 1)
  }

  const packed: ChatCompletionRequest = structuredClone(request)
  for (let mi = 0; mi < packed.messages.length; mi++) {
    const message = packed.messages[mi]
    if (message === undefined || !Array.isArray(message.content)) continue
    const updated: ChatContentPart[] = []
    for (let pi = 0; pi < message.content.length; pi++) {
      const part = message.content[pi]
      if (part === undefined) continue
      const number = positionNumber.get(`${mi}:${pi}`)
      if (number === undefined) {
        updated.push(part)
        continue
      }
      updated.push({
        type: 'text',
        text: `[Original image ${number}: see the panel labeled Image ${number} in the contact sheet.]`,
      })
      if (mi === finalLoc.mi && pi === finalLoc.pi) {
        updated.push({
          type: 'text',
          text: `Visual transport note: the following single PNG contains all ${n} original images, in numbered panels. Each panel retains the original RGB pixels without resizing. Treat the panels as separate original images in their numbered order when answering the original request.`,
        })
        updated.push({
          type: 'image_url',
          image_url: { url: sheetDataUrl },
        })
      }
    }
    message.content = updated
  }

  const auditRecord: Record<string, unknown> = {
    time_unix: Date.now() / 1000,
    transport: 'numbered_lossless_png_no_resize',
    model: request.model,
    ...(sheetPath !== undefined ? { sheet: sheetPath } : {}),
    sheet_sha256: sheetDigest,
    sheet_size: [sheetWidth, sheetHeight],
    columns: cols,
    rows: heights.length,
    images: mapping,
  }

  if (auditRoot !== null) {
    for (const [name, body] of [
      ['original_request', request],
      ['packed_request', packed],
    ] as const) {
      const rawJson = Buffer.from(JSON.stringify(body), 'utf8')
      const gz = gzipDeterministic(rawJson)
      const stored = await storeAtomic(auditRoot, 'requests', gz, '.json.gz')
      auditRecord[name] = { file: stored.path, sha256: stored.digest }
    }
    await enqueueAuditAppend(join(auditRoot, 'requests.jsonl'), `${JSON.stringify(auditRecord)}\n`)
  }

  return { request: packed, auditRecord }
}
