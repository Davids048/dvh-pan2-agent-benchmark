/**
 * Pure-TypeScript lossless PNG codec, magic-byte sniffer, and scaled 5x7 bitmap
 * font renderer (pure Node zlib, zero external image dependencies).
 */
import { deflateSync, inflateSync } from 'node:zlib'
import type { DecodedRgbImage } from './types.ts'

const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

/** Sniff actual image container format from magic bytes rather than trusting MIME labels. */
export function sniffImageFormat(bytes: Buffer): 'png' | 'jpeg' | null {
  if (bytes.length >= 8 && bytes.subarray(0, 8).equals(PNG_SIGNATURE)) return 'png'
  if (bytes.length >= 2 && bytes[0] === 0xff && bytes[1] === 0xd8) return 'jpeg'
  return null
}

// IEEE 802.3 CRC32 lookup table for PNG chunks.
const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1
    }
    table[n] = c >>> 0
  }
  return table
})()

function crc32(typeBytes: Buffer, data: Buffer): number {
  let c = 0xffffffff
  for (const byte of typeBytes) {
    c = (CRC_TABLE[(c ^ byte) & 0xff] ?? 0) ^ (c >>> 8)
  }
  for (const byte of data) {
    c = (CRC_TABLE[(c ^ byte) & 0xff] ?? 0) ^ (c >>> 8)
  }
  return (c ^ 0xffffffff) >>> 0
}

function makeChunk(type: string, data: Buffer): Buffer {
  const typeBytes = Buffer.from(type, 'ascii')
  const out = Buffer.allocUnsafe(12 + data.length)
  out.writeUInt32BE(data.length, 0)
  typeBytes.copy(out, 4)
  data.copy(out, 8)
  out.writeUInt32BE(crc32(typeBytes, data), 8 + data.length)
  return out
}

function encodeRawPng(
  width: number,
  height: number,
  pixels: Uint8Array,
  channels: 3 | 4,
  colorType: 2 | 6,
  compressionLevel: number,
): Buffer {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new Error(`Invalid PNG dimensions: ${width}x${height}`)
  }
  const stride = width * channels
  if (pixels.length !== stride * height) {
    throw new Error(`PNG pixel buffer length mismatch: expected ${stride * height}, got ${pixels.length}`)
  }

  const ihdr = Buffer.allocUnsafe(13)
  ihdr.writeUInt32BE(width, 0)
  ihdr.writeUInt32BE(height, 4)
  ihdr[8] = 8 // bit depth
  ihdr[9] = colorType
  ihdr[10] = 0 // compression method
  ihdr[11] = 0 // filter method
  ihdr[12] = 0 // non-interlaced

  const scanlines = Buffer.allocUnsafe(height * (1 + stride))
  for (let y = 0; y < height; y++) {
    const dst = y * (1 + stride)
    scanlines[dst] = 0 // Filter type 0 (None)
    scanlines.set(pixels.subarray(y * stride, (y + 1) * stride), dst + 1)
  }
  const compressed = deflateSync(scanlines, { level: compressionLevel })

  return Buffer.concat([
    PNG_SIGNATURE,
    makeChunk('IHDR', ihdr),
    makeChunk('IDAT', compressed),
    makeChunk('IEND', Buffer.alloc(0)),
  ])
}

/** Encode an 8-bit RGB24 pixel buffer as a lossless PNG. */
export function encodeRgbPng(
  width: number,
  height: number,
  rgb: Uint8Array,
  compressionLevel = 1,
): Buffer {
  return encodeRawPng(width, height, rgb, 3, 2, compressionLevel)
}

/** Encode an 8-bit RGBA32 pixel buffer as a lossless PNG. */
export function encodeRgbaPng(
  width: number,
  height: number,
  rgba: Uint8Array,
  compressionLevel = 1,
): Buffer {
  return encodeRawPng(width, height, rgba, 4, 6, compressionLevel)
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c
  const pa = Math.abs(p - a)
  const pb = Math.abs(p - b)
  const pc = Math.abs(p - c)
  if (pa <= pb && pa <= pc) return a
  if (pb <= pc) return b
  return c
}

function channelsForColorType(colorType: number): number {
  switch (colorType) {
    case 0: return 1 // Grayscale
    case 2: return 3 // Truecolor RGB
    case 3: return 1 // Indexed-color (palette)
    case 4: return 2 // Grayscale + Alpha
    case 6: return 4 // Truecolor RGBA
    default: throw new Error(`Unsupported PNG color type: ${colorType}`)
  }
}

/**
 * Decode an 8-bit non-interlaced PNG (color types 0, 2, 3, 4, 6; all 5 filter types)
 * into RGB24 bytes plus non-opaque alpha / tRNS transparency detection.
 */
export function decodePng(bytes: Buffer): DecodedRgbImage {
  if (bytes.length < 8 || !bytes.subarray(0, 8).equals(PNG_SIGNATURE)) {
    throw new Error('Invalid PNG signature')
  }

  let offset = 8
  let width = 0
  let height = 0
  let bitDepth = 0
  let colorType = -1
  let sawIhdr = false
  let palette: Buffer | null = null
  let trns: Buffer | null = null
  const idatChunks: Buffer[] = []

  while (offset + 12 <= bytes.length) {
    const length = bytes.readUInt32BE(offset)
    const type = bytes.toString('ascii', offset + 4, offset + 8)
    const dataStart = offset + 8
    const dataEnd = dataStart + length
    if (dataEnd + 4 > bytes.length) {
      throw new Error(`Truncated PNG chunk '${type}'`)
    }
    const data = bytes.subarray(dataStart, dataEnd)
    offset = dataEnd + 4

    if (type === 'IHDR') {
      if (length !== 13) throw new Error('Invalid PNG IHDR chunk length')
      width = data.readUInt32BE(0)
      height = data.readUInt32BE(4)
      bitDepth = data.readUInt8(8)
      colorType = data.readUInt8(9)
      const compression = data.readUInt8(10)
      const filter = data.readUInt8(11)
      const interlace = data.readUInt8(12)
      if (width <= 0 || height <= 0) throw new Error(`Invalid PNG dimensions: ${width}x${height}`)
      if (compression !== 0 || filter !== 0) throw new Error('Unsupported PNG compression/filter method')
      if (interlace !== 0) throw new Error('Interlaced PNG is not supported')
      if (bitDepth !== 8) throw new Error(`Unsupported PNG bit depth: ${bitDepth}`)
      sawIhdr = true
    } else if (type === 'PLTE') {
      palette = data
    } else if (type === 'tRNS') {
      trns = data
    } else if (type === 'IDAT') {
      idatChunks.push(data)
    } else if (type === 'IEND') {
      break
    }
  }

  if (!sawIhdr || idatChunks.length === 0) {
    throw new Error('PNG missing required IHDR or IDAT chunks')
  }

  const bpp = channelsForColorType(colorType)
  const stride = width * bpp
  const inflated = inflateSync(Buffer.concat(idatChunks))
  const expectedLength = height * (1 + stride)
  if (inflated.length < expectedLength) {
    throw new Error(`Truncated PNG image data: expected ${expectedLength} bytes, got ${inflated.length}`)
  }

  const raw = new Uint8Array(height * stride)
  for (let y = 0; y < height; y++) {
    const srcRow = y * (1 + stride)
    const filterType = inflated[srcRow] ?? 0
    const dstRow = y * stride
    const prevRow = (y - 1) * stride

    for (let x = 0; x < stride; x++) {
      const filt = inflated[srcRow + 1 + x] ?? 0
      const a = x >= bpp ? (raw[dstRow + x - bpp] ?? 0) : 0
      const b = y > 0 ? (raw[prevRow + x] ?? 0) : 0
      const c = x >= bpp && y > 0 ? (raw[prevRow + x - bpp] ?? 0) : 0

      let recon: number
      switch (filterType) {
        case 0: recon = filt; break
        case 1: recon = (filt + a) & 0xff; break
        case 2: recon = (filt + b) & 0xff; break
        case 3: recon = (filt + ((a + b) >>> 1)) & 0xff; break
        case 4: recon = (filt + paethPredictor(a, b, c)) & 0xff; break
        default: throw new Error(`Unsupported PNG filter type: ${filterType}`)
      }
      raw[dstRow + x] = recon
    }
  }

  const rgb = new Uint8Array(width * height * 3)
  let hasNonOpaqueAlpha = false

  if (colorType === 2) {
    rgb.set(raw)
    if (trns !== null && trns.length >= 6) {
      const tr = trns.readUInt16BE(0) & 0xff
      const tg = trns.readUInt16BE(2) & 0xff
      const tb = trns.readUInt16BE(4) & 0xff
      for (let i = 0; i < raw.length; i += 3) {
        if (raw[i] === tr && raw[i + 1] === tg && raw[i + 2] === tb) {
          hasNonOpaqueAlpha = true
          break
        }
      }
    }
  } else if (colorType === 6) {
    for (let src = 0, dst = 0; src < raw.length; src += 4, dst += 3) {
      rgb[dst] = raw[src] ?? 0
      rgb[dst + 1] = raw[src + 1] ?? 0
      rgb[dst + 2] = raw[src + 2] ?? 0
      if (raw[src + 3] !== 255) hasNonOpaqueAlpha = true
    }
  } else if (colorType === 0) {
    const transparentGray = trns !== null && trns.length >= 2 ? trns.readUInt16BE(0) & 0xff : -1
    for (let src = 0, dst = 0; src < raw.length; src += 1, dst += 3) {
      const g = raw[src] ?? 0
      rgb[dst] = g
      rgb[dst + 1] = g
      rgb[dst + 2] = g
      if (g === transparentGray) hasNonOpaqueAlpha = true
    }
  } else if (colorType === 4) {
    for (let src = 0, dst = 0; src < raw.length; src += 2, dst += 3) {
      const g = raw[src] ?? 0
      rgb[dst] = g
      rgb[dst + 1] = g
      rgb[dst + 2] = g
      if (raw[src + 1] !== 255) hasNonOpaqueAlpha = true
    }
  } else if (colorType === 3) {
    if (palette === null) throw new Error('Indexed PNG missing PLTE chunk')
    const paletteEntries = Math.floor(palette.length / 3)
    for (let src = 0, dst = 0; src < raw.length; src += 1, dst += 3) {
      const idx = raw[src] ?? 0
      if (idx >= paletteEntries) throw new Error(`PNG palette index ${idx} out of range`)
      rgb[dst] = palette[idx * 3] ?? 0
      rgb[dst + 1] = palette[idx * 3 + 1] ?? 0
      rgb[dst + 2] = palette[idx * 3 + 2] ?? 0
      if (trns !== null && idx < trns.length && trns[idx] !== 255) {
        hasNonOpaqueAlpha = true
      }
    }
  }

  return { width, height, rgb, hasNonOpaqueAlpha }
}

const SPACE_GLYPH: readonly number[] = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]

// 5x7 crisp bitmap glyphs (7 rows, 5 bits per row, MSB = left pixel).
const FONT_5X7: Readonly<Record<string, readonly number[]>> = {
  ' ': SPACE_GLYPH,
  '0': [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
  '1': [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
  '2': [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f],
  '3': [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e],
  '4': [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
  '5': [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
  '6': [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
  '7': [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
  '8': [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
  '9': [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
  'A': [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
  'B': [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e],
  'C': [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e],
  'D': [0x1c, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1c],
  'E': [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f],
  'F': [0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x10],
  'G': [0x0e, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0f],
  'H': [0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11],
  'I': [0x0e, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
  'J': [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0c],
  'K': [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
  'L': [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f],
  'M': [0x11, 0x1b, 0x15, 0x15, 0x11, 0x11, 0x11],
  'N': [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
  'O': [0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
  'P': [0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10, 0x10],
  'Q': [0x0e, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0d],
  'R': [0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11],
  'S': [0x0f, 0x10, 0x10, 0x0e, 0x01, 0x01, 0x1e],
  'T': [0x1f, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
  'U': [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e],
  'V': [0x11, 0x11, 0x11, 0x11, 0x11, 0x0a, 0x04],
  'W': [0x11, 0x11, 0x11, 0x15, 0x15, 0x1b, 0x11],
  'X': [0x11, 0x11, 0x0a, 0x04, 0x0a, 0x11, 0x11],
  'Y': [0x11, 0x11, 0x0a, 0x04, 0x04, 0x04, 0x04],
  'Z': [0x1f, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1f],
  'a': [0x00, 0x00, 0x0e, 0x01, 0x0f, 0x11, 0x0f],
  'b': [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x1e],
  'c': [0x00, 0x00, 0x0e, 0x10, 0x10, 0x11, 0x0e],
  'd': [0x01, 0x01, 0x0d, 0x13, 0x11, 0x11, 0x0f],
  'e': [0x00, 0x00, 0x0e, 0x11, 0x1f, 0x10, 0x0e],
  'f': [0x06, 0x09, 0x08, 0x1c, 0x08, 0x08, 0x08],
  'g': [0x00, 0x0f, 0x11, 0x11, 0x0f, 0x01, 0x0e],
  'h': [0x10, 0x10, 0x16, 0x19, 0x11, 0x11, 0x11],
  'i': [0x04, 0x00, 0x0c, 0x04, 0x04, 0x04, 0x0e],
  'j': [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0c],
  'k': [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12],
  'l': [0x0c, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0e],
  'm': [0x00, 0x00, 0x1a, 0x15, 0x15, 0x15, 0x15],
  'n': [0x00, 0x00, 0x16, 0x19, 0x11, 0x11, 0x11],
  'o': [0x00, 0x00, 0x0e, 0x11, 0x11, 0x11, 0x0e],
  'p': [0x00, 0x1e, 0x11, 0x11, 0x1e, 0x10, 0x10],
  'q': [0x00, 0x0d, 0x13, 0x11, 0x0f, 0x01, 0x01],
  'r': [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10],
  's': [0x00, 0x00, 0x0f, 0x10, 0x0e, 0x01, 0x1e],
  't': [0x08, 0x08, 0x1c, 0x08, 0x08, 0x09, 0x06],
  'u': [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0d],
  'v': [0x00, 0x00, 0x11, 0x11, 0x11, 0x0a, 0x04],
  'w': [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0a],
  'x': [0x00, 0x00, 0x11, 0x0a, 0x04, 0x0a, 0x11],
  'y': [0x00, 0x11, 0x11, 0x11, 0x0f, 0x01, 0x0e],
  'z': [0x00, 0x00, 0x1f, 0x02, 0x04, 0x08, 0x1f],
  '-': [0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00],
  ':': [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
  '.': [0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c],
  '#': [0x0a, 0x1f, 0x0a, 0x0a, 0x1f, 0x0a, 0x00],
}

/**
 * Render crisp ASCII text onto an RGB24 buffer using the built-in 5x7 font scaled by `scale`.
 * At `scale = 3`, each glyph is 15x21 pixels with 3px inter-character spacing.
 */
export function drawBitmapTextRgb(
  canvas: Uint8Array,
  canvasWidth: number,
  canvasHeight: number,
  originX: number,
  originY: number,
  text: string,
  scale = 3,
  color: readonly [number, number, number] = [0, 0, 0],
): void {
  const [r, g, b] = color
  const stepX = 6 * scale
  for (let charIdx = 0; charIdx < text.length; charIdx++) {
    const ch = text[charIdx]
    if (ch === undefined) continue
    const glyph = FONT_5X7[ch] ?? FONT_5X7[ch.toUpperCase()] ?? SPACE_GLYPH
    const baseX = originX + charIdx * stepX
    for (let gy = 0; gy < 7; gy++) {
      const rowBits = glyph[gy] ?? 0
      for (let gx = 0; gx < 5; gx++) {
        if ((rowBits & (1 << (4 - gx))) === 0) continue
        for (let sy = 0; sy < scale; sy++) {
          const py = originY + gy * scale + sy
          if (py < 0 || py >= canvasHeight) continue
          for (let sx = 0; sx < scale; sx++) {
            const px = baseX + gx * scale + sx
            if (px < 0 || px >= canvasWidth) continue
            const offset = (py * canvasWidth + px) * 3
            canvas[offset] = r
            canvas[offset + 1] = g
            canvas[offset + 2] = b
          }
        }
      }
    }
  }
}
