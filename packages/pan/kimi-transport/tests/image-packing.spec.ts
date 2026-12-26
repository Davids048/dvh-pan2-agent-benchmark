/**
 * Unit tests for independent multi-image packing (`native` vs `contact-sheet`),
 * pure-TS lossless PNG codec, magic-byte sniffing, real `@dv/ffmpeg` JPEG
 * decoding, alpha/limit validation, and SHA-256 audit persistence.
 */
import { execFileSync } from 'node:child_process'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gunzipSync } from 'node:zlib'
import { Context } from '@deepseek-ai/cordis'
import DvFfmpeg from '@dv/ffmpeg'
import { afterEach, describe, expect, it } from 'vitest'
import {
  createImageDecoder,
  decodePng,
  encodeRgbaPng,
  encodeRgbPng,
  imagePart,
  packRequestImages,
  PANEL_LABEL_HEIGHT,
  sniffImageFormat,
  textPart,
  type ChatCompletionRequest,
  type ChatContentPart,
} from '../src/index.ts'

const tempDirs: string[] = []

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), 'pan-kimi-pack-test-'))
  tempDirs.push(dir)
  return dir
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    await rm(dir, { recursive: true, force: true })
  }
})

function makePatternRgb(width: number, height: number, seed: number): Uint8Array {
  const rgb = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3
      rgb[idx] = (x * 7 + seed * 31) & 0xff
      rgb[idx + 1] = (y * 13 + seed * 53) & 0xff
      rgb[idx + 2] = ((x + y) * 19 + seed * 97) & 0xff
    }
  }
  return rgb
}

function makeRequest(parts: ChatContentPart[]): ChatCompletionRequest {
  return {
    model: 'kimi-k3.1-pro',
    messages: [{ role: 'user', content: parts }],
    temperature: 0.6,
    max_completion_tokens: 8192,
    chat_template_kwargs: { thinking: true, thinking_effort: 'low' },
  }
}

function resolveBinary(envKey: string, binaryName: string): string {
  const fromEnv = process.env[envKey]
  if (fromEnv && fromEnv.length > 0) return fromEnv
  return execFileSync('which', [binaryName], { encoding: 'utf8' }).trim()
}

describe('packRequestImages & pure-TS PNG codec', () => {
  it('returns request unchanged with null auditRecord in native mode', async () => {
    const png1 = encodeRgbPng(16, 12, makePatternRgb(16, 12, 1))
    const png2 = encodeRgbPng(16, 12, makePatternRgb(16, 12, 2))
    const request = makeRequest([
      textPart('compare'),
      await imagePart(png1, 'image/png'),
      await imagePart(png2, 'image/png'),
    ])

    const result = await packRequestImages(request, { mode: 'native' }, createImageDecoder())
    expect(result.request).toBe(request)
    expect(result.auditRecord).toBeNull()
  })

  it('passes through requests with 0 or 1 images unchanged in contact-sheet mode', async () => {
    const zeroReq = makeRequest([textPart('no images')])
    const zeroRes = await packRequestImages(zeroReq, { mode: 'contact-sheet' }, createImageDecoder())
    expect(zeroRes.request).toBe(zeroReq)
    expect(zeroRes.auditRecord).toBeNull()

    const png1 = encodeRgbPng(16, 12, makePatternRgb(16, 12, 1))
    const oneReq = makeRequest([textPart('single'), await imagePart(png1, 'image/png')])
    const oneRes = await packRequestImages(oneReq, { mode: 'contact-sheet' }, createImageDecoder())
    expect(oneRes.request).toBe(oneReq)
    expect(oneRes.auditRecord).toBeNull()
  })

  it('packs multiple PNGs into a lossless numbered contact sheet preserving exact RGB pixels at rgb_box', async () => {
    const rgb1 = makePatternRgb(40, 30, 1)
    const rgb2 = makePatternRgb(50, 24, 2)
    const rgb3 = makePatternRgb(32, 36, 3)
    const png1 = encodeRgbPng(40, 30, rgb1)
    const png2 = encodeRgbPng(50, 24, rgb2)
    const png3 = encodeRgbPng(32, 36, rgb3)

    const request = makeRequest([
      textPart('Examine these frames:'),
      await imagePart(png1, 'image/png'),
      textPart('middle text'),
      await imagePart(png2, 'image/png'),
      await imagePart(png3, 'image/png'),
    ])

    const { request: packed, auditRecord } = await packRequestImages(
      request,
      { mode: 'contact-sheet' },
      createImageDecoder(),
    )

    expect(auditRecord).not.toBeNull()
    expect(auditRecord!.transport).toBe('numbered_lossless_png_no_resize')
    const panels = auditRecord!.images as Array<{ panel: number; size: [number, number]; rgb_box: [number, number, number, number] }>
    expect(panels).toHaveLength(3)

    // Verify exact verbatim replacement texts and single PNG placement at final image position.
    const parts = packed.messages[0]!.content as ChatContentPart[]
    expect(parts[0]).toEqual({ type: 'text', text: 'Examine these frames:' })
    expect(parts[1]).toEqual({
      type: 'text',
      text: '[Original image 1: see the panel labeled Image 1 in the contact sheet.]',
    })
    expect(parts[2]).toEqual({ type: 'text', text: 'middle text' })
    expect(parts[3]).toEqual({
      type: 'text',
      text: '[Original image 2: see the panel labeled Image 2 in the contact sheet.]',
    })
    expect(parts[4]).toEqual({
      type: 'text',
      text: '[Original image 3: see the panel labeled Image 3 in the contact sheet.]',
    })
    expect(parts[5]).toEqual({
      type: 'text',
      text: 'Visual transport note: the following single PNG contains all 3 original images, in numbered panels. Each panel retains the original RGB pixels without resizing. Treat the panels as separate original images in their numbered order when answering the original request.',
    })
    expect(parts[6]!.type).toBe('image_url')
    const sheetUrl = (parts[6] as Extract<ChatContentPart, { type: 'image_url' }>).image_url.url
    expect(sheetUrl.startsWith('data:image/png;base64,')).toBe(true)

    // Decode the contact sheet PNG and verify pixel-exact lossless roundtrip at every panel's rgb_box.
    const sheetBytes = Buffer.from(sheetUrl.slice('data:image/png;base64,'.length), 'base64')
    expect(sniffImageFormat(sheetBytes)).toBe('png')
    const decoded = decodePng(sheetBytes)
    expect([decoded.width, decoded.height]).toEqual(auditRecord!.sheet_size)

    const originals = [
      { width: 40, height: 30, rgb: rgb1 },
      { width: 50, height: 24, rgb: rgb2 },
      { width: 32, height: 36, rgb: rgb3 },
    ]
    for (let i = 0; i < originals.length; i++) {
      const orig = originals[i]!
      const [x0, y0, x1, y1] = panels[i]!.rgb_box
      expect(x1 - x0).toBe(orig.width)
      expect(y1 - y0).toBe(orig.height)

      // Check every single RGB byte inside rgb_box is identical to the original image.
      for (let py = 0; py < orig.height; py++) {
        for (let px = 0; px < orig.width; px++) {
          const origOff = (py * orig.width + px) * 3
          const sheetOff = ((y0 + py) * decoded.width + (x0 + px)) * 3
          expect(decoded.rgb[sheetOff]).toBe(orig.rgb[origOff])
          expect(decoded.rgb[sheetOff + 1]).toBe(orig.rgb[origOff + 1])
          expect(decoded.rgb[sheetOff + 2]).toBe(orig.rgb[origOff + 2])
        }
      }

      // Check black label pixels exist inside the 40px white label band above rgb_box.
      let blackPixelsInLabel = 0
      const labelTop = y0 - PANEL_LABEL_HEIGHT
      for (let py = labelTop; py < y0; py++) {
        for (let px = x0; px < x1; px++) {
          const off = (py * decoded.width + px) * 3
          if (decoded.rgb[off] === 0 && decoded.rgb[off + 1] === 0 && decoded.rgb[off + 2] === 0) {
            blackPixelsInLabel++
          }
        }
      }
      expect(blackPixelsInLabel).toBeGreaterThan(20)
    }
  })

  it('sniffs PNG magic bytes even when tagged with data:image/jpeg MIME (harness last_frame.png behavior)', async () => {
    const rgb1 = makePatternRgb(20, 20, 4)
    const rgb2 = makePatternRgb(20, 20, 5)
    const png1 = encodeRgbPng(20, 20, rgb1)
    const png2 = encodeRgbPng(20, 20, rgb2)

    // Harness `imagePart` defaults to `image/jpeg` even for PNG files.
    const request = makeRequest([
      await imagePart(png1), // data:image/jpeg;base64,... with PNG bytes!
      await imagePart(png2), // data:image/jpeg;base64,... with PNG bytes!
    ])

    // Must decode purely in TS without ffmpeg because magic bytes identify PNG.
    const { request: packed, auditRecord } = await packRequestImages(
      request,
      { mode: 'contact-sheet' },
      createImageDecoder(),
    )
    expect(auditRecord).not.toBeNull()
    const parts = packed.messages[0]!.content as ChatContentPart[]
    const sheetPart = parts.find(p => p.type === 'image_url') as Extract<ChatContentPart, { type: 'image_url' }>
    const sheet = decodePng(Buffer.from(sheetPart.image_url.url.split(',')[1]!, 'base64'))
    const boxes = (auditRecord!.images as Array<{ rgb_box: [number, number, number, number] }>).map(i => i.rgb_box)
    const [x0, y0] = boxes[0]!
    const off = (y0 * sheet.width + x0) * 3
    expect([sheet.rgb[off], sheet.rgb[off + 1], sheet.rgb[off + 2]]).toEqual([rgb1[0], rgb1[1], rgb1[2]])
  })

  it('decodes real JPEG images via @dv/ffmpeg and packs them losslessly into a contact sheet', async () => {
    const tmp = await makeTempDir()
    const ctx = new Context()
    const fiber = ctx.plugin(DvFfmpeg, {
      ffmpegPath: resolveBinary('DV_FFMPEG', 'ffmpeg'),
      ffprobePath: resolveBinary('DV_FFPROBE', 'ffprobe'),
      outputLimitBytes: 1_048_576,
    })
    await fiber.await()

    try {
      // Create two real JPEG files using ffmpeg from synthetic PNG inputs.
      const src1Png = join(tmp, 'src1.png')
      const src2Png = join(tmp, 'src2.png')
      await writeFile(src1Png, encodeRgbPng(32, 24, makePatternRgb(32, 24, 10)))
      await writeFile(src2Png, encodeRgbPng(32, 24, makePatternRgb(32, 24, 20)))

      const [jpg1Path] = (await ctx.dvFfmpeg.run({
        argv: ['ffmpeg', '-y', '-loglevel', 'error', '-i', '{{in:0}}', '-q:v', '2', '{{out:one.jpg}}'],
        inputs: [src1Png],
        outputs: ['one.jpg'],
        dir: tmp,
      })).outputs
      const [jpg2Path] = (await ctx.dvFfmpeg.run({
        argv: ['ffmpeg', '-y', '-loglevel', 'error', '-i', '{{in:0}}', '-q:v', '2', '{{out:two.jpg}}'],
        inputs: [src2Png],
        outputs: ['two.jpg'],
        dir: tmp,
      })).outputs

      const jpg1 = await readFile(jpg1Path!)
      const jpg2 = await readFile(jpg2Path!)
      expect(sniffImageFormat(jpg1)).toBe('jpeg')
      expect(sniffImageFormat(jpg2)).toBe('jpeg')

      const decoder = createImageDecoder(ctx.dvFfmpeg)
      const decoded1 = await decoder(jpg1, 'image/jpeg')
      const decoded2 = await decoder(jpg2, 'image/jpeg')

      // Intentionally pass misleading MIME on one JPEG to verify magic-byte sniffing.
      const request = makeRequest([
        await imagePart(jpg1, 'image/png'),
        await imagePart(jpg2, 'image/jpeg'),
      ])
      const { request: packed, auditRecord } = await packRequestImages(
        request,
        { mode: 'contact-sheet' },
        decoder,
      )

      const parts = packed.messages[0]!.content as ChatContentPart[]
      const sheetPart = parts.find(p => p.type === 'image_url') as Extract<ChatContentPart, { type: 'image_url' }>
      const sheet = decodePng(Buffer.from(sheetPart.image_url.url.split(',')[1]!, 'base64'))
      const panels = auditRecord!.images as Array<{ rgb_box: [number, number, number, number] }>

      for (const [panel, decodedOrig] of [
        [panels[0]!, decoded1],
        [panels[1]!, decoded2],
      ] as const) {
        const [x0, y0] = panel.rgb_box
        for (let py = 0; py < decodedOrig.height; py++) {
          for (let px = 0; px < decodedOrig.width; px++) {
            const o = (py * decodedOrig.width + px) * 3
            const s = ((y0 + py) * sheet.width + (x0 + px)) * 3
            expect(sheet.rgb[s]).toBe(decodedOrig.rgb[o])
            expect(sheet.rgb[s + 1]).toBe(decodedOrig.rgb[o + 1])
            expect(sheet.rgb[s + 2]).toBe(decodedOrig.rgb[o + 2])
          }
        }
      }
    } finally {
      await fiber.dispose()
    }
  })

  it('rejects non-opaque RGBA alpha images while accepting fully opaque RGBA images', async () => {
    const opaqueRgba = new Uint8Array(8 * 8 * 4)
    opaqueRgba.fill(255)
    const opaquePng = encodeRgbaPng(8, 8, opaqueRgba)

    const semiTransparent = new Uint8Array(8 * 8 * 4)
    semiTransparent.fill(255)
    semiTransparent[3] = 128 // alpha != 255
    const transparentPng = encodeRgbaPng(8, 8, semiTransparent)

    // Two opaque RGBA PNGs succeed.
    const okReq = makeRequest([
      await imagePart(opaquePng, 'image/png'),
      await imagePart(opaquePng, 'image/png'),
    ])
    const okRes = await packRequestImages(okReq, { mode: 'contact-sheet' }, createImageDecoder())
    expect(okRes.auditRecord).not.toBeNull()

    // Non-opaque alpha is rejected.
    const badReq = makeRequest([
      await imagePart(opaquePng, 'image/png'),
      await imagePart(transparentPng, 'image/png'),
    ])
    await expect(
      packRequestImages(badReq, { mode: 'contact-sheet' }, createImageDecoder()),
    ).rejects.toThrow('Transparent image input requires explicit background handling')
  })

  it('rejects more than 32 images (maxImages limit)', async () => {
    const tinyPng = encodeRgbPng(2, 2, new Uint8Array(2 * 2 * 3).fill(42))
    const part = await imagePart(tinyPng, 'image/png')
    const parts: ChatContentPart[] = Array.from({ length: 33 }, () => structuredClone(part))
    const request = makeRequest(parts)

    await expect(
      packRequestImages(request, { mode: 'contact-sheet' }, createImageDecoder()),
    ).rejects.toThrow('Too many images for the temporary one-image transport')
  })

  it('rejects non-inline image URLs and pixel bound overflows', async () => {
    const remoteReq = makeRequest([
      { type: 'image_url', image_url: { url: 'https://example.com/a.png' } },
      { type: 'image_url', image_url: { url: 'https://example.com/b.png' } },
    ])
    await expect(
      packRequestImages(remoteReq, { mode: 'contact-sheet' }, createImageDecoder()),
    ).rejects.toThrow('Multi-image transport accepts inline image data only')

    const img = encodeRgbPng(10, 10, new Uint8Array(10 * 10 * 3).fill(100))
    const overflowReq = makeRequest([await imagePart(img, 'image/png'), await imagePart(img, 'image/png')])
    await expect(
      packRequestImages(overflowReq, { mode: 'contact-sheet', maxPixels: 150 }, createImageDecoder()),
    ).rejects.toThrow('Input images exceed the lossless transport pixel bound')
  })

  it('writes atomic SHA-256 audit files (originals, sheets, gzipped requests, requests.jsonl)', async () => {
    const auditRoot = await makeTempDir()
    const png1 = encodeRgbPng(16, 16, makePatternRgb(16, 16, 7))
    const png2 = encodeRgbPng(16, 16, makePatternRgb(16, 16, 8))
    const request = makeRequest([await imagePart(png1, 'image/png'), await imagePart(png2, 'image/png')])

    const { request: packed, auditRecord } = await packRequestImages(
      request,
      { mode: 'contact-sheet', auditRoot },
      createImageDecoder(),
    )

    expect(auditRecord).not.toBeNull()
    const sheetPath = auditRecord!.sheet as string
    const sheetBytes = await readFile(sheetPath)
    expect(sniffImageFormat(sheetBytes)).toBe('png')

    const images = auditRecord!.images as Array<{ original_file: string; sha256: string }>
    expect(await readFile(images[0]!.original_file)).toEqual(png1)
    expect(await readFile(images[1]!.original_file)).toEqual(png2)

    const origReqMeta = auditRecord!.original_request as { file: string; sha256: string }
    const packedReqMeta = auditRecord!.packed_request as { file: string; sha256: string }
    const unzippedOrig: unknown = JSON.parse(gunzipSync(await readFile(origReqMeta.file)).toString('utf8'))
    const unzippedPacked: unknown = JSON.parse(gunzipSync(await readFile(packedReqMeta.file)).toString('utf8'))
    expect(unzippedOrig).toEqual(request)
    expect(unzippedPacked).toEqual(packed)

    const jsonlLines = (await readFile(join(auditRoot, 'requests.jsonl'), 'utf8'))
      .trim()
      .split('\n')
      .map(line => JSON.parse(line) as Record<string, unknown>)
    expect(jsonlLines).toHaveLength(1)
    expect(jsonlLines[0]!.sheet_sha256).toBe(auditRecord!.sheet_sha256)
  })
})
