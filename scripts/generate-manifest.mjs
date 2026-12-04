import { createHash } from 'node:crypto'
import { mkdir, readdir, readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const DEFAULT_REPO_URL = 'https://github.com/syncshio/kano-wheels'

function normalizePkgName(distSegment) {
  return distSegment.toLowerCase().replace(/[_.]+/g, '-')
}

function parsePlatformTag(platSegment) {
  const lower = platSegment.toLowerCase()
  const os = lower.includes('win')
    ? 'windows'
    : lower.includes('macosx') || lower.includes('darwin')
      ? 'macos'
      : 'linux'
  const arch =
    lower.includes('aarch64') || lower.includes('arm64')
      ? 'arm64'
      : lower.includes('amd64') || lower.includes('x86_64')
        ? 'amd64'
        : 'amd64'
  return { os, arch }
}

/**
 * Parses a standard PEP 427 wheel filename such as:
 *   - `insightface-0.7.3-cp313-cp313-win_amd64.whl`
 *   - `sageattention-2.2.0+cu126torch2.14-cp313-cp313-win_amd64.whl`
 *   - `flash_attn-2.7.4.post1+cu130torch2.14-cp312-cp312-linux_x86_64.whl`
 *   - `nunchaku-1.1.0+cu126torch2.14-cp313-cp313-win_amd64.whl`
 */
export function parseWheelFilename(filename) {
  if (!filename.toLowerCase().endsWith('.whl')) return null
  const stem = filename.slice(0, -4)
  const parts = stem.split('-')
  if (parts.length < 5) return null

  const platSegment = parts.at(-1)
  const pySegment = parts.at(-3)
  const rawVersion = parts[1]
  const pkg = normalizePkgName(parts[0])

  const [baseVersion, localPart = ''] = rawVersion.split('+', 2)
  const cuMatch = /cu(\d+(?:\.\d+)?)/i.exec(localPart)
  const torchMatch = /torch(\d+\.\d+)/i.exec(localPart)

  const { os, arch } = parsePlatformTag(platSegment)
  const python = /^cp\d+/i.test(pySegment) ? pySegment.toLowerCase() : 'py3'

  return {
    pkg,
    version: baseVersion,
    os,
    arch,
    python,
    torch: torchMatch ? torchMatch[1] : '*',
    cuda: cuMatch ? `cu${cuMatch[1].replace(/\./g, '')}`.toLowerCase() : '*',
    filename
  }
}

export async function sha256File(filePath) {
  const buf = await readFile(filePath)
  return createHash('sha256').update(buf).digest('hex')
}

export function mergeWheelEntries(existingWheels, nextWheels) {
  const byKey = new Map()
  const keyOf = (w) => `${w.pkg}|${w.os}|${w.arch}|${w.python}|${w.torch || '*'}|${w.cuda || '*'}`
  for (const item of existingWheels ?? []) {
    byKey.set(keyOf(item), item)
  }
  for (const item of nextWheels) {
    byKey.set(keyOf(item), item)
  }
  return [...byKey.values()].sort((a, b) =>
    `${a.pkg}:${a.os}:${a.python}:${a.cuda}:${a.torch}`.localeCompare(
      `${b.pkg}:${b.os}:${b.python}:${b.cuda}:${b.torch}`
    )
  )
}

export function buildPep503SimpleIndex(manifest) {
  const repoUrl = (manifest.repoUrl || DEFAULT_REPO_URL).replace(/\/+$/, '')
  const byPkg = new Map()
  for (const wheel of manifest.wheels) {
    const list = byPkg.get(wheel.pkg) ?? []
    list.push(wheel)
    byPkg.set(wheel.pkg, list)
  }

  const rootLinks = [...byPkg.keys()]
    .sort()
    .map((pkg) => `    <a href="${pkg}/">${pkg}</a>`)
    .join('\n')
  const rootHtml = `<!DOCTYPE html>\n<html>\n  <body>\n${rootLinks}\n  </body>\n</html>\n`

  const pkgPages = new Map()
  for (const [pkg, wheels] of byPkg.entries()) {
    const links = wheels
      .map((w) => {
        const href =
          w.url ||
          `${repoUrl}/releases/download/${encodeURIComponent(w.releaseTag)}/${encodeURIComponent(w.filename)}`
        const fragment = w.sha256 ? `#sha256=${w.sha256}` : ''
        return `    <a href="${href}${fragment}">${w.filename}</a>`
      })
      .join('\n')
    pkgPages.set(pkg, `<!DOCTYPE html>\n<html>\n  <body>\n${links}\n  </body>\n</html>\n`)
  }
  return { rootHtml, pkgPages }
}

export async function generateManifestFromDir({
  wheelsDir,
  releaseTag,
  repoUrl = DEFAULT_REPO_URL,
  baseManifestPath = '',
  outputManifestPath,
  outputSimpleDir = ''
}) {
  let existingWheels = []
  if (baseManifestPath) {
    try {
      const parsed = JSON.parse(await readFile(baseManifestPath, 'utf8'))
      if (Array.isArray(parsed?.wheels)) existingWheels = parsed.wheels
    } catch {
      // Ignore missing previous manifest on initial release
    }
  }

  const files = (await readdir(wheelsDir)).filter((name) => name.toLowerCase().endsWith('.whl'))
  const nextEntries = []
  for (const file of files) {
    const meta = parseWheelFilename(file)
    if (!meta) continue
    const digest = await sha256File(join(wheelsDir, file))
    nextEntries.push({
      ...meta,
      releaseTag,
      sha256: digest
    })
  }

  const manifest = {
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    repoUrl: repoUrl.replace(/\/+$/, ''),
    wheels: mergeWheelEntries(existingWheels, nextEntries)
  }

  if (outputManifestPath) {
    await writeFile(outputManifestPath, JSON.stringify(manifest, null, 2) + '\n', 'utf8')
  }

  if (outputSimpleDir) {
    const { rootHtml, pkgPages } = buildPep503SimpleIndex(manifest)
    await mkdir(outputSimpleDir, { recursive: true })
    await writeFile(join(outputSimpleDir, 'index.html'), rootHtml, 'utf8')
    for (const [pkg, html] of pkgPages.entries()) {
      const dir = join(outputSimpleDir, pkg)
      await mkdir(dir, { recursive: true })
      await writeFile(join(dir, 'index.html'), html, 'utf8')
    }
  }

  return manifest
}

async function cli() {
  const args = process.argv.slice(2)
  const flag = (name, fallback = '') => {
    const idx = args.indexOf(name)
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback
  }

  const wheelsDir = resolve(flag('--wheels-dir', 'dist-wheels'))
  const releaseTag = flag('--release-tag', process.env.GITHUB_REF_NAME || 'v0.1.0')
  const repoUrl = flag('--repo-url', DEFAULT_REPO_URL)
  const baseManifestPath = flag('--base-manifest', '')
  const outputManifestPath = resolve(flag('--output', join(wheelsDir, 'manifest.json')))
  const outputSimpleDir = flag('--simple-dir', '') ? resolve(flag('--simple-dir')) : ''

  const manifest = await generateManifestFromDir({
    wheelsDir,
    releaseTag,
    repoUrl,
    baseManifestPath,
    outputManifestPath,
    outputSimpleDir
  })
  console.log(
    `Generated manifest.json with ${manifest.wheels.length} wheel(s) -> ${outputManifestPath}`
  )
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await cli()
}
