import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { generateManifestFromDir, parseWheelFilename } from './generate-manifest.mjs'

test('parseWheelFilename extracts ABI, PyTorch, and CUDA tags accurately', () => {
  assert.deepEqual(parseWheelFilename('insightface-0.7.3-cp313-cp313-win_amd64.whl'), {
    pkg: 'insightface',
    version: '0.7.3',
    os: 'windows',
    arch: 'amd64',
    python: 'cp313',
    torch: '*',
    cuda: '*',
    filename: 'insightface-0.7.3-cp313-cp313-win_amd64.whl'
  })

  assert.deepEqual(
    parseWheelFilename('flash_attn-2.8.3+cu130torch2.14-cp313-cp313-manylinux_2_28_x86_64.whl'),
    {
      pkg: 'flash-attn',
      version: '2.8.3',
      os: 'linux',
      arch: 'amd64',
      python: 'cp313',
      torch: '2.14',
      cuda: 'cu130',
      filename: 'flash_attn-2.8.3+cu130torch2.14-cp313-cp313-manylinux_2_28_x86_64.whl'
    }
  )

  assert.deepEqual(parseWheelFilename('nunchaku-1.3.0+cu12.6torch2.14-cp313-cp313-win_amd64.whl'), {
    pkg: 'nunchaku',
    version: '1.3.0',
    os: 'windows',
    arch: 'amd64',
    python: 'cp313',
    torch: '2.14',
    cuda: 'cu126',
    filename: 'nunchaku-1.3.0+cu12.6torch2.14-cp313-cp313-win_amd64.whl'
  })
})

test('generateManifestFromDir merges previous manifest, computes sha256, and writes PEP 503 index', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'kano-wheels-test-'))
  try {
    const prevPath = join(dir, 'prev-manifest.json')
    await writeFile(
      prevPath,
      JSON.stringify({
        schemaVersion: 1,
        wheels: [
          {
            pkg: 'insightface',
            version: '0.7.3',
            os: 'windows',
            arch: 'amd64',
            python: 'cp312',
            torch: '*',
            cuda: '*',
            releaseTag: 'v2026.11.01',
            filename: 'insightface-0.7.3-cp312-cp312-win_amd64.whl',
            sha256: 'b'.repeat(64)
          }
        ]
      }),
      'utf8'
    )

    const wheelsDir = join(dir, 'wheels')
    const simpleDir = join(dir, 'simple')
    const outManifest = join(dir, 'manifest.json')
    await import('node:fs/promises').then((fs) => fs.mkdir(wheelsDir, { recursive: true }))
    await writeFile(
      join(wheelsDir, 'sageattention-2.2.0+cu126torch2.14-cp313-cp313-win_amd64.whl'),
      'dummy-wheel-bytes'
    )

    const manifest = await generateManifestFromDir({
      wheelsDir,
      releaseTag: 'v2026.12.04',
      baseManifestPath: prevPath,
      outputManifestPath: outManifest,
      outputSimpleDir: simpleDir
    })

    assert.equal(manifest.wheels.length, 2)
    const sage = manifest.wheels.find((w) => w.pkg === 'sageattention')
    assert.ok(sage)
    assert.equal(sage.sha256.length, 64)
    assert.equal(sage.releaseTag, 'v2026.12.04')

    const sageHtml = await readFile(join(simpleDir, 'sageattention', 'index.html'), 'utf8')
    assert.match(sageHtml, /#sha256=[a-f0-9]{64}/)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
