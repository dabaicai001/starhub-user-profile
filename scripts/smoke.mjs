import assert from 'node:assert/strict'
import { spawn, spawnSync } from 'node:child_process'
import { mkdtemp, readFile, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import { fileURLToPath } from 'node:url'

const archive = process.argv[2]
assert.ok(archive, 'Usage: npm run smoke -- <tarball>')
const cli = process.env.STARHUB_DSH_CLI
  ? resolve(process.env.STARHUB_DSH_CLI)
  : fileURLToPath(new URL('../node_modules/@deepseek-ai/dsh/lib/bin.js', import.meta.url))
const { version: dshVersion } = JSON.parse(await readFile(join(dirname(cli), '..', 'package.json'), 'utf8'))
console.log(`Testing official DSH ${dshVersion} on ${process.platform}/${process.arch}`)
const home = await mkdtemp(join(await realpath(tmpdir()), 'starhub-user-profile-smoke-'))
const env = { ...process.env, DSH_HOME: home, DSH_TELEMETRY_DISABLED: '1' }
const packageName = '@starhub/dsh-user-profile'
const namespace = 'starhub-user-profile'

async function withHost(check) {
  const child = spawn(process.execPath, [cli, 'web', '--no-open', '--host', '127.0.0.1', '--port', '0'], {
    cwd: home, env, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true,
  })
  const closed = new Promise(resolve => child.once('close', resolve))
  let output = ''
  let launchError
  child.on('error', error => { launchError = error })
  for (const stream of [child.stdout, child.stderr]) {
    stream.on('data', chunk => { output = (output + chunk).slice(-16_000) })
  }
  try {
    const deadline = Date.now() + 60_000
    let loginUrl
    while (Date.now() < deadline && child.exitCode === null && child.signalCode === null) {
      if (launchError) throw launchError
      loginUrl = output.match(/http:\/\/127\.0\.0\.1:\d+\/\?token=[a-zA-Z0-9_-]+/u)?.[0]
      if (loginUrl) break
      await delay(200)
    }
    assert.ok(loginUrl, 'Official DSH did not start')
    const origin = new URL(loginUrl).origin
    const login = await fetch(loginUrl, { redirect: 'manual', signal: AbortSignal.timeout(10_000) })
    const cookie = login.headers.get('set-cookie')?.split(';')[0]
    assert.ok(cookie, `DSH login returned ${login.status}`)

    async function rpc(method, args = {}) {
      const response = await fetch(`${origin}/api/${method}`, {
        method: 'POST', headers: { cookie, 'content-type': 'application/json' },
        signal: AbortSignal.timeout(10_000),
        body: JSON.stringify({ type: 'client-request', rpcId: crypto.randomUUID(), method, payload: { args } }),
      })
      assert.ok(response.ok, `${method} returned HTTP ${response.status}`)
      const { result } = await response.json()
      assert.ok(result.ok, `${method}: ${JSON.stringify(result.error)}`)
      return result.value
    }

    const view = async () => {
      const settings = await rpc('settings/describe')
      const entry = settings.namespaces.find(row => row.ns === namespace)
      assert.ok(entry, 'Plugin is missing from DSH Settings')
      return { revision: entry.revision, document: JSON.parse(entry.value.document) }
    }

    await check({ rpc, view, origin, cookie })
  } catch (error) {
    console.error(output.replace(/([?&]token=)[a-zA-Z0-9_-]+/gu, '$1[redacted]'))
    throw error
  } finally {
    child.kill()
    await closed
  }
}

try {
  const install = spawnSync(process.execPath, [cli, 'plugin', '--profile', 'web', 'add', resolve(archive)], {
    cwd: home, env, stdio: 'inherit', windowsHide: true, timeout: 120_000,
  })
  if (install.error) throw install.error
  assert.equal(install.status, 0, 'Official DSH could not install the package')
  const manifest = JSON.parse(await readFile(join(home, 'profiles', 'web', 'node_modules', packageName, 'package.json'), 'utf8'))
  assert.equal(manifest.name, packageName)
  assert.equal(manifest.os, undefined)
  assert.equal(manifest.cpu, undefined)
  assert.equal(manifest.dsh.bundle.platforms, undefined)

  const text = 'Start code review feedback with the conclusion.'
  await withHost(async ({ rpc, view, origin, cookie }) => {
    const page = await fetch(origin, { headers: { cookie }, signal: AbortSignal.timeout(10_000) })
    assert.ok(page.ok, `DSH index returned ${page.status}`)
    assert.ok((await page.text()).includes(packageName), 'Client module is missing from the DSH boot graph')

    const { document, revision } = await view()
    assert.equal(document.enabled, false)
    const next = { ...document, enabled: true, editGeneration: document.editGeneration + 1, traits: [{
      id: crypto.randomUUID(), dimension: 'communication', text, source: 'manual', status: 'active',
      locked: true, updatedAt: Date.now(),
    }] }
    await rpc('settings/update', { ns: namespace, patch: { document: JSON.stringify(next) }, expectedRevision: revision })
    assert.deepEqual((await view()).document, next)
  })
  await withHost(async ({ view }) => {
    const { document } = await view()
    assert.equal(document.enabled, true)
    assert.equal(document.traits[0]?.text, text)
  })
  console.log(`Verified ${process.platform}/${process.arch}: install, client boot graph, Settings write and restart.`)
} finally {
  await rm(home, { recursive: true, force: true, maxRetries: 3 })
}
