import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createHash } from 'node:crypto'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { apply } from '../src/host/index.ts'
import { projectForCwd } from '../src/host/project.ts'
import {
  applyCompaction, assignProjects, mergeEpisodes, projectOfCwd, scopeMemories, tierOf, upsertMemory,
} from '../src/memory.ts'
import type { Memory } from '../src/memory.ts'
import { decodeProfile, EMPTY_DOCUMENT, NAMESPACE } from '../src/profile.ts'
import type { Profile } from '../src/profile.ts'

const DAY = 24 * 3_600_000
const runApply = apply as unknown as (context: unknown, config: { document: { get: () => string } }) => void

function memory(text: string, overrides: Partial<Memory> = {}): Memory {
  const now = Date.now()
  return {
    id: crypto.randomUUID(), tier: 'semantic', text, kind: 'fact', source: 'observed',
    createdAt: now, updatedAt: now, score: 3, tags: [], ...overrides,
  }
}

function profileWith(memories: Memory[], overrides: Partial<Profile> = {}): Profile {
  const base = decodeProfile(EMPTY_DOCUMENT)
  assert.ok(base)
  return { ...base, enabled: true, memories, ...overrides }
}

function hashSession(id: string): string {
  return createHash('sha256').update(id).digest('hex')
}

function documentState(profile: Profile) {
  return { document: JSON.stringify(profile), revision: 1 }
}

interface CapturedContext {
  name: string
  text: (input: { agent: { session: unknown } }) => string
}

function listenHandlers() {
  const map = new Map<string, ((...args: unknown[]) => void)[]>()
  return {
    map,
    on: (name: string, handler: (...args: unknown[]) => void) => {
      const list = map.get(name) ?? []
      list.push(handler)
      map.set(name, list)
      return () => {}
    },
    emit: (session: unknown, event: { type: string; data?: unknown; surfaceOp?: string }) => {
      for (const handler of map.get('session/event') ?? []) handler(session, event)
    },
  }
}

function streamAnswer(text: string) {
  return (async function* () {
    yield { type: 'block-start', index: 0, blockType: 'text' }
    yield { type: 'text-delta', index: 0, text }
    yield { type: 'block-end', index: 0, block: { type: 'text', text } }
    yield { type: 'finish', reason: { kind: 'stop' } }
  })()
}

test('a project key comes from the session cwd and scopes retrieval to that project', () => {
  assert.equal(projectOfCwd('D:\\code\\new_project\\starhub'), 'starhub')
  assert.equal(projectOfCwd('D:/Flowra/'), 'flowra')
  assert.equal(projectOfCwd('D:\\'), undefined)
  assert.equal(projectOfCwd('/'), undefined)
  assert.equal(projectOfCwd(''), undefined)
  assert.equal(projectOfCwd(undefined), undefined)

  const starhub = memory('StarHub 检索', { project: 'starhub', kind: 'project' })
  const ironman = memory('ironman 订单', { project: 'ironman', kind: 'project' })
  const flowra = memory('flowra 同步', { project: 'flowra', kind: 'project' })
  const manual = memory('手工全局约定', { source: 'manual' })
  const cross = memory('mall_server 价格规则', { project: 'ironman', tags: ['mall_server'] })
  const plainTag = memory('api 技术标签记忆', { project: 'payments', tags: ['api'] })
  const unattributed = memory('尚未回填的旧记忆')
  const all = [starhub, ironman, flowra, manual, cross, plainTag, unattributed]

  assert.deepEqual(scopeMemories(all, 'starhub').map(item => item.text), ['StarHub 检索', '手工全局约定'])
  assert.deepEqual(scopeMemories(all, 'mall_server').map(item => item.text), ['手工全局约定', 'mall_server 价格规则'])
  // A sibling repository name is not the same project; prefix guesses are not used.
  assert.deepEqual(scopeMemories(all, 'starhub-user-profile').map(item => item.text), ['手工全局约定'])
  assert.deepEqual(scopeMemories(all, 'api-gateway').map(item => item.text), ['手工全局约定'],
    'ordinary tags must not prefix-match a project name')
  assert.deepEqual(scopeMemories(all, 'flowra').map(item => item.text), ['flowra 同步', '手工全局约定'])
  // Without a project only profile-wide and not-yet-attributed entries remain.
  assert.deepEqual(scopeMemories(all, undefined).map(item => item.text), ['手工全局约定', '尚未回填的旧记忆'])
})

test('git worktrees and nested directories resolve to the main repository', () => {
  const root = mkdtempSync(join(tmpdir(), 'starhub-project-'))
  try {
    const main = join(root, 'main-repo')
    mkdirSync(join(main, '.git'), { recursive: true })
    mkdirSync(join(main, 'src', 'deep'), { recursive: true })
    assert.equal(projectForCwd(join(main, 'src', 'deep')), 'main-repo')

    const worktree = join(root, 'feature-wt')
    mkdirSync(worktree, { recursive: true })
    const worktreeGit = join(main, '.git', 'worktrees', 'feature-wt')
    mkdirSync(worktreeGit, { recursive: true })
    writeFileSync(join(worktreeGit, 'commondir'), '../..\n')
    writeFileSync(join(worktree, '.git'), `gitdir: ${worktreeGit}\n`)
    assert.equal(projectForCwd(worktree), 'main-repo')

    const sibling = join(root, 'main-repo-client')
    mkdirSync(join(sibling, '.git'), { recursive: true })
    assert.equal(projectForCwd(sibling), 'main-repo-client')
    assert.notEqual(projectForCwd(sibling), projectForCwd(main))
  } finally {
    rmSync(root, { recursive: true, force: true })
  }
})

test('upsert, episode folding and compaction preserve project boundaries', () => {
  const proposal = { text: '订单服务使用 MySQL', kind: 'project' as const, score: 4, tags: ['mysql'] }
  const starhub = upsertMemory([], proposal, 'hash-a', 'observed', 'starhub')
  assert.equal(starhub[0]?.project, 'starhub')
  assert.equal(upsertMemory(starhub, proposal, 'hash-b', 'observed', 'starhub').length, 1)
  const both = upsertMemory(starhub, proposal, 'hash-c', 'observed', 'ironman')
  assert.equal(both.length, 2)
  assert.deepEqual(both.map(item => item.project).sort(), ['ironman', 'starhub'])

  const legacy = memory('订单服务使用 PostgreSQL')
  const adopted = upsertMemory([legacy], {
    text: '订单服务使用 PostgreSQL', kind: 'project', score: 4, tags: [],
  }, 'hash-d', 'observed', 'starhub')
  assert.equal(adopted.length, 1)
  assert.equal(adopted[0]?.project, 'starhub')

  const manual = memory('手工规则', { source: 'manual' })
  const kept = upsertMemory([manual], {
    text: '手工规则', kind: 'fact', score: 4, tags: [],
  }, 'hash-e', 'observed', 'starhub')
  assert.equal(kept.length, 2)
  assert.equal(kept.find(item => item.id === manual.id)?.project, undefined)

  const first = memory('给订单查询加了联合索引', {
    tier: 'episodic', kind: 'task', project: 'starhub', occurredAt: Date.now() - DAY, outcome: 'done',
  })
  const second = memory('给订单查询加了联合索引。', {
    tier: 'episodic', kind: 'task', project: 'ironman', occurredAt: Date.now(), outcome: 'done',
  })
  assert.equal(mergeEpisodes([first, second]).length, 2)
  const twin = memory('给订单查询加了联合索引。', {
    tier: 'episodic', kind: 'task', project: 'starhub', occurredAt: Date.now(), outcome: 'done',
  })
  const folded = mergeEpisodes([first, twin])
  assert.equal(folded.length, 1)
  assert.equal(folded[0]?.project, 'starhub')
  const unknown = [
    memory('未知项目经历甲', { tier: 'episodic', kind: 'task', occurredAt: Date.now() }),
    memory('未知项目经历乙', { tier: 'episodic', kind: 'task', occurredAt: Date.now() }),
  ]
  assert.equal(mergeEpisodes(unknown).length, 2, 'unattributed experiences are never folded together')

  const compacted = applyCompaction(
    [memory('alpha 一条', { project: 'alpha' }), memory('alpha 二条', { project: 'alpha' })],
    [{ text: 'alpha 合并', kind: 'fact', score: 4, tags: [] }],
    'alpha',
  )
  assert.equal(compacted.length, 1)
  assert.equal(compacted[0]?.project, 'alpha')
})

test('legacy memories are attributed from their session, tag or tag evidence', () => {
  const fromStarhub = memory('StarHub 会话留下的记忆', { session: hashSession('session-a') })
  const tagged = memory('flowra 标签记忆', { tags: ['flowra', '同步'] })
  const inferred = memory('cms 日志记忆', { tags: ['cms'] })
  const evidence = memory('ironman cms 记忆', { project: 'ironman', tags: ['cms'] })
  const manual = memory('手工全局', { source: 'manual' })
  const unknown = memory('没有线索', { tags: ['zzz'] })
  const result = assignProjects(
    [fromStarhub, tagged, inferred, evidence, manual, unknown],
    new Map([[hashSession('session-a'), 'starhub']]),
    ['starhub', 'flowra', 'ironman'],
  )
  assert.equal(result.changed, true)
  assert.equal(result.memories[0]?.project, 'starhub')
  assert.equal(result.memories[1]?.project, 'flowra')
  assert.equal(result.memories[2]?.project, 'ironman')
  assert.equal(result.memories[3]?.project, 'ironman')
  assert.equal(result.memories[4]?.project, undefined)
  assert.equal(result.memories[5]?.project, undefined)
})

test('version 3 documents migrate to version 4 without losing memories', () => {
  const id = crypto.randomUUID()
  const document = JSON.stringify({
    version: 3, enabled: true, autoLearn: false, sshSummary: false, editGeneration: 2, traits: [],
    memories: [{
      id, tier: 'semantic', text: '旧记忆', kind: 'project', source: 'observed',
      createdAt: 1, updatedAt: 2, score: 3, tags: ['starhub'],
    }],
  })
  const profile = decodeProfile(document)
  assert.ok(profile)
  assert.equal(profile.version, 4)
  const legacy = profile.memories[0]
  assert.ok(legacy)
  assert.equal(legacy.id, id)
  assert.equal(legacy.project, undefined)
  const stored = decodeProfile(JSON.stringify({ ...profile, memories: [{ ...legacy, project: 'starhub' }] }))
  assert.ok(stored)
  assert.equal(stored.memories[0]?.project, 'starhub')
})

test('a conversation only injects memories of its current project', () => {
  const contexts = new Map<string, CapturedContext['text']>()
  const state = documentState(profileWith([
    memory('StarHub 订单服务使用 MySQL 检索订单', { project: 'starhub', kind: 'project' }),
    memory('ironman 订单服务使用 MySQL 检索订单', { project: 'ironman', kind: 'project' }),
    memory('全局约定：订单服务使用 MySQL 检索', { source: 'manual' }),
    memory('给 StarHub 订单服务加过 MySQL 索引', {
      tier: 'episodic', kind: 'task', project: 'starhub', outcome: 'done', occurredAt: Date.now(),
    }),
    memory('给 ironman 订单服务加过 MySQL 索引', {
      tier: 'episodic', kind: 'task', project: 'ironman', outcome: 'done', occurredAt: Date.now(),
    }),
  ]))
  const session = { id: 'session-scope-test', header: { origin: 'user', cwd: 'D:\\code\\new_project\\starhub' } }
  const events = listenHandlers()
  const ctx = {
    get: () => undefined,
    inject: () => {},
    effect: (run: () => unknown) => { run(); return () => {} },
    on: events.on,
    settings: {
      writable: true,
      describe: () => [{ ns: NAMESPACE, revision: state.revision, value: { document: state.document } }],
      update: async () => true,
      configure: () => () => {},
    },
    fiber: undefined,
    systemPrompt: {
      context: (definition: CapturedContext) => {
        contexts.set(definition.name, definition.text)
        return () => {}
      },
    },
    agents: {
      withoutInitiator: (run: () => Promise<void>) => run(),
      get: () => ({ model: { current: () => ({ provider: 'test', model: 'test' }) } }),
    },
    llm: { resolveModelInfo: async () => ({ context: { contextWindow: 1_000_000 } }) },
  }
  runApply(ctx as never, { document: { get: () => state.document } })
  events.emit(session, { type: 'turn/start' })
  events.emit(session, {
    type: 'user/message', surfaceOp: 'append',
    data: createUserMessage({
      content: [{ type: 'text', text: '订单服务 MySQL 检索 索引' }],
      source: { kind: 'user' },
    }),
  })

  const memories = contexts.get('starhub-user-profile-memory')?.({ agent: { session } }) ?? ''
  assert.match(memories, /StarHub 订单服务/u)
  assert.doesNotMatch(memories, /ironman/u)
  assert.match(memories, /全局约定/u)

  const episodes = contexts.get('starhub-user-profile-episode')?.({ agent: { session } }) ?? ''
  assert.match(episodes, /StarHub 订单服务/u)
  assert.doesNotMatch(episodes, /ironman/u)
})

test('legacy memories receive their session project on startup', async () => {
  const legacy = memory('旧 StarHub 记忆', { session: hashSession('session-zero') })
  const tagged = memory('旧 flowra 记忆', { tags: ['flowra'] })
  const manual = memory('手工全局记忆', { source: 'manual' })
  const state = documentState(profileWith([legacy, tagged, manual], { editGeneration: 5 }))
  const sessionQuery = {
    listSessions: async () => [
      { header: { id: 'session-zero', cwd: 'D:\\code\\new_project\\starhub' } },
      { header: { id: 'session-flowra', cwd: 'D:\\flowra' } },
    ],
  }
  const ctx = {
    get: () => undefined,
    inject: (services: string[], callback: (child: unknown) => void) => {
      if (!Array.isArray(services) || services.includes('webServer')) return
      if (services.includes('sessionQuery')) callback({ sessionQuery })
    },
    effect: (run: () => unknown) => { run(); return () => {} },
    on: () => () => {},
    settings: {
      writable: true,
      describe: () => [{ ns: NAMESPACE, revision: state.revision, value: { document: state.document } }],
      update: async (_ns: string, patch: { document: string }) => {
        state.document = patch.document
        state.revision += 1
        return true
      },
      configure: () => () => {},
    },
    fiber: undefined,
    systemPrompt: { context: () => () => {} },
    agents: { withoutInitiator: (run: () => Promise<void>) => run(), get: () => undefined },
    llm: { resolveModelInfo: async () => ({ context: { contextWindow: 1_000_000 } }) },
  }
  runApply(ctx as never, { document: { get: () => state.document } })

  const deadline = Date.now() + 2_000
  while (Date.now() < deadline &&
    decodeProfile(state.document)?.memories.find(item => item.id === legacy.id)?.project === undefined) {
    await delay(10)
  }
  const saved = decodeProfile(state.document)
  assert.ok(saved)
  assert.equal(saved.version, 4)
  assert.equal(saved.editGeneration, 5)
  assert.equal(saved.memories.find(item => item.id === legacy.id)?.project, 'starhub')
  assert.equal(saved.memories.find(item => item.id === tagged.id)?.project, 'flowra')
  assert.equal(saved.memories.find(item => item.id === manual.id)?.project, undefined)
})

test('a new live project retries an inconclusive legacy backfill', async () => {
  const legacy = memory('只带会话哈希的旧记忆', { session: hashSession('target-session') })
  const state = documentState(profileWith([legacy]))
  let records = [{ header: { id: 'other-session', cwd: 'D:\\other' } }]
  let scans = 0
  const sessionQuery = {
    listSessions: async () => {
      scans += 1
      return records
    },
  }
  const events = listenHandlers()
  const live = { id: 'live-session', header: { origin: 'user', cwd: 'D:\\flowra' } }
  const ctx = {
    get: () => undefined,
    inject: (services: string[], callback: (child: unknown) => void) => {
      if (!Array.isArray(services) || services.includes('webServer')) return
      if (services.includes('sessionQuery')) callback({ sessionQuery })
    },
    effect: (run: () => unknown) => { run(); return () => {} },
    on: events.on,
    settings: {
      writable: true,
      describe: () => [{ ns: NAMESPACE, revision: state.revision, value: { document: state.document } }],
      update: async (_ns: string, patch: { document: string }) => {
        state.document = patch.document
        state.revision += 1
        return true
      },
      configure: () => () => {},
    },
    fiber: undefined,
    systemPrompt: { context: () => () => {} },
    agents: { withoutInitiator: (run: () => Promise<void>) => run(), get: () => undefined },
    llm: { resolveModelInfo: async () => ({ context: { contextWindow: 1_000_000 } }) },
  }
  runApply(ctx as never, { document: { get: () => state.document } })

  const firstScan = Date.now() + 1_000
  while (Date.now() < firstScan && scans === 0) await delay(5)
  await delay(30)
  assert.equal(decodeProfile(state.document)?.memories[0]?.project, undefined,
    'the first inconclusive scan leaves the memory unattributed')

  records = [...records, { header: { id: 'target-session', cwd: 'D:\\flowra' } }]
  events.emit(live, { type: 'turn/start' })
  const deadline = Date.now() + 1_000
  while (Date.now() < deadline &&
    decodeProfile(state.document)?.memories.find(item => item.id === legacy.id)?.project === undefined) {
    await delay(10)
  }
  const saved = decodeProfile(state.document)
  assert.ok(saved)
  assert.equal(saved.memories.find(item => item.id === legacy.id)?.project, 'flowra')
  assert.ok(scans >= 2, `expected a retry scan once a new project appeared, saw ${scans}`)
})

test('new extraction memories inherit the project and only see that project as known', async () => {
  const existingStarhub = memory('StarHub 现有记忆：检索使用 BM25', { project: 'starhub' })
  const existingIronman = memory('ironman 现有记忆：检索使用 BM25', { project: 'ironman' })
  const state = documentState(profileWith([existingStarhub, existingIronman], { autoLearn: false }))
  const payloads: string[] = []
  const events = listenHandlers()
  const session = { id: 'session-extract-project', header: { origin: 'user', cwd: 'D:\\work\\starhub' } }
  const ctx = {
    get: () => undefined,
    inject: () => {},
    effect: (run: () => unknown) => { run(); return () => {} },
    on: events.on,
    settings: {
      writable: true,
      describe: () => [{ ns: NAMESPACE, revision: state.revision, value: { document: state.document } }],
      update: async (_ns: string, patch: { document: string }) => {
        state.document = patch.document
        state.revision += 1
        return true
      },
      configure: () => () => {},
    },
    fiber: undefined,
    systemPrompt: { context: () => () => {} },
    agents: {
      withoutInitiator: (run: () => Promise<void>) => run(),
      get: () => ({ model: { current: () => ({ provider: 'test', model: 'test' }) } }),
    },
    llm: {
      resolveModelInfo: async () => ({ context: { contextWindow: 1_000_000 } }),
      prepareCall: async () => ({
        config: {},
        stream: async function* (request: { messages?: { content?: { text?: string }[] }[] }) {
          payloads.push(request.messages?.[0]?.content?.[0]?.text ?? '')
          yield* streamAnswer(JSON.stringify({
            memories: [{ tier: 'semantic', kind: 'project', text: 'StarHub 使用 pnpm 管理依赖', score: 4, tags: ['starhub'] }],
          }))
        },
      }),
    },
  }
  runApply(ctx as never, { document: { get: () => state.document } })
  events.emit(session, { type: 'turn/start' })
  events.emit(session, {
    type: 'user/message', surfaceOp: 'append',
    data: createUserMessage({
      content: [{ type: 'text', text: '记住：StarHub 使用 pnpm 管理依赖，所有订单服务统一使用 MySQL 8。' }],
      source: { kind: 'user' },
    }),
  })
  events.emit(session, { type: 'turn/end', data: { reason: { kind: 'completed' } } })

  const deadline = Date.now() + 5_000
  while (Date.now() < deadline && decodeProfile(state.document)?.memories.length === 2) await delay(20)
  const saved = decodeProfile(state.document)
  assert.ok(saved)
  const added = saved.memories.find(item => item.text.includes('pnpm 管理依赖'))
  assert.ok(added, 'the extracted memory was stored')
  assert.equal(added.project, 'starhub')
  assert.equal(payloads.length, 1)
  const payload = JSON.parse(payloads[0] ?? '{}') as { project?: string; memories?: { text: string }[] }
  assert.equal(payload.project, 'starhub')
  assert.ok((payload.memories ?? []).every(item => !item.text.includes('ironman')))
})

test('semantic compaction groups calls and results by project', async () => {
  const memories = [
    ...Array.from({ length: 30 }, (_, index) => memory(`alpha 事实 ${index}`, { project: 'alpha', kind: 'project' })),
    ...Array.from({ length: 30 }, (_, index) => memory(`beta 事实 ${index}`, { project: 'beta', kind: 'project' })),
    memory('campaign 事实 0，尚未回填'),
    memory('campaign 事实 1，尚未回填'),
  ]
  const state = documentState(profileWith(memories))
  const routes = new Map<string, (request: IncomingMessage, response: ServerResponse) => Promise<void>>()
  const cleanups: (() => void)[] = []
  const payloads: string[] = []
  let call = 0
  const child = {
    effect: (run: () => unknown) => {
      const result = run()
      if (typeof result === 'function') cleanups.push(result as () => void)
      return () => {}
    },
    webServer: {
      register: (route: { path: string; handler: (request: IncomingMessage, response: ServerResponse) => Promise<void> }) => {
        routes.set(route.path, route.handler)
        return () => {}
      },
    },
  }
  const ctx = {
    get: (name: string) => name === 'agentDefaultModel'
      ? { currentSelection: () => ({ provider: 'test', model: 'test' }) }
      : undefined,
    inject: (services: string[], callback: (childContext: unknown) => void) => {
      if (Array.isArray(services) && services.includes('webServer')) callback(child)
    },
    effect: (run: () => unknown) => {
      const result = run()
      if (typeof result === 'function') cleanups.push(result as () => void)
      return () => {}
    },
    on: () => () => {},
    settings: {
      writable: true,
      describe: () => [{ ns: NAMESPACE, revision: state.revision, value: { document: state.document } }],
      update: async (_ns: string, patch: { document: string }) => {
        state.document = patch.document
        state.revision += 1
        return true
      },
      configure: () => () => {},
    },
    fiber: undefined,
    systemPrompt: { context: () => () => {} },
    agents: { withoutInitiator: (run: () => Promise<void>) => run(), get: () => undefined },
    llm: {
      prepareCall: async () => ({
        config: {},
        stream: async function* (request: { system: string; messages?: { content?: { text?: string }[] }[] }) {
          payloads.push(request.messages?.[0]?.content?.[0]?.text ?? '')
          const limit = Number(/Keep at most (\d+) items/u.exec(request.system)?.[1] ?? 1)
          const items = Array.from({ length: Math.min(limit, 1) }, () => ({
            text: `整理后的记忆 ${call++}`, kind: 'fact', score: 3, tags: [],
          }))
          yield* streamAnswer(JSON.stringify({ memories: items }))
        },
      }),
    },
  }
  runApply(ctx as never, { document: { get: () => state.document } })
  const handler = routes.get('/starhub-user-profile/compact')
  assert.ok(handler, 'manual compaction route is registered')
  const response = {
    status: 0, body: '', writeHead(status: number) { this.status = status }, end(body: string) { this.body = body },
  }
  await handler({ method: 'POST' } as IncomingMessage, response as unknown as ServerResponse)
  assert.equal(response.status, 202)

  const deadline = Date.now() + 3_000
  while (Date.now() < deadline &&
    (decodeProfile(state.document)?.memories.filter(item => tierOf(item) === 'semantic').length ?? 0) > 40) {
    await delay(10)
  }
  const saved = decodeProfile(state.document)
  assert.ok(saved)
  const semantic = saved.memories.filter(item => tierOf(item) === 'semantic')
  assert.ok(semantic.length <= 40)
  assert.equal(semantic.filter(item => item.project === 'alpha').length, 2)
  assert.equal(semantic.filter(item => item.project === 'beta').length, 2)
  assert.equal(semantic.filter(item => item.project === undefined).length, 2,
    'unattributed entries are left untouched until the backfill')
  assert.equal(semantic.length, 6)

  assert.equal(payloads.length, 4, 'one call per project chunk')
  for (const payload of payloads) {
    const chunk = JSON.parse(payload) as { memories: { text: string }[] }
    assert.ok(chunk.memories.length > 0)
    assert.equal(new Set(chunk.memories.map(item => item.text.split(' ')[0])).size, 1,
      'a compaction call never mixes two projects')
  }
  for (const cleanup of cleanups) cleanup()
})
