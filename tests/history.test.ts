import assert from 'node:assert/strict'
import { test } from 'node:test'
import { setTimeout as delay } from 'node:timers/promises'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { groupExcerpts, HISTORY_ROUTE, installHistory, sessionExcerpt } from '../src/host/history.ts'
import type { HistoryStatus } from '../src/host/history.ts'
import { historyText, mergeHistoryTraits, parseProposals } from '../src/host/learning.ts'
import { decodeProfile, EMPTY_DOCUMENT, NAMESPACE } from '../src/profile.ts'
import type { Profile } from '../src/profile.ts'

function profile(): Profile {
  const value = decodeProfile(EMPTY_DOCUMENT)
  assert.ok(value)
  return { ...value, enabled: true, autoLearn: true }
}

test('history excerpts keep authored prose and drop code, quotes and credentials', () => {
  const message = createUserMessage({
    content: [{ type: 'text', text: [
      '我在维护一个 Go 写的订单服务，日常用 MySQL 和 Redis。',
      '```sql',
      'select * from orders',
      '```',
      '> 引用的一段历史',
      'api_key: fixture-value',
    ].join('\n') }],
    source: { kind: 'user' },
  })
  assert.equal(historyText(message), '我在维护一个 Go 写的订单服务，日常用 MySQL 和 Redis。')
  assert.equal(historyText(createUserMessage({
    content: [{ type: 'text', text: '注入的上下文' }],
    source: { kind: 'model', provider: 'test', model: 'test' },
  })), '')
})

test('history traits are additive, active, deduplicated and bounded', () => {
  const before = { ...profile(), traits: [{
    id: crypto.randomUUID(), dimension: 'communication' as const, text: '用中文交流', source: 'manual' as const,
    status: 'active' as const, locked: true, updatedAt: Date.now(),
  }] }
  const updates = parseProposals(JSON.stringify({ traits: [
    { dimension: 'workflow', text: '维护 Go 订单服务', kind: 'observed', evidence: 0 },
    { dimension: 'communication', text: '用中文交流。', kind: 'observed', evidence: 0 },
    { dimension: 'communication', text: '密码: fixture', kind: 'observed', evidence: 0 },
  ] }))
  const merged = mergeHistoryTraits(before, updates)
  assert.equal(merged.traits.length, 2)
  assert.equal(merged.traits[0], before.traits[0])
  assert.equal(merged.traits[1]?.status, 'active')
  assert.equal(merged.traits[1]?.source, 'observed')
})

test('excerpt batching keeps every excerpt and respects size limits', () => {
  const excerpts = Array.from({ length: 11 }, (_, index) => `第 ${index} 段历史内容`.repeat(10))
  const batches = groupExcerpts(excerpts)
  assert.equal(batches.reduce((sum, batch) => sum + batch.count, 0), excerpts.length)
  assert.ok(batches.every(batch => batch.count <= 5))
  assert.deepEqual(groupExcerpts([]), [])
})

test('an oversized excerpt is cut into batches instead of overflowing the model', () => {
  const huge = '长'.repeat(20_000)
  const batches = groupExcerpts([huge])
  assert.ok(batches.length > 1)
  assert.ok(batches.every(batch => batch.text.length <= 6_000))
  assert.equal(batches.reduce((sum, batch) => sum + batch.count, 0), 1, 'the split session still counts once')
  assert.equal(batches.map(batch => batch.text).join('').length, huge.length, 'no excerpt text is dropped')
})

test('one long past session is bounded before it reaches a batch', () => {
  const line = '我在维护一个 Go 写的订单服务，日常用 MySQL 和 Redis。'
  const text = Array.from({ length: 20 }, () => line).join('\n')
  const events = Array.from({ length: 120 }, () => ({
    type: 'user/message',
    data: createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }),
  }))
  const excerpt = sessionExcerpt(events)
  assert.ok(excerpt.length <= 4_010, `bounded excerpt, got ${excerpt.length}`)
  assert.ok(excerpt.startsWith(line.slice(0, 10)) && excerpt.endsWith(line.slice(-10)), 'keeps both the opening and the latest turns')
  const batches = groupExcerpts([excerpt])
  assert.equal(batches.length, 1)
  assert.ok(batches.every(batch => batch.text.length <= 6_000))
})

interface FakeHost {
  document: () => string
  start: () => Promise<{ code: number }>
  cancel: () => Promise<{ code: number }>
  poll: () => Promise<HistoryStatus>
  calls: string[]
}

function host(options: {
  document: string
  sessions: { id: string; messages: string[] }[]
  reply?: string
  replies?: string[]
  model?: boolean
}): FakeHost {
  const state = { document: options.document, revision: 3 }
  const routes = new Map<string, (req: unknown, res: unknown) => void>()
  const calls: string[] = []

  const ctx = {
    effect: (run: () => unknown) => {
      const dispose = run()
      return () => { if (typeof dispose === 'function') (dispose as () => void)() }
    },
    webServer: {
      register: (route: { path: string; handler: (req: unknown, res: unknown) => void }) => {
        routes.set(route.path, route.handler)
        return () => routes.delete(route.path)
      },
    },
    sessionQuery: {
      listSessions: async () => options.sessions.map(session => ({
        header: { id: session.id, origin: 'user' }, live: false, persisted: true,
      })),
      readSurface: async (sessionId: string) => {
        const session = options.sessions.find(item => item.id === sessionId)
        return {
          session: { id: sessionId }, inheritedEventCount: 0, capturedThroughSeq: null,
          events: (session?.messages ?? []).map(text => ({
            type: 'user/message',
            data: createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }),
          })),
        }
      },
    },
    agentDefaultModel: {
      currentSelection: () => options.model === false ? undefined : { provider: 'test', model: 'test' },
    },
    settings: {
      writable: true,
      describe: () => [{ ns: NAMESPACE, revision: state.revision }],
      update: async (_ns: string, patch: { document: string }) => {
        state.document = patch.document
        state.revision += 1
        return true
      },
    },
    llm: {
      prepareCall: async () => ({
        config: {},
        stream: async function* (request: { system: string }) {
          const index = calls.length
          calls.push(request.system)
          const reply = options.replies?.[index] ?? options.reply ?? JSON.stringify({ traits: [
            { dimension: 'workflow', text: '维护 Go 订单服务', kind: 'observed', evidence: 0 },
            { dimension: 'communication', text: '先给结论再给证据', kind: 'observed', evidence: 0 },
          ] })
          yield { type: 'block-start', index: 0, blockType: 'text' }
          yield { type: 'text-delta', index: 0, text: reply }
          yield { type: 'block-end', index: 0, block: { type: 'text', text: reply } }
          yield { type: 'finish', reason: { kind: 'stop' } }
        },
      }),
    },
  }

  installHistory(ctx as never, () => decodeProfile(state.document))

  const call = (method: string, body?: object): Promise<{ code: number; json?: unknown }> => new Promise((resolve, reject) => {
    const handler = routes.get(HISTORY_ROUTE)
    if (!handler) { reject(new Error('history route is missing')); return }
    const chunks = body ? [Buffer.from(JSON.stringify(body))] : []
    const request = {
      method,
      headers: { origin: 'http://127.0.0.1:9', host: '127.0.0.1:9' },
      async *[Symbol.asyncIterator]() { for (const chunk of chunks) yield chunk },
      destroy() {},
    }
    let code = 0
    let text = ''
    const response = {
      writableEnded: false,
      writeHead(value: number) { code = value; return response },
      end(value?: string) { text = value ?? ''; response.writableEnded = true; resolve({ code, json: text ? JSON.parse(text) : undefined }) },
    }
    void Promise.resolve(handler(request, response)).catch(reject)
  })

  const poll = async (): Promise<HistoryStatus> => {
    const result = await call('GET')
    return result.json as HistoryStatus
  }

  return {
    document: () => state.document,
    start: async () => { const result = await call('POST', { action: 'start' }); return { code: result.code } },
    cancel: async () => { const result = await call('POST', { action: 'cancel' }); return { code: result.code } },
    poll,
    calls,
  }
}

async function until(host: FakeHost): Promise<HistoryStatus> {
  const deadline = Date.now() + 4_000
  let status = await host.poll()
  while (status.state === 'running' && Date.now() < deadline) {
    await delay(30)
    status = await host.poll()
  }
  return status
}

test('the route summarizes saved sessions and reports progress', async () => {
  const before = JSON.stringify(profile())
  const fake = host({
    document: before,
    sessions: [
      { id: 's1', messages: ['我在维护一个 Go 写的订单服务，日常用 MySQL 和 Redis，部署在 Linux。', '以后先给结论，再列证据。'] },
      { id: 's2', messages: ['继续优化那条慢查询，索引已经加过了，但还需要确认执行计划里有没有回表。'] },
    ],
  })
  const started = await fake.start()
  assert.equal(started.code, 202)
  const status = await until(fake)
  assert.equal(status.state, 'done')
  assert.equal(status.sessions, 2)
  assert.equal(status.learned, 2)
  assert.equal(status.processed, status.total)
  const document = decodeProfile(fake.document())
  assert.equal(document?.traits.length, 2)

  const again = await fake.start()
  assert.equal(again.code, 202)
  const repeated = await until(fake)
  assert.equal(repeated.learned, 0, 'already covered traits are not added twice')
})

test('a failed batch is skipped while the other batches still add traits', async () => {
  const sessions = Array.from({ length: 6 }, (_, index) => ({
    id: `s${index}`,
    messages: [`第 ${index} 个会话在讨论订单服务的慢查询与索引设计，涉及 MySQL、Redis 和 Linux 部署。`],
  }))
  const valid = JSON.stringify({ traits: [
    { dimension: 'workflow', text: '关注订单服务的慢查询与索引', kind: 'observed', evidence: 0 },
  ] })
  const fake = host({ document: JSON.stringify(profile()), sessions, replies: ['', valid] })
  await fake.start()
  const status = await until(fake)
  assert.equal(status.state, 'done')
  assert.equal(status.note, 'partial')
  assert.equal(status.failed, 1)
  assert.equal(status.learned, 1, 'the successful batch still writes its trait')
  assert.equal(decodeProfile(fake.document())?.traits.length, 1)
})

test('the job only fails when every batch fails', async () => {
  const sessions = Array.from({ length: 6 }, (_, index) => ({
    id: `s${index}`,
    messages: [`第 ${index} 个会话在讨论订单服务的慢查询与索引设计，涉及 MySQL、Redis 和 Linux 部署。`],
  }))
  const fake = host({ document: JSON.stringify(profile()), sessions, replies: ['', ''] })
  await fake.start()
  const status = await until(fake)
  assert.equal(status.state, 'failed')
  assert.equal(status.error, 'llm-failed')
})

test('the route reports an empty corpus and a missing default model', async () => {
  const empty = host({ document: JSON.stringify(profile()), sessions: [{ id: 's1', messages: ['你好'] }] })
  await empty.start()
  const emptyStatus = await until(empty)
  assert.equal(emptyStatus.state, 'done')
  assert.equal(emptyStatus.note, 'no-sessions')

  const unmodeled = host({
    document: JSON.stringify(profile()),
    sessions: [{ id: 's1', messages: ['我在维护一个 Go 写的订单服务，日常用 MySQL 和 Redis，部署在 Linux。'] }],
    model: false,
  })
  await unmodeled.start()
  const failed = await until(unmodeled)
  assert.equal(failed.state, 'failed')
  assert.equal(failed.error, 'model-unavailable')
})
