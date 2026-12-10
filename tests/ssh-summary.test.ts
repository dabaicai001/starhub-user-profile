import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import { installSshSummary, MAX_INVENTORY, mergeSummary, normalizeLine, parseChanges, renderSummaryContext } from '../src/host/ssh.ts'

interface FakeConnection {
  assetId: string
  terminalSessionId: string
  read: () => Promise<string | null>
  write: (expected: string | null, document: string) => Promise<boolean>
}

interface FakeHost {
  connect(connection: FakeConnection): void
  run(turn: { user: string; observations: string[] }): Promise<void>
  writes: string[]
  warnings: string[]
}

function userNote(text: string) {
  return createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } })
}

function assistantText(text: string) {
  return createMessage({
    role: 'assistant' as const,
    content: [{ type: 'text' as const, text }],
    source: { kind: 'model' as const, provider: 'test', model: 'test' },
  })
}

test('model changes survive line breaks, unknown keys and sizes above the old cap', () => {
  assert.equal(normalizeLine('  部署在\n  /srv/app  '), '部署在 /srv/app')
  const answer = JSON.stringify({
    facts: { purpose: '预发布\n环境', note: 'ignored extra field' },
    inventory: { '/srv/app/scripts': '发布与\n回滚脚本' },
    extra: true,
  })
  assert.deepEqual(parseChanges(answer), {
    facts: { purpose: '预发布 环境' },
    inventory: { '/srv/app/scripts': '发布与 回滚脚本' },
    inferred: {},
  })

  const bulky = JSON.stringify({
    facts: { purpose: '预发布环境' },
    inventory: Object.fromEntries(Array.from({ length: 40 }, (_, index) =>
      [`/srv/app/module-${index}`, `${'运维说明'.repeat(20)} ${index}`])),
  })
  assert.ok(bulky.length > 4_000, 'the previous 4 KB cap would have dropped this answer')
  const changes = parseChanges(bulky)
  assert.ok(changes)
  assert.equal(Object.keys(changes.inventory).length, 40)
  assert.equal(Object.keys(mergeSummary({ facts: {}, inventory: {} }, changes).inventory).length, MAX_INVENTORY)
})

test('unusable model answers are reported instead of being written', () => {
  assert.equal(parseChanges(''), undefined)
  assert.equal(parseChanges('not json'), undefined)
  assert.equal(parseChanges('{"facts":{"purpose":42}}'), undefined)
  assert.equal(parseChanges('{"facts":{"purpose":"密码: fixture"}}')?.facts.purpose, undefined)
})

/**
 * Minimal host standing in for StarHub's bridge, turn-target service and LLM
 * seat, so the whole turn → background write path runs in one test.
 */
function host(options: { reply: () => string; finish?: string }): FakeHost {
  const handlers = new Map<string, (first: never, second: never) => unknown>()
  const writes: string[] = []
  const warnings: string[] = []
  const connections: FakeConnection[] = []
  let subscriber: ((connection: FakeConnection) => void) | undefined
  let pending: Promise<unknown> = Promise.resolve()

  const session = { id: 'session-a', header: { origin: 'user' } }
  const agent = { session, model: { current: () => ({ provider: 'test', model: 'test' }) } }
  const service = {
    list: () => connections,
    get: (assetId: string, terminalSessionId: string) =>
      connections.find(item => item.assetId === assetId && item.terminalSessionId === terminalSessionId),
    subscribe: (listener: (connection: FakeConnection) => void) => {
      subscriber = listener
      return () => { subscriber = undefined }
    },
  }

  const ctx = {
    get: (name: string) => name === 'starhub-ssh-summary'
      ? service
      : name === 'starhub-turn-target' ? () => ({ assetId: 'a1', terminalSessionId: 'a1__stale' }) : undefined,
    effect: (run: () => unknown) => { run(); return () => {} },
    on: (name: string, handler: (first: never, second: never) => unknown) => { handlers.set(name, handler) },
    systemPrompt: { context: () => () => {} },
    agents: {
      get: () => agent,
      withoutInitiator: (run: () => Promise<unknown>) => { pending = run(); return pending },
    },
    llm: {
      prepareCall: async () => ({
        config: {},
        stream: async function* () {
          const text = options.reply()
          yield { type: 'block-start', index: 0, blockType: 'text' }
          yield { type: 'text-delta', index: 0, text }
          yield { type: 'block-end', index: 0, block: { type: 'text', text } }
          yield { type: 'finish', reason: { kind: options.finish ?? 'stop' } }
        },
      }),
    },
  }

  installSshSummary(ctx as never, () => true)
  const emit = (name: string, ...args: unknown[]): void => {
    handlers.get(name)?.(...(args as [never, never]))
  }

  return {
    connect(connection) {
      connections.push(connection)
      subscriber?.(connection)
    },
    async run(turn) {
      const warn = console.warn
      console.warn = (...args: unknown[]) => { warnings.push(args.map(String).join(' ')) }
      try {
        const signal = new AbortController().signal
        emit('session/event', session, { type: 'turn/start', data: {} })
        emit('agent/pre-step', { agent, signal }, () => Promise.resolve({ kind: 'enter', messages: [] }))
        emit('session/event', session, { type: 'user/message', surfaceOp: 'append', data: userNote(turn.user) })
        emit('session/event', session, { type: 'tool/call', data: { name: 'ssh_exec' } })
        emit('session/event', session, {
          type: 'assistant/message',
          data: { message: assistantText(turn.observations.join('\n')), interrupted: false },
        })
        emit('session/event', session, { type: 'turn/end', data: { reason: { kind: 'completed' } } })
        await pending
      } finally {
        console.warn = warn
      }
    },
    writes,
    warnings,
  }
}

function connection(onWrite: (expected: string | null, document: string) => void, overrides: Partial<FakeConnection> = {}): FakeConnection {
  return {
    assetId: 'a1',
    terminalSessionId: 'a1__new',
    read: async () => null,
    write: async (expected, document) => { onWrite(expected, document); return true },
    ...overrides,
  }
}

test('a completed SSH turn writes the summary through a replacement connection', async () => {
  const fake = host({ reply: () => JSON.stringify({
    facts: { purpose: '预发布环境' },
    inventory: { '/srv/app/scripts': '发布与回滚脚本' },
  }) })
  fake.connect(connection((expected, document) => {
    assert.equal(expected, null)
    fake.writes.push(document)
  }))
  await fake.run({
    user: '这台服务器是预发布环境,服务部署在 /srv/app',
    observations: ['脚本在 /srv/app/scripts。', '这台机器只跑预发布。'],
  })
  assert.equal(fake.writes.length, 1)
  const saved = JSON.parse(fake.writes[0]!) as { version: number; facts: { purpose: string } }
  assert.equal(saved.version, 3)
  assert.equal(saved.facts.purpose, '预发布环境')
  assert.deepEqual(fake.warnings, [])
})

test('a truncated answer still records the facts it did return', async () => {
  const fake = host({ reply: () => JSON.stringify({ facts: { purpose: '预发布环境' } }), finish: 'max-tokens' })
  fake.connect(connection((_expected, document) => { fake.writes.push(document) }))
  await fake.run({ user: '这台服务器是预发布环境', observations: [] })
  assert.equal(fake.writes.length, 1)
})

test('the attached summary stays inside its prompt budget', () => {
  const inventory = Object.fromEntries(Array.from({ length: 30 }, (_, index) =>
    [`/srv/app/dir-${index}`, `${'运维说明'.repeat(12)} ${index}`]))
  const text = renderSummaryContext({
    facts: { purpose: '预发布环境', environment: 'CentOS 7', deployment: '裸进程', maintenance: 'crontab 每 30 分钟' },
    inventory,
    inferred: { '/srv/app/x': 'likely 发布脚本' },
  })
  assert.ok(text.length <= 1_700, `budget exceeded: ${text.length}`)
  assert.match(text, /inventory \(key paths\)/)
  assert.ok(!text.includes('/srv/app/dir-0'), 'the oldest entries are the ones dropped')
  assert.match(text, /~\/\.starhub\/server-profile\.json/)
})

test('a summary with nothing usable renders no context', () => {
  assert.equal(renderSummaryContext({ facts: {}, inventory: {} }), '')
})

test('an empty answer keeps the existing file and leaves a trace', async () => {
  const fake = host({ reply: () => '', finish: 'max-tokens' })
  fake.connect(connection((_expected, document) => { fake.writes.push(document) }))
  await fake.run({ user: '这台服务器是预发布环境', observations: [] })
  assert.equal(fake.writes.length, 0)
  assert.match(fake.warnings.join('\n'), /finish=max-tokens/)
})
