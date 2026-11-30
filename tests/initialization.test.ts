import assert from 'node:assert/strict'
import { test } from 'node:test'
import { setTimeout as delay } from 'node:timers/promises'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { apply } from '../src/host/index.ts'
import { decodeProfile, EMPTY_DOCUMENT, NAMESPACE } from '../src/profile.ts'
import type { Profile } from '../src/profile.ts'

/** The plugin only needs this slice of the host runtime for the learning pipeline. */
interface FakeHost {
  document: string
  revision: number
  emit: (event: object) => void
  calls: string[]
  dispose: () => void
}

function host(document: string, reply: string): FakeHost {
  const handlers: ((...args: never[]) => void)[] = []
  const cleanups: (() => void)[] = []
  const calls: string[] = []
  const state = { document, revision: 7 }

  const settings = {
    writable: true,
    describe: () => [{ ns: NAMESPACE, revision: state.revision, value: { document: state.document } }],
    update: async (_ns: string, patch: { document: string }) => {
      state.document = patch.document
      state.revision += 1
      return true
    },
    configure: () => () => {},
  }

  const ctx = {
    inject: () => {},
    effect: (run: () => unknown) => {
      const result = run()
      if (typeof result === 'function') cleanups.push(result as () => void)
      return () => {}
    },
    on: (_name: string, handler: (...args: never[]) => void) => { handlers.push(handler); return () => {} },
    settings,
    fiber: undefined,
    systemPrompt: { context: () => () => {} },
    agents: {
      withoutInitiator: (run: () => Promise<void>) => run(),
      get: () => ({ model: { current: () => ({ provider: 'test', model: 'test' }) } }),
    },
    llm: {
      prepareCall: async () => ({
        config: {},
        stream: async function* (request: { system: string }) {
          calls.push(request.system)
          yield { type: 'block-start', index: 0, blockType: 'text' }
          yield { type: 'text-delta', index: 0, text: reply }
          yield { type: 'block-end', index: 0, block: { type: 'text', text: reply } }
          yield { type: 'finish', reason: { kind: 'stop' } }
        },
      }),
    },
  }

  const run = apply as unknown as (ctx: unknown, config: { document: { get: () => string } }) => void
  run(ctx, { document: { get: () => state.document } })
  const session = { id: 'session-1', header: { origin: 'user' } }

  return {
    get document() { return state.document },
    get revision() { return state.revision },
    calls,
    emit: event => {
      for (const handler of handlers) (handler as (session: unknown, event: object) => void)(session, event)
    },
    dispose: () => cleanups.forEach(cleanup => cleanup()),
  }
}

async function converse(options: { document: string; text: string; reply?: string; expectChange: boolean }) {
  const fake = host(options.document, options.reply ?? JSON.stringify({ traits: [{
    dimension: 'workflow', text: '在做 MySQL 查询性能优化', kind: 'observed', evidence: 0,
  }] }))
  try {
    fake.emit({ type: 'turn/start' })
    fake.emit({
      type: 'user/message', surfaceOp: 'append',
      data: createUserMessage({ content: [{ type: 'text', text: options.text }], source: { kind: 'user' } }),
    })
    fake.emit({ type: 'turn/end', data: { reason: { kind: 'completed' } } })
    const deadline = Date.now() + 4_000
    while (options.expectChange && fake.document === options.document && Date.now() < deadline) await delay(50)
    if (!options.expectChange) await delay(2_200)
    return { calls: fake.calls, profile: decodeProfile(fake.document) }
  } finally {
    fake.dispose()
  }
}

function profile(): Profile {
  const value = decodeProfile(EMPTY_DOCUMENT)
  assert.ok(value)
  return { ...value, enabled: true, autoLearn: true }
}

test('a completed first turn initializes an empty profile in the background', async () => {
  const result = await converse({ document: JSON.stringify(profile()), text: '我在做 MySQL 查询性能优化，平时用 Go。', expectChange: true })
  assert.equal(result.calls.length, 1)
  assert.match(result.calls[0] ?? '', /Initialize a basic user profile/u)
  const trait = result.profile?.traits[0]
  assert.equal(trait?.status, 'active')
  assert.equal(trait?.source, 'observed')
  assert.equal(trait?.text, '在做 MySQL 查询性能优化')
})

test('learning disabled or a non-empty profile never initializes', async () => {
  const disabled = { ...profile(), autoLearn: false }
  const off = await converse({ document: JSON.stringify(disabled), text: '我在做 MySQL 查询性能优化，平时用 Go。', expectChange: false })
  assert.deepEqual(off.calls, [])

  const filled = { ...profile(), traits: [{
    id: crypto.randomUUID(), dimension: 'communication' as const, text: '用中文交流', source: 'manual' as const,
    status: 'active' as const, locked: true, updatedAt: Date.now(),
  }] }
  const existing = await converse({ document: JSON.stringify(filled), text: '我在做 MySQL 查询性能优化，平时用 Go。', expectChange: false })
  assert.deepEqual(existing.calls, [])
})
