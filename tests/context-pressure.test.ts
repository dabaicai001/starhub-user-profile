import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { apply, memoriesForExtraction } from '../src/host/index.ts'
import { manualMemory } from '../src/memory.ts'
import { decodeProfile, EMPTY_DOCUMENT, NAMESPACE } from '../src/profile.ts'
import type { ContextPressure } from '../src/host/index.ts'
import type { Profile } from '../src/profile.ts'

interface CapturedContext {
  name: string
  text: (input: { agent: { session: unknown } }) => string
}

function profileWithContext(): Profile {
  const base = decodeProfile(EMPTY_DOCUMENT)
  assert.ok(base)
  const traits = Array.from({ length: 6 }, (_, index) => ({
    id: crypto.randomUUID(),
    dimension: 'communication' as const,
    text: `偏好 ${index} ${'请先给结论再给理由'.repeat(14)}`.slice(0, 170),
    source: 'manual' as const,
    status: 'active' as const,
    locked: false,
    updatedAt: Date.now() + index,
  }))
  return {
    ...base,
    enabled: true,
    autoLearn: false,
    traits,
    memories: [
      manualMemory('星云计划使用 PostgreSQL 做元数据存储', 'project'),
      manualMemory('给星云计划做过一次数据迁移', 'task'),
    ],
  }
}

function hostWithContext(profile: Profile) {
  let pressure: ContextPressure | undefined
  const handlers = new Map<string, ((...args: unknown[]) => void)[]>()
  const contexts = new Map<string, CapturedContext['text']>()
  const session = { id: 'session-pressure-test', header: { origin: 'user' } }
  const state = { document: JSON.stringify(profile), revision: 1 }

  const ctx = {
    get: (name: string) => name === 'tokenMeter'
      ? { contextPressure: () => pressure }
      : undefined,
    inject: () => {},
    effect: (run: () => unknown) => {
      run()
      return () => {}
    },
    on: (name: string, handler: (...args: unknown[]) => void) => {
      const list = handlers.get(name) ?? []
      list.push(handler)
      handlers.set(name, list)
      return () => {}
    },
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
    llm: {
      resolveModelInfo: async () => ({ context: { contextWindow: 1_000_000 } }),
      prepareCall: async () => {
        throw new Error('not used')
      },
    },
  }

  const run = apply as unknown as (context: unknown, config: { document: { get: () => string } }) => void
  run(ctx, { document: { get: () => state.document } })

  function emit(event: { type: string; data?: unknown; surfaceOp?: string }) {
    for (const handler of handlers.get('session/event') ?? []) handler(session, event)
  }

  function render(name: string): string {
    return contexts.get(name)?.({ agent: { session } }) ?? ''
  }

  return {
    session,
    emit,
    render,
    setPressure(value: ContextPressure | undefined) { pressure = value },
  }
}

test('extraction sees a bounded relevant subset of a large memory store', () => {
  const memories = [
    ...Array.from({ length: 260 }, (_, index) => manualMemory(`无关记录 ${index} 的历史任务`, 'fact')),
    manualMemory('星云计划使用 PostgreSQL 做元数据存储', 'project'),
    manualMemory('给星云计划做过一次数据迁移', 'task'),
  ]
  const related = memoriesForExtraction(memories, '星云计划的数据库选型是什么')
  assert.ok(related.length <= 24)
  assert.ok(related.some(memory => memory.text.includes('PostgreSQL')))
  assert.ok(related.some(memory => memory.text.includes('数据迁移')))
  assert.ok(related.every(memory => memory.text.includes('星云计划')))
})

test('high session pressure keeps only a short profile and drops memories', () => {
  const host = hostWithContext(profileWithContext())
  host.emit({ type: 'turn/start' })
  host.emit({
    type: 'user/message', surfaceOp: 'append',
    data: createUserMessage({
      content: [{ type: 'text', text: '星云计划怎么部署' }],
      source: { kind: 'user' },
    }),
  })

  host.setPressure({ pressureTokens: 300_000, contextWindow: 1_000_000 })
  const normalProfile = host.render('starhub-user-profile')
  assert.match(normalProfile, /偏好 5/u)
  assert.match(host.render('starhub-user-profile-memory'), /PostgreSQL/u)
  assert.match(host.render('starhub-user-profile-episode'), /数据迁移/u)

  host.setPressure({ pressureTokens: 700_000, contextWindow: 1_000_000 })
  const shortProfile = host.render('starhub-user-profile')
  assert.ok(shortProfile.length > 0)
  assert.ok(shortProfile.length < normalProfile.length)
  assert.equal(host.render('starhub-user-profile-memory'), '')
  assert.equal(host.render('starhub-user-profile-episode'), '')

  host.setPressure({ pressureTokens: 850_000, contextWindow: 1_000_000 })
  assert.equal(host.render('starhub-user-profile'), '')
  assert.equal(host.render('starhub-user-profile-memory'), '')
  assert.equal(host.render('starhub-user-profile-episode'), '')
})
