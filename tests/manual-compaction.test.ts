import assert from 'node:assert/strict'
import { test } from 'node:test'
import { setTimeout as delay } from 'node:timers/promises'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { apply } from '../src/host/index.ts'
import { decodeProfile, EMPTY_DOCUMENT, NAMESPACE } from '../src/profile.ts'
import { manualMemory, MEMORY_COMPACT_TO, tierOf } from '../src/memory.ts'
import type { Profile } from '../src/profile.ts'

function profileWithManyMemories(count: number): Profile {
  const base = decodeProfile(EMPTY_DOCUMENT)
  assert.ok(base)
  return {
    ...base,
    enabled: true,
    memories: Array.from({ length: count }, (_, index) => ({
      ...manualMemory(`历史事实 ${index}，用于验证大规模整理`, 'fact'),
      source: 'observed' as const,
      project: 'test-project',
    })),
  }
}

test('manual compaction works through several passes with a large store', async () => {
  const state = { document: JSON.stringify(profileWithManyMemories(200)), revision: 1 }
  const routes = new Map<string, (request: IncomingMessage, response: ServerResponse) => Promise<void>>()
  const cleanups: (() => void)[] = []
  let call = 0

  const child = {
    effect: (run: () => unknown) => {
      const result = run()
      if (typeof result === 'function') cleanups.push(result as () => void)
      return () => {}
    },
    webServer: {
      register: (route: {
        path: string
        handler: (request: IncomingMessage, response: ServerResponse) => Promise<void>
      }) => {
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
    agents: {
      withoutInitiator: (run: () => Promise<void>) => run(),
      get: () => undefined,
    },
    llm: {
      prepareCall: async () => ({
        config: {},
        stream: async function* (request: { system: string }) {
          const limit = Number(/Keep at most (\d+) items/u.exec(request.system)?.[1] ?? 1)
          const memories = Array.from({ length: limit }, () => ({
            text: `整理后的记忆 ${call++}`, kind: 'fact', score: 3, tags: [],
          }))
          const text = JSON.stringify({ memories })
          yield { type: 'block-start', index: 0, blockType: 'text' }
          yield { type: 'text-delta', index: 0, text }
          yield { type: 'block-end', index: 0, block: { type: 'text', text } }
          yield { type: 'finish', reason: { kind: 'stop' } }
        },
      }),
    },
  }

  const run = apply as unknown as (context: unknown, config: { document: { get: () => string } }) => void
  run(ctx, { document: { get: () => state.document } })
  const handler = routes.get('/starhub-user-profile/compact')
  assert.ok(handler, 'manual compaction route is registered')

  const response = { status: 0, body: '', writeHead(status: number) { this.status = status }, end(body: string) { this.body = body } }
  await handler({ method: 'POST' } as IncomingMessage, response as unknown as ServerResponse)
  assert.equal(response.status, 202)

  const deadline = Date.now() + 5_000
  while (Date.now() < deadline) {
    const memories = decodeProfile(state.document)?.memories ?? []
    const semantic = memories.filter(memory => tierOf(memory) === 'semantic').length
    if (semantic <= MEMORY_COMPACT_TO) break
    await delay(10)
  }
  const semantic = (decodeProfile(state.document)?.memories ?? [])
    .filter(memory => tierOf(memory) === 'semantic').length
  assert.ok(semantic <= MEMORY_COMPACT_TO, `semantic memories left: ${semantic}`)
  assert.ok(call > 8, `all chunks should get a call, got ${call}`)
  for (const cleanup of cleanups) cleanup()
})
