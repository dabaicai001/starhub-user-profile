import assert from 'node:assert/strict'
import { test } from 'node:test'
import { applyCompaction, parseCompactMemories, parseMemories } from '../src/memory.ts'
import type { Memory, MemoryProposal } from '../src/memory.ts'

function memory(text: string, overrides: Partial<Memory> = {}): Memory {
  const now = Date.now()
  return {
    id: crypto.randomUUID(), tier: 'semantic', text, kind: 'fact', source: 'observed',
    createdAt: now, updatedAt: now, score: 3, tags: [], ...overrides,
  }
}

function proposal(text: string, overrides: Partial<MemoryProposal> = {}): MemoryProposal {
  return { text, kind: 'fact', score: 3, tags: [], ...overrides }
}

test('a compaction answer is not held to the extraction cap', () => {
  const answer = JSON.stringify({ memories: Array.from({ length: 12 }, (_, index) => proposal(`记忆 ${index}`)) })
  assert.equal(parseCompactMemories(answer).length, 12)
  assert.equal(parseMemories(answer).length, 0, 'the per-turn extraction contract still caps at 8')
})

test('a truncated compaction answer is rejected instead of writing its prefix', () => {
  const answer = JSON.stringify({ memories: [proposal('甲项目用 MySQL'), proposal('乙项目用 Redis')] })
  assert.equal(parseCompactMemories(answer).length, 2)
  assert.deepEqual(parseCompactMemories(answer.slice(0, answer.length - 12)), [])
})

test('compaction keeps the identity of entries the model did not rewrite', () => {
  const kept = memory('订单服务用 MySQL 8', { kind: 'project' })
  const merged = memory('部署目录 /srv/app')
  const next = applyCompaction([kept, merged], [
    proposal('订单服务用 MySQL 8', { kind: 'project', score: 4, tags: ['订单'] }),
    proposal('订单库连接池上限 20', { kind: 'project' }),
  ])
  assert.equal(next.length, 2)
  assert.equal(next[0]?.id, kept.id)
  assert.equal(next[0]?.createdAt, kept.createdAt)
  assert.deepEqual(next[0]?.tags, ['订单'])
  assert.equal(next[1]?.id !== merged.id, true)
  assert.equal(next[1]?.tier, 'semantic')
})

test('compaction drops repeated and blank lines', () => {
  const next = applyCompaction([], [proposal('给订单加了索引'), proposal('给订单加了索引。'), proposal('  ')])
  assert.equal(next.length, 1)
})
