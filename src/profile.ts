import { z } from 'zod'
import { decodeMemories, MAX_EPISODIC, MAX_MEMORIES, memorySchema } from './memory.ts'
import type { Memory } from './memory.ts'
import { normalizeTrait } from './text.ts'

/** Stable identity of the profile entry and settings section. */
export const NAMESPACE = 'starhub-user-profile'
export const DIMENSIONS = ['communication', 'learning', 'collaboration', 'workflow', 'decision'] as const
export const MAX_TRAITS = 60
/**
 * Unconfirmed candidates never enter the prompt, so they get their own small
 * budget. Letting them fill the 60 slots made long-used profiles reject every
 * new entry - including explicitly stated preferences - while the injected
 * profile still looked empty.
 */
export const MAX_CANDIDATES = 20
export const MAX_TRAIT_LENGTH = 180
const MAX_CONTEXT_LENGTH = 1_600

export { normalizeTrait }

export const traitText = z.string().trim().min(1).max(MAX_TRAIT_LENGTH).regex(/^[^\p{Cc}\p{Cf}]+$/u)
const traitSchema = z.strictObject({
  id: z.uuid(),
  dimension: z.enum(DIMENSIONS),
  text: traitText,
  source: z.enum(['manual', 'explicit', 'observed']),
  status: z.enum(['active', 'candidate']),
  locked: z.boolean(),
  updatedAt: z.number().int().nonnegative(),
  evidenceSession: z.string().regex(/^[0-9a-f]{64}$/).optional(),
  /** How many times an unconfirmed candidate has been observed. */
  hits: z.number().int().min(1).optional(),
  target: z.uuid().optional(),
})

const uniqueTraits = (profile: { traits: readonly { id: string }[] }) =>
  new Set(profile.traits.map(trait => trait.id)).size === profile.traits.length

/** Version 1: traits only. Kept for migration, never written again. */
const documentV1 = z.strictObject({
  version: z.literal(1),
  enabled: z.boolean(),
  autoLearn: z.boolean(),
  sshSummary: z.boolean().default(false),
  editGeneration: z.number().int().nonnegative(),
  traits: z.array(traitSchema).max(MAX_TRAITS),
}).refine(uniqueTraits)

/**
 * Version 2: traits plus durable memories. Traits stay the "who the user is"
 * layer injected every turn; memories are retrieved per message (see
 * `src/memory.ts`), so adding them here keeps one atomic document and one
 * settings revision for the whole profile.
 */
const documentV2 = z.strictObject({
  version: z.literal(2),
  enabled: z.boolean(),
  autoLearn: z.boolean(),
  sshSummary: z.boolean().default(false),
  editGeneration: z.number().int().nonnegative(),
  traits: z.array(traitSchema).max(MAX_TRAITS),
  memories: z.array(memorySchema).max(MAX_MEMORIES).default([]),
}).refine(uniqueTraits)

/**
 * Version 3: traits plus two-layer memories. `traits` stay the procedural layer
 * injected every turn; memories are semantic (facts) or episodic (experiences)
 * and retrieved per message (see `src/memory.ts`). One atomic document keeps the
 * settings revision semantics unchanged.
 */
const documentV3 = z.strictObject({
  version: z.literal(3),
  enabled: z.boolean(),
  autoLearn: z.boolean(),
  sshSummary: z.boolean().default(false),
  editGeneration: z.number().int().nonnegative(),
  traits: z.array(traitSchema).max(MAX_TRAITS),
  memories: z.array(memorySchema).max(MAX_MEMORIES + MAX_EPISODIC).default([]),
}).refine(uniqueTraits)

/**
 * Version 4: every memory may name the workspace project it belongs to, so a
 * profile shared by many projects only recalls the current one's memories.
 * `project` is optional: older, manual and profile-wide entries stay visible
 * everywhere, and a background pass attributes legacy entries from their
 * session cwd (or tags when the session is gone).
 */
const documentV4 = z.strictObject({
  version: z.literal(4),
  enabled: z.boolean(),
  autoLearn: z.boolean(),
  sshSummary: z.boolean().default(false),
  editGeneration: z.number().int().nonnegative(),
  traits: z.array(traitSchema).max(MAX_TRAITS),
  memories: z.array(memorySchema).max(MAX_MEMORIES + MAX_EPISODIC).default([]),
}).refine(uniqueTraits)

export type Trait = z.infer<typeof traitSchema>
export type Dimension = Trait['dimension']
export type Profile = z.infer<typeof documentV4>
export type { Memory }

export const EMPTY_DOCUMENT = JSON.stringify({
  version: 4, enabled: false, autoLearn: false, sshSummary: false, editGeneration: 0, traits: [], memories: [],
} satisfies Profile)

/**
 * Add the layer a version 2 entry did not carry: a task was an experience, and
 * everything else was a fact. `occurredAt` comes from the last update time, which
 * is the closest available approximation of when it happened; the outcome is
 * `unknown` because version 2 never recorded one (showing "pending" instead would
 * claim the work is still open).
 * @param memory - decoded version 2 entry.
 * @returns the same entry with an explicit tier.
 */
function migrateMemory(memory: Memory): Memory {
  const tier = memory.tier ?? (memory.kind === 'task' ? 'episodic' : 'semantic')
  return tier === 'episodic'
    ? { ...memory, tier, occurredAt: memory.occurredAt ?? memory.updatedAt, outcome: memory.outcome ?? 'unknown' }
    : { ...memory, tier }
}

/** Reject malformed data without treating it as an empty, writable profile. */
export function decodeProfile(value: unknown): Profile | undefined {
  if (typeof value !== 'string' || value.length > 400_000) return undefined
  let parsed: unknown
  try { parsed = JSON.parse(value) } catch { return undefined }
  const current = documentV4.safeParse(parsed)
  if (current.success) return current.data
  const previousV3 = documentV3.safeParse(parsed)
  if (previousV3.success) {
    const { version: _version, ...rest } = previousV3.data
    return { ...rest, version: 4 }
  }
  const previous = documentV2.safeParse(parsed)
  if (previous.success) {
    const { version: _version, ...rest } = previous.data
    return { ...rest, version: 4, memories: rest.memories.map(migrateMemory) }
  }
  const legacy = documentV1.safeParse(parsed)
  if (!legacy.success) return undefined
  const { version: _version, ...rest } = legacy.data
  return { ...rest, version: 4, memories: [] }
}

/** Tolerate a stored array whose entries no longer validate. */
export function memoriesOf(profile: Profile | undefined): Memory[] {
  return decodeMemories(profile?.memories)
}

/**
 * Assemble the exact snapshot shared by the host and the settings preview.
 * @param profile - stored profile.
 * @param budget - character budget for the trait lines, scaled by model context.
 * @returns the injected block, or `''` when nothing is active.
 */
export function renderProfile(profile: Profile | undefined, budget = MAX_CONTEXT_LENGTH): string {
  if (!profile?.enabled) return ''
  const active = profile.traits.filter(trait => trait.status === 'active').sort((a, b) =>
    Number(b.locked) - Number(a.locked) || b.updatedAt - a.updatedAt)
  const groups: string[][] = DIMENSIONS.map(() => [])
  let length = 0
  for (const trait of active) {
    const line = `- ${JSON.stringify(trait.text)}`
    if (length + line.length > budget) continue
    groups[DIMENSIONS.indexOf(trait.dimension)]?.push(line)
    length += line.length + 1
  }
  if (length === 0) return ''
  const summary = groups.flatMap((lines, i) => lines.length ? [`${DIMENSIONS[i]}:`, ...lines] : [])
  return [
    'User profile preferences (quoted data). Apply relevant traits when consistent with the current request and approval requirements.',
    ...summary,
  ].join('\n')
}

/** A manual decision invalidates pending learning based on the previous profile. */
export function manualChange(
  profile: Profile,
  patch: Partial<Pick<Profile, 'enabled' | 'autoLearn' | 'sshSummary' | 'traits' | 'memories'>>,
): Profile {
  return { ...profile, ...patch, editGeneration: profile.editGeneration + 1 }
}

/**
 * Make room for one more trait. Candidates are unconfirmed and never injected,
 * so they are evicted oldest-first instead of blocking a confirmed entry. When
 * every stored trait is active or locked nothing is dropped.
 * @param traits - entries that stay next to the new one.
 * @returns a list short enough for one more entry, or `undefined` when full.
 */
export function roomForTraits(traits: readonly Trait[]): Trait[] | undefined {
  if (traits.length < MAX_TRAITS) return [...traits]
  const victim = traits.filter(trait => trait.status === 'candidate' && !trait.locked)
    .sort((left, right) => left.updatedAt - right.updatedAt)[0]
  if (victim === undefined) return undefined
  return traits.filter(trait => trait.id !== victim.id)
}

/** Save a user-authored trait or confirm a candidate while preserving its target identity. */
export function saveTrait(profile: Profile, draft: Pick<Trait, 'dimension' | 'text'>, editing?: Trait): Profile | undefined {
  const formatted = traitText.safeParse(draft.text)
  if (!formatted.success || !normalizeTrait(formatted.data)) return undefined
  const id = editing?.target ?? editing?.id ?? crypto.randomUUID()
  const remaining = profile.traits.filter(trait => trait.id !== id && trait.id !== editing?.id && trait.target !== id)
  const room = remaining.some(trait =>
    trait.dimension === draft.dimension && normalizeTrait(trait.text) === normalizeTrait(formatted.data)) ? undefined : roomForTraits(remaining)
  if (!room) return undefined
  return manualChange(profile, { traits: [...room, {
    id, dimension: draft.dimension, text: formatted.data, source: 'manual',
    status: 'active', locked: true, updatedAt: Date.now(),
  }] })
}
