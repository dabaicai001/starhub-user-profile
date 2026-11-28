import { z } from 'zod'

/** Stable identity of the profile entry and settings section. */
export const NAMESPACE = 'starhub-user-profile'
export const DIMENSIONS = ['communication', 'learning', 'collaboration', 'workflow', 'decision'] as const
export const MAX_TRAITS = 60
export const MAX_TRAIT_LENGTH = 180
const MAX_CONTEXT_LENGTH = 2400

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
  target: z.uuid().optional(),
})

const documentSchema = z.strictObject({
  version: z.literal(1),
  enabled: z.boolean(),
  autoLearn: z.boolean(),
  sshSummary: z.boolean().default(false),
  editGeneration: z.number().int().nonnegative(),
  traits: z.array(traitSchema).max(MAX_TRAITS),
}).refine(profile => new Set(profile.traits.map(trait => trait.id)).size === profile.traits.length)

export type Trait = z.infer<typeof traitSchema>
export type Dimension = Trait['dimension']
export type Profile = z.infer<typeof documentSchema>

export const EMPTY_DOCUMENT = JSON.stringify({
  version: 1, enabled: false, autoLearn: false, sshSummary: false, editGeneration: 0, traits: [],
} satisfies Profile)

/** Reject malformed data without treating it as an empty, writable profile. */
export function decodeProfile(value: unknown): Profile | undefined {
  if (typeof value !== 'string' || value.length > 80_000) return undefined
  try {
    return documentSchema.safeParse(JSON.parse(value)).data
  } catch {
    return undefined
  }
}

export function normalizeTrait(text: string): string {
  return text.normalize('NFKC').toLowerCase().replace(/[\s\p{P}]+/gu, '')
}

/** Assemble the exact snapshot shared by the host and the settings preview. */
export function renderProfile(profile: Profile | undefined): string {
  if (!profile?.enabled) return ''
  const active = profile.traits.filter(trait => trait.status === 'active').sort((a, b) =>
    Number(b.locked) - Number(a.locked) || b.updatedAt - a.updatedAt)
  const groups: string[][] = DIMENSIONS.map(() => [])
  let length = 0
  for (const trait of active) {
    const line = `- ${JSON.stringify(trait.text)}`
    if (length + line.length > MAX_CONTEXT_LENGTH) continue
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
export function manualChange(profile: Profile, patch: Partial<Pick<Profile, 'enabled' | 'autoLearn' | 'sshSummary' | 'traits'>>): Profile {
  return { ...profile, ...patch, editGeneration: profile.editGeneration + 1 }
}

/** Save a user-authored trait or confirm a candidate while preserving its target identity. */
export function saveTrait(profile: Profile, draft: Pick<Trait, 'dimension' | 'text'>, editing?: Trait): Profile | undefined {
  const formatted = traitText.safeParse(draft.text)
  if (!formatted.success || !normalizeTrait(formatted.data)) return undefined
  const id = editing?.target ?? editing?.id ?? crypto.randomUUID()
  const remaining = profile.traits.filter(trait => trait.id !== id && trait.id !== editing?.id && trait.target !== id)
  if (remaining.length >= MAX_TRAITS || remaining.some(trait =>
    trait.dimension === draft.dimension && normalizeTrait(trait.text) === normalizeTrait(formatted.data))) return undefined
  return manualChange(profile, { traits: [...remaining, {
    id, dimension: draft.dimension, text: formatted.data, source: 'manual',
    status: 'active', locked: true, updatedAt: Date.now(),
  }] })
}
