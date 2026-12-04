import type { Context } from '@deepseek-ai/cordis'
import { BlockAssembler, createUserMessage } from '@deepseek-ai/dsh-llm'
import { NAMESPACE } from '../profile.ts'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    'starhub-user-profile': { kind: 'starhub-user-profile' }
  }
  interface LlmRequestPurposeMap {
    'starhub-user-profile': true
    'starhub-ssh-summary': true
  }
}

export interface Route {
  provider: string
  model: string
}

/** Budget for one short auxiliary call (profile learning, session titles). */
export const DEFAULT_MAX_TOKENS = 1800

/**
 * Budget for the SSH server summary. The contract asks for a JSON object with
 * facts plus a keyed inventory, and reasoning models spend part of the budget
 * on their thinking before emitting it, so the default is too tight.
 */
export const SUMMARY_MAX_TOKENS = 4000

/** One auxiliary answer plus the reason the provider stopped. */
export interface CompletionResult {
  /** Text blocks of the answer; empty when the provider produced none. */
  text: string
  /** Provider stop reason (`stop`, `max-tokens`, `aborted`, `error`, …). */
  finish: string
}

/**
 * Execute an isolated, bounded model call without modifying the conversation.
 *
 * A `max-tokens` stop is not a failure: the JSON contract is usually closed
 * before the model is cut off, so its text stays usable (callers validate the
 * shape). Only `aborted` / `error` streams are discarded.
 *
 * @param ctx - host context carrying the LLM service.
 * @param route - provider/model of the current conversation.
 * @param system - instruction for the auxiliary call.
 * @param input - JSON-serializable material, passed as one user message.
 * @param signal - call lifetime; aborting stops the stream.
 * @param purpose - request attribution used by the LLM accounting.
 * @param maxTokens - completion budget for this call.
 * @returns the answer text and the provider stop reason.
 */
export async function complete(
  ctx: Context,
  route: Route,
  system: string,
  input: object,
  signal: AbortSignal,
  purpose: 'starhub-user-profile' | 'starhub-ssh-summary',
  maxTokens: number = DEFAULT_MAX_TOKENS,
): Promise<CompletionResult> {
  const call = await ctx.llm.prepareCall({ provider: route.provider, model: route.model, maxTokens }, signal)
  signal.throwIfAborted()
  const assembler = new BlockAssembler()
  for await (const chunk of call.stream({
    ...call.config, system,
    messages: [createUserMessage({ content: [{ type: 'text', text: JSON.stringify(input) }], source: { kind: NAMESPACE } })],
    purpose, signal,
  })) {
    signal.throwIfAborted()
    assembler.push(chunk)
  }
  signal.throwIfAborted()
  const finish = assembler.finish.kind
  const text = assembler.blocks().filter(block => block.type === 'text').map(block => block.text).join('').trim()
  if (finish === 'aborted' || finish === 'error') return { text: '', finish }
  return { text, finish }
}
