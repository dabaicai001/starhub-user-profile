import type { Context } from '@deepseek-ai/cordis'
import { BlockAssembler, createUserMessage } from '@deepseek-ai/dsh-llm'
import type {} from '@deepseek-ai/dsh-llm/types'
import { NAMESPACE } from '../profile.ts'

declare module '@deepseek-ai/dsh-llm/types' {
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
  /**
   * Failure detail for `finish: error`, credential-free and short enough to
   * show in the settings page. Without it the only visible symptom is an empty
   * answer, which is exactly the "nothing happens" report this pipeline must
   * not produce.
   */
  error?: string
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
  /**
   * Session identity carried on the request. Provider families that route by
   * conversation (opencode-go rejects a request without `x-opencode-session`
   * with 400 MissingSessionID) refuse an auxiliary call that omits it, which is
   * why learning showed nothing but `empty (error)`. Callers pass the real
   * session when they have one and a stable plugin-scoped label otherwise.
   */
  sessionId: string = NAMESPACE,
): Promise<CompletionResult> {
  const assembler = new BlockAssembler()
  try {
    const call = await ctx.llm.prepareCall({ provider: route.provider, model: route.model, maxTokens }, signal)
    signal.throwIfAborted()
    for await (const chunk of call.stream({
      ...call.config, sessionId: sessionId as never, system,
      messages: [createUserMessage({ content: [{ type: 'text', text: JSON.stringify(input) }], source: { kind: NAMESPACE } })],
      purpose, signal,
    })) {
      signal.throwIfAborted()
      assembler.push(chunk)
    }
    signal.throwIfAborted()
  } catch (error) {
    // A thrown transport/provider failure is the common case behind an empty
    // answer; keep its reason instead of reporting "empty (error)".
    if (signal.aborted) return { text: '', finish: 'aborted' }
    return { text: '', finish: 'error', error: describe(error) }
  }
  const finish = assembler.finish
  if (finish.kind === 'error') return { text: '', finish: 'error', error: describeFailure(finish.failure) }
  if (finish.kind === 'aborted') return { text: '', finish: 'aborted' }
  const text = assembler.blocks().filter(block => block.type === 'text').map(block => block.text).join('').trim()
  return { text, finish: finish.kind }
}

/** Short, credential-free text for one thrown failure. */
function describe(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error)
  return text.replace(/\s+/gu, ' ').slice(0, 300)
}

/** Short provider-neutral text for one streamed `finish: error`. */
function describeFailure(failure: { code?: string; message?: string; status?: number }): string {
  const code = failure.code ?? 'error'
  const status = typeof failure.status === 'number' ? ` (HTTP ${failure.status})` : ''
  const message = (failure.message ?? '').replace(/\s+/gu, ' ').slice(0, 240)
  return `${code}${status}${message === '' ? '' : `: ${message}`}`
}
