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

/** Execute an isolated, bounded model call without modifying the conversation. */
export async function complete(ctx: Context, route: Route, system: string, input: object,
  signal: AbortSignal, purpose: 'starhub-user-profile' | 'starhub-ssh-summary'): Promise<string> {
  const call = await ctx.llm.prepareCall({ provider: route.provider, model: route.model, maxTokens: 1800 }, signal)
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
  if (assembler.finish.kind !== 'stop') return ''
  return assembler.blocks().filter(block => block.type === 'text').map(block => block.text).join('')
}
