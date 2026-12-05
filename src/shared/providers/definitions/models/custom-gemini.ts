import { createGoogle } from '@ai-sdk/google'
import type { CallChatCompletionOptions } from '../../../models/types'
import { createFetchWithProxy } from '../../../models/utils/fetch-proxy'
import { normalizeGeminiCompatibleThinking } from '../../../utils/google-thinking'
import { normalizeGeminiHost } from '../../../utils/llm_utils'
import { GeminiModel, type GeminiModelOptions } from './gemini-base'

interface Options extends GeminiModelOptions {
  apiKey: string
  apiHost: string
  useProxy?: boolean
}

export default class CustomGemini extends GeminiModel<Options> {
  public name = 'Custom Gemini'

  protected getRequestHeaders(_options?: CallChatCompletionOptions): Record<string, string> | undefined {
    return undefined
  }

  protected getProvider(options?: CallChatCompletionOptions) {
    const fetchWithProxy = createFetchWithProxy(this.options.useProxy, this.dependencies)
    const { modelId, geminiThinkingMode } = this.options.model
    const thinking = geminiThinkingMode
      ? normalizeGeminiCompatibleThinking(modelId, geminiThinkingMode, options?.providerOptions?.google?.thinkingConfig)
      : undefined
    return createGoogle({
      apiKey: this.options.apiKey,
      baseURL: normalizeGeminiHost(this.options.apiHost).apiHost,
      fetch: (url, init) => {
        if (typeof init?.body === 'string') {
          const body = JSON.parse(init.body) as {
            labels?: unknown
            generationConfig?: { thinkingConfig?: { thinkingLevel?: string } }
          } | null
          // Some Gemini-compatible gateways reject the SDK's optional billing labels.
          if (body !== null && typeof body === 'object') {
            const hadLabels = Object.hasOwn(body, 'labels')
            if (hadLabels) delete body.labels
            const wireThinking = body.generationConfig?.thinkingConfig
            if (wireThinking && thinking?.thinkingLevel) {
              wireThinking.thinkingLevel = thinking.thinkingLevel.toUpperCase()
            }
            if (hadLabels || (wireThinking && thinking?.thinkingLevel)) {
              return fetchWithProxy(url, { ...init, body: JSON.stringify(body) })
            }
          }
        }
        return fetchWithProxy(url, init)
      },
      headers: this.getRequestHeaders(options),
    })
  }

  async listModels() {
    try {
      const { apiHost } = normalizeGeminiHost(this.options.apiHost)
      return await this.fetchModels({
        url: `${apiHost}/models?key=${this.options.apiKey}`,
        method: 'GET',
        useProxy: this.options.useProxy,
        headers: {},
      })
    } catch (error) {
      console.error('Failed to fetch Gemini models:', error)
      return []
    }
  }
}
