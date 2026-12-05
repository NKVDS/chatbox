import type { ApiRequestOptions, ModelDependencies } from '@shared/types/adapters'
import type { SentryScope } from '@shared/utils/sentry_adapter'
import { generateText, streamText } from 'ai'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ModelProviderType, SessionSettingsSchema } from '../../../types'
import { getReasoningControlOptions, getReasoningProviderOptions } from '../../../utils/reasoning-control'
import { withResolvedModelApiStyle } from '../../api-style'
import type { CreateModelConfig } from '../../types'
import { createCustomProviderModel } from '../../utils'
import CustomClaude from './custom-claude'
import CustomGemini from './custom-gemini'

const mockScope: SentryScope = {
  setTag: vi.fn(),
  setExtra: vi.fn(),
}

function createDependencies(apiRequest: ModelDependencies['request']['apiRequest']): ModelDependencies {
  return {
    request: {
      apiRequest,
      fetchWithOptions: vi.fn(),
    },
    storage: {
      saveImage: vi.fn(),
      getImage: vi.fn(),
    },
    sentry: {
      captureException: vi.fn(),
      withScope: vi.fn((callback: (scope: SentryScope) => void) => callback(mockScope)),
    },
    getRemoteConfig: vi.fn(),
    platformType: 'mobile',
  }
}

describe('custom provider network compatibility', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('forwards useProxy when creating Custom Claude and Gemini models', () => {
    const dependencies = createDependencies(vi.fn())
    const config = {
      settings: {} as CreateModelConfig['settings'],
      globalSettings: {} as CreateModelConfig['globalSettings'],
      config: {} as CreateModelConfig['config'],
      dependencies,
      providerSetting: { useProxy: true },
      formattedApiHost: 'http://192.168.1.10:8000',
      formattedApiPath: '',
      model: { modelId: 'test-model', type: 'chat' as const },
      effectiveApiKey: 'test-key',
    } satisfies CreateModelConfig

    const claude = createCustomProviderModel(config, ModelProviderType.Claude, dependencies) as CustomClaude
    const gemini = createCustomProviderModel(config, ModelProviderType.Gemini, dependencies) as CustomGemini

    expect(claude.options.useProxy).toBe(true)
    expect(gemini.options.useProxy).toBe(true)
  })

  it('routes Custom Claude chat and model listing through useProxy', async () => {
    const apiRequest = vi.fn((options: ApiRequestOptions) => {
      if (options.method === 'POST') {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              id: 'msg_test',
              type: 'message',
              role: 'assistant',
              model: 'claude-test',
              content: [{ type: 'text', text: 'ok' }],
              stop_reason: 'end_turn',
              stop_sequence: null,
              usage: { input_tokens: 1, output_tokens: 1 },
            }),
            { headers: { 'content-type': 'application/json' } }
          )
        )
      }

      return Promise.resolve(
        new Response(
          JSON.stringify({
            data: [{ id: 'claude-test', type: 'model' }],
          }),
          { headers: { 'content-type': 'application/json' } }
        )
      )
    })
    const dependencies = createDependencies(apiRequest)
    const model = new CustomClaude(
      {
        apiKey: 'test-key',
        apiHost: 'http://192.168.1.10:8000/v1',
        model: { modelId: 'claude-test', type: 'chat' },
        stream: false,
        useProxy: true,
      },
      dependencies
    )

    await model.chat([{ role: 'user', content: 'hello' }], {})
    await model.listModels()

    expect(apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'POST',
        url: 'http://192.168.1.10:8000/v1/messages',
        useProxy: true,
        retry: 0,
      })
    )
    expect(apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'GET',
        url: 'http://192.168.1.10:8000/v1/models?limit=990',
        useProxy: true,
      })
    )
  })

  it('streams Custom Claude chat through useProxy', async () => {
    const events = [
      {
        type: 'message_start',
        message: {
          id: 'msg_test',
          type: 'message',
          role: 'assistant',
          model: 'claude-test',
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 1, output_tokens: 0 },
        },
      },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
      { type: 'content_block_stop', index: 0 },
      { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ]
    const apiRequest = vi.fn(() =>
      Promise.resolve(
        new Response(events.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join(''), {
          headers: { 'content-type': 'text/event-stream' },
        })
      )
    )
    const model = new CustomClaude(
      {
        apiKey: 'test-key',
        apiHost: 'http://192.168.1.10:8000/v1',
        model: { modelId: 'claude-test', type: 'chat' },
        useProxy: true,
      },
      createDependencies(apiRequest)
    )

    const result = await model.chat([{ role: 'user', content: 'hello' }], {})

    expect(result.contentParts).toContainEqual({ type: 'text', text: 'ok' })
    expect(apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'POST',
        url: 'http://192.168.1.10:8000/v1/messages',
        useProxy: true,
      })
    )
  })

  it('routes Custom Gemini chat and model listing through useProxy', async () => {
    const apiRequest = vi.fn((options: ApiRequestOptions) => {
      if (options.method === 'POST') {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              candidates: [
                {
                  content: { role: 'model', parts: [{ text: 'ok' }] },
                  finishReason: 'STOP',
                },
              ],
              usageMetadata: {
                promptTokenCount: 1,
                candidatesTokenCount: 1,
                totalTokenCount: 2,
              },
            }),
            { headers: { 'content-type': 'application/json' } }
          )
        )
      }

      return Promise.resolve(
        new Response(
          JSON.stringify({
            models: [
              {
                name: 'models/gemini-test',
                version: '1',
                displayName: 'Gemini Test',
                description: '',
                inputTokenLimit: 1024,
                outputTokenLimit: 128,
                supportedGenerationMethods: ['generateContent'],
                temperature: 1,
                topP: 1,
                topK: 1,
              },
            ],
          }),
          { headers: { 'content-type': 'application/json' } }
        )
      )
    })
    const dependencies = createDependencies(apiRequest)
    const model = new CustomGemini(
      {
        apiKey: 'test-key',
        apiHost: 'http://192.168.1.10:8000',
        model: { modelId: 'gemini-test', type: 'chat' },
        useProxy: true,
      },
      dependencies
    )

    await model.chat([{ role: 'user', content: 'hello' }], {})
    await model.listModels()

    expect(apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'POST',
        url: expect.stringContaining('http://192.168.1.10:8000/v1beta/models/gemini-test:'),
        useProxy: true,
        retry: 0,
      })
    )
    const post = apiRequest.mock.calls.find(([request]) => request.method === 'POST')?.[0]
    expect(JSON.parse(String(post?.body))).not.toHaveProperty('labels')
    expect(apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: 'GET',
        url: 'http://192.168.1.10:8000/v1beta/models?key=test-key',
        useProxy: true,
      })
    )
  })

  it.each([
    { id: 'gateway-alias', level: 'medium', expected: { thinkingLevel: 'MEDIUM' } },
    { id: 'gateway-alias', level: 'default', expected: undefined },
    { id: 'gateway-alias', mode: 'budget', level: 'high', expected: { thinkingBudget: 24576 } },
    { id: 'gemini-2.5-pro', level: 'low', expected: { thinkingBudget: 1024 } },
    { id: 'gemini-3-pro-preview', level: 'high', expected: { thinkingLevel: 'HIGH' } },
    { id: 'gemini-4-carbon', level: 'high', expected: { thinkingLevel: 'HIGH' } },
    { id: 'gemini-4-hydrogen', level: 'xhigh', expected: { thinkingLevel: 'XHIGH' } },
  ] as const)('serializes the Gemini setting for $id ($level) in both request modes', async (test) => {
    const provider = 'my-gemini-group'
    const info = withResolvedModelApiStyle(
      { modelId: test.id, providerId: provider },
      {
        providerId: provider,
        providerType: ModelProviderType.Gemini,
        isCustom: true,
        geminiThinkingMode: 'mode' in test ? test.mode : undefined,
      }
    )
    expect(getReasoningControlOptions(provider, info).map(({ level }) => level)).toEqual([
      'default',
      'low',
      ...(test.id === 'gemini-3-pro-preview' ? [] : ['medium']),
      'high',
      ...(test.id === 'gemini-4-hydrogen' ? ['xhigh'] : []),
    ])
    const selected = getReasoningProviderOptions(provider, info, test.level)
    const key = `${provider}:${test.id}`
    const { providerOptionsByModel } = SessionSettingsSchema.parse({
      providerOptionsByModel: selected ? { [key]: selected } : undefined,
    })
    const providerOptions = providerOptionsByModel?.[key]
    expect(providerOptions).toEqual(selected)
    for (const stream of [false, true]) {
      const response = JSON.stringify({
        candidates: [{ content: { role: 'model', parts: [{ text: 'ok' }] }, finishReason: 'STOP' }],
        usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
      })
      const apiRequest = vi.fn((_request: ApiRequestOptions) =>
        Promise.resolve(
          new Response(stream ? `data: ${response}\n\n` : response, {
            headers: { 'content-type': stream ? 'text/event-stream' : 'application/json' },
          })
        )
      )
      const model = new CustomGemini(
        { apiKey: 'test-key', apiHost: 'https://gemini.example.com', model: info, stream },
        createDependencies(apiRequest)
      )
      await model.chat([{ role: 'user', content: 'hello' }], { providerOptions })
      const request = apiRequest.mock.calls[0]?.[0]
      expect(new URL(request.url).pathname).toContain(stream ? ':streamGenerateContent' : ':generateContent')
      const body = JSON.parse(String(request.body))
      expect(body).not.toHaveProperty('labels')
      expect(body.generationConfig?.thinkingConfig).toEqual(
        test.expected ? { ...test.expected, includeThoughts: true } : undefined
      )
    }
  })

  it.each(['generateContent', 'streamGenerateContent'] as const)(
    'strips Gemini billing labels from %s requests',
    async (endpoint) => {
      const streaming = endpoint === 'streamGenerateContent'
      const response = JSON.stringify({
        candidates: [{ content: { role: 'model', parts: [{ text: 'ok' }] }, finishReason: 'STOP' }],
        usageMetadata: { promptTokenCount: 1, candidatesTokenCount: 1, totalTokenCount: 2 },
      })
      const apiRequest = vi.fn((_request: ApiRequestOptions) =>
        Promise.resolve(
          new Response(streaming ? `data: ${response}\n\n` : response, {
            headers: { 'content-type': streaming ? 'text/event-stream' : 'application/json' },
          })
        )
      )
      class TestCustomGemini extends CustomGemini {
        getSdkModel() {
          return this.getProvider().chat('gemini-test')
        }
      }
      const model = new TestCustomGemini(
        {
          apiKey: 'test-key',
          apiHost: 'https://gemini.example.com',
          model: { modelId: 'gemini-test', type: 'chat' },
        },
        createDependencies(apiRequest)
      )
      const options = {
        model: model.getSdkModel(),
        prompt: 'hello',
        maxRetries: 0,
        providerOptions: { google: { labels: { tenant: 'test' } } },
      }

      const result = streaming ? streamText(options) : await generateText(options)
      expect(await result.text).toBe('ok')

      expect(apiRequest).toHaveBeenCalledTimes(1)
      const [request] = apiRequest.mock.calls[0]
      expect(new URL(request.url).pathname).toBe(`/v1beta/models/gemini-test:${endpoint}`)
      const body = JSON.parse(String(request.body))
      expect(body).not.toHaveProperty('labels')
      expect(body.contents).toEqual([{ role: 'user', parts: [{ text: 'hello' }] }])
    }
  )
})
