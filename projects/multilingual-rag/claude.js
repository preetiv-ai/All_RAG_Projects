// Optional generation step. Loaded only when someone presses "Write answer".
import { Anthropic } from './vendor/anthropic.js';

const MODEL = 'claude-opus-5-6';

export async function answer(apiKey, { system, user }, onText) {
  // The visitor supplies their own key and it stays in this tab, which is why browser use is switched on here.
  const client = new Anthropic({ apiKey, dangerouslyAllowBrowser: true });
  try {
    const stream = client.beta.messages.stream({
      model: MODEL,
      max_tokens: 16000,
      system,
      output_config: { effort: 'low' },
      // If a safety check declines the request, the API retries it on a fallback model.
      betas: ['server-side-fallback-2026-07-01'],
      fallbacks: 'default',
      messages: [{ role: 'user', content: user }],
    });
    let text = '';
    stream.on('text', t => { text += t; onText(text); });
    const message = await stream.finalMessage();
    if (message.stop_reason === 'refusal') throw new Error('Claude declined to answer this question.');
    const full = message.content.filter(b => b.type === 'text').map(b => b.text).join('');
    return message.stop_reason === 'max_tokens' ? full + ' (The answer was cut off.)' : full;
  } catch (e) {
    if (e instanceof Anthropic.AuthenticationError) throw new Error('Anthropic did not accept that API key.');
    if (e instanceof Anthropic.RateLimitError) throw new Error('Rate limit reached. Wait a minute and try again.');
    if (e instanceof Anthropic.APIConnectionError) throw new Error('Could not reach Anthropic. Check your connection.');
    if (e instanceof Anthropic.APIError) throw new Error(`Anthropic returned an error: ${e.message}`);
    throw e;
  }
}
