// Written answers with Claude, using the visitor's own API key.
import Anthropic from "../vendor/anthropic.js";

export async function askClaude({ key, system, question, passages }) {
  const client = new Anthropic({ apiKey: key, dangerouslyAllowBrowser: true });
  const msg = await client.beta.messages.create({
    model: "claude-opus-5-6",
    max_tokens: 16000,
    output_config: { effort: "low" },
    betas: ["server-side-fallback-2026-07-01"],
    fallbacks: "default",
    system,
    messages: [
      {
        role: "user",
        content: [
          ...passages.map((p) => ({
            type: "document",
            title: p.heading ? `${p.title} - ${p.heading}` : p.title,
            context: `Page ${p.url}, copied ${p.fetched}`,
            source: { type: "text", media_type: "text/plain", data: p.text },
            citations: { enabled: true },
          })),
          { type: "text", text: question },
        ],
      },
    ],
  });
  if (msg.stop_reason === "refusal") return null;
  return msg.content
    .filter((b) => b.type === "text")
    .map((b) => ({ text: b.text, sources: [...new Set((b.citations || []).map((c) => c.document_index))] }));
}

export function explainError(e) {
  if (e instanceof Anthropic.AuthenticationError) return "Claude didn't accept that API key. Check it in Answer settings.";
  if (e instanceof Anthropic.RateLimitError) return "Your Claude account is at its rate limit. Try again in a minute.";
  if (e instanceof Anthropic.APIConnectionError) return "Couldn't reach Claude. Check your connection.";
  return `Claude returned an error: ${e.message}`;
}
