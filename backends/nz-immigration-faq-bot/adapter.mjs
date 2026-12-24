// NZ visa rules bot: finds the sections of immigration law that match a question.
import { readFileSync } from 'node:fs';
import { project, readJSON, required, transformers, UserError } from '../../hub/sdk.mjs';
import { Search, expand, matches, sectionName } from '../../projects/nz-immigration-faq-bot/docs/js/retrieval.js';

const HOME = ['nz-immigration-faq-bot', 'docs'];
const rules = readJSON(project(...HOME, 'data/rules.json'));
const system = readFileSync(project(...HOME, 'data/system_prompt.txt'), 'utf8');
const search = new Search(readJSON(project(...HOME, 'data/index.json')));

async function loadModels() {
  const { pipeline, AutoTokenizer, AutoModelForSequenceClassification } = await transformers();
  const reranker = 'Xenova/ms-marco-MiniLM-L-6-v2';
  const [embedder, tokenizer, model] = await Promise.all([
    pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', { dtype: 'q8' }),
    AutoTokenizer.from_pretrained(reranker), AutoModelForSequenceClassification.from_pretrained(reranker, { dtype: 'q8' })]);
  return {
    embed: async (q) => (await embedder(q, { pooling: 'mean', normalize: true })).data,
    score: async (q, texts) => Array.from((await model(tokenizer(texts.map(() => q), { text_pair: texts, padding: true, truncation: true, max_length: 512 }))).logits.data),
  };
}

async function askClaude(key, question, passages) {
  const claude = await import('../../projects/nz-immigration-faq-bot/docs/js/claude.js');
  try { return await claude.askClaude({ key, system, question, passages }); } catch (e) { throw new UserError(claude.explainError(e)); }
}

const source = (p) => ({ title: `${sectionName(p)}, ${p.title}`, url: p.url, meta: `Copied ${p.fetched}`, text: p.text });

export async function run(inputs, ctx) {
  const question = required(inputs, 'question', 'Type a question first.');
  if (!search.models) {
    ctx.status('Loading two search models. The first time, this downloads 46 MB');
    try { search.models = await loadModels(); } catch (e) { console.error(e); }
  }
  ctx.status('Searching immigration law');
  const passages = await search.find(expand(question, rules.expand), { minScore: rules.min_score });
  const blocks = [];
  if (!search.models) blocks.push({ type: 'note', tone: 'warn', text: 'The search models did not load, so this used keywords only.' });
  if (matches(question, rules.advice_patterns)) blocks.push({ type: 'note', tone: 'warn', text: rules.advice_notice, url: rules.advice_link.url, link: rules.advice_link.label });
  const gap = matches(question, rules.gap_patterns);
  if (gap) blocks.push({ type: 'note', tone: 'warn', text: rules.gap_notice, url: rules.not_found_link.url, link: rules.not_found_link.label });
  if (!passages.length) return [...blocks, { type: 'answer', tone: 'warn', text: rules.not_found }];

  if (ctx.writer !== 'none') {
    ctx.status('Writing an answer from the law');
    const full = passages.map((p) => search.withLead(p));
    if (ctx.writer === 'claude') {
      const parts = await askClaude(ctx.claudeKey, question, full);
      if (parts) blocks.push({ type: 'answer', text: parts.map((p) => p.text + p.sources.map((i) => ` [${i + 1}]`).join('')).join('') });
    } else {
      const context = full.map((p, i) => `[${i + 1}] ${sectionName(p)}, ${p.title}\n${p.text}`).join('\n\n');
      blocks.push({ type: 'answer', text: await ctx.localChat(`${system}\nCite the numbered passages you use, like [1].`, `${context}\n\nQuestion: ${question}`, 350) });
    }
    blocks.push({ type: 'sources', title: 'Law used', items: full.map(source) });
  } else {
    const weak = gap || !(passages[0].score >= rules.weak_score);
    blocks.push({ type: 'answer', tone: weak ? 'warn' : undefined, text: weak ? rules.weak_notice : 'This is the official text that best matches your question.' });
    blocks.push({ type: 'sources', title: 'Best matching law', open: true, items: search.sections(passages).map(({ passage, parts }) => ({
      ...source(passage), text: parts.map((x) => x.text).join('\n'), highlight: parts.length > 1 ? parts.find((x) => x.hit).text : '' })) });
  }
  return [...blocks, { type: 'note', text: rules.disclaimer }];
}
