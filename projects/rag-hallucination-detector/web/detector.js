// Port of hallucination_detector/text.py and the scoring in detector.py. Change them together:
// tests/test_js_parity.py checks that both give the same numbers.

const STOPWORDS = new Set(`a an the and or but if then so of in on at to for from by with as is are was were be been being
it its this that these those there here which who whom whose what when where why how not no nor do does
did done has have had having can could may might must shall should will would you your yours we our us
they their them he she his her i me my also such than too very just more most some any each other into
over under about between through during both either only own same while because however therefore
based given provided passage passages context according mention mentions mentioned state states stated`.split(/\s+/));

const ABBREVIATIONS = new Set(
  "mr mrs ms dr prof st vs etc e.g i.e inc ltd co corp no fig approx dept est jr sr u.s u.k a.m p.m".split(" "));

const META = /unable to (?:answer|determine|provide)|(?:cannot|can't|can not|could not|impossible to|difficult to|not possible to) (?:answer|determine|be determined|give a definitive|provide a)|(?:passages?|context|text|documents?)(?: provided| given)? (?:do|does|did)(?: not|n't)|(?:is|are) (?:no|not enough|insufficient) (?:information|mention)/i;

const LEAD_IN = /^(?:(?:based on|according to|as (?:stated|mentioned|per)(?: in)?)[^,.]{0,60}(?:passages?|context|text|information|sources?|documents?)[^,.]{0,30},\s*|passages? \d (?:also )?(?:states?|mentions?|says?|notes?|explains?|suggests?) (?:that )?)/i;

const LIST_PREFIX = /^\s*(?:\d{1,2}[.)]|[-*\u2022])\s+/;
const LIST_MARKER = /^\s*(?:\d{1,2}[.)]|[-*\u2022])\s*$/;

const EVIDENCE_SENTENCES = 3;
const LOG_FLOOR = -12;
const WRONG_NUMBER_SCORE = 0.5;

export function splitSentences(text) {
  const boundary = /[.!?]+["')\]\u201d\u2019]*(?=\s+["'(\[\u201c\u2018]*[A-Z0-9])|\n+/g;
  const pieces = [];
  let start = 0;
  const push = (end) => {
    const raw = text.slice(start, end);
    const body = raw.trim();
    if (/[A-Za-z0-9]/.test(body)) {
      const offset = start + raw.length - raw.trimStart().length;
      pieces.push({ text: body, start: offset, end: offset + body.length });
    }
  };
  for (const match of text.matchAll(boundary)) {
    const before = text.slice(start, match.index);
    if (!match[0].startsWith("\n")) {
      const last = (before.trim().split(/\s+/).pop() ?? "").toLowerCase().replace(/^[("']+/, "");
      if (match[0].startsWith(".") && (ABBREVIATIONS.has(last) || /^[a-z]$/.test(last))) continue;
      if (LIST_MARKER.test(before + ".")) continue; // "1." belongs to the item that follows it
    }
    push(match.index + match[0].length);
    start = match.index + match[0].length;
  }
  push(text.length);
  return pieces;
}

function stem(word) {
  word = word.toLowerCase().replace(/['\u2019]s$/, "");
  for (const suffix of ["ing", "edly", "ed", "ies", "es", "ly", "s"]) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 3) {
      word = word.slice(0, -suffix.length) + (suffix === "ies" ? "y" : "");
      break;
    }
  }
  if (word.length > 3 && word.endsWith("e")) word = word.slice(0, -1); // price, prices and priced all become "pric"
  return word.replace(/([a-z])\1$/, "$1"); // stopped -> stop
}

const isNumber = (token) => /^\d/.test(token);

function contentWords(text) {
  const words = [];
  for (const [token] of text.matchAll(/[A-Za-z]+(?:['\u2019][A-Za-z]+)?|\d+(?:[.,]\d+)*/g)) {
    if (isNumber(token)) words.push(token.replaceAll(",", ""));
    else if (!STOPWORDS.has(token.toLowerCase()) && token.length > 1) words.push(stem(token));
  }
  return words;
}

const pairsOf = (words) => words.slice(1).map((word, i) => `${words[i]} ${word}`);
const share = (items, pool) => (items.length ? items.filter((i) => !pool.has(i)).length / items.length : 0);

export function lexicalFeatures(sentence, context) {
  const body = sentence.replace(LIST_PREFIX, "").replace(/\bpassages? \d(?:(?:,| and|, and) \d)*/gi, "");
  const words = contentWords(body);
  const source = contentWords(context);
  const known = new Set(source);
  const names = [...body.matchAll(/[A-Z][A-Za-z]+/g)]
    .filter((m) => m.index > 0 && !STOPWORDS.has(m[0].toLowerCase()))
    .map((m) => stem(m[0]));
  return {
    missing_words: share(words, known),
    missing_pairs: share(pairsOf(words), new Set(pairsOf(source))),
    missing_numbers: share(words.filter(isNumber), known),
    missing_names: share(names, known),
    log_length: Math.log1p(words.length),
  };
}

/** The words in a sentence that appear nowhere in the passages, for showing to people. */
export function missingWords(sentence, context) {
  const known = new Set(contentWords(context));
  const tokens = sentence.match(/[A-Za-z]+(?:['\u2019][A-Za-z]+)?|\d+(?:[.,]\d+)*/g) ?? [];
  return [...new Set(tokens.filter((t) => contentWords(t).some((w) => !known.has(w))))];
}

export function rankEvidence(sentence, passages, limit = EVIDENCE_SENTENCES) {
  const wanted = new Set(contentWords(sentence));
  const scored = [];
  passages.forEach((passage, index) => {
    for (const { text } of splitSentences(passage)) {
      const words = new Set(contentWords(text));
      const overlap = [...words].filter((w) => wanted.has(w)).length;
      scored.push({ score: overlap / Math.sqrt(words.size + 1), passage: index, text });
    }
  });
  return scored.sort((a, b) => b.score - a.score).slice(0, limit); // sort is stable, so ties keep reading order
}

export function cleanClaim(sentence) {
  const claim = sentence.replace(LIST_PREFIX, "").replace(LEAD_IN, "");
  return claim.slice(0, 1).toUpperCase() + claim.slice(1);
}

/**
 * Check an answer. `head` is one entry of weights.json. `classify(evidence, claim)` resolves to the NLI model's
 * [contradiction, entailment, neutral] probabilities; leave it out when using the "lexical" head.
 */
export async function checkAnswer(answer, passages, head, classify, onProgress = () => {}) {
  const context = passages.join("\n");
  const sentences = splitSentences(answer);
  const checks = [];
  for (const sentence of sentences) {
    onProgress(checks.length, sentences.length);
    const claim = cleanClaim(sentence.text);
    const evidence = rankEvidence(claim, passages);
    const row = lexicalFeatures(sentence.text, context);
    let contradiction = null;
    let entailment = null;
    if (classify) {
      [contradiction, entailment] = await classify(evidence.map((e) => e.text).join(" "), claim);
      row.log_entailment = Math.max(LOG_FLOOR, Math.log(entailment));
      row.log_contradiction = Math.max(LOG_FLOOR, Math.log(contradiction));
    }
    const z = Object.entries(head.weights).reduce((sum, [name, weight]) => sum + weight * row[name], head.bias);
    let score = 1 / (1 + Math.exp(-z));
    // A figure that is in no passage is worth a look even when the rest of the sentence matches word for word.
    if (row.missing_numbers > 0 && !(entailment > 0.5)) score = Math.max(score, WRONG_NUMBER_SCORE);
    const noClaim = META.test(sentence.text);
    checks.push({
      ...sentence, evidence, contradiction, entailment, noClaim,
      score: noClaim ? 0 : score,
      missing: missingWords(claim, context),
    });
  }
  return checks;
}

export function verdict(check, threshold) {
  if (check.noClaim) return "no_claim";
  if (check.score < threshold) return "supported";
  return check.contradiction > 0.5 ? "contradicted" : "unsupported";
}
