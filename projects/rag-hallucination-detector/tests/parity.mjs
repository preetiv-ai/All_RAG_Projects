// Reads [{sentence, passages, answer}] on stdin and prints what the JavaScript port computes.
import { cleanClaim, lexicalFeatures, rankEvidence, splitSentences } from "../web/detector.js";
let input = "";
for await (const chunk of process.stdin) input += chunk;
const out = JSON.parse(input).map(({ answer, passages }) =>
  splitSentences(answer).map((s) => ({
    ...s,
    claim: cleanClaim(s.text),
    features: lexicalFeatures(s.text, passages.join("\n")),
    evidence: rankEvidence(cleanClaim(s.text), passages).map((e) => [e.passage, e.text]),
  })));
console.log(JSON.stringify(out));
