import assert from "node:assert/strict";
import test from "node:test";
import { Brain, bestSentence, chunkPages, chunkText, splitText } from "../web/brain.js";

test("markdown splits at headings, PDFs at pages", () => {
  const md = chunkText("a/n.md", "intro\r\n\r\n# One\nfirst\n## Two\nsecond");
  assert.deepEqual(md.map((c) => [c.locator, c.text]), [["§ start", "intro"], ["§ One", "first"], ["§ One › Two", "second"]]);
  assert.deepEqual(chunkPages("b.pdf", ["x", "", "y"]).map((c) => c.locator), ["p. 1", "p. 3"]);
});

test("long text is split without losing any", () => {
  const text = "word ".repeat(2000).trim();
  assert.equal(splitText(text).join(""), text);
  assert.ok(splitText(text).every((t) => t.length <= 1500));
});

test("search, remove and empty library", () => {
  const b = new Brain();
  assert.deepEqual(b.search("anything").hits, []);
  b.add(chunkText("car.md", "# Tyres\nRuns 33 psi."));
  b.add(chunkText("dal.md", "# Method\nSimmer the lentils."));
  assert.equal(b.search("tyre pressure").hits[0].path, "car.md");
  b.remove("car.md");
  assert.deepEqual(b.search("tyre pressure").hits, []);
});

test("nothing close in meaning gives no answer", () => {
  const b = new Brain();
  b.add(chunkText("car.md", "Runs 33 psi."));
  b.chunks[0].vector = [1, 0];
  assert.deepEqual(b.search("33 psi", [0, 1]).hits, []);
  assert.equal(b.search("33 psi", [1, 0]).hits.length, 1);
});

test("the closest sentence is picked", async () => {
  const chunk = { text: "Wash it weekly. The motor is covered for ten years. Keep it dry." };
  assert.equal(await bestSentence("motor cover", chunk), "The motor is covered for ten years.");
});
