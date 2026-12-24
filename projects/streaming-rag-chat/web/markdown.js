// A small Markdown subset. Everything is escaped before any tag is added, so
// model output can never put its own HTML on the page.
const escape = (s) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

const inline = (text, sources) =>
  text.split(/(`[^`]+`)/).map((part, i) => {
    if (i % 2) return `<code>${part.slice(1, -1)}</code>`;
    return part
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      // Only numbers that match a real passage become links.
      .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (whole, list) => {
        const numbers = list.split(",").map(Number);
        return numbers.every((n) => n >= 1 && n <= sources)
          ? numbers.map((n) => `<button type="button" class="cite" data-n="${n}" aria-label="Passage ${n}">${n}</button>`).join("")
          : whole;
      });
  }).join("");

export function render(markdown, sources) {
  const html = [];
  // An unclosed fence is normal while an answer is still arriving.
  escape(markdown).split(/^```.*$/m).forEach((part, i) => {
    if (i % 2) return html.push(`<pre><code>${part.replace(/^\n/, "")}</code></pre>`);
    let list = "";
    let paragraph = [];
    const endParagraph = () => {
      if (paragraph.length) html.push(`<p>${inline(paragraph.join(" "), sources)}</p>`);
      paragraph = [];
    };
    const endList = () => { if (list) html.push(`</${list}>`); list = ""; };
    for (const line of part.split("\n")) {
      const item = line.match(/^\s*(?:[-*]|(\d+)\.)\s+(.*)/);
      const heading = line.match(/^#{1,6}\s+(.*)/);
      if (item) {
        endParagraph();
        const kind = item[1] ? "ol" : "ul";
        if (list !== kind) { endList(); html.push(kind === "ol" ? `<ol start="${item[1]}">` : "<ul>"); list = kind; }
        html.push(`<li>${inline(item[2], sources)}</li>`);
      } else if (heading) {
        endParagraph(); endList();
        html.push(`<h3>${inline(heading[1], sources)}</h3>`);
      } else if (line.trim()) {
        endList();
        paragraph.push(line.trim());
      } else {
        endParagraph();
      }
    }
    endParagraph(); endList();
  });
  return html.join("");
}
