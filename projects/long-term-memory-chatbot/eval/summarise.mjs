// Adds up the output of longmemeval.mjs:  node eval/summarise.mjs shard0.json shard1.json ...
import { readFile } from 'node:fs/promises';
const rows = (await Promise.all(process.argv.slice(2).map(async f => JSON.parse(await readFile(f, 'utf8'))))).flat();
for (const type of [...new Set(rows.map(r => r.type)), 'all']) {
  const of = rows.filter(r => type === 'all' || r.type === type);
  console.log(`${type} (${of.length})`);
  for (const key of Object.keys(of[0]).filter(k => k !== 'type')) {
    const pct = f => (100 * of.filter(r => r[key][f]).length / of.length).toFixed(1).padStart(5) + '%';
    console.log(`  ${key.padEnd(20)} any right session in top 5 ${pct('any')}   every right session in top 5 ${pct('all')}`);
  }
}
