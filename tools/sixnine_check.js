// sixnine_check.js - scores webapp/sixnine.js on the 6 and 9 photos written by tools/sixnine_dump.py.
//   node tools/sixnine_check.js DIR train          # develop on the training photos
//   node tools/sixnine_check.js DIR validation     # score once, after the rule is fixed
'use strict';
const fs = require('fs'), path = require('path');
const SN = require('../webapp/sixnine.js');
const [dir, split = 'train', verbose] = process.argv.slice(2);
const index = JSON.parse(fs.readFileSync(path.join(dir, 'index.json'))).filter(r => r.partition === split);
const tally = {}, misses = [];
let right = 0, wrong = 0, none = 0;
for (const r of index) {
  const px = fs.readFileSync(path.join(dir, r.file));
  const out = SN.sixOrNine(px, 240, 320, 4);
  const k = r.deck;
  tally[k] = tally[k] || { right: 0, wrong: 0, none: 0 };
  if (out.result === null) { none++; tally[k].none++; misses.push(r.src + ' ' + r.label + ' -> unsure (' + out.why + ')'); }
  else if (out.result === r.label) { right++; tally[k].right++; }
  else { wrong++; tally[k].wrong++; misses.push(r.src + ' ' + r.label + ' -> ' + out.result + ' (' + out.why + ')'); }
}
const n = index.length;
console.log(split + ': ' + n + ' photos. right ' + right + ', wrong ' + wrong + ', unsure ' + none +
  ' | answered ' + (right + wrong) + '/' + n + ', correct when answered ' + (right / Math.max(1, right + wrong) * 100).toFixed(1) + '%');
for (const k in tally) console.log('  ' + k + ': ' + JSON.stringify(tally[k]));
if (verbose) misses.forEach(m => console.log('  ' + m));
