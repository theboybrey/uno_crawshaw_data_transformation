// Node check of the phone page's logic (run with: node --disallow-code-generation-from-strings).
// Reads frames written by tools/webapp_check.py: <bin> of records [int32 kind][int32 w][int32 h][w*h*3 RGB],
// kind 0 = 128x128 letterboxed model input, kind 1 = photo for the colour detector. Prints one JSON line per record.
const fs = require('fs');
const path = require('path');
const dir = path.join(__dirname, '..', 'webapp');
globalThis.Module = require(path.join(dir, 'edge-impulse-standalone.js'));
const EdgeImpulseClassifier = require(path.join(dir, 'run-impulse.js'));
const Uno = require(path.join(dir, 'uno.js'));
(async () => {
  let evalBlocked = false;
  try { new Function('return 1')(); } catch (e) { evalBlocked = true; }
  const clf = new EdgeImpulseClassifier();
  await clf.init();
  const buf = fs.readFileSync(process.argv[2]);
  let off = 0, out = [];
  while (off < buf.length) {
    const kind = buf.readInt32LE(off), w = buf.readInt32LE(off + 4), h = buf.readInt32LE(off + 8);
    off += 12;
    const px = buf.subarray(off, off + w * h * 3);
    off += w * h * 3;
    if (kind === 0) {
      const r = clf.classify(Uno.features128(px, 3));
      const best = r.results.reduce((a, b) => (b.value > a.value ? b : a));
      out.push({ kind: 'model', label: best.label, value: best.value });
    } else {
      out.push({ kind: 'colour', colour: Uno.classifyColour(px, w, h, 3).colour });
    }
  }
  console.log(JSON.stringify({ evalBlocked, project: clf.getProjectInfo(), results: out }));
})().catch(e => { console.error('FAILED', e); process.exit(1); });
