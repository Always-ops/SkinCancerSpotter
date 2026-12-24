// Self-check for engine.js and the triage() rules in index.html. Run after any change:  node app/check.js
// Compares with Python (js_reference.json, written by models/web_export.py) and tests the rules that failed the 2026-12-24 audit.
const fs = require('fs'), path = require('path'), assert = require('assert');
const APP = __dirname, eng = require(path.join(APP, 'engine.js')), html = fs.readFileSync(path.join(APP, 'index.html'), 'utf8');
const code = html.slice(html.indexOf('/* ---------- triage ---------- */'), html.indexOf('// The card leads with'));
const triage = new Function('S', 'M', code + '\nreturn triage();');
const near = (a, b, tol, what) => a.forEach((v, i) => assert(Math.abs(v - b[i]) < tol, `${what}: ${v} vs ${b[i]}`));
(async () => {
  const meta = JSON.parse(fs.readFileSync(path.join(APP, 'model/meta.json')));
  const E = await eng.load(meta, async p => { const b = fs.readFileSync(path.join(APP, 'model', p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); });
  const ref = JSON.parse(fs.readFileSync(path.join(APP, '../models/results/run3_PAD_MILK/js_reference.json')));
  const unsure = Object.fromEntries(Object.keys(meta.sym_yes).map(k => [k, 'unknown']));
  ref.photos.forEach((x, i) => {
    const c = eng.runCnn(E.cnn, Float32Array.from(x)); near(c.prob, ref.cnn[i], .005, `photo ${i} photo model`);
    for (const [name, symptoms] of [['recorded', ref.answers[i].symptoms], ['all_unsure', unsure]]) {
      const got = eng.score(E, c.emb, { ...ref.answers[i], symptoms });
      near(got.svm, ref[name].svm[i], .005, `photo ${i} ${name} combined`); near(got.rf, ref[name].rf[i], .001, `photo ${i} ${name} answers`);
    }
  });
  const M = { meta }, go = (S) => triage({ res: null, noPhoto: false, ans: {}, ...S }, M).k;
  assert.equal(go({ region: 'OUT' }), 'review'); assert.equal(go({ region: 'OUT', ans: { bleed: 'yes' } }), 'urgent', 'bleeding on a palm must be urgent');
  assert.equal(go({ region: 'BACK', noPhoto: true, ans: { grew: 'yes' } }), 'urgent', 'growing spot without a clear photo must be urgent');
  assert.equal(go({ region: 'BACK', noPhoto: true }), 'review', 'no clear photo must never mean "wait at home"');
  assert(!html.includes('age:45'), 'age must be entered, not assumed');
  console.log('all checks passed:', ref.photos.length, 'photos x 2 answer sets match Python; rules behave');
})().catch(e => { console.error('CHECK FAILED:', e.message); process.exit(1); });
