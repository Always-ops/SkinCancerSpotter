// SkinCancerSpotter on-device engine.
// Runs the three trained branches with no server: ResNet18 image branch (BatchNorm folded, float16 weights),
// Random Forest questionnaire branch, and the RBF-SVM fusion branch. Weights come from models/web_export.py.
// Works as a Web Worker in the app and as a plain script under Node for testing.
(function (root) {
  'use strict';

  function f16(u) {
    const out = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) {
      const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      out[i] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * Math.pow(2, e - 15);
    }
    return out;
  }

  function fromBase64(bytes) {
    const s = atob(new TextDecoder().decode(bytes)), u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    return u.buffer;
  }

  async function loadGroup(group, fetchBytes) {
    const parts = await Promise.all(group.parts.map(async p => { const b = await fetchBytes(p); return p.endsWith('.txt') ? fromBase64(b) : b; }));
    const buf = new Uint8Array(group.bytes); let off = 0;
    for (const p of parts) { buf.set(new Uint8Array(p), off); off += p.byteLength; }
    const out = {};
    for (const [name, a] of Object.entries(group.arrays)) {
      const n = a.shape.reduce((x, y) => x * y, 1);
      out[name] = group.dtype === 'float16' ? f16(new Uint16Array(buf.buffer, a.offset, n))
        : group.dtype === 'int32' ? new Int32Array(buf.buffer, a.offset, n) : new Float32Array(buf.buffer, a.offset, n);
      out[name].shape = a.shape;
    }
    return out;
  }

  // ---------- ResNet18 ----------
  function conv(x, C, H, W, L, w, b) {
    const k = L.k, s = L.stride, p = L.pad, Co = L.cout;
    const Ho = Math.floor((H + 2 * p - k) / s) + 1, Wo = Math.floor((W + 2 * p - k) / s) + 1;
    const P = Ho * Wo, K = C * k * k;
    let col = x;
    if (!(k === 1 && s === 1 && p === 0)) {
      col = new Float32Array(K * P);
      for (let c = 0; c < C; c++) for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) {
        const row = ((c * k + ky) * k + kx) * P;
        for (let oy = 0; oy < Ho; oy++) {
          const iy = oy * s - p + ky; if (iy < 0 || iy >= H) continue;
          const src = (c * H + iy) * W, dst = row + oy * Wo;
          for (let ox = 0; ox < Wo; ox++) { const ix = ox * s - p + kx; if (ix >= 0 && ix < W) col[dst + ox] = x[src + ix]; }
        }
      }
    }
    const out = new Float32Array(Co * P);
    for (let co = 0; co < Co; co += 4) {
      const o0 = co * P, o1 = o0 + P, o2 = o1 + P, o3 = o2 + P;
      out.fill(b[co], o0, o1); out.fill(b[co + 1], o1, o2); out.fill(b[co + 2], o2, o3); out.fill(b[co + 3], o3, o3 + P);
      for (let kk = 0; kk < K; kk++) {
        const w0 = w[co * K + kk], w1 = w[(co + 1) * K + kk], w2 = w[(co + 2) * K + kk], w3 = w[(co + 3) * K + kk];
        const r = kk * P;
        for (let q = 0; q < P; q++) {
          const v = col[r + q];
          out[o0 + q] += w0 * v; out[o1 + q] += w1 * v; out[o2 + q] += w2 * v; out[o3 + q] += w3 * v;
        }
      }
    }
    if (L.relu) for (let i = 0; i < out.length; i++) if (out[i] < 0) out[i] = 0;
    return { x: out, C: Co, H: Ho, W: Wo };
  }

  function maxpool(t) {
    const Ho = Math.floor((t.H - 1) / 2) + 1, Wo = Math.floor((t.W - 1) / 2) + 1, out = new Float32Array(t.C * Ho * Wo);
    for (let c = 0; c < t.C; c++) for (let oy = 0; oy < Ho; oy++) for (let ox = 0; ox < Wo; ox++) {
      let m = -Infinity;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const iy = oy * 2 + dy, ix = ox * 2 + dx;
        if (iy >= 0 && iy < t.H && ix >= 0 && ix < t.W) { const v = t.x[(c * t.H + iy) * t.W + ix]; if (v > m) m = v; }
      }
      out[(c * Ho + oy) * Wo + ox] = m;
    }
    return { x: out, C: t.C, H: Ho, W: Wo };
  }

  function softmax(z) {
    const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0);
    return e.map(v => v / s);
  }

  function runCnn(M, x) {
    const L = {}; for (const l of M.layers) L[l.name] = l;
    const W = M.w, c = (t, n) => conv(t.x, t.C, t.H, t.W, L[n], W[n + '.w'], W[n + '.b']);
    let t = maxpool(c({ x, C: 3, H: 224, W: 224 }, 'conv1'));
    for (let li = 1; li <= 4; li++) for (let bi = 0; bi < 2; bi++) {
      const n = `l${li}.${bi}`, a = c(t, n + '.a'), bb = c(a, n + '.b'), sc = L[n + '.d'] ? c(t, n + '.d') : t;
      for (let i = 0; i < bb.x.length; i++) { const v = bb.x[i] + sc.x[i]; bb.x[i] = v > 0 ? v : 0; }
      t = bb;
    }
    const P = t.H * t.W, emb = new Float32Array(t.C);
    for (let k = 0; k < t.C; k++) { let s = 0; for (let q = 0; q < P; q++) s += t.x[k * P + q]; emb[k] = s / P; }
    const fw = W['fc.w'], logits = [];
    for (let j = 0; j < 6; j++) { let s = W['fc.b'][j]; for (let k = 0; k < 512; k++) s += fw[j * 512 + k] * emb[k]; logits.push(s); }
    const prob = softmax(logits);
    // Heat map: where the photo model saw signs of cancer. It weights the feature maps by the gradient of
    // log(P(cancer) / P(not cancer)). The old map used the top class, so in 37% of urgent results it showed why the
    // spot looked harmless.
    const mal = M.mal, ben = logits.map((_, j) => j).filter(j => !mal.includes(j)), part = g => { const p = softmax(g.map(j => logits[j])); return j => p[g.indexOf(j)]; };
    const pm = part(mal), pb = part(ben), cam = new Float32Array(P);
    for (let k = 0; k < 512; k++) {
      let wk = 0; for (const j of mal) wk += pm(j) * fw[j * 512 + k]; for (const j of ben) wk -= pb(j) * fw[j * 512 + k];
      for (let q = 0; q < P; q++) cam[q] += wk * t.x[k * P + q];
    }
    let mx = 0; for (let q = 0; q < P; q++) { if (cam[q] < 0) cam[q] = 0; if (cam[q] > mx) mx = cam[q]; }
    if (mx > 0) for (let q = 0; q < P; q++) cam[q] /= mx;
    return { prob, emb, cam: Array.from(cam), camSize: t.H };
  }

  // ---------- Random Forest ----------
  function runRf(R, x) {
    const { feature, left, right, roots } = R.i, { threshold, leaves } = R.f, p = [0, 0, 0, 0, 0, 0];
    for (let t = 0; t < roots.length; t++) {
      let n = roots[t];
      while (feature[n] >= 0) n = Math.fround(x[feature[n]]) <= threshold[n] ? left[n] : right[n];
      const leaf = -left[n] - 1;
      for (let j = 0; j < 6; j++) p[j] += leaves[leaf * 6 + j];
    }
    return p.map(v => v / roots.length);
  }

  // ---------- SVM (libsvm one-vs-one + pairwise coupling, as in scikit-learn's predict_proba) ----------
  function coupling(k, r) {
    const Q = [], p = new Array(k).fill(1 / k), Qp = new Array(k), eps = 0.005 / k;
    for (let t = 0; t < k; t++) {
      Q.push(new Array(k).fill(0));
      for (let j = 0; j < t; j++) { Q[t][t] += r[j][t] * r[j][t]; Q[t][j] = Q[j][t]; }
      for (let j = t + 1; j < k; j++) { Q[t][t] += r[j][t] * r[j][t]; Q[t][j] = -r[j][t] * r[t][j]; }
    }
    for (let iter = 0; iter < Math.max(100, k); iter++) {
      let pQp = 0;
      for (let t = 0; t < k; t++) { Qp[t] = 0; for (let j = 0; j < k; j++) Qp[t] += Q[t][j] * p[j]; pQp += p[t] * Qp[t]; }
      let maxErr = 0; for (let t = 0; t < k; t++) maxErr = Math.max(maxErr, Math.abs(Qp[t] - pQp));
      if (maxErr < eps) break;
      for (let t = 0; t < k; t++) {
        const diff = (-Qp[t] + pQp) / Q[t][t];
        p[t] += diff;
        pQp = (pQp + diff * (diff * Q[t][t] + 2 * Qp[t])) / (1 + diff) / (1 + diff);
        for (let j = 0; j < k; j++) { Qp[j] = (Qp[j] + diff * Q[t][j]) / (1 + diff); p[j] /= (1 + diff); }
      }
    }
    return p;
  }

  // Squared distance from the photo features to every support vector: the same whatever the answers are.
  function photoDist(S, emb) {
    const [nSV, D] = S.sv.shape, nI = emb.length, out = new Float64Array(nSV), z = new Float64Array(nI);
    for (let i = 0; i < nI; i++) z[i] = (emb[i] - S.img_mean[i]) / S.img_scale[i] / Math.sqrt(nI);
    for (let s = 0; s < nSV; s++) { let d = 0; const o = s * D; for (let i = 0; i < nI; i++) { const u = z[i] - S.sv[o + i]; d += u * u; } out[s] = d; }
    return out;
  }

  function runSvm(S, meta, dPhoto, tab) {
    const [nSV, D] = S.sv.shape, nT = tab.length, nI = D - nT, z = new Float64Array(nT), kv = new Float64Array(nSV), g = meta.svm_gamma;
    for (let i = 0; i < nT; i++) z[i] = (tab[i] - S.tab_mean[i]) / S.tab_scale[i] / Math.sqrt(nT);
    for (let s = 0; s < nSV; s++) { let d = dPhoto[s]; const o = s * D + nI; for (let i = 0; i < nT; i++) { const u = z[i] - S.sv[o + i]; d += u * u; } kv[s] = Math.exp(-g * d); }
    const ns = meta.svm_n_support, k = ns.length, start = [0];
    for (let i = 1; i < k; i++) start.push(start[i - 1] + ns[i - 1]);
    const r = Array.from({ length: k }, () => new Array(k).fill(0));
    let pIdx = 0;
    for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++, pIdx++) {
      let sum = 0;
      for (let s = 0; s < ns[i]; s++) sum += S.dual_coef[(j - 1) * nSV + start[i] + s] * kv[start[i] + s];
      for (let s = 0; s < ns[j]; s++) sum += S.dual_coef[i * nSV + start[j] + s] * kv[start[j] + s];
      const dec = sum + S.intercept[pIdx], f = dec * S.probA[pIdx] + S.probB[pIdx];
      const sig = f >= 0 ? Math.exp(-f) / (1 + Math.exp(-f)) : 1 / (1 + Math.exp(f));
      r[i][j] = Math.min(Math.max(sig, 1e-7), 1 - 1e-7); r[j][i] = 1 - r[i][j];
    }
    const pk = coupling(k, r), out = [0, 0, 0, 0, 0, 0];
    meta.svm_classes.forEach((c, i) => { out[c] = pk[i]; });
    return out;
  }

  function tabVector(meta, a) {
    // a = {age, region, symptoms: {itch: 'yes'|'no', ...}}
    return meta.tab_columns.map(col => {
      if (col === 'age') return a.age;
      const [k, v] = col.split('=');
      return (k === 'region' ? a.region : a.symptoms[k]) === v ? 1 : 0;
    });
  }

  // "Not sure" (or a missing answer) is averaged over yes and no, weighted by how often people said yes in training.
  // The models cannot read "unknown" itself: it appears in only 2 to 9 of 1,626 training photos for four questions, so
  // the SVM put it 13-28 standard deviations away from anything it had seen. Answering "Not sure" to everything
  // moved every one of 135 test cancers out of "2 days"; "Not sure" on "Is it raised?" alone sent every harmless spot there.
  // Returns [[weight, answers], ...], at most 2^6 = 64 entries.
  function fillings(meta, a) {
    const given = a.symptoms || {}, unsure = Object.keys(meta.sym_yes).filter(k => given[k] !== 'yes' && given[k] !== 'no'), out = [];
    for (let b = 0; b < 1 << unsure.length; b++) {
      let w = 1; const symptoms = Object.assign({}, given);
      unsure.forEach((k, i) => { const yes = b >> i & 1; symptoms[k] = yes ? 'yes' : 'no'; w *= yes ? meta.sym_yes[k] : 1 - meta.sym_yes[k]; });
      out.push([w, { age: a.age, region: a.region, symptoms }]);
    }
    return out;
  }

  // Questionnaire-model and combined-model class chances for one photo's features and one set of answers.
  function score(E, emb, answers) {
    const rf = [0, 0, 0, 0, 0, 0], svm = [0, 0, 0, 0, 0, 0], dPhoto = photoDist(E.svm, emb);
    for (const [w, a] of fillings(E.meta, answers)) {
      const tab = tabVector(E.meta, a), r = runRf(E.rf, tab), p = runSvm(E.svm, E.meta, dPhoto, tab);
      for (let j = 0; j < 6; j++) { rf[j] += w * r[j]; svm[j] += w * p[j]; }
    }
    return { rf, svm };
  }

  async function load(meta, fetchBytes) {
    const F = meta.files;
    const [w, ri, rf, sv] = await Promise.all([loadGroup(F.cnn, fetchBytes), loadGroup(F.rf_i, fetchBytes), loadGroup(F.rf_f, fetchBytes), loadGroup(F.svm, fetchBytes)]);
    return { meta, cnn: { w, layers: F.cnn.layers, mal: meta.malignant.map(c => meta.classes.indexOf(c)) }, rf: { i: ri, f: rf }, svm: sv };
  }

  function analyse(E, x, answers) {
    const t0 = Date.now();
    const c = runCnn(E.cnn, x);
    const t1 = Date.now();
    const { rf, svm } = score(E, c.emb, answers);
    return { cnn: c.prob, rf, svm, cam: c.cam, camSize: c.camSize, ms: { cnn: t1 - t0, rest: Date.now() - t1 } };
  }

  const api = { load, analyse, runCnn, score };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;

  // Web Worker protocol: {type:'load', base} -> {type:'ready'}; {type:'run', id, x, answers} -> {type:'result', id, ...}
  if (typeof WorkerGlobalScope !== 'undefined' && root instanceof WorkerGlobalScope) {
    let E = null;
    root.onmessage = async ev => {
      const m = ev.data;
      try {
        if (m.type === 'load') {
          const get = async p => { const r = await fetch(m.base + p); if (!r.ok) throw new Error('Could not load ' + p); return r.arrayBuffer(); };
          const meta = await (await fetch(m.base + 'meta.json')).json();
          E = await load(meta, get);
          root.postMessage({ type: 'ready', meta: { t_urgent: meta.t_urgent, t_low: meta.t_low, classes: meta.classes, regions: meta.regions, mean: meta.mean, std: meta.std } });
          analyse(E, new Float32Array(3 * 224 * 224), { age: 50, region: '', symptoms: {} });   // warm-up: the first run is several times slower
        } else if (m.type === 'run') {
          // Same steps as analyse(), posting each branch's output as soon as it is ready.
          const t0 = Date.now(), c = runCnn(E.cnn, m.x), t1 = Date.now();
          root.postMessage({ type: 'partial', id: m.id, stage: 'cnn', prob: c.prob });
          const { rf, svm } = score(E, c.emb, m.answers);
          root.postMessage({ type: 'partial', id: m.id, stage: 'rf', prob: rf });
          root.postMessage({ type: 'result', id: m.id, cnn: c.prob, rf, svm, cam: c.cam, camSize: c.camSize, ms: { cnn: t1 - t0, rest: Date.now() - t1 } });
        }
      } catch (e) { root.postMessage({ type: 'error', id: m.id, message: String(e && e.message || e) }); }
    };
  }
})(typeof self !== 'undefined' ? self : globalThis);
