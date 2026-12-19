(function (root) {
  'use strict';

  // 配信プラットフォームの avatar-core.js と同じ LPC 母音判定。
  // 1/24 秒ごとに音量で口の開閉を決め、開いたコマの中央 40ms を 20 帯の LPC 包絡で判定する。
  const SHAPE_RATE = 24;
  const LPC_ORDER = 10;
  const THRESHOLD = -42;
  const VOWEL_BANDS = Array.from({ length: 20 }, (_, i) => 250 * Math.pow(16, i / 19));
  const VOWELS = {
    a: [-9.1, -8.9, -8.6, -8.2, -7.7, -6.9, -5.8, -4.3, -2, 1.7, 8.6, 26.9, 13.7, 21.3, 4, -4.8, -9.1, -9.7, -4.8, 13.7],
    i: [1.7, 2.2, 2.7, 3.3, 3.7, 3.5, 2.3, 0.3, -2, -4.2, -6.3, -7.9, -9.1, -9.7, -9.4, -8, -4.9, 1, 12.9, 27.8],
    u: [7.8, 9.3, 11.7, 14.1, 11.7, 8.4, 4.7, 1.3, -1.5, -3.7, -5.3, -6, -5.1, -1.3, 2.4, -8.4, -13.5, -15.1, -12.4, 1],
    e: [-7.7, -7.3, -6.8, -6.1, -5.1, -3.6, -1.3, 2.9, 10.3, 4.2, -2.1, -5.8, -8.1, -9, -8.4, -5.6, 1.2, 24, 11.5, 22.8],
    o: [-8.2, -7.9, -7.4, -6.8, -5.9, -4.6, -2.7, 0.1, 4.9, 17.3, 15.4, 9.9, 18.6, 5.1, -4.8, -9.8, -11.8, -10.5, -4.2, 13.3],
  };
  const VOWEL_LIST = Object.entries(VOWELS);
  const lpcR = new Float64Array(LPC_ORDER + 1);
  const lpcA = new Float64Array(LPC_ORDER + 1);
  const lpcNext = new Float64Array(LPC_ORDER + 1);
  const bandEnv = new Float64Array(VOWEL_BANDS.length);
  let lpcY = new Float64Array(0);
  let bandRate = NaN;
  let bandCos = null;
  let bandSin = null;

  function bandTables(rate) {
    if (rate === bandRate) return;
    bandCos = new Float64Array(VOWEL_BANDS.length * (LPC_ORDER + 1));
    bandSin = new Float64Array(bandCos.length);
    VOWEL_BANDS.forEach((hz, b) => {
      const w = 2 * Math.PI * hz / rate;
      for (let k = 0; k <= LPC_ORDER; k++) {
        bandCos[b * (LPC_ORDER + 1) + k] = Math.cos(w * k);
        bandSin[b * (LPC_ORDER + 1) + k] = Math.sin(w * k);
      }
    });
    bandRate = rate;
  }

  function envelope(segment, sampleRate) {
    const step = Math.max(1, Math.round(sampleRate / 11025));
    const rate = sampleRate / step;
    const n = Math.floor(segment.length / step);
    if (lpcY.length < n) lpcY = new Float64Array(n);
    const y = lpcY;
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let j = 0; j < step; j++) sum += segment[i * step + j];
      y[i] = sum / step;
    }
    for (let i = n - 1; i > 0; i--) y[i] -= 0.63 * y[i - 1];
    for (let i = 0; i < n; i++) y[i] *= 0.54 - 0.46 * Math.cos(2 * Math.PI * i / (n - 1));
    for (let k = 0; k <= LPC_ORDER; k++) {
      let sum = 0;
      for (let i = k; i < n; i++) sum += y[i] * y[i - k];
      lpcR[k] = sum;
    }
    lpcR[0] *= 1.001;
    let a = lpcA;
    let next = lpcNext;
    let error = lpcR[0];
    a.fill(0);
    a[0] = 1;
    for (let i = 1; i <= LPC_ORDER; i++) {
      let acc = lpcR[i];
      for (let j = 1; j < i; j++) acc += a[j] * lpcR[i - j];
      const k = -acc / error;
      next.set(a);
      for (let j = 1; j < i; j++) next[j] = a[j] + k * a[i - j];
      next[i] = k;
      const done = a;
      a = next;
      next = done;
      error *= 1 - k * k;
    }
    bandTables(rate);
    for (let b = 0; b < bandEnv.length; b++) {
      let re = 0;
      let im = 0;
      for (let k = 0; k <= LPC_ORDER; k++) {
        re += a[k] * bandCos[b * (LPC_ORDER + 1) + k];
        im -= a[k] * bandSin[b * (LPC_ORDER + 1) + k];
      }
      bandEnv[b] = -10 * Math.log10(re * re + im * im);
    }
    let sum = 0;
    for (let b = 0; b < bandEnv.length; b++) sum += bandEnv[b];
    const mean = sum / bandEnv.length;
    for (let b = 0; b < bandEnv.length; b++) bandEnv[b] -= mean;
    return bandEnv;
  }

  function vowelOf(segment, sampleRate) {
    const env = envelope(segment, sampleRate);
    let best = 'a';
    let distance = Infinity;
    for (const [vowel, reference] of VOWEL_LIST) {
      let d = 0;
      for (let i = 0; i < env.length; i++) d += (env[i] - reference[i]) ** 2;
      if (d < distance) {
        distance = d;
        best = vowel;
      }
    }
    return best;
  }

  const shut = (shape) => shape === 'closed' || shape === 'half';

  function smoothShapes(shapes) {
    const out = shapes.slice();
    for (let i = 0; i < out.length; i++) {
      if (shut(out[i])) continue;
      const previous = i > 0 ? out[i - 1] : null;
      const next = i + 1 < out.length ? shapes[i + 1] : null;
      if (previous === out[i] || next === out[i]) continue;
      const fill = previous && !shut(previous) ? previous : next && !shut(next) ? next : null;
      if (fill) out[i] = fill;
    }
    return out;
  }

  const MOUTH_DIP = 25;
  const MOUTH_SHUT = 12;
  const MOUTH_VALLEY = 5;
  const MOUTH_PEAK_SPAN = 6;
  const MOUTH_FAINT = 10;
  const MOUTH_LONG = 8;
  const MOUTH_VERY_LONG = 12;
  const MOUTH_LONG_SHUT = 7.5;
  const MOUTH_GAP_SPAN = 3;
  const MOUTH_KEEP = 3;

  function maxOf(values, from, to) {
    let maximum = -Infinity;
    for (let i = from, end = Math.min(to, values.length); i < end; i++) {
      const value = values[i];
      if (value !== value) return NaN;
      if (value > maximum) maximum = value;
      else if (value === 0 && maximum === 0) maximum += value;
    }
    return maximum;
  }

  function closeWideValleys(db, state) {
    const out = state.slice();
    for (let start = 0; start < state.length;) {
      let end = start;
      while (end < state.length && state[end] !== 'closed') end++;
      const need = end - start >= MOUTH_VERY_LONG ? MOUTH_LONG_SHUT : MOUTH_SHUT;
      const valleys = [];
      for (let i = start + MOUTH_KEEP; end - start >= MOUTH_LONG && i < end - MOUTH_KEEP; i++) {
        const left = maxOf(db, i - MOUTH_GAP_SPAN, i);
        const right = maxOf(db, i + 1, i + 1 + MOUTH_GAP_SPAN);
        const depth = Math.min(left, right) - db[i];
        if (db[i] <= db[i - 1] && db[i] <= db[i + 1] && depth >= need) valleys.push({ i, depth });
      }
      const chosen = [];
      for (const valley of valleys.sort((a, b) => b.depth - a.depth)) {
        if (chosen.every((other) => Math.abs(other - valley.i) > MOUTH_KEEP)) chosen.push(valley.i);
      }
      for (const i of chosen) out[i] = 'closed';
      start = end + 1;
    }
    return out;
  }

  function mouthOpenings(db, threshold) {
    const found = closeWideValleys(db, db.map((value, i) => {
      const peak = maxOf(db, Math.max(0, i - MOUTH_PEAK_SPAN), i + MOUTH_PEAK_SPAN + 1);
      const depth = i > 0 && i + 1 < db.length ? Math.min(db[i - 1], db[i + 1]) - value : 0;
      if (value < threshold || value < peak - MOUTH_DIP || depth >= MOUTH_SHUT) return 'closed';
      return depth >= MOUTH_VALLEY ? 'half' : 'open';
    }));
    const isShut = (i) => (found[i] ?? 'closed') === 'closed';
    const state = found.map((shape, i) => (
      shape !== 'closed' && isShut(i - 1) && isShut(i + 1) && db[i] < threshold + MOUTH_FAINT ? 'closed' : shape
    ));
    for (let i = 2; i < state.length; i++) {
      if (state[i] === 'closed' && state[i - 1] === 'open' && state[i - 2] === 'open') state[i - 1] = 'half';
    }
    return state;
  }

  const SMALL_MOUTHS = new Set(['i', 'e', 'u']);

  function settleSmallMouths(shapes) {
    const out = shapes.slice();
    for (let i = 1; i < out.length; i++) {
      if (out[i] === 'half' && SMALL_MOUTHS.has(out[i - 1])) out[i] = out[i - 1];
    }
    return out;
  }

  function stereoSample(left, right) {
    return Math.fround(Math.fround(0 + left / 2) + right / 2);
  }

  function monoEnergy(data, start, end) {
    let sum = 0;
    for (let j = start; j < end; j++) sum += data[j] * data[j];
    return sum;
  }

  function stereoEnergy(left, right, start, end) {
    let sum = 0;
    for (let j = start; j < end; j++) {
      const sample = stereoSample(left[j], right[j]);
      sum += sample * sample;
    }
    return sum;
  }

  function mouthTrack(channels, sampleRate, threshold = THRESHOLD) {
    const channel = channels[0];
    const length = channel?.length || 0;
    const db = [];
    const right = channels.length === 2 && channel instanceof Float32Array && channels[1] instanceof Float32Array
      ? channels[1] : null;
    const mono = !right && channels.length === 1 && channel instanceof Float32Array ? channel : null;
    const mixed = mono || right ? null : (j) => {
      let sample = 0;
      for (let c = 0; c < channels.length; c++) sample = Math.fround(sample + channels[c][j] / channels.length);
      return sample;
    };
    const frame = sampleRate / SHAPE_RATE;
    const span = Math.round(sampleRate * 0.04);
    for (let i = 0; i * frame < length; i++) {
      const start = Math.round(i * frame);
      const end = Math.min(length, Math.round((i + 1) * frame));
      let sum;
      if (right) sum = stereoEnergy(channel, right, start, end);
      else if (mono) sum = monoEnergy(mono, start, end);
      else {
        sum = 0;
        for (let j = start; j < end; j++) {
          const sample = mixed(j);
          sum += sample * sample;
        }
      }
      db.push(end > start && sum > 0 ? 10 * Math.log10(sum / (end - start)) : -Infinity);
    }
    let mixedWindow;
    const shapes = mouthOpenings(db, threshold).map((state, i) => {
      if (state !== 'open') return state;
      const start = Math.max(0, Math.round((i + 0.5) * frame - span / 2));
      const end = Math.min(length, start + span);
      if (mono) {
        const segment = mono.subarray(start, end);
        return segment.length >= span / 2 ? vowelOf(segment, sampleRate) : 'closed';
      }
      const size = end - start;
      if (size < span / 2) return 'closed';
      mixedWindow ??= new Float32Array(Math.min(length, span));
      if (right) {
        for (let j = 0; j < size; j++) mixedWindow[j] = stereoSample(channel[start + j], right[start + j]);
      } else {
        for (let j = 0; j < size; j++) mixedWindow[j] = mixed(start + j);
      }
      return vowelOf(size === mixedWindow.length ? mixedWindow : mixedWindow.subarray(0, size), sampleRate);
    });
    const openings = db.map((value) => 0.58 + 0.47 * Math.max(0, Math.min(1, (value - threshold) / 30)));
    const settled = settleSmallMouths(smoothShapes(shapes));
    return { shapes: settled, openings: smoothOpenings(openings, settled) };
  }

  function smoothOpenings(openings, shapes) {
    return openings.map((value, i) => {
      if (shapes[i] === 'closed') return value;
      let sum = 2 * value;
      let weight = 2;
      if (i >= 1 && shapes[i - 1] !== 'closed') {
        sum += openings[i - 1];
        weight++;
      }
      if (i + 1 < openings.length && shapes[i + 1] !== 'closed') {
        sum += openings[i + 1];
        weight++;
      }
      return sum / weight;
    });
  }

  function mouthShapes(channels, sampleRate, threshold) {
    return mouthTrack(channels, sampleRate, threshold).shapes;
  }

  function shapeAt(shapes, position) {
    if (!(position >= 0)) return 'closed';
    return shapes[Math.floor(position * SHAPE_RATE)] || 'closed';
  }

  function openingAt(openings, position) {
    if (!openings?.length || !(position >= 0)) return 1;
    const f = Math.min(openings.length - 1, Math.max(0, position * SHAPE_RATE - 0.5));
    const i = Math.floor(f);
    const next = openings[Math.min(i + 1, openings.length - 1)];
    return openings[i] + (next - openings[i]) * (f - i);
  }

  const api = {
    SHAPE_RATE,
    vowelOf,
    mouthShapes,
    mouthTrack,
    smoothShapes,
    settleSmallMouths,
    shapeAt,
    openingAt,
  };
  if (typeof module !== 'undefined') module.exports = api;
  else root.RozeLipsync = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
