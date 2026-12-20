'use strict';
// マイクとロゼの波形を、同じ時間縮尺のローリング表示にするための計算だけを持つ。
// 画面（app.js）は「今」を右端にして、再生済みの音だけを 1 本ずつ追加する。
(function (root) {
  // USER 側の 1 本は、web/mic.js の 4096 サンプル（16kHz で約 256ms）を 12 分割したもの。
  const FRAME_SAMPLES = 4096;
  const SAMPLE_RATE = 16000;
  const PIECES = 12;
  const BIN_SECONDS = (FRAME_SAMPLES / SAMPLE_RATE) / PIECES;   // 約 21.3ms
  const BINS = 180;                                             // 約 3.84 秒
  const SCALE = 1.35;
  const MIN_AMPLITUDE = 0.008;

  function clamp(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return 0;
    return Math.max(0, Math.min(1, number));
  }

  // 旧 app.js の pushUserAudio / audioPeaks と同じ見た目のスケール。
  function amplitudeOf(peak) {
    return Math.min(1, Math.sqrt(Math.max(0, peak)) * SCALE);
  }

  function slicePeak(data, start, end) {
    let peak = 0;
    const limit = Math.min(end, data.length);
    for (let index = start; index < limit; index++) {
      const value = Math.abs(data[index]);
      if (value > peak) peak = value;
    }
    return amplitudeOf(peak);
  }

  // マイク 1 フレームを、時間が一定の本数へ分ける（16kHz なら 12 本）。
  function framePeaks(data, sampleRate = SAMPLE_RATE, binSeconds = BIN_SECONDS) {
    const length = data?.length || 0;
    if (!length) return [];
    const seconds = length / (sampleRate > 0 ? sampleRate : SAMPLE_RATE);
    const count = Math.max(1, Math.round(seconds / binSeconds));
    const peaks = [];
    for (let bin = 0; bin < count; bin++) {
      const start = Math.floor(bin * length / count);
      const end = Math.max(start + 1, Math.floor((bin + 1) * length / count));
      peaks.push(slicePeak(data, start, end));
    }
    return peaks;
  }

  // 再生位置 [startSeconds, endSeconds) の山。文節 WAV 全体を 180 本へ潰さない。
  function rangePeak(channels, sampleRate, startSeconds, endSeconds) {
    if (!channels?.length || !(sampleRate > 0)) return 0;
    const length = channels[0]?.length || 0;
    if (!length) return 0;
    const start = Math.max(0, Math.floor(startSeconds * sampleRate));
    const end = Math.min(length, Math.max(start + 1, Math.ceil(endSeconds * sampleRate)));
    if (start >= length || end <= start) return 0;
    let peak = 0;
    for (const channel of channels) {
      const limit = Math.min(end, channel.length);
      for (let index = start; index < limit; index++) {
        const value = Math.abs(channel[index]);
        if (value > peak) peak = value;
      }
    }
    return amplitudeOf(peak);
  }

  class RollingWave {
    constructor(bins = BINS, binSeconds = BIN_SECONDS) {
      this.bins = Math.max(1, Math.floor(bins));
      this.binSeconds = binSeconds > 0 ? binSeconds : BIN_SECONDS;
      this.peaks = new Array(this.bins).fill(0);
      this.carry = 0;
    }

    reset() {
      this.peaks.fill(0);
      this.carry = 0;
    }

    push(value) {
      this.peaks.push(clamp(value));
      if (this.peaks.length > this.bins) this.peaks.splice(0, this.peaks.length - this.bins);
    }

    append(values) {
      for (const value of values) this.push(value);
    }

    // 実時間 seconds だけ流す。sampler(tStart, tEnd) は 1 本ぶんの山を返す。
    // sampler を渡さなければ無音（平ら）を流す。戻り値は追加した本数。
    advance(seconds, sampler = null) {
      const delta = Number(seconds);
      if (!Number.isFinite(delta) || delta <= 0) return 0;
      this.carry += delta;
      const count = Math.floor(this.carry / this.binSeconds + 1e-9);
      if (count <= 0) return 0;
      this.carry -= count * this.binSeconds;
      if (this.carry < 0 && this.carry > -1e-9) this.carry = 0;
      // 画面より古い本は押し出されるので、最後の bins 本だけ計算する。
      const first = Math.max(0, count - this.bins);
      for (let index = first; index < count; index++) {
        const start = index * this.binSeconds;
        const value = sampler ? sampler(start, start + this.binSeconds) : 0;
        this.push(value);
      }
      return count;
    }

    nonzero(min = MIN_AMPLITUDE) {
      return this.peaks.filter((value) => value > min).length;
    }
  }

  function windowSeconds(bins = BINS, binSeconds = BIN_SECONDS) {
    return bins * binSeconds;
  }

  function windowText(bins = BINS, binSeconds = BIN_SECONDS) {
    return `直近 ${windowSeconds(bins, binSeconds).toFixed(1)} 秒`;
  }

  // マイクが動いている間は、返答の再生が終わっても無音を流し続ける（波形を止めない）。
  function shouldScroll(micRunning, playing) {
    return Boolean(micRunning || playing);
  }

  const api = {
    BINS,
    BIN_SECONDS,
    BIN_MS: BIN_SECONDS * 1000,
    MIN_AMPLITUDE,
    amplitudeOf,
    framePeaks,
    rangePeak,
    RollingWave,
    windowSeconds,
    windowText,
    shouldScroll,
  };
  if (typeof module !== 'undefined') module.exports = api;
  else root.RozeWave = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
