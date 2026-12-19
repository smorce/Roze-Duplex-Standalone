'use strict';
// 16kHz mono Int16LE に変換して /ws/mic へ送る。AEC はブラウザの getUserMedia を使う。
(function (root) {
  const SR = 16000;
  const FRAME = 4096;

  function micConstraints() {
    return {
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    };
  }

  function downmix(buffer) {
    const channels = buffer.numberOfChannels;
    const length = buffer.length;
    if (channels === 1) return Float32Array.from(buffer.getChannelData(0));
    const out = new Float32Array(length);
    for (let c = 0; c < channels; c++) {
      const data = buffer.getChannelData(c);
      for (let i = 0; i < length; i++) out[i] += data[i] / channels;
    }
    return out;
  }

  function resample(data, inputRate, outputRate = SR) {
    if (inputRate === outputRate) return data;
    const ratio = inputRate / outputRate;
    const length = Math.floor(data.length / ratio);
    const out = new Float32Array(length);
    for (let i = 0; i < length; i++) {
      const position = i * ratio;
      const left = Math.floor(position);
      const right = Math.min(left + 1, data.length - 1);
      const fraction = position - left;
      out[i] = data[left] * (1 - fraction) + data[right] * fraction;
    }
    return out;
  }

  function toInt16(data) {
    const out = new Int16Array(data.length);
    for (let i = 0; i < data.length; i++) {
      const value = Math.max(-1, Math.min(1, data[i]));
      out[i] = value < 0 ? value * 0x8000 : value * 0x7fff;
    }
    return out;
  }

  class MicLink {
    constructor(options = {}) {
      this.onState = options.onState || function () {};
      this.onError = options.onError || function () {};
      this.onAudio = options.onAudio || function () {};
      this.running = false;
      this.stream = null;
      this.ctx = null;
      this.source = null;
      this.node = null;
      this.gain = null;
      this.ws = null;
    }

    async start() {
      if (this.running) return;
      const status = await fetch('/api/duplex/status').then((response) => response.json());
      if (!status.enabled) throw new Error('Full-duplex が無効です');
      if (!status.connected) throw new Error('engine に接続できません。先に start-engine.sh を起動してください');
      if (status.session_sent === false) throw new Error('セッション準備中です。少し待ってから押し直してください');
      this.stream = await navigator.mediaDevices.getUserMedia(micConstraints());
      const Context = window.AudioContext || window.webkitAudioContext;
      this.ctx = new Context({ sampleRate: SR });
      if (this.ctx.state === 'suspended') await this.ctx.resume();
      this.source = this.ctx.createMediaStreamSource(this.stream);
      this.node = this.ctx.createScriptProcessor(FRAME, 1, 1);
      this.node.onaudioprocess = (event) => this.push(event.inputBuffer);
      this.gain = this.ctx.createGain();
      this.gain.gain.value = 0;
      this.source.connect(this.node);
      this.node.connect(this.gain);
      this.gain.connect(this.ctx.destination);
      this.running = true;
      this.open();
      this.onState('on');
    }

    open() {
      const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${scheme}://${location.host}/ws/mic`);
      ws.binaryType = 'arraybuffer';
      ws.onopen = () => {
        this.ws = ws;
        this.onState('linked');
      };
      ws.onclose = () => {
        if (this.ws === ws) this.ws = null;
        if (!this.running) return;
        this.onState('reconnecting');
        setTimeout(() => { if (this.running) this.open(); }, 2000);
      };
      ws.onerror = () => {};
    }

    push(buffer) {
      const mono = downmix(buffer);
      const rate = this.ctx ? this.ctx.sampleRate : SR;
      if (this.running) this.onAudio(mono, rate);
      if (!this.running || !this.ws || this.ws.readyState !== 1) return;
      this.ws.send(toInt16(resample(mono, rate, SR)).buffer);
    }

    stop() {
      this.running = false;
      if (this.ws) {
        try { this.ws.close(); } catch (error) { /* ignore */ }
        this.ws = null;
      }
      if (this.node) this.node.disconnect();
      if (this.source) this.source.disconnect();
      if (this.gain) this.gain.disconnect();
      this.node = this.source = this.gain = null;
      if (this.stream) this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
      if (this.ctx) this.ctx.close();
      this.ctx = null;
      this.onState('off');
    }
  }

  const api = { MicLink, downmix, resample, toInt16, micConstraints, SR, FRAME };
  if (typeof module !== 'undefined') module.exports = api;
  else root.RozeMic = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
