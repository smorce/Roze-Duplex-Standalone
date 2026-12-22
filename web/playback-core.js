'use strict';
// 文節の再生。声と、末尾に足した無音を続けて鳴らし、それぞれの終わりを実再生から知らせる。
(function (root) {
  // 声の終わりは、無音を足さないときの再生の終わり（source の onended）と同じ仕組みで分かる。
  // 時間を計って推定しないので、通知の遅れや再生の開始待ちがあってもずれない。
  function playClause(context, buffer, pause, { onVoiceEnded, onEnded }) {
    const voice = pause > 0 ? Math.max(0, buffer.duration - pause) : buffer.duration;
    const sources = [];
    function add(at, offset, length, ended) {
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      source.onended = ended;
      source.start(at, offset, length);
      sources.push(source);
    }
    const startedAt = context.currentTime;
    if (voice < buffer.duration) {
      add(startedAt, 0, voice, onVoiceEnded);
      add(startedAt + voice, voice, buffer.duration - voice, onEnded);
    } else {
      add(startedAt, 0, voice, onEnded);
    }
    return {
      startedAt,
      stop() {
        for (const source of sources) {
          source.onended = null;
          try { source.stop(); } catch (error) { /* already stopped */ }
          source.disconnect();
        }
      },
    };
  }

  const api = { playClause };
  if (typeof module !== 'undefined') module.exports = api;
  else root.RozePlayback = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
