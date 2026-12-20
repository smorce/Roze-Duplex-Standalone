'use strict';

(() => {
  const idleImage = document.getElementById('idle');
  const mouthImage = document.getElementById('mouth');
  const vowelLabel = document.getElementById('vowel');
  const engineDot = document.getElementById('engineDot');
  const engineStatus = document.getElementById('engineStatus');
  const playbackStatus = document.getElementById('playbackStatus');
  const mtpStatus = document.getElementById('mtpStatus');
  const chatElement = document.getElementById('chat');
  const notice = document.getElementById('notice');
  const micButton = document.getElementById('micButton');
  const clearButton = document.getElementById('clearButton');
  const textForm = document.getElementById('textForm');
  const textInput = document.getElementById('textInput');
  const sendButton = document.getElementById('sendButton');
  const canvases = {
    user: document.getElementById('userWave'),
    assistant: document.getElementById('assistantWave'),
  };

  const mouthUrls = {
    closed: '/assets/closed.jpg',
    half: '/assets/closed.jpg',
    a: '/assets/a.jpg',
    i: '/assets/i.jpg',
    u: '/assets/uo.jpg',
    e: '/assets/e.jpg',
    o: '/assets/uo.jpg',
  };
  const vowelNames = { closed: 'ん・無音', half: '半開き', a: 'あ', i: 'い', u: 'う', e: 'え', o: 'お' };
  Object.values(mouthUrls).forEach((url) => { const image = new Image(); image.src = url; });

  const state = {
    ws: null,
    owner: false,
    generation: 0,
    current: null,
    audioContext: null,
    chats: new RozeChat.ChatLog(),
    transcripts: { user: null, assistant: null },
    userWave: new RozeWave.RollingWave(),
    assistantWave: new RozeWave.RollingWave(),
    waveLast: null,
    engineConnected: false,
    mouth: 'closed',
    mouthSeen: [],
    playing: false,
    completed: 0,
    failed: 0,
  };

  function setNotice(text, error = false) {
    notice.textContent = text;
    notice.classList.toggle('error', error);
  }

  function send(message) {
    if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(message));
  }

  function formatTime(timestamp) {
    if (!timestamp) return '--:--';
    return new Date(timestamp).toLocaleTimeString('ja-JP', { hour: '2-digit', minute: '2-digit' });
  }

  // 上下とも「右端が今」で、同じ 1 本＝同じ秒数。未再生の山は描かない。
  function drawWave(role) {
    const canvas = canvases[role];
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const ratio = window.devicePixelRatio || 1;
    const width = Math.round(rect.width * ratio);
    const height = Math.round(rect.height * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const context = canvas.getContext('2d');
    context.clearRect(0, 0, width, height);
    const peaks = role === 'user' ? state.userWave.peaks : state.assistantWave.peaks;
    const color = role === 'user' ? '32, 216, 237' : '240, 211, 79';
    const center = height / 2;
    const step = width / Math.max(1, peaks.length);
    context.lineWidth = Math.max(1, ratio);
    context.strokeStyle = `rgba(${color}, .18)`;
    context.beginPath();
    context.moveTo(0, center);
    context.lineTo(width, center);
    context.stroke();
    for (let index = 0; index < peaks.length; index++) {
      const amplitude = Math.max(0.008, Math.min(1, peaks[index])) * height * 0.43;
      const x = (index + 0.5) * step;
      context.strokeStyle = `rgba(${color}, .9)`;
      context.lineWidth = Math.max(1, step * 0.42);
      context.beginPath();
      context.moveTo(x, center - amplitude);
      context.lineTo(x, center + amplitude);
      context.stroke();
    }
  }

  function renderTranscripts() {
    for (const role of ['user', 'assistant']) {
      const transcript = state.transcripts[role];
      const prefix = role === 'user' ? 'user' : 'assistant';
      document.getElementById(`${prefix}Transcript`).textContent = transcript
        ? RozeChat.displayText(transcript)
        : (role === 'user'
          ? 'マイクまたはテキストで話しかけてください'
          : 'ロゼの返答がここに表示されます');
      document.getElementById(`${prefix}TranscriptTime`).textContent = formatTime(transcript?.at);
    }
    // 文節ごとの現在/総尺はやめ、上下で同じ「表示窓の秒数」を出す。
    const windowText = RozeWave.windowText();
    document.getElementById('userDuration').textContent = windowText;
    document.getElementById('assistantDuration').textContent = windowText;
    drawWave('user');
    drawWave('assistant');
  }

  function pushUserAudio(data, sampleRate) {
    // 1 フレームは約 256ms。同じ時間縮尺の 12 本として右端へ足す。
    state.userWave.append(RozeWave.framePeaks(data, sampleRate));
    renderTranscripts();
  }

  // ロゼの波形は、再生位置までの音だけを実時間で右へ足す。文節が替わっても
  // バッファを入れ替えず、間や終了後は無音（平ら）が右から流れて古い山が左へ抜ける。
  function advanceAssistantWave(now) {
    const ticket = state.current;
    const span = Math.min(0.5, Math.max(0, now - (state.waveLast ?? now)));
    let position = null;
    if (ticket?.channels && state.playing) position = now - ticket.startedAt;
    const from = position === null ? null : position - span;
    state.assistantWave.advance(span, (offset) => {
      if (from === null) return 0;
      const start = from + offset;
      const end = start + RozeWave.BIN_SECONDS;
      if (end <= 0 || start >= ticket.duration) return 0;
      return RozeWave.rangePeak(ticket.channels, ticket.sampleRate,
        Math.max(0, start), Math.min(ticket.duration, end));
    });
  }

  function waveTick() {
    requestAnimationFrame(waveTick);
    const context = state.audioContext;
    if (!context) return;
    const now = context.currentTime;
    if (state.waveLast === null || !RozeWave.shouldScroll(mic.running, state.playing)) {
      // 止まっている間は時計だけ合わせ、再開時に大きな飛びを作らない。
      state.waveLast = now;
      return;
    }
    if (now <= state.waveLast) return;
    advanceAssistantWave(now);
    state.waveLast = now;
    drawWave('assistant');
  }

  function setMouth(shape) {
    const mouth = mouthUrls[shape] ? shape : 'closed';
    if (state.mouth !== mouth) {
      state.mouth = mouth;
      state.mouthSeen.push(mouth);
      mouthImage.src = mouthUrls[mouth];
    }
    vowelLabel.textContent = state.playing ? `口：${vowelNames[mouth]}` : '待機';
  }

  function addChat(message) {
    const stored = state.chats.apply(message);
    if (!stored) return;
    // 遅れて届いた古い文字起こしで、左下の最新表示を巻き戻さない。
    state.transcripts.user = state.chats.latest('user');
    state.transcripts.assistant = state.chats.latest('assistant');
    renderChat();
    renderTranscripts();
  }

  function avatar(role) {
    const element = document.createElement('span');
    if (role === 'assistant') {
      element.className = 'message-avatar avatar-crop';
      const image = document.createElement('img');
      image.src = '/assets/idle.png';
      image.alt = '';
      element.append(image);
    } else {
      element.className = 'message-avatar user-icon';
      element.setAttribute('aria-hidden', 'true');
      element.innerHTML = '<svg viewBox="0 0 24 24"><path d="M12 12a5 5 0 1 0 0-10 5 5 0 0 0 0 10Zm0 2c-5 0-9 3-9 7v1h18v-1c0-4-4-7-9-7Z"/></svg>';
    }
    return element;
  }

  function renderChat() {
    // 並びはターン・返答の番号で決める。行の更新では位置が変わらない。
    const messages = state.chats.all();
    chatElement.replaceChildren();
    for (const message of messages) {
      const row = document.createElement('article');
      row.className = `message ${message.role}`;
      row.dataset.turn = message.turn;
      row.dataset.reply = message.reply;
      const content = document.createElement('div');
      content.className = 'message-content';
      const meta = document.createElement('div');
      meta.className = 'message-meta';
      const role = document.createElement('span');
      role.textContent = message.role === 'assistant'
        ? 'ロゼ' : message.kind === 'correction' ? 'あなた（訂正）' : 'あなた';
      const time = document.createElement('time');
      time.textContent = formatTime(message.at);
      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      bubble.textContent = RozeChat.displayText(message);
      meta.append(role, time);
      content.append(meta, bubble);
      row.append(avatar(message.role), content);
      chatElement.append(row);
    }
    chatElement.scrollTop = chatElement.scrollHeight;
  }

  function clearChat() {
    state.chats.clear();
    state.transcripts = { user: null, assistant: null };
    state.userWave.reset();
    state.assistantWave.reset();
    renderChat();
    renderTranscripts();
  }

  function updatePresence() {
    const online = state.engineConnected;
    engineDot.classList.toggle('connected', online);
    let label = 'idle';
    let className = '';
    if (!online) { label = 'offline'; className = 'offline'; }
    else if (state.playing) { label = 'speaking'; className = 'speaking'; }
    else if (mic.running) { label = 'listening'; className = 'listening'; }
    playbackStatus.textContent = label;
    playbackStatus.className = `state-pill ${className}`.trim();
  }

  async function ensureAudioContext() {
    const Context = window.AudioContext || window.webkitAudioContext;
    state.audioContext ??= new Context();
    if (state.audioContext.state === 'suspended') await state.audioContext.resume();
    return state.audioContext;
  }

  function animate(ticket) {
    if (state.current !== ticket || !state.playing) return;
    const position = state.audioContext.currentTime - ticket.startedAt;
    setMouth(RozeLipsync.shapeAt(ticket.shapes, position));
    ticket.animation = requestAnimationFrame(() => animate(ticket));
  }

  function finish(ticket, kind, error = null) {
    if (state.current !== ticket) return;
    state.current = null;
    state.playing = false;
    if (ticket.animation) cancelAnimationFrame(ticket.animation);
    if (ticket.source) ticket.source.onended = null;
    mouthImage.hidden = true;
    idleImage.hidden = false;
    setMouth('closed');
    if (kind === 'ended') {
      state.completed++;
    } else {
      state.failed++;
      setNotice(error?.message || '音声を再生できませんでした', true);
    }
    updatePresence();
    send({ type: kind, id: ticket.id, generation: ticket.generation, message: error?.message });
  }

  function stopCurrent() {
    const ticket = state.current;
    if (!ticket) return;
    state.current = null;
    state.playing = false;
    if (ticket.animation) cancelAnimationFrame(ticket.animation);
    if (ticket.source) {
      ticket.source.onended = null;
      try { ticket.source.stop(); } catch (error) { /* not started */ }
      ticket.source.disconnect();
    }
    mouthImage.hidden = true;
    idleImage.hidden = false;
    setMouth('closed');
    updatePresence();
  }

  async function play(message) {
    if (state.current) return;
    const ticket = { id: message.id, generation: message.generation, source: null, animation: null };
    state.current = ticket;
    try {
      const context = await ensureAudioContext();
      const response = await fetch(message.url);
      if (!response.ok) throw new Error(`音声取得に失敗しました (${response.status})`);
      const buffer = await context.decodeAudioData(await response.arrayBuffer());
      if (state.current !== ticket || ticket.generation !== state.generation) return;
      const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
      const track = RozeLipsync.mouthTrack(channels, buffer.sampleRate);
      // 波形は再生位置ぶんだけを後から足すので、音源そのものを持っておく。
      ticket.channels = channels;
      ticket.sampleRate = buffer.sampleRate;
      ticket.duration = buffer.duration;
      ticket.shapes = track.shapes;
      ticket.source = context.createBufferSource();
      ticket.source.buffer = buffer;
      ticket.source.connect(context.destination);
      ticket.source.onended = () => finish(ticket, 'ended');
      ticket.startedAt = context.currentTime;
      ticket.source.start();
      state.playing = true;
      mouthImage.hidden = false;
      idleImage.hidden = true;
      updatePresence();
      renderTranscripts();
      send({ type: 'started', id: ticket.id, generation: ticket.generation });
      animate(ticket);
    } catch (error) {
      if (state.current === ticket && ticket.generation === state.generation) finish(ticket, 'failed', error);
    }
  }

  function handle(message) {
    if (message.type === 'hello') {
      state.owner = message.owner;
      state.generation = message.generation;
      if (state.owner) send({ type: 'ready', ready: true });
    } else if (message.type === 'role') {
      state.owner = message.owner;
      state.generation = message.generation;
      if (state.owner) send({ type: 'ready', ready: true });
    } else if (message.type === 'utterance') {
      play(message);
    } else if (message.type === 'clear') {
      state.generation = message.generation;
      stopCurrent();
    } else if (message.type === 'speech_snapshot') {
      state.generation = message.generation;
      if (message.reset_chat) clearChat();
    } else if (message.type === 'duplex_chat') {
      addChat(message);
    } else if (message.type === 'speech_status') {
      if (message.phase === 'failed') setNotice(message.message || '再生エラー', true);
      updatePresence();
    }
  }

  function connect() {
    const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${scheme}://${location.host}/ws`);
    state.ws = ws;
    ws.onopen = () => refreshStatus();
    ws.onmessage = (event) => handle(JSON.parse(event.data));
    ws.onclose = () => {
      if (state.ws !== ws) return;
      state.ws = null;
      state.owner = false;
      state.engineConnected = false;
      stopCurrent();
      engineStatus.textContent = 'サーバー再接続中';
      updatePresence();
      setTimeout(connect, 1500);
    };
  }

  async function refreshStatus() {
    try {
      const response = await fetch('/api/duplex/status', { cache: 'no-store' });
      const status = await response.json();
      state.engineConnected = Boolean(status.connected && status.session_sent !== false);
      engineStatus.textContent = state.engineConnected
        ? 'オンライン' : status.session_pending ? 'セッション準備中' : 'オフライン';
      const ready = status.ready || {};
      mtpStatus.textContent = ready.mtp_enabled
        ? `MTP k=${ready.mtp_k ?? 2}${ready.mtp_active === false ? '・通常' : ''}` : 'MTP 無効';
    } catch (error) {
      state.engineConnected = false;
      engineStatus.textContent = 'サーバー未接続';
    }
    updatePresence();
  }

  const mic = new RozeMic.MicLink({
    onState(value) {
      const labels = { on: '停止', linked: '停止', reconnecting: '再接続中', off: 'マイク' };
      micButton.textContent = labels[value] || 'マイク';
      micButton.classList.toggle('on', value === 'on' || value === 'linked');
      if (value === 'on') {
        state.userWave.reset();
        state.assistantWave.reset();
        state.waveLast = state.audioContext ? state.audioContext.currentTime : null;
      }
      updatePresence();
    },
    onAudio: pushUserAudio,
  });

  micButton.addEventListener('click', async () => {
    if (mic.running) {
      mic.stop();
      return;
    }
    try {
      await ensureAudioContext();
      await mic.start();
      setNotice('マイク入力中です。再生中に話しかけると割り込めます。');
    } catch (error) {
      mic.stop();
      setNotice(error.message, true);
    }
  });

  clearButton.addEventListener('click', async () => {
    try {
      const response = await fetch('/api/clear', { method: 'POST' });
      if (!response.ok) throw new Error(`クリアに失敗しました (${response.status})`);
      setNotice('会話と再生キューをクリアしました。');
    } catch (error) {
      setNotice(error.message, true);
    }
  });

  textForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    const text = textInput.value.trim();
    if (!text) return;
    sendButton.disabled = true;
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(payload.detail || `送信に失敗しました (${response.status})`);
      textInput.value = '';
      state.userWave.reset();
      renderTranscripts();
      setNotice('テキストを送信しました。');
    } catch (error) {
      setNotice(error.message, true);
    } finally {
      sendButton.disabled = false;
      textInput.focus();
    }
  });

  document.addEventListener('pointerdown', () => {
    if (state.audioContext?.state === 'suspended') state.audioContext.resume().catch(() => {});
  });
  window.addEventListener('resize', renderTranscripts);
  setInterval(() => { if (mic.running) renderTranscripts(); }, 500);

  // 自動ゲートから、実再生・表示・口パクの状態を読むための読み取り専用スナップショット。
  window.RozeStandalone = {
    snapshot() {
      return {
        owner: state.owner,
        generation: state.generation,
        playing: state.playing,
        currentId: state.current?.id || null,
        mouth: state.mouth,
        mouthSeen: [...new Set(state.mouthSeen)],
        completed: state.completed,
        failed: state.failed,
        chats: state.chats.all(),
        transcripts: state.transcripts,
        micRunning: mic.running,
        engineConnected: state.engineConnected,
        wave: {
          bins: RozeWave.BINS,
          binMs: RozeWave.BIN_SECONDS * 1000,
          seconds: RozeWave.windowSeconds(),
          userNonZero: state.userWave.nonzero(),
          assistantNonZero: state.assistantWave.nonzero(),
          windowText: RozeWave.windowText(),
        },
      };
    },
  };

  connect();
  refreshStatus();
  renderTranscripts();
  setInterval(refreshStatus, 2000);
  requestAnimationFrame(waveTick);
})();
