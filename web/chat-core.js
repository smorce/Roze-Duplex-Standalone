'use strict';
// チャット欄の並びを、届いた順ではなく「ターン・返答」の番号で固定する。
// ユーザーの吹き出しは発話の検出時点で空のまま確保し、文字起こしが届いたら
// 同じ行（同じ id）の中身だけを差し替える。後から挿入しないので、吹き出しは跳ばない。
(function (root) {
  const TAG = /\[[a-z_]{1,20}\]/g;
  const UNHEARD = '（聞き取れませんでした）';
  const LISTENING = '聞き取り中…';
  const CORRECTING = '聞き取り中（訂正）…';
  const PENDING_STATES = new Set(['listening', 'correcting']);

  function cleanText(text) {
    return String(text || '').replace(TAG, '').trim();
  }

  function isPending(state) {
    return PENDING_STATES.has(state);
  }

  // 吹き出しに出す文字。確保だけした行は、まだ中身が無くても状態を出す。
  function displayText(row) {
    if (!row) return '';
    if (row.pending) return row.state === 'correcting' ? CORRECTING : LISTENING;
    return row.text || UNHEARD;
  }

  class ChatLog {
    constructor() {
      this.rows = new Map();
      this.seq = 0;
    }

    clear() {
      this.rows.clear();
      this.seq = 0;
    }

    key(message) {
      if (message.id) return `id:${message.id}`;
      return `${message.role}:${message.turn}:${message.reply}:${message.kind || ''}`;
    }

    // 1 行を足すか、同じ行を更新する。返した行は位置（order）を変えない。
    apply(message) {
      if (!message || !['user', 'assistant'].includes(message.role)) return null;
      const text = cleanText(message.text);
      const state = String(message.state || '');
      const pending = isPending(state);
      const key = this.key(message);
      const previous = this.rows.get(key);
      if (previous) {
        if (message.role === 'assistant') {
          if (text) previous.text += text;
        } else if (text) {
          previous.text = text;
        }
        if (state) {
          previous.state = state;
          previous.pending = pending;
          if (!pending && !previous.text) previous.text = UNHEARD;
        }
        return previous;
      }
      if (!text && !pending) return null;
      const row = {
        role: message.role,
        text: text || (pending ? '' : UNHEARD),
        turn: Number(message.turn) || 0,
        reply: Number(message.reply) || 0,
        kind: message.kind || '',
        id: message.id || '',
        state,
        pending,
        at: Date.now(),
        order: this.seq++,
      };
      this.rows.set(key, row);
      return row;
    }

    all() {
      return [...this.rows.values()].sort((a, b) => (
        a.turn - b.turn || a.reply - b.reply ||
        (a.role === b.role ? 0 : a.role === 'user' ? -1 : 1) ||
        a.order - b.order
      ));
    }

    // 左下の欄に出す「その役の最新」。遅れて届いた古い文字起こしで上書きしない。
    latest(role) {
      let found = null;
      for (const row of this.all()) if (row.role === role) found = row;
      return found;
    }
  }

  const api = { ChatLog, cleanText, displayText, isPending, UNHEARD, LISTENING, CORRECTING };
  if (typeof module !== 'undefined') module.exports = api;
  else root.RozeChat = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
