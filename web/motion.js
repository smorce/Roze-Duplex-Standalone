'use strict';

// 非同期の微細モーション: 呼吸・頭の微動・ツインテールの遅延・瞬き・
// サッカード・マイクロ表情を、口パクとは独立した周期で動かす。
(() => {
  const portrait = document.getElementById('portrait');
  const frame = document.getElementById('roseFrame');
  const eyes = document.getElementById('eyes');
  const twintails = document.getElementById('twintails');
  if (!portrait || !frame || !eyes || !twintails) return;

  const ASPECT = 1485 / 1059; // idle.png
  const eyeUrls = {
    half: '/assets/eyes-half.jpg',
    closed: '/assets/eyes-closed.jpg',
    wide: '/assets/eyes-wide.jpg',
  };
  Object.values(eyeUrls).forEach((url) => { const i = new Image(); i.src = url; });

  function fit() {
    const w = portrait.clientWidth;
    const h = portrait.clientHeight;
    const fw = Math.min(w, h * ASPECT);
    frame.style.width = `${fw}px`;
    frame.style.height = `${fw / ASPECT}px`;
    frame.style.left = `${(w - fw) / 2}px`;
    frame.style.top = `${(h - fw / ASPECT) / 2}px`;
  }
  new ResizeObserver(fit).observe(portrait);
  fit();

  let eyeShift = { x: 0, y: 0 };
  let nodUntil = 0;
  let nodStart = 0;

  function showEyes(kind, ms) {
    eyes.src = eyeUrls[kind];
    eyes.hidden = false;
    if (ms) setTimeout(() => { eyes.hidden = true; }, ms);
  }

  function blink() {
    // サッカード: 瞬きの直前に瞳だけ 1〜3px ずらして戻す。
    eyeShift = { x: (Math.random() * 4 - 2), y: (Math.random() * 2 - 1) };
    setTimeout(() => { eyeShift = { x: 0, y: 0 }; }, 140);
    showEyes('half', 70);
    setTimeout(() => showEyes('closed', 100), 70);
    setTimeout(() => showEyes('half', 70), 170);
    setTimeout(blink, 2800 + Math.random() * 2700);
  }
  setTimeout(blink, 1600);

  function micro() {
    const pick = Math.random();
    if (pick < 0.45) {
      showEyes('half', 420); // 眉を寄せる代わりの半目
    } else if (pick < 0.7) {
      showEyes('wide', 320);
    } else {
      nodStart = performance.now();
      nodUntil = nodStart + 700; // うなずき（縦往復）
    }
    setTimeout(micro, 6000 + Math.random() * 6000);
  }
  setTimeout(micro, 5000);

  function tick(now) {
    const t = now / 1000;
    const breath = 1.006 + 0.006 * Math.sin((t / 4.0) * Math.PI * 2);
    const sway = 0.45 * Math.sin((t / 7.3) * Math.PI * 2);
    const bob = 2.2 * Math.sin((t / 5.1) * Math.PI * 2 + 1.3);
    let nod = 0;
    if (now < nodUntil) {
      nod = 9 * Math.sin(((now - nodStart) / 700) * Math.PI);
    }
    frame.style.transform =
      `translateY(${bob + nod}px) rotate(${sway}deg) scaleY(${breath})`;
    // ツインテールは頭の動きに 0.22 秒遅れて逆位相で揺れる。
    const lag = 0.9 * Math.sin(((t - 0.22) / 7.3) * Math.PI * 2);
    twintails.style.transform = `rotate(${-lag}deg)`;
    eyes.style.transform = `translate(${eyeShift.x}px, ${eyeShift.y}px)`;
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
