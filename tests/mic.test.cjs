const {test}=require('node:test');
const assert=require('node:assert/strict');
const {MicLink,downmix,resample,toInt16,micConstraints,SR,FRAME}=require('../web/mic.js');

function buffer(channels){
 const data=channels.map(c=>Float32Array.from(c));
 return {numberOfChannels:data.length,length:data[0].length,getChannelData:i=>data[i]};
}

test('モノラルはそのまま、ステレオは全チャンネルの平均にする',()=>{
 assert.deepEqual([...downmix(buffer([[0.5,-0.5]]))],[0.5,-0.5]);
 assert.deepEqual([...downmix(buffer([[0.5,0.5],[0,0]]))],[0.25,0.25]);
});

test('Int16 は範囲内をそのまま、範囲外は丸める',()=>{
 const out=toInt16(Float32Array.from([0,1,-1,2,-2,0.5]));
 assert.equal(out.length,6);
 assert.deepEqual([...out],[0,32767,-32768,32767,-32768,16383]);
 assert.ok(out instanceof Int16Array);
});

test('48kHz から 16kHz へ 1/3 の長さに落とす',()=>{
 const input=Float32Array.from({length:4800},(_,i)=>Math.sin(i/10));
 const out=resample(input,48000,SR);
 assert.equal(out.length,1600);
 assert.ok(Number.isFinite(out[0]));
 // 同じレートなら素通し。
 assert.equal(resample(input,16000,SR).length,input.length);
});

test('マイクは AEC・ノイズ抑制・自動ゲインを有効にし、モノラルを頼む',()=>{
 const audio=micConstraints().audio;
 assert.equal(audio.echoCancellation,true);
 assert.equal(audio.noiseSuppression,true);
 assert.equal(audio.autoGainControl,true);
 assert.equal(audio.channelCount,1);
});

test('フレーム長と送信レートは 16kHz・約256ms',()=>{
 assert.equal(SR,16000);
 assert.equal(FRAME,4096);
 assert.ok(FRAME/SR>0.2&&FRAME/SR<0.3);
});

test('session 未確定のままマイクを開始しない',async()=>{
 const originalFetch=global.fetch;
 global.fetch=async()=>({json:async()=>({enabled:true,connected:true,session_sent:false})});
 try{
  await assert.rejects(new MicLink().start(),/セッション準備中/);
 }finally{
  global.fetch=originalFetch;
 }
});

test('マイク波形用に送信前のモノラル音声を通知する',()=>{
 const received=[];
 const mic=new MicLink({onAudio:(data,rate)=>received.push({data:[...data],rate})});
 mic.running=true;
 mic.ctx={sampleRate:48000};
 mic.push(buffer([[0.25,-0.5],[0.25,0.5]]));
 assert.deepEqual(received,[{data:[0.25,0],rate:48000}]);
});
