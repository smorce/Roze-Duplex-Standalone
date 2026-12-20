const {test}=require('node:test');
const assert=require('node:assert/strict');
const {
 BINS,BIN_SECONDS,MIN_AMPLITUDE,amplitudeOf,framePeaks,rangePeak,RollingWave,shouldScroll,
 windowSeconds,windowText,
}=require('../web/wave-core.js');
const {downmix,resample,toInt16,SR,FRAME}=require('../web/mic.js');

const secondsOfBins=bins=>bins*BIN_SECONDS;
const expectedBins=seconds=>Math.round(seconds/BIN_SECONDS);
const tone=duration=>start=>start>=0&&start<duration?1:0;
const spikeAt=second=>start=>start<=second&&second<start+BIN_SECONDS?1:0;

test('マイク 1 フレーム（約256ms）を、時間が一定の12本へ分ける',()=>{
 const frame=new Float32Array(FRAME).fill(.25);
 const peaks=framePeaks(frame,SR);
 assert.equal(peaks.length,12);
 assert.ok(peaks.every(value=>Math.abs(value-amplitudeOf(.25))<1e-9));
 // 48kHz のフレームでも、同じ時間なら同じ本数になる。
 assert.equal(framePeaks(new Float32Array(FRAME*3).fill(.25),48000).length,12);
 // 無音のフレームは 0。
 assert.ok(framePeaks(new Float32Array(FRAME),SR).every(value=>value===0));
});

test('1本は 21.3ms、180本で約3.84秒（USER と同じ時間縮尺）',()=>{
 assert.equal(BINS,180);
 assert.ok(Math.abs(BIN_SECONDS-.021333333)<1e-8);
 assert.ok(Math.abs(windowSeconds()-3.84)<1e-9);
 assert.equal(windowText(),'直近 3.8 秒');
 // ブラウザのマイクは 16kHz・4096 サンプルで、12 分割がこの 1 本に一致する。
 assert.equal(FRAME,4096);
 assert.equal(SR,16000);
 assert.ok(Math.abs((FRAME/SR)/12-BIN_SECONDS)<1e-12);
});

test('山は再生した区間だけ。未再生の 2 秒を先に描かない',()=>{
 const wave=new RollingWave();
 const source=tone(2.0);
 const played=wave.advance(.5,source);
 assert.ok(played>0);
 assert.equal(wave.nonzero(),played);
 // 右端（今）より先＝未再生の山は 0 のまま。
 assert.ok(wave.peaks.slice(0,BINS-played).every(value=>value===0));
 assert.ok(wave.peaks.slice(-played).every(value=>value>0));
 // 2 秒の音源でも、.5 秒ぶんしか描かれていない。
 assert.ok(wave.nonzero()<BINS);
});

test('1 秒の文節と 2 秒の文節で、山の移動速度が同じ（px/秒）',()=>{
 const short=new RollingWave();
 const long=new RollingWave();
 short.advance(.6,spikeAt(.5));
 long.advance(.6,spikeAt(.5));
 const indexOf=wave=>wave.peaks.findIndex(value=>value>0);
 const first=indexOf(short);
 assert.ok(first>=0);
 assert.equal(indexOf(long),first);
 assert.equal(short.nonzero(),1);
 // もう .2 秒流すと、同じ本数だけ左へ動く。
 const moved=short.advance(.2,()=>0);
 assert.equal(long.advance(.2,()=>0),moved);
 assert.equal(indexOf(short),first-moved);
 assert.equal(indexOf(long),first-moved);
 assert.ok(Math.abs((1/BIN_SECONDS)-46.875)<1e-6);
});

test('2 文節連続でもリセットせず、境目の無音が平らに流れる',()=>{
 const wave=new RollingWave();
 const first=wave.advance(1.0,tone(1.0));
 assert.equal(wave.nonzero(),first);
 // 文節の間（無音）は、波形を入れ替えずに平らな分だけ左へ流す。
 const gapBins=wave.advance(.3);
 assert.equal(wave.nonzero(),first);
 assert.ok(wave.peaks.slice(-gapBins).every(value=>value===0));
 // 最初の文節の山は、消えずに gap の分だけ左へ寄っている。
 assert.ok(wave.peaks.slice(-gapBins-first,-gapBins).every(value=>value>0));
 // 次の文節は同じバッファの右端へ足す（前の山は消えない）。
 const second=wave.advance(.5,tone(1.0));
 assert.ok(wave.nonzero()>first);
 assert.ok(wave.peaks.slice(-second).every(value=>value>0));
 assert.ok(wave.peaks.slice(-(second+gapBins+first),-(second+gapBins)).every(value=>value>0));
 assert.equal(wave.nonzero(),first+second);
});

test('再生終了後も無音が右から伸び、古い山は左へ抜ける',()=>{
 const wave=new RollingWave();
 wave.advance(.5,tone(.5));
 assert.ok(wave.nonzero()>0);
 // 終了後 1 秒: 山は残っているが、右側は平ら。
 wave.advance(1.0);
 assert.ok(wave.nonzero()>0);
 assert.ok(wave.peaks.slice(-expectedBins(1.0)).every(value=>value===0));
 // さらに 3 秒流すと、古い山は窓から抜けて全て 0 になる（静止しない）。
 wave.advance(3.0);
 assert.equal(wave.nonzero(),0);
 assert.ok(wave.peaks.every(value=>value===0));
});

test('波形はマイク稼働中なら再生終了後も流れ続ける',()=>{
 assert.equal(shouldScroll(true,false),true);
 assert.equal(shouldScroll(true,true),true);
 assert.equal(shouldScroll(false,true),true);
 assert.equal(shouldScroll(false,false),false);
});

test('再生位置の範囲から山を取る（全体を 180 本に潰さない）',()=>{
 const channels=[Float32Array.from([0,.5,0,0,0,0,0,0])];
 const rate=8;
 assert.ok(Math.abs(rangePeak(channels,rate,.125,.25)-amplitudeOf(.5))<1e-9);
 assert.equal(rangePeak(channels,rate,0,.125),0);
 assert.equal(rangePeak(channels,rate,.5,.75),0);
 assert.equal(rangePeak([],rate,0,.1),0);
 assert.ok(rangePeak(channels,rate,-1,.25)>0);
 assert.ok(rangePeak(channels,rate,.125,9)>0);
});

test('マイクのフレームを足しても、時間の刻みは変わらない',()=>{
 const wave=new RollingWave();
 // 16kHz の 256ms フレームを 4 回（=約1.02 秒）。
 for(let i=0;i<4;i++)wave.append(framePeaks(new Float32Array(FRAME).fill(.25),SR));
 const filled=wave.nonzero();
 assert.equal(filled,48);
 assert.ok(Math.abs(secondsOfBins(filled)-FRAME*4/SR)<BIN_SECONDS);
 assert.ok(wave.peaks.slice(-filled).every(value=>value>=MIN_AMPLITUDE*.99));
});

test('44100/48000Hz の入力を 16kHz に落としても、フレームは12本',()=>{
 const frame=new Float32Array(FRAME*3).fill(.1);
 const mono=downmix({numberOfChannels:1,length:frame.length,getChannelData:()=>frame});
 const converted=resample(mono,48000,SR);
 assert.equal(toInt16(converted).length,FRAME);
 assert.equal(framePeaks(converted,SR).length,12);
});
