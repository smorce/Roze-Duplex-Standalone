const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('fs');
const path=require('path');
const {vowelOf,mouthShapes,smoothShapes,shapeAt,mouthTrack,SHAPE_RATE}=require('../web/lipsync-core.js');

// 16bit PCM の WAV をチャンネルごとの Float32Array にする。
function readWav(file){
 const b=fs.readFileSync(file);let o=12,rate,channels,data;
 while(o<b.length){const id=b.toString('ascii',o,o+4),n=b.readUInt32LE(o+4);if(id==='fmt '){channels=b.readUInt16LE(o+10);rate=b.readUInt32LE(o+12);}if(id==='data')data=b.subarray(o+8,o+8+n);o+=8+n+(n&1);}
 const length=data.length/2/channels;
 const out=Array.from({length:channels},()=>new Float32Array(length));
 for(let i=0;i<length;i++)for(let c=0;c<channels;c++)out[c][i]=data.readInt16LE((i*channels+c)*2)/32768;
 return {channels:out,rate};
}
const fixture=name=>readWav(path.join(__dirname,'fixtures/vowels',name+'.wav'));

test('読み上げの声（Speech.cpp）で伸ばした母音を、その母音と判定する',()=>{
 for(const vowel of ['a','i','u','e','o']){
  const {channels,rate}=fixture(vowel);
  const len=Math.round(rate*.04);
  const got=[];
  for(let start=0;start+len<=channels[0].length;start+=len)got.push(vowelOf(channels[0].subarray(start,start+len),rate));
  const hits=got.filter(v=>v===vowel).length;
  assert.ok(hits/got.length>=.8,`${vowel}: ${got.join('')}`);
 }
});

// 母音 a の録音を、区間ごとに音量(dB)を変えてつなぐ。
function shaped(parts){
 const {channels,rate}=fixture('a'),src=channels[0],out=[];
 for(const [seconds,db] of parts){
  const n=Math.round(rate*seconds),gain=db===null?0:Math.pow(10,db/20);
  for(let i=0;i<n;i++)out.push(src[(out.length)%src.length]*gain);
 }
 return {signal:Float32Array.from(out),rate};
}
const VOWEL=s=>['a','i','u','e','o'].includes(s);
test('口の形は1/24秒ごと。無音は閉じた口、声は母音の口',()=>{
 const {channels,rate}=fixture('a');
 const silence=new Float32Array(Math.round(rate*.25));
 const joined=new Float32Array(silence.length+channels[0].length);
 joined.set(silence);joined.set(channels[0],silence.length);
 const shapes=mouthShapes([joined],rate);
 assert.equal(SHAPE_RATE,24);
 assert.equal(shapes.length,Math.ceil(joined.length/(rate/24)));
 assert.ok(shapes.slice(0,4).every(s=>s==='closed'));
 const voiced=shapes.slice(8,-1).filter(VOWEL);
 assert.ok(voiced.filter(s=>s==='a').length>=voiced.length*.8,shapes.join(','));
});

test('深い谷（前後より12dB以上低い）では、半分の口をはさんでゆっくり閉じる',()=>{
 const {signal,rate}=shaped([[3/24,0],[1/24,-14],[3/24,0]]);
 const shapes=mouthShapes([signal],rate);
 assert.deepEqual(shapes.slice(1,4).map(s=>VOWEL(s)?'o':s),['o','half','closed'],shapes.join(','));
 assert.ok(shapes.slice(4,7).every(s=>s!=='closed'),shapes.join(','));
});

test('話し終わり（無音）の前も、半分の口をはさんで閉じる',()=>{
 const {signal,rate}=shaped([[4/24,0],[4/24,null]]);
 const shapes=mouthShapes([signal],rate);
 assert.deepEqual(shapes.map(s=>VOWEL(s)?'o':s),['o','o','o','half','closed','closed','closed','closed'],shapes.join(','));
});

test('浅い谷（前後より5〜12dB低い）は閉じきらず、半分の口にする',()=>{
 const {signal,rate}=shaped([[2/24,0],[1/24,-6],[2/24,0]]);
 assert.equal(mouthShapes([signal],rate)[2],'half');
});

test('長く伸ばす「あ」は、声の続く間すぼめない',()=>{
 const {signal,rate}=shaped([[1,0]]);
 const shapes=mouthShapes([signal],rate);
 assert.ok(shapes.every(s=>s==='a'),shapes.join(','));
});

test('同じ母音の開き幅は声が弱まると小さくなり、一定音量では安定する',()=>{
 const {mouthTrack,openingAt}=require('../web/lipsync-core.js');
 const rate=48000,signal=new Float32Array(rate);
 for(let i=0;i<rate;i++)signal[i]=Math.sin(2*Math.PI*240*i/rate)*(i<rate/2?.2:.04);
 const {openings}=mouthTrack([signal],rate);
 const loud=openingAt(openings,.25),quiet=openingAt(openings,.75);
 assert.ok(loud-quiet>.15);
 assert.ok(Math.abs(openingAt(openings,.4)-loud)<.001);
 assert.ok(openingAt(openings,.5)<loud&&openingAt(openings,.5)>quiet);
});

test('小さい口の後の半開きだけを抑え、短い母音と無音の境界は保つ',()=>{
 const {settleSmallMouths}=require('../web/lipsync-core.js');
 assert.deepEqual(settleSmallMouths(['e','e','half','closed']),['e','e','e','closed']);
 const shapes=['closed','u','closed','closed','i','i','e','e','u','u'];
 assert.deepEqual(settleSmallMouths(shapes),shapes);
});

test('1コマだけの母音は前の母音で埋める。閉じた口と半分の口は1コマでも残す',()=>{
 assert.deepEqual(smoothShapes(['closed','closed','a','a','o','a','a','closed','a','a']),['closed','closed','a','a','a','a','a','closed','a','a']);
 assert.deepEqual(smoothShapes(['a','a','i','i','closed','closed','u','u']),['a','a','i','i','closed','closed','u','u']);
 assert.deepEqual(smoothShapes(['a','a','half','a','a','half','closed']),['a','a','half','a','a','half','closed']);
 assert.deepEqual(smoothShapes(['half','e','a','a']),['half','a','a','a']);
 // 先頭の1コマは次の形に合わせる
 assert.deepEqual(smoothShapes(['e','a','a']),['a','a','a']);
});

test('再生位置から口の形を引く。範囲外と負の位置は閉じた口',()=>{
 const shapes=['a','i','u'];
 assert.equal(shapeAt(shapes,1/SHAPE_RATE+.001),'i');
 assert.equal(shapeAt(shapes,-.1),'closed');
 assert.equal(shapeAt(shapes,1),'closed');
});

test('文節の末尾に足した無音の間は口を閉じる',()=>{
 const {channels,rate}=fixture('a');
 const voice=channels[0],padded=new Float32Array(voice.length+Math.round(rate*0.35));
 padded.set(voice);
 const {shapes}=mouthTrack([padded],rate);
 assert.ok(shapes.some(shape=>shape!=='closed'));
 const first=Math.ceil(voice.length/rate*SHAPE_RATE)+1;
 assert.ok(shapes.length-first>=5);
 assert.ok(shapes.slice(first).every(shape=>shape==='closed'),shapes.slice(first).join());
});
