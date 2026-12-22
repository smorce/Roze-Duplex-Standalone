const {test}=require('node:test');
const assert=require('node:assert/strict');
const {playClause}=require('../web/playback-core.js');

// 時刻を手で進める AudioContext。予約した音源は、実物と同じく鳴り終わった時点で onended を呼ぶ。
function fakeContext(){
 const context={currentTime:2,destination:{},sources:[],
  createBufferSource(){
   const source={connect(){},disconnect(){source.gone=true;},stop(){source.stopped=true;},
    start(at,offset,length){Object.assign(source,{at,offset,length});}};
   context.sources.push(source);
   return source;
  },
  advance(to){
   context.currentTime=to;
   for(const source of context.sources)
    if(!source.done&&!source.stopped&&source.at+source.length<=to+1e-9){source.done=true;source.onended?.();}
  }};
 return context;
}
function play(duration,pause){
 const context=fakeContext(),log=[];
 const playback=playClause(context,{duration},pause,{
  onVoiceEnded:()=>log.push(['voice',context.currentTime]),onEnded:()=>log.push(['ended',context.currentTime])});
 return {context,log,playback};
}

test('声の終わりは、無音を足さないときの再生の終わりと同じ時刻に知らせる',()=>{
 const plain=play(1,0),padded=play(1.35,.35);
 for(const {context} of [plain,padded])for(const at of [2.5,3,3.2,3.35])context.advance(at);
 assert.deepEqual(plain.log,[['ended',3]]);
 assert.deepEqual(padded.log,[['voice',3],['ended',3.35]]);
});

test('声と無音は切れ目なく続き、音声の全体を鳴らす',()=>{
 const {context}=play(1.35,.35),[voice,pause]=context.sources;
 assert.equal(voice.at,2);
 assert.equal(voice.at+voice.length,pause.at);
 assert.equal(voice.offset+voice.length,pause.offset);
 assert.ok(Math.abs(pause.offset+pause.length-1.35)<1e-9);
 assert.equal(play(1,0).context.sources.length,1);
});

test('止めた後は、予約済みの無音も鳴らず、何も知らせない',()=>{
 const {context,log,playback}=play(1.35,.35);
 context.advance(2.5);
 playback.stop();
 context.advance(4);
 assert.deepEqual(log,[]);
 assert.ok(context.sources.every(source=>source.stopped&&source.gone));
});
