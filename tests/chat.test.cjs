const {test}=require('node:test');
const assert=require('node:assert/strict');
const {ChatLog,cleanText,displayText,UNHEARD,LISTENING,CORRECTING}=require('../web/chat-core.js');

const rowsOf=log=>log.all().map(row=>`${row.role}:${row.turn}:${row.reply}:${row.kind}`);

test('発話検出で確保した「あなた」の行に、文字起こしが同じ位置のまま入る',()=>{
 const log=new ChatLog();
 // ATD が発話を検出した時点（返答より先）。中身は空でよい。
 log.apply({role:'user',text:'',turn:1,reply:1,kind:'turn',id:'turn-1',state:'listening'});
 assert.deepEqual(rowsOf(log),['user:1:1:turn']);
 const pending=log.latest('user');
 assert.equal(pending.pending,true);
 assert.equal(displayText(pending),LISTENING);
 // 返答の文節が先に届いても、その下に並ぶ（あなた→ロゼ）。
 log.apply({role:'assistant',text:'3個ですね。',turn:1,reply:1,kind:'reply'});
 assert.deepEqual(rowsOf(log),['user:1:1:turn','assistant:1:1:reply']);
 const before=log.all();
 // 約2秒後に文字起こしが届く。行は増えず、同じオブジェクトの中身だけが変わる。
 log.apply({role:'user',text:'りんごを3個お願いします。',turn:1,reply:1,kind:'turn',id:'turn-1',state:'done'});
 const after=log.all();
 assert.deepEqual(rowsOf(log),['user:1:1:turn','assistant:1:1:reply']);
 assert.equal(after[0],before[0]);
 assert.equal(after[0].text,'りんごを3個お願いします。');
 assert.equal(after[0].pending,false);
 assert.equal(after[0].at,before[0].at);
 assert.equal(displayText(after[0]),'りんごを3個お願いします。');
});

test('文字起こしが空でも行を消さず、「聞き取れませんでした」で閉じる',()=>{
 const log=new ChatLog();
 log.apply({role:'user',text:'',turn:1,reply:1,kind:'turn',id:'turn-1',state:'listening'});
 log.apply({role:'user',text:'   ',turn:1,reply:1,kind:'turn',id:'turn-1',state:'done'});
 const row=log.latest('user');
 assert.equal(row.pending,false);
 assert.equal(row.text,UNHEARD);
 assert.equal(displayText(row),UNHEARD);
 assert.equal(log.all().length,1);
});

test('訂正も検出時点で行を確保し、元の発話・返答の後ろに固定される',()=>{
 const log=new ChatLog();
 log.apply({role:'user',text:'',turn:1,reply:1,kind:'turn',id:'turn-1',state:'listening'});
 log.apply({role:'assistant',text:'3個ですね。',turn:1,reply:1,kind:'reply'});
 log.apply({role:'user',text:'',turn:1,reply:2,kind:'correction',id:'correction-2',state:'correcting'});
 assert.equal(displayText(log.latest('user')),CORRECTING);
 log.apply({role:'assistant',text:'5個に変えるわね。',turn:1,reply:2,kind:'reply'});
 assert.deepEqual(rowsOf(log),[
  'user:1:1:turn','assistant:1:1:reply','user:1:2:correction','assistant:1:2:reply']);
 const order=rowsOf(log);
 log.apply({role:'user',text:'ごめん、五個で。',turn:1,reply:2,kind:'correction',id:'correction-2',state:'done'});
 assert.deepEqual(rowsOf(log),order);
 assert.equal(log.latest('user').text,'ごめん、五個で。');
});

test('遅れて届いた古い文字起こしは、左下の最新表示を巻き戻さない',()=>{
 const log=new ChatLog();
 log.apply({role:'user',text:'',turn:1,reply:1,kind:'turn',id:'turn-1',state:'listening'});
 log.apply({role:'assistant',text:'一つ目の返答。',turn:1,reply:1,kind:'reply'});
 log.apply({role:'user',text:'',turn:2,reply:2,kind:'turn',id:'turn-2',state:'listening'});
 log.apply({role:'user',text:'一つ目の文字起こし。',turn:1,reply:1,kind:'turn',id:'turn-1',state:'done'});
 assert.equal(log.latest('user').turn,2);
 assert.equal(displayText(log.latest('user')),LISTENING);
});

test('同じ返答の文節は 1 行に足し、身ぶりタグは表示しない',()=>{
 const log=new ChatLog();
 log.apply({role:'assistant',text:'[smile]こんにちは。',turn:2,reply:3,kind:'reply'});
 log.apply({role:'assistant',text:'今日も元気？',turn:2,reply:3,kind:'reply'});
 assert.equal(log.all().length,1);
 assert.equal(log.all()[0].text,'こんにちは。今日も元気？');
 assert.equal(cleanText('[deny]違うわよ。[alt_smile]そう'),'違うわよ。そう');
});

test('中身も状態も無いメッセージは行を作らない',()=>{
 const log=new ChatLog();
 assert.equal(log.apply({role:'user',text:'',turn:1,reply:1,kind:'turn'}),null);
 assert.equal(log.apply({role:'system',text:'x',turn:1,reply:1}),null);
 assert.equal(log.all().length,0);
});

test('発話中は途中経過（partial）を同じ行に上書きし、確定で置き換える',()=>{
 const log=new ChatLog();
 log.apply({role:'user',text:'',turn:1,reply:1,kind:'turn',id:'turn-1',state:'listening'});
 const pending=log.latest('user');
 assert.equal(displayText(pending),LISTENING);
 // speech.cpp の delta が届くたびに、同じ行の本文だけが伸びる（行は増えない）。
 log.apply({role:'user',text:'りんごを',turn:1,reply:1,kind:'turn',id:'turn-1',state:'partial'});
 assert.equal(log.all().length,1);
 assert.equal(log.latest('user'),pending);
 assert.equal(displayText(log.latest('user')),'りんごを');
 assert.equal(log.latest('user').pending,false);
 log.apply({role:'user',text:'りんごを3個',turn:1,reply:1,kind:'turn',id:'turn-1',state:'partial'});
 assert.equal(displayText(log.latest('user')),'りんごを3個');
 // 確定は同じ行を done で置き換える。並びも位置も変わらない。
 const before=log.all()[0];
 log.apply({role:'user',text:'りんごを3個お願いします。',turn:1,reply:1,kind:'turn',id:'turn-1',state:'done'});
 assert.equal(log.all().length,1);
 assert.equal(log.all()[0],before);
 assert.equal(displayText(log.all()[0]),'りんごを3個お願いします。');
 assert.equal(log.all()[0].state,'done');
});
