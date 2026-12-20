const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const net=require('node:net');
const {spawn}=require('node:child_process');
const crypto=require('node:crypto');
const {chromium}=require('playwright');

const root=path.join(__dirname,'..');
const python=process.env.ROZE_TEST_PYTHON||path.join(root,'.venv-server',process.platform==='win32'?'Scripts/python.exe':'bin/python');

function freePort(){
 return new Promise((resolve,reject)=>{
  const server=net.createServer();server.unref();server.on('error',reject);
  server.listen(0,'127.0.0.1',()=>{const port=server.address().port;server.close(()=>resolve(port));});
 });
}
function sleep(ms){return new Promise(resolve=>setTimeout(resolve,ms));}
async function waitFor(check,timeout=15000){
 const end=Date.now()+timeout;
 while(Date.now()<end){const value=await check();if(value)return value;await sleep(100);}
 throw new Error('timed out');
}
async function stop(child){
 if(!child||child.exitCode!==null)return;
 child.kill('SIGTERM');
 await Promise.race([new Promise(resolve=>child.once('exit',resolve)),sleep(3000)]);
 if(child.exitCode===null)child.kill('SIGKILL');
}

test('疑似マイクから文字起こし・返答・実 WAV 再生・母音口パクまで通る',{timeout:60000},async()=>{
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'roze-standalone-'));
 const ready=path.join(temp,'engine-ready.json');
 const enginePort=await freePort(),serverPort=await freePort();
 const config=fs.readFileSync(path.join(root,'config.toml'),'utf8')
  .replace(/port = 17963/,`port = ${serverPort}`)
  .replace(/engine_port = 17965/,`engine_port = ${enginePort}`);
 const configPath=path.join(temp,'config.toml');fs.writeFileSync(configPath,config);
 let engine,server,browser;
 const errors=[];
 try{
  engine=spawn(python,[path.join(__dirname,'fake_engine.py'),'--port',String(enginePort),'--ready-file',ready,
   '--wav',path.join(__dirname,'fixtures/vowels/a.wav')],{stdio:['ignore','pipe','pipe']});
  await waitFor(()=>fs.existsSync(ready));
  server=spawn(python,[path.join(root,'server.py'),'--config',configPath],{cwd:root,stdio:['ignore','pipe','pipe']});
  let serverLog='';server.stdout.on('data',data=>serverLog+=data);server.stderr.on('data',data=>serverLog+=data);
  const base=`http://127.0.0.1:${serverPort}`;
  await waitFor(async()=>{
   try{const status=await fetch(base+'/api/duplex/status').then(r=>r.json());return status.connected&&status.session_sent;}
   catch{return false;}
  }).catch(error=>{throw new Error(serverLog+'\n'+error.message)});

  const browserArgs=['--autoplay-policy=no-user-gesture-required',
   '--disable-features=LocalNetworkAccessChecks,LocalNetworkAccessForNavigations,LocalNetworkAccessChecksWebSockets',
   '--disable-local-network-access-check'];
  if(process.env.ROZE_CHROME_POLICY){
   const policy=fs.readFileSync(process.env.ROZE_CHROME_POLICY);
   const hash=crypto.createHash('sha256').update(policy).digest('hex');
   browserArgs.push(`--hatch-webgl-allowed-domains-file=${process.env.ROZE_CHROME_POLICY}`,
    `--hatch-webgl-allowed-domains-sha256=${hash}`);
  }
  browser=await chromium.launch({executablePath:process.env.ROZE_CHROME||undefined,headless:true,args:browserArgs,
   env:{...process.env,...(process.env.ROZE_CHROME_CRASHPAD?{BREAKPAD_DUMP_LOCATION:process.env.ROZE_CHROME_CRASHPAD}:{})}});
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  page.on('pageerror',error=>errors.push(error.message));
  await page.goto(base);
  await page.waitForFunction(()=>window.RozeStandalone?.snapshot().owner);
  // 実際のユーザー操作と同じく、クリックで Web Audio を再生可能にする。
  await page.locator('#clearButton').click();

  const mic=new WebSocket(`ws://127.0.0.1:${serverPort}/ws/mic`);
  await new Promise((resolve,reject)=>{mic.onopen=resolve;mic.onerror=reject;});
  const frame=new Int16Array(4096);
  for(let i=0;i<4;i++){mic.send(frame.buffer);await sleep(60);}
  mic.close();

  // 発話検出で「あなた」の行が先に確保され、左下は聞き取り中の表示になる。
  await page.waitForFunction(()=>{
   const snapshot=RozeStandalone.snapshot();
   return snapshot.chats.length>=2&&snapshot.chats.some(row=>row.state==='partial');
  },{},{timeout:15000});
  const orderOf=()=>page.evaluate(()=>[...document.querySelectorAll('#chat .message')]
   .map(row=>`${row.dataset.turn}:${row.dataset.reply}:${row.classList.contains('user')?'user':'assistant'}`));
  const orderBefore=await orderOf();
  assert.deepEqual(orderBefore,['1:1:user','1:1:assistant']);
  assert.equal(await page.locator('#userTranscript').textContent(),'りんごを3個');
  assert.equal(await page.locator('#chat .message.user').count(),1);

  await page.waitForFunction(()=>RozeStandalone.snapshot().playing,{},{timeout:15000});
  await page.waitForFunction(()=>RozeStandalone.snapshot().mouthSeen.includes('a'),{},{timeout:10000});
  fs.mkdirSync(path.join(root,'test-results'),{recursive:true});
  await page.screenshot({path:path.join(root,'test-results/mouth-a.png'),fullPage:true});
  await page.waitForFunction(()=>RozeStandalone.snapshot().completed>=1,{},{timeout:15000});
  // 文字起こしは同じ行の中身だけを更新し、並び（あなた→ロゼ）を動かさない。
  await page.waitForFunction(()=>RozeStandalone.snapshot().chats.some(
   row=>row.role==='user'&&!row.pending&&row.text.includes('りんごを3個')));
  const snapshot=await page.evaluate(()=>RozeStandalone.snapshot());
  assert.equal(snapshot.failed,0);
  assert.equal(snapshot.currentId,null);
  assert.deepEqual(await orderOf(),orderBefore);
  assert.match(await page.locator('#userTranscript').textContent(),/りんごを3個/);
  assert.ok(snapshot.chats.some(row=>row.role==='user'&&row.text.includes('りんごを3個')));
  assert.ok(snapshot.chats.some(row=>row.role==='assistant'&&row.text.includes('3個ですね')));
  assert.ok(snapshot.mouthSeen.includes('a'));
  assert.equal(await page.locator('#mouth').isHidden(),true);
  // ロゼの波形は再生済みの音だけ。0.2 秒の WAV が 180 本を埋めない。
  assert.equal(snapshot.wave.bins,180);
  assert.ok(Math.abs(snapshot.wave.seconds-3.84)<1e-9);
  assert.ok(snapshot.wave.assistantNonZero>0,JSON.stringify(snapshot.wave));
  assert.ok(snapshot.wave.assistantNonZero<30,JSON.stringify(snapshot.wave));
  assert.equal(await page.locator('#userDuration').textContent(),'直近 3.8 秒');
  assert.equal(await page.locator('#assistantDuration').textContent(),'直近 3.8 秒');

  // テキスト入力も同じ会話・TTS・口パク経路へ進む。
  await page.locator('#textInput').fill('テキストでも話しかけます。');
  await page.locator('#sendButton').click();
  await page.waitForFunction(()=>RozeStandalone.snapshot().chats.some(
   row=>row.kind==='text'&&row.text==='テキストでも話しかけます。'));
  await page.waitForFunction(()=>RozeStandalone.snapshot().completed>=2,{},{timeout:15000});
  const textSnapshot=await page.evaluate(()=>RozeStandalone.snapshot());
  assert.ok(textSnapshot.chats.some(row=>row.role==='assistant'&&row.text.includes('テキストで受け取りました')));
  assert.equal(textSnapshot.failed,0);
  assert.equal(await page.locator('#textInput').inputValue(),'');
  assert.equal(await page.locator('#assistantTranscript').textContent(),'テキストで受け取りました。');
  assert.ok(await page.locator('#assistantWave').evaluate(canvas=>canvas.width>0));

  const sizes=await page.evaluate(()=>({left:document.querySelector('.portrait').getBoundingClientRect().width,
   right:document.querySelector('.sidebar').getBoundingClientRect().width,
   idle:[idle.naturalWidth,idle.naturalHeight],mouth:[mouth.naturalWidth,mouth.naturalHeight]}));
  assert.ok(Math.abs(sizes.left/sizes.right-2)<.02,JSON.stringify(sizes));
  assert.deepEqual(sizes.idle,[1485,1059]);
  assert.deepEqual(sizes.mouth,[1184,844]);
  assert.deepEqual(errors,[]);
  fs.mkdirSync(path.join(root,'test-results'),{recursive:true});
  await page.screenshot({path:path.join(root,'test-results/standalone.png'),fullPage:true});
  console.log(JSON.stringify({base,snapshot:textSnapshot,sizes},null,2));
 }finally{
  if(browser)await browser.close();
  await stop(server);await stop(engine);
  fs.rmSync(temp,{recursive:true,force:true});
 }
});
