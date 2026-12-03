// Run from scripts/frontend_smoke.py against its isolated loopback origin.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {existsSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const [base, profile, expected] = process.argv.slice(2);
const browser = process.env.BROWSER_BINARY || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const proc = spawn(browser, ['--headless=new','--disable-gpu','--no-first-run',
  '--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],
  {windowsHide:true,stdio:'ignore'});
let socket;
try {
  const portFile = join(profile,'DevToolsActivePort');
  for (let i=0;i<300 && !existsSync(portFile);i++) await sleep(100);
  const port = readFileSync(portFile,'utf8').split(/\r?\n/)[0];
  const tabs = await (await fetch('http://127.0.0.1:'+port+'/json/list')).json();
  socket = new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);
  await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
  const pending = new Map();
  let sequence=0;
  socket.onmessage=({data})=>{
    const reply=JSON.parse(data);
    const receiver=pending.get(reply.id);
    if (receiver) {pending.delete(reply.id);reply.error?receiver.reject(Error(reply.error.message)):receiver.resolve(reply.result);}
  };
  function command(method,params={}) {
    const id=++sequence;
    return new Promise((resolve,reject)=>{pending.set(id,{resolve,reject});socket.send(JSON.stringify({id,method,params}));});
  }
  async function evaluate(expression) {
    const reply=await command('Runtime.evaluate',{expression,returnByValue:true});
    if(reply.exceptionDetails) throw Error(reply.exceptionDetails.text);
    return reply.result.value;
  }
  async function until(expression) {
    for(let i=0;i<1200;i++) {if(await evaluate(expression))return;await sleep(100);}
    throw Error('Timed out waiting for '+expression);
  }
  await command('Page.navigate',{url:base});
  await until("document.querySelector('.waffle')?.children.length === 256");
  for(const [id,match] of [['performance','95% interval'],['comparison','HOG + Random Forest'],
    ['about','reproducible imaging study'],['methodology','One patient, one partition'],
    ['limitations','False positives and missed findings'],['gallery','Sample review is pending']]) {
    await evaluate("document.querySelector('nav a[href=\"#"+id+"\"]').click()");
    await until('document.querySelector("main")?.innerText.includes('+JSON.stringify(match)+')');
  }
  await command('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});
  await evaluate("document.querySelector('button.menu').click()");
  await until("document.querySelector('button.menu').getAttribute('aria-expanded') === 'true'");
  await evaluate("document.querySelector('nav a[href=\"#prediction\"]').click()");
  await until("document.querySelector('main').innerText.includes('Sample review is pending')");
  assert.ok(await evaluate('document.documentElement.scrollWidth <= innerWidth'));
  // Harness installs its private fixture only after checking the empty catalog.
  console.log('EMPTY_CATALOG_VERIFIED');
  await new Promise(resolve=>process.stdin.once('data',resolve));
  await command('Page.navigate',{url:base+'#gallery'});
  await until("Boolean(document.querySelector('a[href=\"#prediction/private-fixture\"]'))");
  await evaluate("document.querySelector('a[href=\"#prediction/private-fixture\"]').click()");
  await until("document.querySelector('#sample')?.value === 'private-fixture'");
  await evaluate("document.querySelector('button.btn-primary').click()");
  await until("document.querySelector('[aria-label=\"Educational research report\"]')?.innerText.includes('vgg-search-v1')");
  await until("Array.from(document.querySelectorAll('.panels figure img')).filter(im=>im.complete && im.naturalWidth===224).length===3");
  assert.ok(await evaluate("document.querySelector('.facts dd').textContent === "+JSON.stringify(Number(expected).toFixed(4))));
  assert.ok(await evaluate('document.documentElement.scrollWidth <= innerWidth'));
  console.log('Eight views, mobile menu, empty catalog, real prediction and rendered Grad-CAM verified.');
} finally {
  socket?.close();
  proc.kill();
  process.stdin.pause();
}

