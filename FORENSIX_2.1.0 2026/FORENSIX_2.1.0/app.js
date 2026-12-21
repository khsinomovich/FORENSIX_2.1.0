'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const anatomy = ['Нижняя часть завитка','Нижняя ветвь противозавитка','Ладьевидный желобок','Средняя часть завитка','Средняя ветвь противозавитка','Верхняя ветвь противозавитка','Верхняя часть завитка','Дарвинов бугорок','Трёхсторонняя ямка','Начальная часть завитка','Полость ушной раковины','Козелок','Противокозелок','Мочка'];
const N = anatomy.length, MODEL = 'models/forensix_pose.onnx', LETTERS = 'AB';
const pages = {dashboard:['▦','Обзор'],analysis:['▣','Анализ изображений'],morph:['∠','Морфометрия'],archive:['▱','Архив исследований'],reports:['▤','Отчёты'],settings:['⚙','Настройки']};
const blank = () => ({img:null,src:'',name:'',side:'Не указано',demo:false,pts:Array(N).fill(null),zoom:1,rot:0,pan:{x:0,y:0},gray:false,scale:null,free:[],pending:[],ai:null,aiOriginal:null,score:null});
let images=[blank(),blank()], measures=[], sessions=[], logs=[], active=0, selected=[0,0], mode='point', showAI=true, aiSelected=[0,0], aiTarget=[0,0], currentPage='analysis', comparisonSelected=-1;
let opts={labels:true,size:5};
try { Object.assign(opts,JSON.parse(localStorage.getItem('fx-settings'))); } catch {}
const views=[], fmt=(n,d=1)=>Number(n).toLocaleString(loc(),{maximumFractionDigits:d}), dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
let lastMessage='',lastModel='Модель загружается при запуске анализа.';
const say=t=>{lastMessage=t;$('#msg').textContent=trMessage(t);};
const ask=t=>confirm(trMessage(t));
const log=t=>{logs.unshift({time:new Date().toLocaleTimeString(loc()),message:t});renderDash();};
const table=(head,rows)=>'<table><thead><tr>'+head.map(h=>'<th>'+tr(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function go(id){currentPage=id;
  document.querySelectorAll('main>section').forEach(s=>s.classList.toggle('active',s.id===id));
  document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b.dataset.id===id));
  $('#title').textContent=$('#crumb').textContent=tr(pages[id][1]); say('');
  if(id==='analysis') refresh();
  if(id==='morph'){renderTable();renderComparison();}
  if(id==='reports') renderReport();
  if(id==='dashboard') renderDash();
  if(id==='archive') renderSessions();
}
function newExam(){
  if(images.some(s=>s.img)&&!ask('Начать заново? Текущее исследование будет заменено.'))return;
  images=[blank(),blank()];measures=[];selected=[0,0];aiSelected=[0,0];aiTarget=[0,0];active=0;
  ['caseId','researcher','notes'].forEach(id=>$('#'+id).value='');
  modelState('Модель загружается при запуске анализа.');setMode('point');go('analysis');log('Начато новое исследование');
}
function setMode(m){mode=m;if(m==='correct'){showAI=true;$('#toggleAI').textContent=tr('Скрыть подсказки');}images.forEach(s=>s.pending=[]);document.querySelectorAll('[data-mode]').forEach(b=>b.classList.toggle('active',b.dataset.mode===mode));refresh();}
function setActive(i){if(i!==active){images[active].pending=[];active=i;}refresh();}
function instruction(){
  const count=images[active].pending.length, need=mode==='angle'?3:2;
  const tips={point:'Выберите анатомический элемент справа, затем щёлкните по снимку.',dist:'Щёлкните по двум концам отрезка.',angle:'Отметьте три точки; вторая — вершина угла.',scale:'Введите известную длину эталона и отметьте два его конца на снимке.',pan:'Перетащите изображение мышью или пальцем.',correct:'Выберите номер ИИ и переместите точку или щёлкните в правильном месте.'};
  $('#instruction').innerHTML='<b>'+tr('Объект')+' '+LETTERS[active]+':</b> '+tr(tips[mode])+(count?' <b>'+tr('Осталось точек:')+' '+(need-count)+'</b>':'');
  $('#cancelPending').hidden=!count;$('#scaleControls').hidden=mode!=='scale';
}
/* ONNX inference: YOLOv8n-Pose, output [1, 47, 8400] = box(4) + ear score(1) + 14 x (x, y, confidence) */
const SIZE = 640, ANCHORS = 8400, MIN_SCORE = 0.25, LOW_CONF = 0.5;
let sessionPromise = null, busy = false;
const modelState = t => {lastModel=t;document.querySelectorAll('.model-state').forEach(e => e.textContent = trMessage(t));};

function loadModel() {
  if (!sessionPromise) {
    modelState('Модель загружается…');
    sessionPromise = (async () => {
      if (!window.ort) await loadRuntime();
      ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
      ort.env.wasm.numThreads = 1; // Live Server has no cross-origin isolation
      const session = await ort.InferenceSession.create(MODEL, {executionProviders:['wasm']});
      modelState('Модель готова (WASM).');
      return session;
    })().catch(err => {
      sessionPromise = null; // allows a retry
      modelState('Ошибка загрузки модели: ' + err.message);
      throw err;
    });
  }
  return sessionPromise;
}

/* Letterbox to 640x640 (gray 114 padding), RGB, 0..1, NCHW */
function preprocess(img) {
  const scale = Math.min(SIZE / img.width, SIZE / img.height);
  const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
  const padX = Math.round((SIZE - w) / 2 - 0.1), padY = Math.round((SIZE - h) / 2 - 0.1);
  const c = document.createElement('canvas');
  c.width = c.height = SIZE;
  const ctx = c.getContext('2d', {willReadFrequently:true});
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, padX, padY, w, h);
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data, area = SIZE * SIZE;
  const input = new Float32Array(3 * area);
  for (let i = 0; i < area; i++)
    for (let ch = 0; ch < 3; ch++) input[ch * area + i] = rgba[i * 4 + ch] / 255;
  return {input, sx:w / img.width, sy:h / img.height, padX, padY};
}

/* Takes the highest-scoring ear; with one object needed, NMS is unnecessary */
function decode(data, dims, t, width, height) {
  if (dims.join() !== [1, 5 + N * 3, ANCHORS].join()) throw new Error('Неожиданная форма выхода: [' + dims + '].');
  const at = (ch, i) => data[ch * ANCHORS + i];
  let best = 0;
  for (let i = 1; i < ANCHORS; i++) if (at(4, i) > at(4, best)) best = i;
  const score = at(4, best);
  if (!(score >= MIN_SCORE)) return null;
  if (score > 1) throw new Error('Оценки вне диапазона 0–1, проверьте экспорт модели.');
  const clamp = (v, max) => Math.min(max, Math.max(0, v));
  const pts = Array.from({length:N}, (_, k) => ({
    x: clamp((at(5 + k*3, best) - t.padX) / t.sx, width),
    y: clamp((at(6 + k*3, best) - t.padY) / t.sy, height),
    conf: at(7 + k*3, best)
  }));
  return {score, pts};
}

function loadRuntime(){
  return new Promise((resolve,reject)=>{
    const script=document.createElement('script');script.src='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js';
    const timeout=setTimeout(()=>{script.remove();reject(new Error('Не удалось загрузить библиотеку ONNX Runtime Web.'));},15000);
    script.onload=()=>{clearTimeout(timeout);window.ort?resolve():reject(new Error('Библиотека недоступна.'));};
    script.onerror=()=>{clearTimeout(timeout);script.remove();reject(new Error('Нет доступа к ONNX Runtime Web. Ручной режим доступен.'));};document.head.append(script);
  });
}
async function analyze(){
  if(busy)return;
  if(images.some(s=>s.ai?.some(p=>p?.edited))&&!ask('Повторный анализ заменит исправленные подсказки ИИ. Ручные метки сохранятся. Продолжить?'))return;
  const targets=images.map((s,i)=>({s,i})).filter(o=>o.s.img&&!o.s.demo);
  if(!targets.length)return say('Для нейросетевой проверки загрузите реальную фотографию. Учебные схемы предназначены для ручной разметки.');
  busy=true;$('#run').disabled=true;$('#run').textContent=tr('Анализ…');say('');const notes=[];
  try{
    const session=await loadModel();
    for(const {s,i} of targets){
      modelState('Обрабатывается изображение '+LETTERS[i]+'…');
      const t=preprocess(s.img),out=await session.run({[session.inputNames[0]]:new ort.Tensor('float32',t.input,[1,3,SIZE,SIZE])});
      const tensor=out[session.outputNames[0]],found=decode(tensor.data,tensor.dims,t,s.img.width,s.img.height);
      if(images[i]!==s)continue;
      s.ai=found?found.pts:null;s.aiOriginal=found?clone(found.pts):null;s.score=found?found.score:null;
      notes.push('Объект '+LETTERS[i]+': '+(found?'подсказки сформированы, оценка '+Number(found.score.toFixed(2))+'.':'ухо не обнаружено.'));
    }
    showAI=true;$('#toggleAI').textContent=tr('Скрыть подсказки');modelState(notes.join(' '));log('Нейросетевая подсказка');
  }catch(err){modelState('Анализ не выполнен.');say('Ошибка ИИ: '+err.message+' Ручная разметка остаётся доступной.');}
  finally{busy=false;$('#run').disabled=false;$('#run').textContent=tr('Запустить анализ');refresh();}
}
function matrix(s,c,original=false){
  if(original)return new DOMMatrix().scale(c.width/s.img.width,c.height/s.img.height);
  const turned=s.rot%180!==0,fit=Math.min(c.width/(turned?s.img.height:s.img.width),c.height/(turned?s.img.width:s.img.height))*.96;
  return new DOMMatrix().translate(c.width/2+s.pan.x,c.height/2+s.pan.y).rotate(s.rot).scale(fit*s.zoom).translate(-s.img.width/2,-s.img.height/2);
}
function drawOverlay(ctx,m,points,color,dashed=false,marker=''){
  if(!points.length)return;const q=points.map(p=>m.transformPoint(p));
  ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;ctx.setLineDash(dashed?[5,4]:[]);ctx.beginPath();q.forEach((p,i)=>i?ctx.lineTo(p.x,p.y):ctx.moveTo(p.x,p.y));ctx.stroke();ctx.setLineDash([]);
  q.forEach(p=>{ctx.beginPath();ctx.arc(p.x,p.y,3.5,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#173545';ctx.lineWidth=1;ctx.stroke()});
  if(marker){const p=q[Math.floor(q.length/2)]; label(ctx,marker,p.x+8,p.y+14,color,11);}
}
function label(ctx,t,x,y,color,size=12){
  ctx.font='700 '+size+'px system-ui';const w=ctx.measureText(t).width;
  ctx.fillStyle='#102335e8';ctx.fillRect(x-3,y-size,w+7,size+5);ctx.fillStyle=color;ctx.fillText(t,x,y);
}
function paint(ctx,s,m,k=1,report=false){
  ctx.setTransform(m);ctx.filter=!report&&s.gray?'grayscale(1) contrast(1.35)':'none';ctx.drawImage(s.img,0,0);ctx.filter='none';ctx.setTransform(1,0,0,1,0,0);
  if(s.scale)drawOverlay(ctx,m,s.scale.points,'#ffd166',true,tr('Эталон')+' '+fmt(s.scale.mm,3)+' '+tr('мм'));
  s.free.forEach((f,i)=>drawOverlay(ctx,m,f.points,f.type==='angle'?'#f5aeff':'#74ddfe',false,'M'+(i+1)));
  const captionPoint=(p,i,ai)=>{const q=m.transformPoint(p),color=ai?(p.edited?'#ff9f5f':'#ffd166'):'#28e7cf';
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(q.x,q.y,opts.size*k,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#102335';ctx.lineWidth=1.5*k;ctx.stroke();
    if(ai&&mode==='correct'&&s===images[active]&&i===aiSelected[active]){ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(q.x,q.y,opts.size*k+5,0,Math.PI*2);ctx.stroke();}
    if(opts.labels||report)label(ctx,(ai?'AI ':'')+(i+1),q.x+8*k,q.y-5*k,color,12*k);
  };
  if(!report&&showAI&&s.ai&&mode!=='correct')s.ai.forEach((p,i)=>p&&captionPoint(p,i,true));
  s.pts.forEach((p,i)=>p&&captionPoint(p,i,false));
  if(!report&&showAI&&s.ai&&mode==='correct')s.ai.forEach((p,i)=>p&&captionPoint(p,i,true));
  if(!report&&s.pending.length)drawOverlay(ctx,m,s.pending,'#fff',true);
}
function draw(v){
  const s=images[v.i],c=v.canvas;
  v.el.classList.toggle('focused',v.i===active);v.side.value=s.side;v.zoom.textContent=Math.round(s.zoom*100)+'%';v.empty.hidden=!!s.img;c.classList.toggle('pan',mode==='pan');
  v.info.textContent=s.img?(s.demo?tr('Учебная схема')+' '+LETTERS[v.i]:s.name)+' · '+s.img.width+' × '+s.img.height+' px':tr('Нет изображения');
  v.scale.textContent=s.scale?'1 '+tr('мм')+' = '+fmt(s.scale.pxPerMm,3)+' px':tr('Масштаб: px');
  v.removeScale.hidden=!s.scale;v.warn.textContent=s.img?(s.demo?tr('Синтетическая учебная схема'):Math.min(s.img.width,s.img.height)<640?tr('Низкое разрешение: меньшая сторона меньше 640 px.'):''):'';
  if(!c.clientWidth||!c.clientHeight)return;
  c.width=c.clientWidth;c.height=c.clientHeight;
  const ctx=c.getContext('2d');if(s.img)paint(ctx,s,matrix(s,c));
}
function fileURL(file){return new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(file)});}
function decodeImage(src){return new Promise((res,rej)=>{const img=new Image();img.onload=()=>res(img);img.onerror=()=>rej(new Error('Не удалось прочитать изображение.'));img.src=src;});}
async function load(v,file){
  if(!file)return;
  if(!/^image\/(jpeg|png|webp)$/.test(file.type))return say('Допустимые форматы: JPG, PNG, WEBP.');
  if(file.size>30*1024*1024)return say('Файл больше 30 МБ.');
  const before=images[v.i];
  if(before.img&&!ask('Заменить снимок? Его разметка, калибровка и измерения будут удалены.'))return;
  try{const src=await fileURL(file),img=await decodeImage(src);if(images[v.i]!==before)return;images[v.i]={...blank(),src,img,name:file.name};selected[v.i]=0;aiSelected[v.i]=0;aiTarget[v.i]=0;active=v.i;say('');refresh();log('Загружен объект '+LETTERS[v.i]);}
  catch(err){say('Ошибка загрузки: '+err.message);}
}
function makeViewer(i){
  const el=document.createElement('article');el.className='panel viewer';const letter=LETTERS[i];
  el.innerHTML='<div class="viewer-head"><div class="subject"><span class="letter '+(i?'b':'')+'">'+letter+'</span><div><strong>'+(i?'Сравнительный образец':'Исследуемый объект')+'</strong><small>Фотография '+letter+'</small></div></div><select class="side" aria-label="Сторона уха '+letter+'"><option value="Не указано">Не указано</option><option value="Правое">Правое</option><option value="Левое">Левое</option></select></div><div class="viewport"><canvas aria-label="Поле разметки '+letter+'"></canvas><div class="empty-upload"><div class="upload-icon">▧</div><strong>Загрузите фотографию</strong><small>Перетащите или выберите файл</small><button class="primary" data-a="upload">Выбрать файл</button><small>JPG, PNG, WEBP · до 30 МБ</small></div></div><input type="file" accept="image/jpeg,image/png,image/webp" hidden><div class="viewer-controls"><button data-a="out" title="Уменьшить">−</button><span class="zoom-label">100%</span><button data-a="in" title="Увеличить">＋</button><button data-a="rot" title="Повернуть 90°">↻</button><button data-a="fit" title="По размеру">⛶</button><button data-a="gray" title="Чёрно-белый режим">Ч/Б</button><button data-a="upload">Файл</button><button data-a="remove" title="Удалить снимок">×</button><button data-a="unscale" hidden title="Удалить калибровку">Сброс мм</button></div><div class="viewer-meta"><span class="file-info"></span><span class="scale-badge"></span></div><div class="viewer-warning"></div>';
  $('#viewers').append(el);registerStatic(el);
  const v={i,el,canvas:el.querySelector('canvas'),side:el.querySelector('.side'),empty:el.querySelector('.empty-upload'),info:el.querySelector('.file-info'),scale:el.querySelector('.scale-badge'),warn:el.querySelector('.viewer-warning'),zoom:el.querySelector('.zoom-label'),removeScale:el.querySelector('[data-a=unscale]')};views.push(v);
  const input=el.querySelector('input');input.onchange=e=>{load(v,e.target.files[0]);e.target.value='';};v.side.onchange=()=>{images[i].side=v.side.value;setActive(i);};
  el.onclick=e=>{const a=e.target.closest('[data-a]')?.dataset.a;if(!a)return;setActive(i);let s=images[i];
    if(a==='upload'){input.click();return;} if(!s.img)return;
    if(a==='in')s.zoom=Math.min(12,s.zoom*1.25);if(a==='out')s.zoom=Math.max(.2,s.zoom/1.25);
    if(a==='rot')s.rot=(s.rot+90)%360;
    if(a==='fit'){s.zoom=1;s.pan={x:0,y:0};}
    if(a==='gray')s.gray=!s.gray;
    if(a==='unscale'&&ask('Удалить масштабную калибровку?'))s.scale=null;
    if(a==='remove'&&ask('Удалить снимок и все его материалы?')){images[i]=blank();selected[i]=0;}
    refresh();
  };
  const c=v.canvas;let drag=null;
  c.ondragover=e=>{e.preventDefault();c.classList.add('over');};c.ondragleave=()=>c.classList.remove('over');c.ondrop=e=>{e.preventDefault();c.classList.remove('over');load(v,e.dataTransfer.files[0]);};
  function screen(e){const r=c.getBoundingClientRect();return{x:(e.clientX-r.left)*c.width/r.width,y:(e.clientY-r.top)*c.height/r.height};}
  function point(e,s){const p=matrix(s,c).inverse().transformPoint(screen(e));return p.x>=0&&p.y>=0&&p.x<=s.img.width&&p.y<=s.img.height?{x:p.x,y:p.y}:null;}
  c.onpointerdown=e=>{const s=images[i];if(!s.img||e.button!==0)return;setActive(i);const xy=screen(e),m=matrix(s,c);
    const layer=mode==='point'?s.pts:mode==='correct'?s.ai:null;const hit=layer?layer.findIndex(p=>p&&dist(m.transformPoint(p),xy)<opts.size+8):-1;if(hit>=0&&mode==='correct'){aiSelected[i]=hit;aiTarget[i]=hit;}
    drag={s,hit,x:xy.x,y:xy.y,px:s.pan.x,py:s.pan.y,moved:false};c.setPointerCapture(e.pointerId);
  };
  c.onpointermove=e=>{if(!drag||images[i]!==drag.s)return;const s=drag.s,xy=screen(e),dx=xy.x-drag.x,dy=xy.y-drag.y;if(Math.hypot(dx,dy)>4)drag.moved=true;if(!drag.moved)return;
    if(drag.hit>=0&&mode==='point'){const p=point(e,s);if(p)s.pts[drag.hit]=p;}else if(drag.hit>=0&&mode==='correct'){const p=point(e,s);if(p)setAIPoint(s,drag.hit,p);}
    else if(mode==='pan'||mode==='point')s.pan={x:drag.px+dx,y:drag.py+dy};draw(v);
  };
  c.onpointerup=e=>{if(!drag)return;const s=drag.s,old=drag;drag=null;if(images[i]!==s)return;
    const p=point(e,s);if(!old.moved&&p){
      if(mode==='point'){if(old.hit>=0)selected[i]=old.hit;else{s.pts[selected[i]]=p;selected[i]=Math.min(N-1,selected[i]+1);}}
      else if(mode==='correct'){if(old.hit>=0){aiSelected[i]=old.hit;aiTarget[i]=old.hit;}else setAIPoint(s,aiSelected[i],p);say('Точка ИИ исправлена.');}else if(mode!=='pan')addFree(s,p);
    }
    refresh();
  };
  c.onpointercancel=()=>{drag=null;refresh();};
}
function measure(type,p){if(type==='dist')return dist(p[0],p[1]);if(type==='ratio'){const d=dist(p[2],p[3]);return d>0?dist(p[0],p[1])/d:null;}
  const [a,b,c]=p;if(!dist(a,b)||!dist(c,b))return null;const u={x:a.x-b.x,y:a.y-b.y},v={x:c.x-b.x,y:c.y-b.y};return Math.acos(Math.max(-1,Math.min(1,(u.x*v.x+u.y*v.y)/(Math.hypot(u.x,u.y)*Math.hypot(v.x,v.y)))))*180/Math.PI;
}
function addFree(s,p){
  if(mode==='scale'){const mm=Number($('#referenceMM').value);if(!Number.isFinite(mm)||mm<=0){s.pending=[];return say('Введите положительную длину эталона в миллиметрах.');}}
  s.pending.push(p);const n=mode==='angle'?3:2;if(s.pending.length<n)return;
  const pts=s.pending;s.pending=[];
  if(mode==='scale'){const d=dist(pts[0],pts[1]),mm=Number($('#referenceMM').value);if(d<1)return say('Точки эталона должны быть различимы.');s.scale={mm,pxPerMm:d/mm,points:pts};log('Выполнена калибровка '+LETTERS[active]);}
  else{const value=measure(mode,pts);if(value===null||mode==='dist'&&value<.001)return say('Укажите разные точки.');s.free.push({type:mode,points:pts,name:mode==='dist'?'Расстояние':'Угол'});log('Добавлено измерение '+LETTERS[active]);}
  say('');
}
function renderInspector(){
  const s=images[active],count=s.pts.filter(Boolean).length;$('#progressText').textContent=count+' / 14';$('#progressBar').style.width=count/N*100+'%';
  $('#totalPoints').textContent=images.reduce((n,v)=>n+v.pts.filter(Boolean).length,0)+' '+tr('из 28 меток');
  document.querySelectorAll('[data-object]').forEach(b=>b.classList.toggle('active',+b.dataset.object===active));
  $('#anatomyList').innerHTML=anatomy.map((name,i)=>'<button class="anatomy-item '+(selected[active]===i?'selected':'')+'" data-point="'+i+'" aria-pressed="'+(selected[active]===i)+'"><span class="anatomy-num">'+String(i+1).padStart(2,'0')+'</span><span class="anatomy-name">'+esc(tr(name))+'</span><span class="point-state '+(s.pts[i]?'done':'')+'">'+(s.pts[i]?'✓':'·')+'</span></button>').join('');
  $('#deletePoint').disabled=!s.pts[selected[active]];$('#clearPoints').disabled=!count;
}
const xy=p=>p?fmt(p.x)+'; '+fmt(p.y):'—';
function coordTable(){return table(['№','Анатомический элемент','A (x; y), px','B (x; y), px'],anatomy.map((a,i)=>[i+1,esc(tr(a)),xy(images[0].pts[i]),xy(images[1].pts[i])]));}
function renderCoords(){
  $('#coords').innerHTML=coordTable();
  const status=p=>!p?'—':p.edited?tr('Исправлена'):Number.isFinite(p.conf)?fmt(p.conf,2):'—';
  $('#aiCoords').innerHTML=images.some(s=>s.ai?.some(Boolean))?table(['Точка модели','A (x; y)','Оценка A','B (x; y)','Оценка B'],anatomy.map((_,i)=>['AI '+(i+1),xy(images[0].ai?.[i]),status(images[0].ai?.[i]),xy(images[1].ai?.[i]),status(images[1].ai?.[i])])):'';
}
function displayValue(v,type,s){
  if(v===null)return tr('нет данных');
  if(type==='dist')return s.scale?fmt(v/s.scale.pxPerMm,2)+' '+tr('мм')+' <small>('+fmt(v)+' px)</small>':fmt(v)+' px';
  return fmt(v,type==='ratio'?3:1)+(type==='angle'?'°':'');
}
function freeRows(editable=false){
  const rows=images.flatMap((s,i)=>s.free.map((m,k)=>[LETTERS[i], 'M'+(k+1), editable?'<input data-name="'+i+':'+k+'" value="'+esc(m.customName?m.name:tr(m.name))+'" aria-label="'+esc(tr('Название измерения'))+'">':esc(m.customName?m.name:tr(m.name)),'<span class="value">'+displayValue(measure(m.type,m.points),m.type,s)+'</span>',esc(m.points.map(p=>'('+xy(p)+')').join(' — ')),...(editable?['<button data-free-delete="'+i+':'+k+'">'+tr('Удалить')+'</button>']:[])]));
  return rows.length?table(['Объект','№','Измерение','Значение','Координаты (px)',...(editable?['']:[])],rows):'<div class="empty-table">'+tr('Измерений пока нет. Выберите «Расстояние» или «Угол» над снимками.')+'</div>';
}
function calc(m,s){const p=m.ids.map(n=>s.pts[n]);return p.some(v=>!v)?null:measure(m.type,p);}
function measureRows(editable=false){
  if(!measures.length)return '<div class="empty-table">'+tr('Сравнительных измерений пока нет.')+'</div>';
  return table(['Измерение','A','B','B − A',...(editable?['']:[])],measures.map((m,k)=>{
    const a=calc(m,images[0]),b=calc(m,images[1]);let diff='—';
    if(a!==null&&b!==null){if(m.type==='dist'){if(images.every(s=>s.scale))diff=fmt(b/images[1].scale.pxPerMm-a/images[0].scale.pxPerMm,2)+' '+tr('мм');}else diff=fmt(b-a,m.type==='ratio'?3:1)+(m.type==='angle'?'°':'');}
    const name=tr({dist:'Расстояние',angle:'Угол',ratio:'Пропорция'}[m.type])+' '+m.ids.map(n=>n+1).join('–');
    return [name,displayValue(a,m.type,images[0]),displayValue(b,m.type,images[1]),diff,...(editable?['<button data-k="'+k+'">'+tr('Удалить')+'</button>']:[])];
  }));
}
function renderPicks(){const n={dist:2,angle:3,ratio:4}[$('#type').value];$('#picks').innerHTML=Array.from({length:n},(_,i)=>'<label>'+tr('Точка')+' '+(i+1)+'<select>'+anatomy.map((name,j)=>'<option value="'+j+'" '+(i===j?'selected':'')+'>'+(j+1)+'. '+esc(tr(name))+'</option>').join('')+'</select></label>').join('');}
function renderTable(){$('#table').innerHTML=measureRows(true);$('#freeMorph').innerHTML=freeRows(false);}
function refresh(){views.forEach(draw);renderInspector();instruction();renderCoords();$('#freeTable').innerHTML=freeRows(true);renderTable();renderDash();renderAIEditor();if(currentPage==='morph')renderComparison();}
function demoImage(variant){const c=document.createElement('canvas');c.width=640;c.height=760;let g=c.getContext('2d');g.fillStyle='#e1e9ed';g.fillRect(0,0,640,760);g.fillStyle='#b8c7ce';g.font='600 18px Arial';g.textAlign='center';g.fillText(tr('УЧЕБНАЯ СХЕМА · НЕ ФОТОГРАФИЯ'),320,44);g.save();g.translate(95,65);g.scale(1+variant*.035,1);const grad=g.createLinearGradient(60,90,390,520);grad.addColorStop(0,'#eec7b3');grad.addColorStop(.55,'#d4a48d');grad.addColorStop(1,'#b57d68');g.fillStyle=grad;g.strokeStyle='#956853';g.lineWidth=5;g.beginPath();g.moveTo(137,589);g.bezierCurveTo(88,553,75,486,89,431);g.bezierCurveTo(35,358,30,240,69,147);g.bezierCurveTo(100,52,217,8,309,53);g.bezierCurveTo(385,89,417,164,389,243);g.bezierCurveTo(367,307,309,337,301,411);g.bezierCurveTo(298,483,263,574,212,599);g.bezierCurveTo(185,614,158,610,137,589);g.fill();g.stroke();
g.lineJoin='round';g.lineCap='round';g.strokeStyle='#9a6c5c';g.lineWidth=17;g.beginPath();g.moveTo(99,428);g.bezierCurveTo(70,320,78,158,168,111);g.bezierCurveTo(242,70,333,106,338,176);g.bezierCurveTo(342,238,291,267,250,295);g.stroke();g.strokeStyle='#b17c67';g.lineWidth=16;g.beginPath();g.moveTo(174,493);g.bezierCurveTo(147,421,142,314,198,253);g.bezierCurveTo(218,227,237,196,219,143);g.moveTo(189,272);g.bezierCurveTo(164,219,151,193,174,162);g.stroke();g.strokeStyle='#f4cbb5';g.lineWidth=7;g.beginPath();g.moveTo(180,484);g.bezierCurveTo(154,421,157,325,205,260);g.bezierCurveTo(226,231,241,200,227,147);g.stroke();g.fillStyle='#956652';g.beginPath();g.ellipse(228,377,57,88,-.24,0,Math.PI*2);g.fill();g.fillStyle='#d9a890';g.beginPath();g.ellipse(205,363,35,58,-.3,0,Math.PI*2);g.fill();g.fillStyle='#a16c57';g.beginPath();g.ellipse(283,379,20,31,-.6,0,Math.PI*2);g.fill();g.fillStyle='#e0ad94';g.beginPath();g.ellipse(227,464,25,20,-.4,0,Math.PI*2);g.fill();g.restore();
g.fillStyle='#4b6473';g.font='14px Arial';g.fillText(tr('Синтетический учебный рисунок — масштаб не задан'),320,730);return c}
function demo(){
  if(images.some(s=>s.img)&&!ask('Заменить текущие фотографии учебными схемами?'))return false;
  images=[0,1].map(i=>{const img=demoImage(i);return {...blank(),img,src:img.toDataURL('image/png'),name:'Учебная схема '+LETTERS[i],demo:true};});
  measures=[];active=0;selected=[0,0];aiSelected=[0,0];aiTarget=[0,0];['caseId','researcher','notes'].forEach(id=>$('#'+id).value='');setMode('point');go('analysis');say('Загружены синтетические учебные схемы, не реальные фотографии.');log('Загружен учебный пример');return true;
}
function demoCompare(){
  if(!demo())return;
  // Fixed illustrative coordinates on the synthetic training drawings, never on a real person.
  const anchors=[[193,480],[263,470],[210,290],[175,335],[289,345],[279,229],[256,128],[413,164],[275,253],[365,335],[308,435],[375,445],[316,529],[273,632]];
  const changes=[[0,4],[6,-8],[-3,4],[5,0],[0,6],[-9,-2],[2,3],[5,5],[-4,7],[2,-2],[-2,5],[0,4],[4,-5],[-4,-6]];
  images.forEach((s,i)=>{s.side='Правое';s.pts=anchors.map(([x,y],j)=>({x:i?95+(x-95)*1.035+changes[j][0]:x,y:i?y+changes[j][1]:y}));});
  refresh();go('morph');say('Загружены синтетические учебные схемы, не реальные фотографии.');
}
function snapshot(s){
  if(!s.img)return '';const c=document.createElement('canvas'),k=Math.min(1,1000/Math.max(s.img.width,s.img.height));c.width=Math.max(1,Math.round(s.img.width*k));c.height=Math.max(1,Math.round(s.img.height*k));
  paint(c.getContext('2d'),s,matrix(s,c,true),1.1,true);return c.toDataURL('image/png');
}
const thumbs=(arr,labels=false)=>'<div class="thumbs">'+arr.map((src,i)=>'<div>'+(labels?'<strong>'+LETTERS[i]+'. '+tr(i?'Сравнительный образец':'Исследуемый объект')+'</strong><p>'+esc(images[i].demo?tr('Учебная схема')+' '+LETTERS[i]:images[i].name||tr('Не загружено'))+' · '+esc(tr(images[i].side))+(images[i].demo?' · '+tr('учебная схема'):'')+'</p>':'')+(src?'<img src="'+src+'" alt="'+tr('Изображение')+' '+LETTERS[i]+'">':'<p>'+tr('Изображение')+' '+LETTERS[i]+' '+tr('не загружено')+'</p>')+'</div>').join('')+'</div>';
function renderReport(){
  const calibration=images.map((s,i)=>'<p><b>'+tr('Объект')+' '+LETTERS[i]+':</b> '+(s.scale?tr('эталон')+' '+fmt(s.scale.mm,4)+' '+tr('мм')+'; '+fmt(s.scale.pxPerMm,4)+' px/'+tr('мм')+'; '+tr('координаты:')+' '+esc(s.scale.points.map(p=>'('+xy(p)+')').join(' — ')):tr('масштаб не задан (расстояния в px).'))+'</p>').join('');
  const result=shapeStats(images[0].pts,images[1].pts), score=result.score===null?tr('Не рассчитано'):fmt(result.score,1)+'%';
  const h=n=>'<h3>'+tr(n)+'</h3>';
  $('#report').innerHTML='<h2>'+tr('FORENSIX 2.1 · Отчёт исследования')+'</h2><p><b>'+tr('Номер:')+'</b> '+esc($('#caseId').value||'—')+'<br><b>'+tr('Специалист:')+'</b> '+esc($('#researcher').value||'—')+'<br><b>'+tr('Дата формирования:')+'</b> '+esc(new Date().toLocaleString(loc()))+'</p>'+h('1. Фототаблица')+thumbs(images.map(snapshot),true)+h('2. Анатомическая разметка')+coordTable()+h('3. Масштабная калибровка')+calibration+h('4. Геометрические измерения')+freeRows(false)+h('5. Сравнительная морфометрия')+measureRows(false)+h('6. Геометрическое сходство')+'<p><b>'+tr('Геометрический индекс')+': '+score+'</b> · '+tr('Общие ориентиры')+': '+result.ids.length+' / 14. '+tr('Не вероятность идентификации')+'.</p>'+comparisonTable(result)+h('7. Наблюдения специалиста')+'<p class="notes-text">'+esc($('#notes').value.trim()||tr('Не указаны.'))+'</p>'+h('8. Методика и ограничения')+'<p class="report-limits">'+tr('Координаты и измерения рассчитаны в исходной системе изображения. Анатомические метки нанесены вручную либо подтверждены специалистом после коррекции ИИ. Миллиметры корректны только при надлежащей калибровке в плоскости объекта. Результаты зависят от ракурса, масштаба и качества снимка. Платформа является учебно-исследовательским прототипом и не формирует вывод о тождестве личности.')+'</p>';
}
function clone(s){return structuredClone(s);}
function metadata(){return {caseId:$('#caseId').value,researcher:$('#researcher').value,notes:$('#notes').value};}
function makeSession(){return{format:'FORENSIX-project',version:1,id:'FX-'+Date.now().toString(36).toUpperCase(),date:new Date().toLocaleString(loc()),meta:metadata(),images:images.map(s=>{const {img,pending,...rest}=s;return clone(rest);}),measures:clone(measures)};}
async function restore(data){
  if(data.format!=='FORENSIX-project'||data.version!==1||!Array.isArray(data.images)||data.images.length!==2||!Array.isArray(data.measures))throw new Error('Неподдерживаемый формат проекта.');
  const validPoint=p=>p&&typeof p.x==='number'&&typeof p.y==='number'&&Number.isFinite(p.x)&&Number.isFinite(p.y)&&p.x>=0&&p.y>=0;
  const restored=await Promise.all(data.images.map(async raw=>{
    const s=blank();if(!raw||typeof raw.src!=='string')throw new Error('Некорректное изображение.');
    if(raw.src){if(!/^data:image\/(png|jpeg|webp);base64,[A-Za-z0-9+/=]+$/.test(raw.src))throw new Error('Недопустимый формат изображения.');s.img=await decodeImage(raw.src);s.src=raw.src;}
    const inBounds=p=>s.img&&validPoint(p)&&p.x<=s.img.width&&p.y<=s.img.height;
    s.name=String(raw.name||'').slice(0,300);s.demo=!!raw.demo;s.side=['Правое','Левое'].includes(raw.side)?raw.side:'Не указано';
    if(!Array.isArray(raw.pts)||raw.pts.length!==N||raw.pts.some(p=>p!==null&&!inBounds(p)))throw new Error('Некорректные ориентиры.');
    s.pts=raw.pts.map(p=>p&&{x:p.x,y:p.y});
    if(!Array.isArray(raw.free)||raw.free.some(m=>!m||!['dist','angle'].includes(m.type)||!Array.isArray(m.points)||m.points.length!==(m.type==='dist'?2:3)||m.points.some(p=>!inBounds(p))||measure(m.type,m.points)===null))throw new Error('Некорректные измерения.');
    s.free=raw.free.map(m=>({type:m.type,points:m.points.map(p=>({x:p.x,y:p.y})),name:String(m.name||'').slice(0,300),customName:!!m.customName}));
    if(raw.scale){const sc=raw.scale;if(!Number.isFinite(sc.mm)||sc.mm<=0||!Array.isArray(sc.points)||sc.points.length!==2||sc.points.some(p=>!inBounds(p))||dist(...sc.points)<1)throw new Error('Некорректный масштаб.');s.scale={mm:sc.mm,points:sc.points,pxPerMm:dist(...sc.points)/sc.mm};}
    const restoreAI=a=>Array.isArray(a)&&a.length===N&&a.every(p=>p===null||inBounds(p))?a.map(p=>p&&({x:p.x,y:p.y,conf:Number.isFinite(p.conf)?p.conf:null,edited:!!p.edited})):null;s.ai=restoreAI(raw.ai);s.aiOriginal=restoreAI(raw.aiOriginal)||(!s.ai?.some(p=>p?.edited)?clone(s.ai):null);s.score=Number.isFinite(raw.score)?raw.score:null;
    return s;
  }));
  const nextMeasures=data.measures.map(m=>{if(!m||!['dist','angle','ratio'].includes(m.type)||!Array.isArray(m.ids)||m.ids.length!==({dist:2,angle:3,ratio:4}[m.type])||m.ids.some(n=>!Number.isInteger(n)||n<0||n>=N))throw new Error('Некорректные сравнительные измерения.');return {type:m.type,ids:m.ids};});
  images=restored;measures=nextMeasures;active=0;selected=[0,0];aiSelected=[0,0];aiTarget=[0,0];for(const id of ['caseId','researcher','notes'])$('#'+id).value=String(data.meta?.[id]||'');setMode('point');go('analysis');say('Проект восстановлен.');log('Открыт сохранённый проект');
}
function renderSessions(){
  $('#sessions').innerHTML=sessions.length?sessions.map((s,k)=>'<div class="panel"><h3>'+esc(s.data.id)+'</h3><p>'+esc(s.data.date)+'</p>'+thumbs(s.thumbs)+'<div class="formline"><button data-open="'+k+'">'+tr('Открыть')+'</button><button data-del="'+k+'">'+tr('Удалить')+'</button></div></div>').join(''):'<div class="panel empty-table">'+tr('Сохранённых сеансов в памяти пока нет.')+'</div>';
}
function renderDash(){
  $('#dashPoints').textContent=images.reduce((n,s)=>n+s.pts.filter(Boolean).length,0)+' / 28';$('#dashMeasures').textContent=measures.length+images.reduce((n,s)=>n+s.free.length,0);$('#dashSessions').textContent=sessions.length;$('#recent').textContent=sessions.length?tr('Последний:')+' '+sessions.at(-1).data.id:tr('Сеансов пока нет');
  $('#log').innerHTML=logs.length?logs.slice(0,6).map(t=>'<li>'+esc(t.time+' · '+trMessage(t.message))+'</li>').join(''):'<li>'+tr('Нет действий')+'</li>';
}
/* Correctable AI layer. The original neural output is never overwritten by edits. */
function setAIPoint(s,i,p){
  if(!s.img||i<0||i>=N||!p||!Number.isFinite(p.x)||!Number.isFinite(p.y)||p.x<0||p.y<0||p.x>s.img.width||p.y>s.img.height)return false;
  if(!s.ai)s.ai=Array(N).fill(null);
  s.ai[i]={x:p.x,y:p.y,conf:null,edited:true};return true;
}
function confirmAIPoint(s,source,target){
  const p=s.ai?.[source];if(!p||target<0||target>=N)return false;
  s.pts[target]={x:p.x,y:p.y};return true;
}
function renderAIEditor(){
  const s=images[active],p=s.ai?.[aiSelected[active]];$('#manualInspector').hidden=mode==='correct';$('#aiEditor').hidden=mode!=='correct';
  $('#aiFocus').textContent=tr('Объект')+' '+LETTERS[active];
  $('#aiPoint').innerHTML=anatomy.map((_,i)=>'<option value="'+i+'">AI '+String(i+1).padStart(2,'0')+(s.ai?.[i]?' ✓':'')+'</option>').join('');
  $('#aiPoint').value=String(aiSelected[active]);
  $('#aiAnatomy').innerHTML=anatomy.map((n,i)=>'<option value="'+i+'">'+(i+1)+'. '+esc(tr(n))+'</option>').join('');
  $('#aiAnatomy').value=String(aiTarget[active]);
  $('#acceptAI').disabled=!p;$('#deleteAI').disabled=!p;$('#acceptAllAI').disabled=!s.ai?.some(Boolean);$('#restoreAI').disabled=!s.aiOriginal;$('#editAI').disabled=!s.img;
}
/* A descriptive, scale-invariant index over confirmed landmark distance ratios.
   No trained identity model or identity threshold is used. */
function shapeStats(a,b){
  const ids=Array.from({length:N},(_,i)=>i).filter(i=>[a[i],b[i]].every(p=>p&&Number.isFinite(p.x)&&Number.isFinite(p.y)));
  const empty={ids,score:null,points:[],pairs:0};if(ids.length<4)return empty;
  const pairs=[];
  for(let j=0;j<ids.length;j++)for(let k=j+1;k<ids.length;k++){
    const i=ids[j],l=ids[k],da=dist(a[i],a[l]),db=dist(b[i],b[l]);
    if(da<1e-8||db<1e-8||!Number.isFinite(da)||!Number.isFinite(db))return empty;
    pairs.push({i,l,da,db});
  }
  const ra=Math.sqrt(pairs.reduce((sum,p)=>sum+p.da*p.da,0)/pairs.length),rb=Math.sqrt(pairs.reduce((sum,p)=>sum+p.db*p.db,0)/pairs.length);
  if(!ra||!rb||!Number.isFinite(ra)||!Number.isFinite(rb))return empty;
  const per=new Map(ids.map(i=>[i,[]]));
  for(const p of pairs){
    const x=p.da/ra,y=p.db/rb;p.value=100*Math.min(x,y)/Math.max(x,y);
    per.get(p.i).push(p.value);per.get(p.l).push(p.value);
  }
  return {ids,score:pairs.reduce((sum,p)=>sum+p.value,0)/pairs.length,pairs:pairs.length,points:ids.map(i=>({i,score:per.get(i).reduce((x,y)=>x+y,0)/per.get(i).length}))};
}
function comparisonTable(result,interactive=false){
  if(!result.ids.length)return '';
  return table(['№','Анатомический элемент','A (x; y), px','B (x; y), px','Сходство расстояний'],result.ids.map(i=>[
    i+1,interactive?'<button class="compare-row-button" data-highlight="'+i+'">'+esc(tr(anatomy[i]))+'</button>':esc(tr(anatomy[i])),
    xy(images[0].pts[i]),xy(images[1].pts[i]),result.score===null?'—':'<span class="value">'+fmt(result.points.find(p=>p.i===i).score,1)+'%</span>'
  ]));
}
function comparisonCanvas(canvas,s,i,ids){
  const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight);canvas.width=w;canvas.height=h;
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,w,h);
  if(!s.img){ctx.fillStyle='#92aaba';ctx.font='14px system-ui';ctx.textAlign='center';ctx.fillText(tr('Нет изображения'),w/2,h/2);return null;}
  const scale=Math.max(.001,Math.min((w-30)/s.img.width,(h-24)/s.img.height)),tx=(w-s.img.width*scale)/2,ty=(h-s.img.height*scale)/2;
  ctx.drawImage(s.img,tx,ty,s.img.width*scale,s.img.height*scale);
  const pos=p=>({x:tx+p.x*scale,y:ty+p.y*scale});
  const coords={};
  s.pts.forEach((p,n)=>{
    if(!p)return;const q=pos(p);const shared=ids.includes(n),focus=comparisonSelected<0||comparisonSelected===n;
    ctx.globalAlpha=focus?1:.25;ctx.fillStyle=shared?'#4de2cc':'#a2bac8';ctx.beginPath();ctx.arc(q.x,q.y,shared?5:3,0,Math.PI*2);ctx.fill();ctx.strokeStyle='#102335';ctx.lineWidth=1;ctx.stroke();
    if(shared){label(ctx,String(n+1),q.x+8,q.y-5,'#4de2cc',12);coords[n]=q;}ctx.globalAlpha=1;
  });
  return coords;
}
function renderComparison(){
  if(currentPage!=='morph')return;
  const result=shapeStats(images[0].pts,images[1].pts),score=result.score;
  $('#similarity').textContent=score===null?'—':fmt(score,1)+'%';
  $('#compareCoverage').textContent=result.ids.length+' / '+N+' · '+result.pairs+' '+tr('Пары ориентиров').toLowerCase();
  $('#similarityBar').style.width=(score??0)+'%';
  let status=!images.every(s=>s.img)?'Загрузите обе фотографии, чтобы сравнить ориентиры.':result.ids.length<4?'Для расчёта отметьте не менее 4 одинаковых анатомических ориентиров на обоих снимках.':score===null?'Невозможно рассчитать индекс: проверьте расположение точек.':'Ориентиры сопоставлены. Процент описывает сходство формы, а не тождество личности.';
  $('#compareStatus').textContent=tr(status)+(images.every(s=>s.side!=='Не указано')&&images[0].side!==images[1].side?' '+tr('Внимание: указаны разные стороны уха. Сопоставление формы ограничено.'):'');
  const options=$('#compareSelect');if(!result.ids.includes(comparisonSelected))comparisonSelected=-1;
  options.innerHTML='<option value="-1">'+tr('Все общие точки')+'</option>'+result.ids.map(i=>'<option value="'+i+'">'+(i+1)+'. '+esc(tr(anatomy[i]))+'</option>').join('');options.value=String(comparisonSelected);
  $('#compareRows').innerHTML=comparisonTable(result,true);
  document.querySelectorAll('.compare-caption strong').forEach((el,i)=>{el.textContent=tr(i?'Сравнительный образец':'Исследуемый объект')+(images[i].demo?' · '+tr('учебная схема'):'');});const stage=$('#comparisonStage'),ca=$('#compA'),cb=$('#compB'),svg=$('#comparisonLines'),a=comparisonCanvas(ca,images[0],0,result.ids),b=comparisonCanvas(cb,images[1],1,result.ids);
  svg.innerHTML='';if(!a||!b||!$('#showLinks').checked)return;
  const sr=stage.getBoundingClientRect(),ar=ca.getBoundingClientRect(),br=cb.getBoundingClientRect();
  svg.setAttribute('viewBox','0 0 '+stage.clientWidth+' '+stage.clientHeight);
  const ns='http://www.w3.org/2000/svg';
  const defs=document.createElementNS(ns,'defs'),marker=document.createElementNS(ns,'marker');
  marker.setAttribute('id','linkArrow');marker.setAttribute('markerWidth','7');marker.setAttribute('markerHeight','7');marker.setAttribute('refX','5');marker.setAttribute('refY','3');marker.setAttribute('orient','auto-start-reverse');
  const tri=document.createElementNS(ns,'path');tri.setAttribute('d','M0 0 L6 3 L0 6 Z');tri.setAttribute('fill','#34cab8');marker.append(tri);defs.append(marker);svg.append(defs);
  for(const i of result.ids){
    if(comparisonSelected!==-1&&comparisonSelected!==i)continue;
    const p=a[i],q=b[i];if(!p||!q)continue;
    const line=document.createElementNS(ns,'line');line.setAttribute('x1',ar.left-sr.left+p.x);line.setAttribute('y1',ar.top-sr.top+p.y);line.setAttribute('x2',br.left-sr.left+q.x);line.setAttribute('y2',br.top-sr.top+q.y);
    line.setAttribute('stroke','#36d5c4');line.setAttribute('stroke-width',comparisonSelected===i?'2.6':'1.35');line.setAttribute('stroke-opacity',comparisonSelected===i?'0.98':'.65');line.setAttribute('marker-end','url(#linkArrow)');line.setAttribute('marker-start','url(#linkArrow)');svg.append(line);
  }
}
function applyUI(){
  document.documentElement.dataset.theme=fxTheme;
  $('#language').value=fxLang;$('#themeToggle').textContent=fxTheme==='dark'?'☀':'☾';
  translateStatic();
  $('#themeToggle').title=tr(fxTheme==='dark'?'Светлая тема':'Тёмная тема');$('#themeToggle').setAttribute('aria-label',$('#themeToggle').title);
  document.querySelectorAll('nav button').forEach(b=>b.querySelector('.nav-name').textContent=tr(pages[b.dataset.id][1]));
  views.forEach(v=>{v.side.setAttribute('aria-label',tr('Сторона уха')+' '+LETTERS[v.i]);v.canvas.setAttribute('aria-label',tr('Поле разметки')+' '+LETTERS[v.i]);v.el.querySelector('.subject small').textContent=tr('Фотография')+' '+LETTERS[v.i];});
  $('#title').textContent=$('#crumb').textContent=tr(pages[currentPage][1]);$('#toggleAI').textContent=tr(showAI?'Скрыть подсказки':'Показать подсказки');$('#run').textContent=tr(busy?'Анализ…':'Запустить анализ');
  const vals=[...$('#picks').querySelectorAll('select')].map(el=>el.value);renderPicks();[...$('#picks').querySelectorAll('select')].forEach((el,i)=>{if(vals[i]!==undefined)el.value=vals[i];});
  say(lastMessage);modelState(lastModel);refresh();if(currentPage==='reports')renderReport();if(currentPage==='archive')renderSessions();saveUI();
}

registerStatic(document.body);
Object.entries(pages).forEach(([id,[icon,name]])=>{const b=document.createElement('button');b.innerHTML='<span class="nav-icon" aria-hidden="true">'+icon+'</span><span class="nav-name">'+tr(name)+'</span>';b.dataset.id=id;b.onclick=()=>go(id);$('#nav').append(b);});
makeViewer(0);makeViewer(1);
$('#newExam').onclick=newExam;$('#startWork').onclick=()=>go('analysis');$('#demoBtn').onclick=demo;$('#reportBtn').onclick=()=>go('reports');$('#toMorph').onclick=()=>go('morph');
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
document.querySelectorAll('[data-object]').forEach(b=>b.onclick=()=>setActive(+b.dataset.object));
$('#cancelPending').onclick=()=>{images[active].pending=[];refresh();};
$('#anatomyList').onclick=e=>{const b=e.target.closest('[data-point]');if(b){selected[active]=+b.dataset.point;setMode('point');}};
$('#deletePoint').onclick=()=>{images[active].pts[selected[active]]=null;refresh();};
$('#clearPoints').onclick=()=>{if(ask('Удалить все ручные метки активного объекта?')){images[active].pts.fill(null);refresh();}};
$('#type').onchange=renderPicks;
$('#add').onclick=()=>{const type=$('#type').value,ids=[...$('#picks').querySelectorAll('select')].map(s=>+s.value),bad=type==='ratio'?ids[0]===ids[1]||ids[2]===ids[3]:new Set(ids).size<ids.length;if(bad)return say('Выберите разные точки.');measures.push({type,ids});renderTable();log('Добавлено сравнительное измерение');say('');};
$('#table').onclick=e=>{if(e.target.dataset.k!==undefined){measures.splice(+e.target.dataset.k,1);renderTable();renderDash();renderAIEditor();if(currentPage==='morph')renderComparison();}};
$('#freeTable').onclick=e=>{if(e.target.dataset.freeDelete){const [i,k]=e.target.dataset.freeDelete.split(':').map(Number);images[i].free.splice(k,1);refresh();}};
$('#freeTable').onchange=e=>{if(e.target.dataset.name){const [i,k]=e.target.dataset.name.split(':').map(Number);images[i].free[k].name=e.target.value.slice(0,300);images[i].free[k].customName=true;renderTable();}};
$('#save').onclick=()=>{if(!images.some(s=>s.img))return say('Сначала загрузите изображение.');sessions.push({data:makeSession(),thumbs:images.map(snapshot)});renderSessions();log('Сеанс сохранён в памяти');say('Сеанс сохранён в памяти вкладки.');};
$('#sessions').onclick=async e=>{const {open,del}=e.target.dataset;if(open!==undefined&&ask('Заменить текущее исследование сохранённым?'))try{await restore(sessions[+open].data);}catch(err){say(err.message);}if(del!==undefined&&ask('Удалить сеанс из памяти?')){sessions.splice(+del,1);renderSessions();renderDash();}};
$('#exportProject').onclick=()=>{if(!images.some(s=>s.img))return say('Сначала загрузите изображение.');const url=URL.createObjectURL(new Blob([JSON.stringify(makeSession())],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='FORENSIX_project_'+Date.now()+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);say('Файл проекта подготовлен для скачивания.');};
$('#importProject').onchange=async e=>{const f=e.target.files[0];e.target.value='';if(!f)return;if(f.size>100*1024*1024)return say('Файл проекта слишком большой (максимум 100 МБ).');if(images.some(s=>s.img)&&!ask('Заменить текущее исследование импортированным?'))return;try{await restore(JSON.parse(await f.text()));}catch(err){say('Ошибка импорта: '+err.message);}};
['researcher','caseId','notes'].forEach(id=>$('#'+id).oninput=renderReport);$('#print').onclick=()=>{renderReport();window.print();};
$('#labels').checked=opts.labels;$('#size').value=opts.size;
$('#labels').onchange=$('#size').oninput=()=>{opts={labels:$('#labels').checked,size:+$('#size').value};try{localStorage.setItem('fx-settings',JSON.stringify(opts));}catch{}views.forEach(draw);};
$('#run').onclick=analyze;$('#toggleAI').onclick=()=>{showAI=!showAI;$('#toggleAI').textContent=tr(showAI?'Скрыть подсказки':'Показать подсказки');views.forEach(draw);};
$('#language').onchange=e=>{fxLang=e.target.value;applyUI();};
$('#themeToggle').onclick=()=>{fxTheme=fxTheme==='dark'?'light':'dark';applyUI();};
$('#aiPoint').onchange=e=>{aiSelected[active]=+e.target.value;aiTarget[active]=aiSelected[active];setMode('correct');};
$('#aiAnatomy').onchange=e=>{aiTarget[active]=+e.target.value;};
$('#editAI').onclick=()=>{if(!images[active].img)return say('В этом объекте нет изображения.');setMode('correct');};
$('#acceptAI').onclick=()=>{const s=images[active],target=aiTarget[active];if(!s.ai?.[aiSelected[active]])return say('Сначала разместите выбранную точку ИИ.');if(s.pts[target]&&!ask('Заменить существующую ручную метку?'))return;if(confirmAIPoint(s,aiSelected[active],target)){say('Точка подтверждена и перенесена в ручную разметку.');refresh();}};
$('#acceptAllAI').onclick=()=>{const s=images[active];if(!s.ai?.some(Boolean))return;if(!ask('Проверьте все номера: вы подтверждаете, что они соответствуют анатомическому списку 1–14. Существующие ручные метки с этими номерами будут заменены. Продолжить?'))return;s.ai.forEach((p,i)=>{if(p)confirmAIPoint(s,i,i);});say('Точки ИИ подтверждены специалистом.');refresh();};
$('#restoreAI').onclick=()=>{const s=images[active];if(!s.aiOriginal)return say('Исходных подсказок нет.');if(ask('Восстановить исходные подсказки? Исправления ИИ будут сброшены; ручные метки останутся.')){s.ai=clone(s.aiOriginal);refresh();}};
$('#deleteAI').onclick=()=>{const s=images[active];if(s.ai){s.ai[aiSelected[active]]=null;refresh();}};
$('#demoCompare').onclick=demoCompare;$('#backToMark').onclick=()=>{go('analysis');setMode('point');};
$('#showLinks').onchange=renderComparison;
$('#compareSelect').onchange=e=>{comparisonSelected=+e.target.value;renderComparison();};
$('#compareRows').onclick=e=>{const b=e.target.closest('[data-highlight]');if(b){comparisonSelected=+b.dataset.highlight;renderComparison();}};
window.addEventListener('resize',()=>{views.forEach(draw);if(currentPage==='morph')renderComparison();});renderPicks();renderSessions();go('analysis');applyUI();
