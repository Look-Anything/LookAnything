
from __future__ import annotations

import argparse
import base64
import binascii
import json
import logging
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from predict import (DEFAULT_CHECKPOINT, MAX_IMAGE_BYTES, Predictor, decode_image)

MAX_REQUEST_BYTES = 17 * 1024 * 1024
_MC_Q_SUFFIX = "\nThis is a single-choice question. Select exactly one option.\nChoices:\n"
_MC_Q_CHOICES = {
    "GCD": ("A. yes", "B. no"),
    "GDO": ("A. yes", "B. no"),
    "GDR": ("A. left-closer", "B. left-farther", "C. right-closer", "D. right-farther"),
}


def prepare_prompt(task: str, question: str) -> str:
    if task not in _MC_Q_CHOICES:
        return question
    question = question.split(_MC_Q_SUFFIX, 1)[0].strip()
    if not question.endswith("?"):
        raise ValueError("MCQ question must end with a question mark")
    return question + _MC_Q_SUFFIX + "\n".join(_MC_Q_CHOICES[task])


def display_answer(task: str, question: str, answer: str) -> str:
    if task not in _MC_Q_CHOICES:
        return answer
    match = re.fullmatch(r"\s*(?:<answer>\s*)?([A-Da-d])(?:\s*</answer>)?\s*", answer)
    if not match:
        return "模型未返回有效选项，请重试。"
    letter = match.group(1).upper()
    if task == "GDR":
        direction = {
            "A": "left-closer", "B": "left-farther",
            "C": "right-closer", "D": "right-farther",
        }[letter]
        return f"The gaze target is to the {direction} of the person's head from the camera."
    if letter not in "AB":
        return "模型未返回有效选项，请重试。"
    rest = question.removeprefix("Is ").rstrip("?")
    if task == "GCD":
        rest = re.sub(
            r"^(.*?) looking (at|toward) ",
            lambda m: m.group(1) + (" is" if letter == "A" else " is not") + " looking " + m.group(2) + " ",
            rest, count=1,
        )
        return ("Yes, " if letter == "A" else "No, ") + rest + "."
    rest = rest.replace(" closer to ", " is closer to ", 1).replace(" farther from ", " is farther from ", 1)
    if letter == "B":
        rest = rest.replace(" is closer to ", " is not closer to ", 1).replace(" is farther from ", " is not farther from ", 1)
    return ("Yes, " if letter == "A" else "No, ") + rest + "."

INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LookAnything · 图像推理</title>
<style>
:root { font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #19233b; background: #f3f5f9; }
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; min-width: 320px; }
button, input, select, textarea { font: inherit; }
button { cursor: pointer; }
button:disabled { cursor: not-allowed; opacity: .55; }
:focus-visible { outline: 3px solid #a1b0ff; outline-offset: 2px; }
.hero { background: radial-gradient(circle at 72% -30%, #5176e9 0, transparent 40%), linear-gradient(110deg,#101f3d,#192e56 70%,#293e74); color: #fff; padding: 23px max(24px, calc((100vw - 1280px)/2)) 78px; }
.topline { display:flex; align-items:center; justify-content:space-between; gap:16px; }
.brand { display:flex; align-items:center; gap:11px; font-size:18px; font-weight:750; letter-spacing:-.04em; }
.mark { display:inline-grid; place-items:center; width:32px; height:32px; border-radius:10px; color:#162c60; background:linear-gradient(135deg,#def7f7,#a2b8ff); font-size:23px; }
.topnote { color:#b9c9ef; font-size:12px; letter-spacing:.08em; text-transform:uppercase; }
.shell { max-width:1328px; padding:0 24px 65px; margin:-62px auto 0; display:grid; grid-template-columns:minmax(320px,408px) minmax(0,1fr); gap:22px; align-items:start; position:relative; }
.panel { background:#fff; border:1px solid #e4e9f2; border-radius:18px; box-shadow:0 22px 50px rgba(22,40,84,.085); overflow:hidden; }
.panel-head { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:23px 25px 18px; border-bottom:1px solid #edf0f5; }
.panel-head h2 { font-size:17px; letter-spacing:-.02em; margin:0; }
.panel-head span { color:#8592a7; font-size:12px; }
.controls { padding:24px 25px 27px; }
.section-title { display:flex; align-items:center; gap:9px; font-size:13px; font-weight:730; margin:0 0 13px; }
.num { display:grid; place-items:center; width:23px; height:23px; border-radius:7px; color:#445cce; background:#eef1ff; font-size:11px; }
.group { margin-bottom:25px; }
.segment { display:flex; gap:5px; padding:5px; background:#f0f3f8; border-radius:11px; }
.segment button { flex:1; border:0; color:#69758b; background:transparent; border-radius:8px; padding:9px; font-weight:650; font-size:13px; }
.segment button.active { background:#fff; color:#263ba0; box-shadow:0 2px 9px rgba(20,39,88,.11); }
.upload { display:block; border:1.5px dashed #c6d1e3; border-radius:12px; padding:21px 15px; text-align:center; cursor:pointer; color:#40516c; background:#fafbfe; transition:border-color .2s,background .2s; }
.upload:hover { background:#f4f6ff; border-color:#7387e3; }
.upload strong { display:block; margin-bottom:5px; font-size:14px; }
.upload small, .hint { font-size:12px; color:#8390a4; line-height:1.55; }
#image { position:absolute; width:1px; height:1px; opacity:0; }
.camera-actions { display:none; gap:8px; }
.camera-actions button { flex:1; }
.field { display:block; font-size:12px; font-weight:680; color:#4b5870; margin:13px 0 7px; }
input[type=text],input[type=number],select,textarea { width:100%; border:1px solid #dce3ee; color:#263148; background:#fff; border-radius:9px; padding:10px 11px; font-size:13px; }
input[type=range] { width:100%; accent-color:#415ad7; }
.viz-controls { margin-top:18px; padding:12px 14px 16px; border:1px solid #e1e7f0; border-radius:10px; font-size:13px; color:#485976; }
.viz-controls summary { font-weight:650; cursor:pointer; }
.viz-controls output { color:#354fc3; }
textarea { min-height:108px; resize:none; line-height:1.55; }
textarea[readonly] { background:#f6f8fc; color:#43516a; cursor:default; }
input:focus,select:focus,textarea:focus { border-color:#6e82df; }
.form-row { display:flex; align-items:end; gap:8px; }
.form-row select { flex:1; min-width:0; }
.ghost { border:1px solid #dbe2ee; background:#fff; color:#43536f; border-radius:9px; padding:10px 12px; font-size:12px; font-weight:650; }
.ghost:hover { border-color:#8899d9; background:#f7f8ff; }
.choices { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:9px; }
.choice { display:flex; gap:8px; align-items:center; padding:10px 9px; border:1px solid #dfe5f0; border-radius:9px; font-size:12px; color:#47536a; cursor:pointer; }
.choice:has(input:checked) { background:#f2f5ff; color:#243c9f; border-color:#a7b7f8; }
.choice:has(input:disabled) { opacity:.48; cursor:not-allowed; }
.choice input { accent-color:#455cdb; margin:0; }
.primary { width:100%; border:0; border-radius:10px; padding:13px 18px; font-size:14px; font-weight:710; background:#415ad7; color:#fff; box-shadow:0 6px 14px rgba(65,90,215,.18); }
.primary:hover { background:#304ac5; }
.status { min-height:22px; margin:12px 0 0; color:#65758e; font-size:12px; line-height:1.5; }
.status.error { color:#bc3850; }
.viewer { padding:19px; }
.stage { position:relative; display:inline-block; max-width:100%; overflow:hidden; vertical-align:middle; border-radius:10px; background:#101a31; }
.stage img,.stage video { display:none; max-width:100%; max-height:510px; width:auto; height:auto; vertical-align:middle; }
#overlay { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }
.viewport { min-height:340px; border-radius:13px; background:radial-gradient(circle at 50% 30%,#263755,#142238 72%); display:grid; place-items:center; text-align:center; overflow:hidden; }
.empty { color:#b5c6e0; line-height:1.7; font-size:13px; padding:24px; }
.empty .icon { display:block; font-size:31px; margin-bottom:13px; }
.legend { display:flex; flex-wrap:wrap; gap:9px 16px; margin-top:14px; min-height:21px; font-size:11px; color:#68778c; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
.results { padding:0 19px 22px; }
.results h3 { font-size:14px; margin:22px 0 10px; }
.result-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:9px; }
.tile { background:#f6f8fc; border:1px solid #ebeff6; border-radius:10px; padding:13px; min-width:0; }
.tile b { display:block; font-size:11px; color:#7c889d; margin-bottom:6px; }
.tile span { display:block; font-size:13px; color:#25324e; overflow-wrap:anywhere; white-space:pre-wrap; }
#raw-details { margin-top:20px; font-size:12px; color:#76839a; }
#raw { background:#f6f8fc; border-radius:9px; padding:12px; overflow:auto; max-height:320px; color:#35415b; }
.footnote { font-size:11px; color:#8996aa; padding:13px 20px; text-align:center; }
@media(max-width:830px) { .shell { grid-template-columns:1fr; margin-top:-45px; } .hero { padding-bottom:82px; } }
@media(max-width:550px) { .shell { padding:0 12px 45px; gap:14px; } .hero { padding:25px 18px 75px; } .topline { margin-bottom:35px; } .topnote { display:none; } .controls { padding:20px; } .choices { grid-template-columns:1fr 1fr; } .viewport { min-height:240px; } }
</style>
</head>
<body>
<header class="hero">
  <div class="topline"><div class="brand"><span class="mark">◉</span> LookAnything</div><div class="topnote">Visual intelligence / live studio</div></div>
</header>
<main class="shell">
  <section class="panel"><div class="panel-head"><h2>推理设置</h2><span>LA-2B · INFERENCE</span></div>
    <form id="form" class="controls">
      <div class="group"><h3 class="section-title"><span class="num">01</span> 输入图像</h3>
        <div class="segment"><button type="button" id="mode-upload" class="active">上传图片</button><button type="button" id="mode-camera">实时摄像头</button></div>
        <label class="upload" id="upload-area" for="image" style="margin-top:12px"><strong>点击选择本地图片</strong><small>支持 JPEG / PNG / WebP，文件不超过 12 MB</small></label>
        <input id="image" type="file" accept="image/*">
        <div class="camera-actions" id="camera-actions" style="margin-top:12px"><button type="button" class="ghost" id="camera-open">打开摄像头</button><button type="button" class="ghost" id="camera-close" disabled>关闭摄像头</button></div>
        <p class="hint" id="camera-hint" hidden>摄像头需 HTTPS 或 Mac 上的 localhost。远程 HTTP 页面可使用 SSH 端口转发后在 localhost 打开。</p>
      </div>
      <div class="group"><h3 class="section-title"><span class="num">02</span> 提问方式</h3>
        <label class="field" for="task">任务模板</label>
        <select id="task"><option value="GTL">GTL · 注视目标定位</option><option value="GTD">GTD · 注视目标描述</option><option value="GSL">GSL · 注视源定位</option><option value="GSD">GSD · 注视源描述</option><option value="GCD">GCD · 视线交流检测</option><option value="GDO">GDO · 注视深度关系</option><option value="GDR">GDR · 注视方向识别</option></select>
        <div id="gtl-format-area"><label class="field" for="gtl-format">GTL 文本格式</label><select id="gtl-format"><option value="GTL_POINT">目标点 (x,y)</option><option value="GTL_BOX">目标框 [x1,y1,x2,y2]</option></select></div>
        <div id="source-area"><label class="field" for="source">注视源描述</label><input id="source" type="text" maxlength="160" value="the person" placeholder="例如 the man in a blue jacket"></div>
        <div id="target-area" hidden><label class="field" for="subject">注视目标描述</label><input id="subject" type="text" maxlength="160" value="the red cup" placeholder="例如 the red cup"></div>
        <p class="hint">问题取自 vqa_0830_singlev4 预设模板，不可直接编辑；单选题的选项在推理时自动追加，不在问题框中展示。</p>
        <label class="field" for="prompt">自然语言指令</label><textarea id="prompt" maxlength="4096" readonly></textarea>
      </div>
      <div class="group"><h3 class="section-title"><span class="num">03</span> 输出模态</h3>
        <div class="choices" id="modalities">
          <label class="choice"><input type="checkbox" value="heatmap" checked> Heatmap 热图</label>
          <label class="choice"><input type="checkbox" value="head_mask"> Head mask 头部掩码</label>
          <label class="choice"><input type="checkbox" value="query_point" checked> Query point</label>
          <label class="choice"><input type="checkbox" value="query_bbox" checked> Query bbox</label>
          <label class="choice"><input type="checkbox" value="text" checked> 文本回答（点 / 框自动解析）</label>
        </div>
        <label class="field" for="tokens">最大生成 token 数</label><input id="tokens" type="number" min="1" max="512" value="64">
        <details class="viz-controls"><summary>可视化参数</summary>
          <label class="field" for="heatmap-alpha">热图叠加度 <output id="heatmap-alpha-value">60%</output></label><input id="heatmap-alpha" type="range" min="0" max="100" value="60">
          <label class="field" for="head-alpha">Head mask 叠加度 <output id="head-alpha-value">50%</output></label><input id="head-alpha" type="range" min="0" max="100" value="50">
          <label class="field" for="point-size">点大小 <output id="point-size-value">10</output> px</label><input id="point-size" type="range" min="3" max="36" value="10">
          <label class="field" for="line-width">线条粗细 <output id="line-width-value">4</output> px</label><input id="line-width" type="range" min="1" max="16" value="4">
        </details>
        <div id="fps-area" hidden><label class="field" for="fps">连续推理目标 FPS <span id="fps-value">2</span></label><input id="fps" type="range" min="0.5" max="10" step="0.5" value="2"><p class="hint">每次只处理一帧；模型耗时较长时实际 FPS 可能低于设定值。</p></div>
      </div>
      <button class="primary" id="submit" type="submit">运行单帧推理 →</button>
      <button class="ghost" id="live-toggle" type="button" hidden style="width:100%;margin-top:8px">开启连续推理</button>
      <p class="status" id="status" role="status" aria-live="polite">选择图片或打开摄像头开始。</p>
    </form>
  </section>
  <section class="panel"><div class="panel-head"><h2>可视化工作台</h2><span id="source-indicator">等待图像输入</span></div>
    <div class="viewer"><div class="viewport" id="viewport"><div class="empty" id="empty"><span class="icon">◎</span>选择本地图片，或开启摄像头<br>预测点、目标框和热图将在这里叠加显示</div><div class="stage" id="stage" hidden><img id="preview" alt="输入图片"><video id="camera" autoplay muted playsinline></video><canvas id="overlay"></canvas></div></div>
      <div class="legend" id="legend" hidden><span><i class="dot" style="background:#f55c60"></i>热图</span><span><i class="dot" style="background:#2965ed"></i>Head mask</span><span><i class="dot" style="background:#40efc2"></i>Query point</span><span><i class="dot" style="background:#67b9ff"></i>Query bbox</span><span><i class="dot" style="background:#ffe07e"></i>Text point / bbox</span></div>
    </div>
    <div class="results" id="results" hidden><h3>推理结果</h3><div class="result-grid" id="result-grid"></div><details id="raw-details"><summary>JSON 结果（热图矩阵省略）</summary><pre id="raw"></pre></details></div>
  </section>
</main>
<div class="footnote">无身份验证，仅建议在可信网络使用 · Mac 摄像头需 HTTPS 或 localhost 安全上下文</div>
<script>
const $ = id => document.getElementById(id);
const fileInput = $('image');
const video = $('camera');
const preview = $('preview');
const stage = $('stage');
const overlay = $('overlay');
const status = $('status');
const submit = $('submit');
const modalities = [...document.querySelectorAll('#modalities input')];
let mode = 'upload', stream = null, previewUrl = null, live = false, timer = null, busy = false, session = 0, lastResult = null;
const templates = {
  GTL_POINT: s => `Where is ${s} looking at? Output only its normalized point as (x,y), using integer coordinates from 0 to 1000.`,
  GTL_BOX: s => `Where is ${s} looking at? Output only its normalized bounding box as [x1,y1,x2,y2], using integer coordinates from 0 to 1000.`,
  GTL_B2P: s => `Locate the gaze target of the person with head box ${s}. Output only its normalized point as (x,y), using integer coordinates from 0 to 1000.`,
  GTD: s => `What is ${s} looking at?`,
  GSL: s => `Find the gaze source for ${s}. Output only the person's normalized head bounding box as [x1,y1,x2,y2], using integer coordinates from 0 to 1000. If multiple people satisfy the condition, provide all of their head bounding boxes.`,
  GSD: s => `Who is looking at ${s}? Provide all gaze sources that satisfy the condition.`,
  GCD: s => `Is ${s} looking at the camera?`,
  GDO: s => `Is the head of ${s} closer to the camera than what the person is looking at?`,
  GDR: s => `From the camera's perspective, relative to the head of ${s}, is the gaze target left or right in the image, and closer to or farther from the camera?`
};
function setStatus(message, error=false) { status.textContent = message; status.className = error ? 'status error' : 'status'; }
function taskCode() { return $('task').value === 'GTL' ? $('gtl-format').value : $('task').value; }
function subjectValue() { return ['GSL','GSD'].includes(taskCode()) ? ($('subject').value.trim() || 'the target object') : ($('source').value.trim() || 'the person'); }
function applyPrompt() { $('prompt').value = templates[taskCode()](subjectValue()); }
function updateTask() {
  const task = $('task').value, gtl = task === 'GTL';
  $('gtl-format-area').hidden = !gtl;
  $('source-area').hidden = ['GSL','GSD'].includes(task);
  $('target-area').hidden = !['GSL','GSD'].includes(task);
  for (const m of modalities) {
    m.disabled = !gtl && !['text', 'head_mask'].includes(m.value);
    m.checked = gtl ? m.value !== 'head_mask' : m.value === 'text';
  }
  applyPrompt();
}
$('task').addEventListener('change', updateTask);
$('gtl-format').addEventListener('change', updateTask);
$('subject').addEventListener('input', applyPrompt);
$('source').addEventListener('input', applyPrompt);
$('fps').addEventListener('input', () => { $('fps-value').textContent = $('fps').value; });
for (const id of ['heatmap-alpha','head-alpha','point-size','line-width']) {
  $(id).addEventListener('input', () => {
    $(id+'-value').textContent = $(id).value + (id.endsWith('alpha') ? '%' : '');
    if (lastResult) drawOverlay(lastResult);
  });
}
updateTask();
function stopLive() {
  live = false;
  clearTimeout(timer);
  timer = null;
  $('live-toggle').textContent = '开启连续推理';
}
function clearResult() {
  lastResult = null;
  $('results').hidden = true;
  $('legend').hidden = true;
  overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
}
function showStage(show) { stage.hidden = !show; $('empty').hidden = show; }
function stopCamera() {
  stopLive(); session++;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null; video.srcObject = null; video.style.display = 'none';
  $('camera-close').disabled = true; $('camera-open').disabled = false;
  $('live-toggle').hidden = true;
}
function switchMode(next) {
  if (mode === 'camera') stopCamera();
  mode = next;
  $('fps-area').hidden = next !== 'camera';
  $('mode-upload').classList.toggle('active', next === 'upload');
  $('mode-camera').classList.toggle('active', next === 'camera');
  $('upload-area').style.display = next === 'upload' ? 'block' : 'none';
  $('camera-actions').style.display = next === 'camera' ? 'flex' : 'none';
  $('camera-hint').hidden = next !== 'camera';
  preview.style.display = next === 'upload' && fileInput.files.length ? 'block' : 'none';
  $('source-indicator').textContent = next === 'camera' ? '摄像头未开启' : (fileInput.files[0]?.name || '等待图像输入');
  showStage(next === 'upload' && !!fileInput.files.length);
  clearResult(); setStatus(next === 'camera' ? '打开摄像头后可单帧或连续推理。' : '选择图片后即可开始推理。');
}
$('mode-upload').addEventListener('click', () => switchMode('upload'));
$('mode-camera').addEventListener('click', () => switchMode('camera'));
fileInput.addEventListener('change', () => {
  session++;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = fileInput.files[0];
  if (!file) { showStage(false); return; }
  if (file.size > 12 * 1024 * 1024) { fileInput.value = ''; showStage(false); setStatus('图片不能超过 12 MB。', true); return; }
  previewUrl = URL.createObjectURL(file);
  preview.src = previewUrl;
  preview.style.display = 'block';
  $('source-indicator').textContent = file.name;
  showStage(true); clearResult(); setStatus('图片已就绪，可以开始推理。');
});
preview.addEventListener('load', () => { if (lastResult) drawOverlay(lastResult); });
$('camera-open').addEventListener('click', async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus('浏览器摄像头要求 HTTPS 或 localhost；可在 Mac 上通过 SSH -L 8000:localhost:8000 端口转发后访问 http://localhost:8000/。', true);
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio:false, video:{facingMode:'user',width:{ideal:1280},height:{ideal:720}}});
    if (mode !== 'camera') { stopCamera(); return; }
    video.srcObject = stream;
    await video.play();
    preview.style.display = 'none'; video.style.display = 'block';
    $('camera-open').disabled = true; $('camera-close').disabled = false;
    $('live-toggle').hidden = false;
    $('source-indicator').textContent = '摄像头 · 在线';
    showStage(true); clearResult(); setStatus('摄像头已开启。选择单帧推理或连续推理。');
  } catch (error) { stopCamera(); setStatus('无法打开摄像头：' + (error.message || error), true); }
});
$('camera-close').addEventListener('click', () => { stopCamera(); showStage(false); clearResult(); $('source-indicator').textContent = '摄像头未开启'; setStatus('摄像头已关闭。'); });
window.addEventListener('pagehide', stopCamera);
function cameraFrame() {
  const w = video.videoWidth, h = video.videoHeight;
  if (!w || !h) throw new Error('摄像头画面尚未准备好');
  const scale = Math.min(1, 960 / Math.max(w,h));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(w*scale); canvas.height = Math.round(h*scale);
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg',.82).split(',')[1];
}
function readFileBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = () => reject(new Error('读取图片失败'));
    reader.readAsDataURL(file);
  });
}
function renderResults(data) {
  const grid = $('result-grid'); grid.replaceChildren();
  const values = [
    ['prediction','文本回答（点 / 框自动可视化）'],['query_point_text','Query point · 0–1000'],
    ['query_box_text','Query bbox · 0–1000'],['heatmap_argmax_text','Heatmap 峰值 · 0–1000']
  ];
  for (const [key,label] of values) {
    if (!(key in data)) continue;
    const tile = document.createElement('div'), title = document.createElement('b'), value = document.createElement('span');
    tile.className = 'tile'; title.textContent = label; value.textContent = data[key] || '模型未生成坐标';
    tile.append(title,value); grid.append(tile);
  }
  if (!grid.children.length) { const tile=document.createElement('div'); tile.className='tile'; tile.textContent='预测已完成，结果显示在画面叠加层中。'; grid.append(tile); }
  const compact = {...data}; delete compact.heatmap; delete compact.head_mask;
  $('raw').textContent = JSON.stringify(compact,null,2);
  $('results').hidden = false;
  $('legend').hidden = false;
  lastResult = data; drawOverlay(data);
}
function drawOverlay(data) {
  const w = mode === 'camera' ? video.videoWidth : preview.naturalWidth;
  const h = mode === 'camera' ? video.videoHeight : preview.naturalHeight;
  if (!w || !h) return;
  overlay.width = w; overlay.height = h;
  const ctx = overlay.getContext('2d');
  const displayScale = w / (stage.getBoundingClientRect().width || w);
  function overlayGrid(grid, opacity, colors) {
    if (!Array.isArray(grid) || !grid.length || !Array.isArray(grid[0]) || !grid[0].length || opacity<=0) return;
    const gh=grid.length, gw=grid[0].length, small=document.createElement('canvas');
    small.width=gw; small.height=gh;
    const smallCtx=small.getContext('2d'), pixels=smallCtx.createImageData(gw,gh);
    const values=grid.flat().filter(Number.isFinite);
    if (!values.length) return;
    const min=Math.min(...values), max=Math.max(...values), range=max-min;
    for (let y=0;y<gh;y++) for (let x=0;x<gw;x++) {
      const raw=grid[y][x], v=colors ? (range>1e-7 ? Math.max(0,Math.min(1,(raw-min)/range)) : 0) : Math.max(0,Math.min(1,raw));
      const i=(y*gw+x)*4;
      if (colors) {
        pixels.data[i]=Math.round(255*Math.max(0,Math.min(1,1.5-Math.abs(4*v-3))));
        pixels.data[i+1]=Math.round(255*Math.max(0,Math.min(1,1.5-Math.abs(4*v-2))));
        pixels.data[i+2]=Math.round(255*Math.max(0,Math.min(1,1.5-Math.abs(4*v-1))));
        pixels.data[i+3]=Math.round(255*(opacity/100)*Math.min(1,v*3));
      } else {
        pixels.data[i]=30; pixels.data[i+1]=100; pixels.data[i+2]=245;
        pixels.data[i+3]=Math.round(255*(opacity/100)*Math.max(0,(v-.15)/.85));
      }
    }
    smallCtx.putImageData(pixels,0,0);
    ctx.imageSmoothingEnabled=true; ctx.drawImage(small,0,0,w,h);
  }
  overlayGrid(data.heatmap, Number($('heatmap-alpha').value), true);
  overlayGrid(data.head_mask, Number($('head-alpha').value), false);
  function point(coords,color,label) {
    if (!Array.isArray(coords) || coords.length!==2 || coords.some(v=>!Number.isFinite(v)||v<0||v>1)) return;
    const x=coords[0]*w,y=coords[1]*h,r=Number($('point-size').value)*displayScale;
    const line=Number($('line-width').value)*displayScale;
    ctx.strokeStyle='#0f1d32';ctx.lineWidth=line+2*displayScale;
    ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.stroke();
    ctx.strokeStyle=color;ctx.lineWidth=line;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.stroke();
    ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,Math.max(2*displayScale,r*.3),0,Math.PI*2);ctx.fill();
    ctx.font=`bold ${Math.max(13*displayScale,r*1.5)}px sans-serif`;
    ctx.fillStyle=color;ctx.fillText(label,Math.min(x+r*1.5,w-85*displayScale),Math.max(y-r*1.2,22*displayScale));
  }
  function box(coords,color) {
    if (!Array.isArray(coords) || coords.length!==4 || coords.some(v=>!Number.isFinite(v)||v<0||v>1)) return;
    const [x1,y1,x2,y2]=coords;ctx.strokeStyle=color;ctx.lineWidth=Number($('line-width').value)*displayScale;
    ctx.strokeRect(Math.min(x1,x2)*w,Math.min(y1,y2)*h,Math.abs(x2-x1)*w,Math.abs(y2-y1)*h);
  }
  box(data.query_box_xy01,'#67b9ff');
  if (Array.isArray(data.text_bboxes_xy1000)) {
    for (const coords of data.text_bboxes_xy1000) box(coords.map(v=>v/1000),'#ffe07e');
  } else if (data.text_bbox_xy1000) box(data.text_bbox_xy1000.map(v=>v/1000),'#ffe07e');
  point(data.query_point_xy01,'#40efc2','Query');
  if (data.text_point_xy1000) point(data.text_point_xy1000.map(v=>v/1000),'#ffe07e','Text');
}
async function runInference() {
  timer = null;
  if (busy) {
    if (live && stream) timer = setTimeout(runInference, 100);
    return;
  }
  const cameraMode = mode === 'camera';
  if (cameraMode && !stream) { setStatus('请先打开摄像头。',true); stopLive(); return; }
  if (!cameraMode && !fileInput.files[0]) { setStatus('请先上传图片。',true); return; }
  const selected = modalities.filter(m=>m.checked&&!m.disabled).map(m=>m.value);
  if (!selected.length) { setStatus('请至少选择一种输出模态。',true); stopLive(); return; }
  const prompt = $('prompt').value.trim();
  if (!prompt) { setStatus('请填写问题。',true); stopLive(); return; }
  const tokens = Number($('tokens').value);
  if (!Number.isInteger(tokens) || tokens<1 || tokens>512) { setStatus('token 数必须为 1–512。',true); stopLive(); return; }
  const current = session, started = performance.now();
  busy=true; submit.disabled=true; setStatus('模型推理中，请稍候…');
  try {
    const imageBase64 = cameraMode ? cameraFrame() : await readFileBase64(fileInput.files[0]);
    const response = await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image_base64:imageBase64,prompt:prompt,task:taskCode(),output_modalities:selected,max_new_tokens:tokens})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
    if (current===session) { renderResults(data); setStatus(live ? '连续推理进行中 · 画面按帧更新' : '推理完成。'); }
  } catch (error) {
    if (current===session) { setStatus(error.message || '请求失败',true); stopLive(); }
  } finally {
    busy=false; submit.disabled=false;
    if (live && stream && !timer) {
      const interval = 1000 / Number($('fps').value);
      timer = setTimeout(runInference, Math.max(0, interval - (performance.now() - started)));
    }
  }
}
$('form').addEventListener('submit', e => {e.preventDefault(); runInference();});
$('live-toggle').addEventListener('click', () => {
  if (live) { stopLive(); setStatus('连续推理已暂停。'); return; }
  if (!stream) { setStatus('请先打开摄像头。',true); return; }
  live=true; $('live-toggle').textContent='暂停连续推理';
  if (!busy) runInference();
});
</script>
</body>
</html>
"""


class InferenceHandler(BaseHTTPRequestHandler):
    def send_json(self, status: int, data: dict) -> None:
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path == "/":
            payload = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == "/health":
            self.send_json(200, {"status": "ready"})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/predict":
            self.send_json(404, {"error": "not found"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Content-Type must be application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_json(411, {"error": "Content-Length required"})
            return
        if length < 1 or length > MAX_REQUEST_BYTES:
            self.send_json(413, {"error": "request too large or empty"})
            return
        try:
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("expected JSON object")
            image_base64 = request.get("image_base64")
            if not isinstance(image_base64, str):
                raise ValueError("image_base64 must be a base64 string")
            if len(image_base64) > (MAX_IMAGE_BYTES + 2) // 3 * 4:
                raise ValueError("image too large")
            image = decode_image(base64.b64decode(image_base64, validate=True))
            task = request.get("task", "GTL_POINT")
            question = request.get("prompt")
            if not isinstance(question, str) or not isinstance(task, str):
                raise ValueError("task and prompt must be strings")
            model_prompt = prepare_prompt(task.upper(), question)
            with self.server.predict_lock:
                prediction = self.server.predictor.predict(
                    image, model_prompt, task=task,
                    max_new_tokens=request.get("max_new_tokens", 128),
                    include_heatmap=request.get("include_heatmap", False),
                    output_modalities=request.get("output_modalities"),
                )
            if "prediction" in prediction and task.upper() in _MC_Q_CHOICES:
                prediction["prediction"] = display_answer(
                    task.upper(), question.split(_MC_Q_SUFFIX, 1)[0].strip(), prediction["prediction"]
                )
        except (ValueError, UnicodeDecodeError, binascii.Error, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        except Exception:
            logging.exception("model inference failed")
            self.send_json(500, {"error": "model inference failed"})
            return
        self.send_json(200, prediction)


def main() -> None:
    parser = argparse.ArgumentParser(description="LookAnything HTTP inference service")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default=None)
    parser.add_argument("--min-pixels", type=int, default=28 * 28 * 16)
    parser.add_argument("--max-pixels", type=int, default=28 * 28 * 576)
    args = parser.parse_args()
    predictor = Predictor(args.checkpoint, device=args.device, dtype=args.dtype,
                          min_pixels=args.min_pixels, max_pixels=args.max_pixels)
    server = ThreadingHTTPServer((args.host, args.port), InferenceHandler)
    server.predictor = predictor
    server.predict_lock = threading.Lock()
    print(f"Ready at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
