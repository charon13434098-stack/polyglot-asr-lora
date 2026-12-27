"""Loopback-only audio demo. Only model inference is serialized."""

from __future__ import annotations

import itertools
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter

import numpy as np

from polyglot_asr.export.runtime import RATE, EdgeModel, decode_audio, load_transcriber
from polyglot_asr.metrics.mer import split_tokens_by_script, tokenize_mixed
from polyglot_asr.metrics.normalizer import TextNormalizer

MAX_BYTES = 32 * 1024**2
READ_TIMEOUT = 30


def chunk_audio_samples(
    samples,
    sample_rate=RATE,
    max_seconds=28.0,
    search_seconds=4.0,
    silence_threshold=0.015,
):
    """Cut at the last quiet 30 ms window near the limit, preserving every sample."""
    data = np.asarray(samples)
    if (
        data.ndim != 1
        or sample_rate <= 0
        or max_seconds <= 0
        or search_seconds < 0
        or silence_threshold < 0
    ):
        raise ValueError(
            "Expected mono samples, positive rate and valid chunk parameters"
        )
    limit = int(sample_rate * max_seconds)
    if not limit:
        raise ValueError("Chunk length below one sample")
    window = max(1, round(sample_rate * 0.03))
    frames = min(limit // 2, int(sample_rate * search_seconds)) // window
    chunks = []
    start = 0
    while len(data) - start > limit:
        end = start + limit
        if frames:
            tail = (
                data[end - frames * window : end]
                .astype(np.float64)
                .reshape(frames, window)
            )
            quiet = np.flatnonzero(np.mean(tail**2, axis=1) <= silence_threshold**2)
            if len(quiet):
                end -= (frames - 1 - int(quiet[-1])) * window + window // 2
        chunks.append(data[start:end])
        start = end
    if start < len(data):
        chunks.append(data[start:])
    return chunks


def transcribe_clip(samples, engines, normalizer):
    duration = len(samples) / RATE
    chunks = chunk_audio_samples(samples)
    results = []
    for config, predict in engines:
        start = perf_counter()
        text = " ".join(predict(chunk) for chunk in chunks).strip()
        latency = perf_counter() - start
        tokens = tokenize_mixed(text, normalizer)
        cjk, latin = split_tokens_by_script(tokens)
        results.append(
            {
                "backend": config.backend,
                "model": config.path,
                "text": text,
                "latency_s": latency,
                "rtf": latency / duration,
                "cjk": len(cjk),
                "latin": len(latin),
                "switches": sum(
                    a.isascii() != b.isascii() for a, b in itertools.pairwise(tokens)
                ),
                "tokens": [
                    {"text": t, "script": "latin" if t.isascii() else "cjk"}
                    for t in tokens
                ],
            }
        )
    return {"duration_s": duration, "chunks": len(chunks), "results": results}


def make_server(models, port=8765, device="auto", language=None):
    if not 1 <= len(models) <= 2:
        raise ValueError("Provide one or two models")
    for model in models:
        model.verify()
    norm = TextNormalizer()
    page = _PAGE.replace(
        "@mode",
        "Mock · synthetic transcripts"
        if models[0].backend == "mock"
        else models[0].backend,
    )
    page = page.replace("@layout", "A / B" if len(models) == 2 else "Single model")

    # MLX streams are thread-local. Load and run both models on one persistent
    # worker while HTTP threads keep accepting uploads and health checks.
    worker = ThreadPoolExecutor(max_workers=1)

    class DemoServer(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            worker.shutdown(wait=True)

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(READ_TIMEOUT)
            # A socket idle timeout alone can be kept alive by trickling bytes.
            # One deadline covers the request line, headers and entire upload.
            self.deadline = threading.Timer(READ_TIMEOUT, self.expire_read)
            self.deadline.start()

        def expire_read(self):
            try:
                self.connection.shutdown(socket.SHUT_RD)
            except OSError:
                pass  # Already disconnected.

        def finish(self):
            self.deadline.cancel()
            super().finish()

        def reply(self, status, body):
            html = isinstance(body, str)
            payload = (body if html else json.dumps(body, ensure_ascii=False)).encode(
                "utf-8"
            )
            self.send_response(status)
            self.send_header(
                "Content-Type",
                ("text/html" if html else "application/json") + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, page)
            elif self.path == "/health":
                self.reply(200, {"ok": True, "models": len(engines)})
            else:
                self.reply(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if self.path not in {"/transcribe", "/api/transcribe"}:
                self.reply(404, {"error": "Unknown endpoint"})
                return
            allowed = {
                f"{host}:{self.server.server_port}"
                for host in ("127.0.0.1", "localhost")
            }
            host, origin = self.headers.get("Host"), self.headers.get("Origin")
            if host not in allowed or (origin and origin != f"http://{host}"):
                self.reply(403, {"error": "Local requests only"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size > MAX_BYTES:
                    self.reply(413, {"error": "Upload exceeds 32 MiB"})
                    return
                if size <= 0:
                    raise ValueError("Empty upload")
                data = self.rfile.read(size)
                self.deadline.cancel()
                if len(data) != size:
                    raise ValueError("Incomplete upload")
                samples = decode_audio(data, max_seconds=600)
            except (ValueError, OSError, EOFError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            try:
                result = worker.submit(transcribe_clip, samples, engines, norm).result()
            except (ValueError, RuntimeError, OSError) as exc:
                self.reply(500, {"error": str(exc)})
                return
            self.reply(200, result)

    try:
        engines = [
            (model, worker.submit(load_transcriber, model, device, language).result())
            for model in models
        ]
        return DemoServer(("127.0.0.1", port), Handler)
    except BaseException:
        worker.shutdown(wait=True)
        raise


def run_cli(args):
    if args.mock:
        models = [EdgeModel("mock", "mock", "A")]
        if args.model_b:
            models.append(EdgeModel("mock", "mock", "B"))
    else:
        if not args.model:
            raise ValueError("Supply --model or --mock")
        models = [
            EdgeModel(
                args.backend,
                precision
                or ("int8" if args.backend == "faster-whisper" else "float16"),
                path,
            )
            for path, precision in [
                (args.model, args.precision),
                (args.model_b, args.precision_b or args.precision),
            ]
            if path
        ]
    with make_server(models, args.port, args.device, args.language) as server:
        print(
            f"Open http://127.0.0.1:{server.server_port}/ · Ctrl+C stops the demo",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Polyglot ASR · Listen</title>
<style>
body{margin:auto;max-width:940px;padding:6vw 4vw;font:16px/1.55 system-ui;color:#193247;background:#f2f6f8}
header,nav,footer{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header{justify-content:space-between;font-weight:650;color:#34566f}
h1{font-size:clamp(30px,5vw,48px);letter-spacing:-.04em;line-height:1.1;margin-bottom:10px}
section,article{padding:24px;background:white;border:1px solid #d9e2ea;border-radius:18px}
section{margin:26px 0 14px}button,label{font:inherit;font-weight:600;border:0;border-radius:9px;
padding:12px 20px;background:#264db4;color:white;cursor:pointer}
label{background:#e8eefb;color:#254592}label:focus-within{outline:2px solid}
input{width:1px;opacity:0}button:disabled{opacity:.6}button.active{background:#ac2f3b}
small,#status{color:#46627a;overflow-wrap:anywhere}audio{display:block;width:100%;margin-top:14px}
audio[hidden]{display:none}main{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(100%,335px),1fr))}
article{overflow-wrap:anywhere}h2{margin:0}article p{font-size:20px}
.cjk,.latin{display:inline-block;padding:2px 5px;margin:2px 1px;border-radius:5px;font-weight:500}
.cjk{background:#dcf5e8;color:#075f4a}.latin{background:#e9e6ff;color:#48359a}
footer{border-top:1px solid #dee6eb;padding-top:15px;margin-top:18px;font-variant-numeric:tabular-nums}
</style><body><header>POLYGLOT ASR <span>@mode · @layout</span></header>
<h1>Listen across languages</h1>
<p>Record a clip or choose a file. Audio stays on this computer.</p>
<section><nav><button id="record">● Record</button>
<label>Choose file<input type="file" id="file" accept=".wav,.mp3,.m4a,.flac"></label>
<small>WAV · MP3 · M4A · FLAC · 32 MiB · 10 min</small></nav>
<audio id="player" controls hidden></audio>
<p id="status" role="status">Ready</p></section><main id="results"></main>
<script>
const by=id=>document.getElementById(id),button=by('record'),file=by('file'),statusLine=by('status');
let recorder,stream,url,context;
function add(parent,tag,text,cls=''){
 const el=document.createElement(tag);el.className=cls;el.textContent=text;parent.append(el);return el;
}
function wav(buffer){
 const n=buffer.length,out=new ArrayBuffer(44+n*2),v=new DataView(out);
 function str(i,s){for(let j=0;j<s.length;j++)v.setUint8(i+j,s.charCodeAt(j))}
 str(0,'RIFF');v.setUint32(4,36+n*2,true);str(8,'WAVEfmt ');v.setUint32(16,16,true);
 [1,1].forEach((x,i)=>v.setUint16(20+2*i,x,true));
 v.setUint32(24,buffer.sampleRate,true);v.setUint32(28,2*buffer.sampleRate,true);
 v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,n*2,true);
 const samples=buffer.getChannelData(0);
 for(let i=0;i<n;i++)v.setInt16(44+i*2,Math.max(-1,Math.min(1,samples[i]))*32767,true);
 return new Blob([out],{type:'audio/wav'});
}
function busy(on){file.disabled=button.disabled=on}
function fail(e){statusLine.textContent=e.message;busy(false)}
async function send(blob){
 busy(true);by('results').replaceChildren();statusLine.textContent='Transcribing…';
 try{
  if(blob.size>32*1024*1024)throw Error('Upload exceeds 32 MiB');
  if(url)URL.revokeObjectURL(url);
  by('player').src=url=URL.createObjectURL(blob);by('player').hidden=false;
  const res=await fetch('/api/transcribe',{method:'POST',body:blob}),data=await res.json();
  if(!res.ok)throw Error(data.error);
  statusLine.textContent=data.duration_s.toFixed(2)+' s audio · '+data.chunks+' chunk(s)';
  data.results.forEach((m,i)=>{
   const card=add(by('results'),'article','');
   add(card,'h2',(i?'B':'A')+' · '+m.backend);add(card,'small',m.model);
   add(card,'p',m.text||'No speech detected');
   const line=add(card,'div','');for(const t of m.tokens)add(line,'span',t.text,t.script);
   add(card,'span','CJK '+m.cjk,'cjk');add(card,'span','English / Latin '+m.latin,'latin');
   add(card,'small',' · '+m.switches+' switches');
   add(card,'footer',(1000*m.latency_s).toFixed(1)+' ms · RTF '+m.rtf.toFixed(4));
  });
 }catch(e){fail(e)}finally{busy(false);file.value=''}
}
file.onchange=()=>{if(file.files[0])send(file.files[0])};
button.onclick=async()=>{
 if(recorder?.state==='recording'){busy(true);recorder.stop();return}
 busy(true);
 try{
  context=new AudioContext({sampleRate:16000});
  stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1}});
  recorder=new MediaRecorder(stream);const parts=[];
  recorder.ondataavailable=e=>parts.push(e.data);
  recorder.onstop=async()=>{
   stream.getTracks().forEach(t=>t.stop());clearTimeout(limit);
   button.textContent='● Record';button.classList.remove('active');
   try{
    const bytes=await new Blob(parts).arrayBuffer(),audio=await context.decodeAudioData(bytes);
    await context.close();await send(wav(audio));
   }catch(e){fail(e)}
  };
  recorder.start();const limit=setTimeout(()=>button.click(),599000);
  button.disabled=false;button.textContent='■ Stop & transcribe';button.classList.add('active');
  statusLine.textContent='Recording…';
 }catch(e){stream?.getTracks().forEach(t=>t.stop());context?.close();fail(e)}
};
</script></body></html>"""
