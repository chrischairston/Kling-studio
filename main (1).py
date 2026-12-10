import os
import json
import asyncio
from typing import Optional
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Body, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

PIKA_BASE = "https://api.dev.pika.art"
PIKA_API_KEY = os.environ.get("PIKA_API_KEY")

mcp = FastMCP(
    "Kling Image Animator",
    stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

async def wait_and_get_url(request_id: str) -> str:
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        for _ in range(150):
            r = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}", headers=headers)
            r.raise_for_status()
            job = r.json()
            if job.get("status") == "completed":
                cr = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}/content", headers=headers)
                cr.raise_for_status()
                return cr.json().get("url")
            if job.get("status") == "failed":
                raise RuntimeError(str(job.get("error")))
            await asyncio.sleep(3)
    raise TimeoutError("Pika job timed out.")

@mcp.tool()
async def generate_image(prompt: str, aspect_ratio: str = "16:9") -> str:
    """Generate a start or end frame image using Seedream 5.0 Lite first (cheaper) and return its URL."""
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    candidates = [
        ("bytedance/seedream-5.0-lite/text-to-image", {"prompt": prompt.strip(), "aspect_ratio": aspect_ratio}),
        ("bytedance/seedream-4.5/text-to-image", {"prompt": prompt.strip(), "aspect_ratio": aspect_ratio}),
    ]
    errors = []
    async with httpx.AsyncClient(timeout=60) as client:
        for path, payload in candidates:
            r = await client.post(f"{PIKA_BASE}/v1/media/{path}", headers=headers, json=payload)
            if r.status_code == 200 and "application/json" in r.headers.get("content-type", ""):
                data = r.json()
                if data.get("id"):
                    url = await wait_and_get_url(data["id"])
                    return json.dumps({"status": "completed", "image_url": url})
            errors.append(f"{path} -> {r.status_code} (loc={r.headers.get('location')}): {r.text[:120]}")
    raise RuntimeError(" | ".join(errors))

@mcp.tool()
async def generate_video(
    prompt: str,
    start_image_url: str,
    end_image_url: Optional[str] = None,
    duration: int = 5,
    resolution: str = "720p",
    audio: str = "off",
    model: str = "kling",
) -> str:
    """Animate 1 or 2 frame URLs into a 5s or 10s Kling or Pika video."""
    dur = 10 if duration == 10 else 5
    res = "1080p" if resolution == "1080p" else "720p"
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        if model.lower() == "pika":
            ep = f"{PIKA_BASE}/v1/media/pika/pikaframes/image-to-video"
            body = {
                "image_urls": [start_image_url, end_image_url] if end_image_url else [start_image_url],
                "prompt": prompt.strip(),
                "duration": dur,
                "resolution": res,
            }
            r = await client.post(ep, headers=headers, json=body)
        else:
            ep = f"{PIKA_BASE}/v1/media/kling/kling-3.0/image-to-video"
            body = {
                "image_url": start_image_url,
                "prompt": prompt.strip(),
                "duration": dur,
                "resolution": res,
                "audio": "on" if audio == "on" else "off",
            }
            if end_image_url:
                body["tail_image_url"] = end_image_url
            r = await client.post(ep, headers=headers, json=body)
            if r.status_code == 422 and end_image_url:
                body.pop("tail_image_url", None)
                r = await client.post(ep, headers=headers, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        video_url = await wait_and_get_url(r.json()["id"])
    return json.dumps({"status": "completed", "video_url": video_url, "download_url": video_url})

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(title="Kling Image Animator", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/api/upload")
async def upload_existing_image(file: UploadFile = File(...)):
    """2-step Pika presigned upload for saved ChatGPT character/frame images."""
    content = await file.read()
    content_type = file.content_type or "image/png"
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        r1 = await client.post(
            f"{PIKA_BASE}/v1/media/uploads",
            headers=headers,
            json={"content_type": content_type, "size_bytes": len(content)},
        )
        r1.raise_for_status()
        up_data = r1.json()
        upload_url = up_data["upload_url"]
        public_url = up_data.get("url") or up_data.get("file_url") or up_data.get("image_url")
        r2 = await client.put(upload_url, content=content, headers={"Content-Type": content_type})
        r2.raise_for_status()
        return {"status": "completed", "image_url": public_url}

@app.post("/api/image")
async def rest_generate_image(data: dict = Body(...)):
    res = await generate_image(
        prompt=data["prompt"],
        aspect_ratio=data.get("aspect_ratio", "16:9"),
    )
    return json.loads(res)

@app.post("/api/video")
async def rest_generate_video(data: dict = Body(...)):
    res = await generate_video(
        prompt=data["prompt"],
        start_image_url=data["start_image_url"],
        end_image_url=data.get("end_image_url") or None,
        duration=int(data.get("duration", 5)),
        resolution=data.get("resolution", "720p"),
        audio=data.get("audio", "off"),
        model=data.get("model", "kling"),
    )
    return json.loads(res)

@app.get("/studio", response_class=HTMLResponse)
async def studio_ui():
    return """<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kling & Seedream Studio</title>
<style>
body { font-family: sans-serif; background: #111; color: #eee; padding: 16px; max-width: 600px; margin: auto; }
input, textarea, select, button { width: 100%; padding: 10px; margin: 6px 0 14px; border-radius: 6px; border: 1px solid #333; background: #222; color: #fff; box-sizing: border-box; }
button { background: #2563eb; font-weight: bold; border: none; cursor: pointer; }
button.sec { background: #374151; margin-top: 4px; }
button:disabled { background: #555; }
.card { background: #1a1a1a; padding: 14px; border-radius: 8px; margin-bottom: 20px; border: 1px solid #2a2a2a; }
img, video { width: 100%; border-radius: 6px; margin-top: 10px; }
</style>
</head>
<body>
<h2>Kling & Seedream Studio</h2>
<div class="card">
<h3>Option A: Upload Saved Image</h3>
<input type="file" id="fileInput" accept="image/*">
<button id="upBtn" onclick="upImg()">Upload & Get Public URL</button>
<div id="upOut"></div>
</div>
<div class="card">
<h3>Option B: Generate Frame (Seedream 5.0 Lite)</h3>
<textarea id="imgPrompt" rows="3" placeholder="Paste Start or End Frame prompt here..."></textarea>
<select id="aspect"><option value="16:9">16:9</option><option value="9:16">9:16</option><option value="1:1">1:1</option></select>
<button id="imgBtn" onclick="genImg()">Generate Frame</button>
<div id="imgOut"></div>
</div>
<div class="card">
<h3>Animate Video (Kling 3.0 / Pika)</h3>
<input id="startUrl" placeholder="Start Image URL (Required)">
<input id="endUrl" placeholder="End Image URL (Optional)">
<textarea id="vidPrompt" rows="3" placeholder="Motion prompt..."></textarea>
<select id="model"><option value="kling">Kling 3.0</option><option value="pika">Pikaframes</option></select>
<select id="dur"><option value="5">5 Seconds</option><option value="10">10 Seconds</option></select>
<select id="res"><option value="720p">720p</option><option value="1080p">1080p</option></select>
<select id="audio"><option value="off">Audio Off</option><option value="on">Audio On (Kling)</option></select>
<button id="vidBtn" onclick="genVid()">Generate Video</button>
<div id="vidOut"></div>
</div>
<script>
function renderFrameResult(targetId, url) {
  document.getElementById(targetId).innerHTML = '<p style="word-break:break-all;font-size:12px;color:#9ca3af;">' + url + '</p><img src="' + url + '"><button class="sec" onclick="document.getElementById(\'startUrl\').value=\'' + url + '\'">Set as Start Frame</button><button class="sec" onclick="document.getElementById(\'endUrl\').value=\'' + url + '\'">Set as End Frame</button>';
}
async function upImg() {
  const file = document.getElementById('fileInput').files[0];
  if (!file) return alert('Pick an image first');
  const btn = document.getElementById('upBtn'); btn.disabled = true; btn.innerText = 'Uploading...';
  try {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('upOut', d.image_url);
  } catch(e) { alert('Upload Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Upload & Get Public URL';
}
async function genImg() {
  const btn = document.getElementById('imgBtn'); btn.disabled = true; btn.innerText = 'Generating Frame...';
  try {
    const r = await fetch('/api/image', { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ prompt: document.getElementById('imgPrompt').value, aspect_ratio: document.getElementById('aspect').value }) });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('imgOut', d.image_url);
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Frame';
}
async function genVid() {
  const btn = document.getElementById('vidBtn'); btn.disabled = true; btn.innerText = 'Generating Video (1-3 mins)...';
  try {
    const r = await fetch('/api/video', { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        start_image_url: document.getElementById('startUrl').value,
        end_image_url: document.getElementById('endUrl').value,
        prompt: document.getElementById('vidPrompt').value,
        model: document.getElementById('model').value,
        duration: document.getElementById('dur').value,
        resolution: document.getElementById('res').value,
        audio: document.getElementById('audio').value
      }) });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    document.getElementById('vidOut').innerHTML = '<video controls src="' + d.video_url + '"></video><a href="/download?url=' + encodeURIComponent(d.video_url) + '"><button>Download MP4</button></a>';
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Video';
}
</script>
</body>
</html>"""

@app.get("/download")
async def download_video(url: str):
    async def stream():
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("GET", url) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk
    return StreamingResponse(stream(), media_type="video/mp4", headers={"Content-Disposition": "attachment; filename=video.mp4"})

app.mount("/", mcp.streamable_http_app())
