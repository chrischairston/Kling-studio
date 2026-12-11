import os
import json
import asyncio
import secrets
from urllib.parse import urlparse, parse_qs
from typing import Optional
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Body, UploadFile, File, Header, HTTPException, Depends
from fastapi.responses import StreamingResponse, HTMLResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# ---------- Settings (read from environment variables) ----------
PIKA_BASE = "https://api.dev.pika.art"
PIKA_API_KEY = os.environ.get("PIKA_API_KEY")
STUDIO_PASSWORD = os.environ.get("STUDIO_PASSWORD")
MCP_SECRET_PATH = os.environ.get("MCP_SECRET_PATH")
DOWNLOAD_HOSTS = [h.strip() for h in os.environ.get("DOWNLOAD_HOSTS", "").split(",") if h.strip()]
MAX_IMAGE_BYTES = 20 * 1024 * 1024
REFERENCE_MODEL = os.environ.get(
    "PIKA_REFERENCE_MODEL",
    "bytedance/seedream-5.0-flash/image-to-image",
)

for name, value in [
    ("PIKA_API_KEY", PIKA_API_KEY),
    ("STUDIO_PASSWORD", STUDIO_PASSWORD),
    ("MCP_SECRET_PATH", MCP_SECRET_PATH),
]:
    if not value:
        raise RuntimeError(f"Environment variable {name} is not set.")

mcp = FastMCP(
    "Kling Image Animator",
    stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


# ---------- Helpers ----------
def validate_https_url(url: str):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("A valid HTTPS image URL is required.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials are not allowed.")


def detect_image_type(content: bytes) -> str:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def require_password(x_studio_password: Optional[str] = Header(None)):
    """Blocks web requests that don't send the correct studio password."""
    if not x_studio_password or not secrets.compare_digest(x_studio_password, STUDIO_PASSWORD):
        raise HTTPException(status_code=401, detail="Wrong or missing studio password.")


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


# ---------- Tools Claude can use ----------
@mcp.tool()
async def generate_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    reference_image_urls: Optional[list[str]] = None,
    frame_type: str = "start",
    previous_frame_url: Optional[str] = None,
) -> str:
    """Generate a start or end frame image using low-cost Seedream models with optional character references and automatic polling."""
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}

    if reference_image_urls:
        if frame_type not in ("start", "end"):
            raise ValueError("Frame type must be 'start' or 'end'.")
        if aspect_ratio not in ("9:16", "16:9", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"):
            raise ValueError("Unsupported aspect ratio.")

        image_urls = list(reference_image_urls)
        if frame_type == "end":
            if not previous_frame_url:
                raise ValueError("An approved start frame URL is required for end-frame generation.")
            image_urls.insert(0, previous_frame_url)

        image_urls = list(dict.fromkeys(image_urls))
        if len(image_urls) > 10:
            raise ValueError("A maximum of 10 references is supported.")
        for url in image_urls:
            validate_https_url(url)

        identity_instruction = (
            "Create one cinematic photographic frame, not a character sheet or collage. "
            "Preserve the established character's facial identity, skin tone, hair, age, physique, "
            "costume, and distinguishing features. Use the supplied images as visual reference. "
        )
        if frame_type == "end":
            identity_instruction += (
                "The first reference is the approved start frame. Maintain scene continuity, "
                "lighting, wardrobe, environment, and character identity while implementing "
                "the requested change in action. "
            )

        payload = {
            "prompt": f"{identity_instruction}\n\n{prompt.strip()}",
            "image_urls": image_urls,
            "aspect_ratio": aspect_ratio,
        }
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
            r = await client.post(f"{PIKA_BASE}/v1/media/{REFERENCE_MODEL}", headers=headers, json=payload)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
            request_id = r.json().get("id")
            if not request_id:
                raise RuntimeError("Pika did not return a job ID.")
            url = await wait_and_get_url(request_id)
            return json.dumps({
                "status": "completed",
                "image_url": url,
                "frame_type": frame_type,
                "aspect_ratio": aspect_ratio,
                "model": REFERENCE_MODEL,
            })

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
            errors.append(f"{path} -> {r.status_code}: {r.text[:120]}")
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


@mcp.tool()
async def check_generation_status(request_id: str) -> str:
    """Check the current status or retrieve the final URL of a generation job by ID."""
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        r = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}", headers=headers)
        r.raise_for_status()
        job = r.json()
        status = job.get("status")
        if status == "completed":
            cr = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}/content", headers=headers)
            cr.raise_for_status()
            return json.dumps({"status": "completed", "url": cr.json().get("url")})
        return json.dumps({"status": status, "error": job.get("error")})


# ---------- Web app ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="Kling Image Animator", lifespan=lifespan)


@app.post("/api/upload", dependencies=[Depends(require_password)])
async def upload_existing_image(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 20 MB.")
    content_type = file.content_type or detect_image_type(content)
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        r1 = await client.post(
            f"{PIKA_BASE}/v1/media/uploads",
            headers=headers,
            json={"content_type": content_type, "size_bytes": len(content)},
        )
                    r1.raise_for_status()
            up_data = r1.json()
            print("Pika upload response keys:", list(up_data.keys()))
            upload_url = up_data["upload_url"]
            public_url = up_data.get("url") or up_data.get("file_url") or up_data.get("image_url")

            signed = parse_qs(urlparse(upload_url).query).get("X-Amz-SignedHeaders", [""])[0]
            print("Signed headers:", signed)

            put_headers = {"Content-Type": content_type}
            if "cache-control" in signed.split(";"):
                # Replace with the value Pika signed with (see the logs and Pika's docs)
                put_headers["Cache-Control"] = up_data.get("cache_control", "")

            r2 = await client.put(upload_url, content=content, headers=put_headers)
            if r2.status_code >= 400:
                print("R2 rejected upload:", r2.status_code, r2.text[:1000])
                raise HTTPException(502, f"Storage upload failed ({r2.status_code}). Check server logs.")
            return {"status": "completed", "image_url": public_url}

@app.post("/api/image", dependencies=[Depends(require_password)])
async def rest_generate_image(data: dict = Body(...)):
    res = await generate_image(prompt=data["prompt"], aspect_ratio=data.get("aspect_ratio", "16:9"))
    return json.loads(res)


@app.post("/api/video", dependencies=[Depends(require_password)])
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


@app.get("/download", dependencies=[Depends(require_password)])
async def download_video(url: str):
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in DOWNLOAD_HOSTS:
        raise HTTPException(status_code=400, detail="This download address is not allowed. Set DOWNLOAD_HOSTS.")

    async def stream():
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("GET", url) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk

    return StreamingResponse(
        stream(),
        media_type="video/mp4",
        headers={"Content-Disposition": "attachment; filename=video.mp4"},
    )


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
<h3>Option B: Generate Frame</h3>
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
let PW = null;
function pw() {
  if (!PW) PW = prompt('Enter the studio password:');
  return PW || '';
}
function authHeaders(extra) {
  return Object.assign({ 'X-Studio-Password': pw() }, extra || {});
}
function renderFrameResult(targetId, url) {
  document.getElementById(targetId).innerHTML = '<p style="word-break:break-all;font-size:12px;color:#9ca3af;">' + url + '</p><img src="' + url + '"><button class="sec" onclick="document.getElementById(\\'startUrl\\').value=\\'' + url + '\\'">Set as Start Frame</button><button class="sec" onclick="document.getElementById(\\'endUrl\\').value=\\'' + url + '\\'">Set as End Frame</button>';
}
async function upImg() {
  const file = document.getElementById('fileInput').files[0];
  if (!file) return alert('Pick an image first');
  const btn = document.getElementById('upBtn'); btn.disabled = true; btn.innerText = 'Uploading...';
  try {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/api/upload', { method: 'POST', headers: authHeaders(), body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('upOut', d.image_url);
  } catch(e) { alert('Upload Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Upload & Get Public URL';
}
async function genImg() {
  const btn = document.getElementById('imgBtn'); btn.disabled = true; btn.innerText = 'Generating Frame...';
  try {
    const r = await fetch('/api/image', { method: 'POST', headers: authHeaders({'Content-Type': 'application/json'}),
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
    const r = await fetch('/api/video', { method: 'POST', headers: authHeaders({'Content-Type': 'application/json'}),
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
    document.getElementById('vidOut').innerHTML = '<video controls src="' + d.video_url + '"></video><button onclick="downloadVid(\\'' + d.video_url + '\\')">Download MP4</button>';
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Video';
}
async function downloadVid(url) {
  try {
    const r = await fetch('/download?url=' + encodeURIComponent(url), { headers: authHeaders() });
    if (!r.ok) throw new Error('Download failed (' + r.status + ')');
    const blob = await r.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = 'video.mp4'; a.click();
  } catch(e) { alert(e); }
}
</script>
</body>
</html>"""


# The MCP (Claude connection) lives at /<MCP_SECRET_PATH>/mcp
# The secret path acts as the password for Claude's connection.
app.mount("/" + MCP_SECRET_PATH, mcp.streamable_http_app())
