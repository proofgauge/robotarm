"""Dark-mode local robotics web studio for robotarm (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
import math
import threading
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_KEYS, PRESET_LIST, get_preset, simulate, telemetry, trajectory_json
from .renderer import render_frame

_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>robotarm Studio — 6-DOF IK &amp; Torque Lab</title>
<style>
:root{--bg:#060a13;--panel:#0c1424;--border:#1e324d;--text:#e6eef8;--muted:#8aa7c7;--accent:#22d3ee}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#08101e;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#12233c;color:var(--text);border:1px solid #2b4a70;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#06b6d4;border-color:#22d3ee;color:#04101d}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#08101e;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}

:root { color-scheme: dark; }
input:focus-visible, select:focus-visible, textarea:focus-visible,
button:focus-visible, a:focus-visible {
  outline: 3px solid #88dbff;
  outline-offset: 2px;
}
@media (forced-colors: active) {
  :focus-visible { outline-color: Highlight; }
}

nav { display: none; }
aside, main { min-width: 0; }
aside { overflow-wrap: anywhere; }
aside select { min-width: 0; max-width: 100%; text-overflow: ellipsis; }
main img { box-sizing: border-box; min-width: 0; height: auto; object-fit: contain; }
@media (max-width: 800px) {
  body { flex-direction: column; }
  nav {
    position: sticky; top: 0; z-index: 2; display: flex;
    background: #0c111c; border-bottom: 1px solid #30394c;
  }
  nav a {
    flex: 1; text-align: center; padding: 14px 6px; color: #cce7ff;
    font-size: 14px; line-height: 20px; text-underline-offset: 4px;
  }
  nav a:focus-visible { outline-offset: -4px; }
  aside, main {
    width: 100%; box-sizing: border-box; scroll-margin-top: 56px;
  }
  aside { padding: 16px; border-right: 0; }
  aside input[type=range] { margin-inline: 0; min-height: 28px; }
  aside select, aside button { min-height: 38px; }
  main { padding: 12px; flex: none; }
  main img { width: 100%; max-height: none; }
}
</style></head><body>
<nav aria-label="Studio sections">
  <a href="#settings">Settings</a>
  <a href="#stage">Preview</a>
</nav>
<aside id="settings" tabindex="-1">
<div><h1>ROBOTARM STUDIO</h1><div class="sub">6-DOF IK · Minimum-Jerk · Torque Telemetry · MIT</div></div>
<label>Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Target shift X</span><span id="v_tx">0.00 m</span></span><input id="tx" type="range" min="-0.2" max="0.2" step="0.01" value="0"/></label>
<label><span class="row"><span>Target shift Y</span><span id="v_ty">0.00 m</span></span><input id="ty" type="range" min="-0.2" max="0.2" step="0.01" value="0"/></label>
<label><span class="row"><span>Target shift Z</span><span id="v_tz">0.00 m</span></span><input id="tz" type="range" min="-0.15" max="0.2" step="0.01" value="0"/></label>
<label><span class="row"><span>Payload Mass</span><span id="v_payload">preset</span></span><input id="payload" type="range" min="0" max="12" step="0.25" value="0"/></label>
<label><span class="row"><span>Damping &lambda;</span><span id="v_damping">preset</span></span><input id="damping" type="range" min="0.005" max="0.4" step="0.005" value="0.05"/></label>
<label><span class="row"><span>Speed</span><span id="v_speed">1.00x</span></span><input id="speed" type="range" min="0.25" max="3" step="0.05" value="1"/></label>
<label><span class="row"><span>Timeline</span><span id="v_frame">60%</span></span><input id="frame" type="range" min="0" max="1" step="0.01" value="0.6"/></label>
<div class="btns">
<button id="playBtn" type="button">Play</button><button id="resetBtn" type="button">Reset Sliders</button>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export Trajectory JSON</a>
</div>
<div class="stats" id="stats">Loading telemetry...</div>
</aside>
<main id="stage" tabindex="-1"><img id="preview" alt="Robotic arm simulation"/></main>
<script>
const ids=["preset","tx","ty","tz","payload","damping","speed","frame"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let timer=null, touched={payload:false,damping:false}, lastModel=null;
function q(){const p=new URLSearchParams({preset:el.preset.value,tx:el.tx.value,ty:el.ty.value,tz:el.tz.value,speed:el.speed.value,frame:el.frame.value});
 if(touched.payload)p.set("payload",el.payload.value); if(touched.damping)p.set("damping",el.damping.value); return p.toString();}
function refresh(){
 for(const k of ["tx","ty","tz"])document.getElementById("v_"+k).textContent=Number(el[k].value).toFixed(2)+" m";
 document.getElementById("v_payload").textContent=touched.payload?Number(el.payload.value).toFixed(2)+" kg":"preset";
 document.getElementById("v_damping").textContent=touched.damping?Number(el.damping.value).toFixed(3):"preset";
 document.getElementById("v_speed").textContent=Number(el.speed.value).toFixed(2)+"x";
 document.getElementById("v_frame").textContent=Math.round(el.frame.value*100)+"%";
 const s=q(); document.getElementById("preview").src="/api/render.png?"+s;
 document.getElementById("dlPng").href="/api/render.png?"+s+"&download=1";
 document.getElementById("dlJson").href="/api/trajectory.json?"+s;
 const model=new URLSearchParams(s);
 model.delete("frame");
 const key=model.toString();
 if(key===lastModel)return;
 lastModel=key;
 const stats=document.getElementById("stats");
 stats.textContent="Calculating trajectory...";
 fetch("/api/telemetry?"+key).then(r=>r.json()).then(d=>{
  if(key!==lastModel)return;
  if(d.error)throw new Error(d.error);
  stats.textContent=[
   "PRESET  "+d.preset,
   "MAX POSITION ERROR  "+d.max_error_mm.toFixed(3)+" mm",
   "MAX ROTATION ERROR  "+(d.max_rotation_error_rad*180/Math.PI).toFixed(3)+" deg",
   "UNCONVERGED ARM SAMPLES  "+d.unconverged_arm_samples,
   "MIN MANIPULABILITY  "+d.min_manipulability.toFixed(4),
   "PEAK TORQUE  "+d.peak_torque_nm.toFixed(1)+" N·m",
   "PEAK TOTAL POWER  "+d.peak_power_w.toFixed(1)+" W",
   "ABSOLUTE WORK  "+d.absolute_mechanical_work_j.toFixed(1)+" J"
  ].join("\n");
 }).catch(error=>{
  if(key===lastModel){stats.textContent=error.message;lastModel=null;}
 });
}
ids.forEach(k=>el[k].addEventListener("input",()=>{if(k==="payload"||k==="damping")touched[k]=true;refresh();}));
document.getElementById("resetBtn").onclick=()=>{["tx","ty","tz"].forEach(k=>el[k].value=0);el.speed.value=1;el.frame.value=0.6;touched={payload:false,damping:false};refresh();};
document.getElementById("playBtn").onclick=(e)=>{if(timer){clearInterval(timer);timer=null;e.target.textContent="Play";}
 else{e.target.textContent="Pause";timer=setInterval(()=>{el.frame.value=((Number(el.frame.value)+0.025)%1.0001).toFixed(3);refresh();},120);}};
refresh();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(f'<option value="{p.key}">{p.title}</option>' for p in PRESET_LIST)
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["figure-eight"])[0]
    get_preset(preset)

    def f(name: str, default: float | None) -> float | None:
        if name not in query:
            return default
        value = float(query[name][0])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    return {
        "preset": preset,
        "payload": f("payload", None),
        "damping": f("damping", None),
        "speed": float(f("speed", 1.0)),
        "target_shift": (float(f("tx", 0.0) or 0.0), float(f("ty", 0.0) or 0.0), float(f("tz", 0.0) or 0.0)),
        "frame": min(max(float(f("frame", 0.6) or 0.0), 0.0), 1.0),
    }


_simulation_lock = threading.Lock()
_cached_simulation = lru_cache(maxsize=8)(simulate)


def _scenario(params: dict, frames: int = 48):
    # Concurrent requests for the frame and telemetry share one immutable
    # trajectory. Moving the timeline only changes which sample is drawn.
    with _simulation_lock:
        return _cached_simulation(
            params["preset"],
            frames=frames,
            payload=params["payload"],
            damping=params["damping"],
            speed=params["speed"],
            target_shift=params["target_shift"],
        )


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/trajectory.json", "/api/telemetry"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            params = parse_params(query)
            scn = _scenario(params)
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = params["preset"]
        if parsed.path == "/api/render.png":
            k = int(round(params["frame"] * (scn.frames - 1)))
            buf = io.BytesIO()
            render_frame(scn, k, 960, 600).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/trajectory.json":
            body = json.dumps(trajectory_json(scn), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-trajectory.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(scn)).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"robotarm studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["PRESET_KEYS", "StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
