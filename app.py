import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
import subprocess
import concurrent.futures
from pathlib import Path
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

st.set_page_config(
    page_title="Indoor Fire Detection System",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&family=Inter:wght@300;400;500&display=swap');
:root {
    --fire:#FF4500;--ember:#FF8C00;--smoke:#94A3B8;--safe:#22D3A5;
    --fake:#38BDF8;--critical:#FF1744;--bg:#080C14;--surface:#0D1321;
    --border:#1E2D45;--text:#E2E8F0;--muted:#64748B;
}
html,body,[class*="css"]{font-family:'Inter',sans-serif;color:var(--text);}
.stApp{background:var(--bg);}
::-webkit-scrollbar{width:4px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--fire);border-radius:2px;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border);}
[data-testid="stSidebar"] .block-container{padding:1rem;}
.hero{background:linear-gradient(135deg,#0D1321 0%,#12192B 50%,#0D1321 100%);border:1px solid var(--border);border-radius:16px;padding:2rem 2.5rem;margin-bottom:1.5rem;position:relative;overflow:hidden;}
.hero::before{content:'';position:absolute;inset:0;background:radial-gradient(ellipse at 20% 50%,rgba(255,69,0,0.08) 0%,transparent 60%),radial-gradient(ellipse at 80% 50%,rgba(255,140,0,0.05) 0%,transparent 60%);pointer-events:none;}
.hero-title{font-family:'Orbitron',monospace;font-size:2.4rem;font-weight:900;letter-spacing:0.05em;background:linear-gradient(90deg,#FF4500,#FF8C00,#FF4500);background-size:200%;-webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:shimmer 3s linear infinite;margin:0;}
@keyframes shimmer{0%{background-position:0%}100%{background-position:200%}}
.hero-sub{font-family:'Share Tech Mono',monospace;color:var(--muted);font-size:0.85rem;margin-top:0.4rem;letter-spacing:0.1em;}
.hero-badges{display:flex;gap:0.6rem;margin-top:1rem;flex-wrap:wrap;}
.badge{background:rgba(255,69,0,0.12);border:1px solid rgba(255,69,0,0.3);color:var(--ember);font-family:'Share Tech Mono',monospace;font-size:0.72rem;padding:0.25rem 0.7rem;border-radius:100px;letter-spacing:0.08em;}
.badge.smoke{background:rgba(148,163,184,0.1);border-color:rgba(148,163,184,0.3);color:var(--smoke);}
.badge.safe{background:rgba(34,211,165,0.1);border-color:rgba(34,211,165,0.3);color:var(--safe);}
.badge.fake{background:rgba(56,189,248,0.1);border-color:rgba(56,189,248,0.3);color:var(--fake);}
.stats-row{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-bottom:1.5rem;}
.stat-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1.2rem;position:relative;overflow:hidden;}
.stat-card::after{content:'';position:absolute;bottom:0;left:0;right:0;height:3px;border-radius:0 0 12px 12px;}
.stat-card.fire::after{background:linear-gradient(90deg,var(--fire),var(--ember));}
.stat-card.smoke::after{background:var(--smoke);}
.stat-card.fake::after{background:var(--fake);}
.stat-card.normal::after{background:var(--safe);}
.stat-num{font-family:'Orbitron',monospace;font-size:2rem;font-weight:700;line-height:1;}
.stat-card.fire .stat-num{color:var(--fire);}
.stat-card.smoke .stat-num{color:var(--smoke);}
.stat-card.fake .stat-num{color:var(--fake);}
.stat-card.normal .stat-num{color:var(--safe);}
.stat-label{font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:var(--muted);letter-spacing:0.1em;margin-top:0.3rem;}
.log-table{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;font-family:'Share Tech Mono',monospace;font-size:0.78rem;width:100%;}
.log-table th{background:rgba(255,69,0,0.08);color:var(--ember);padding:0.7rem 1rem;text-align:left;letter-spacing:0.08em;border-bottom:1px solid var(--border);}
.log-table td{padding:0.6rem 1rem;border-bottom:1px solid rgba(30,45,69,0.5);}
.log-table tr:last-child td{border-bottom:none;}
.log-table tr:hover td{background:rgba(255,69,0,0.04);}
.tag{display:inline-block;padding:0.15rem 0.6rem;border-radius:100px;font-size:0.68rem;font-weight:600;letter-spacing:0.05em;}
.tag.critical{background:rgba(255,23,68,0.15);color:#FF1744;border:1px solid #FF174440;}
.tag.normal{background:rgba(34,211,165,0.12);color:#22D3A5;border:1px solid #22D3A540;}
.tag.smoke{background:rgba(148,163,184,0.12);color:#94A3B8;border:1px solid #94A3B840;}
.tag.fake{background:rgba(56,189,248,0.12);color:#38BDF8;border:1px solid #38BDF840;}
.section-header{font-family:'Orbitron',monospace;font-size:0.75rem;font-weight:700;letter-spacing:0.15em;color:var(--muted);text-transform:uppercase;border-left:3px solid var(--fire);padding-left:0.7rem;margin:1.2rem 0 0.8rem;}
.pipeline{display:flex;align-items:center;gap:0.5rem;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1rem 1.5rem;margin-bottom:1.5rem;flex-wrap:wrap;}
.pipe-step{display:flex;align-items:center;gap:0.5rem;background:rgba(255,69,0,0.06);border:1px solid rgba(255,69,0,0.2);border-radius:8px;padding:0.5rem 1rem;font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:var(--ember);white-space:nowrap;}
.pipe-arrow{color:var(--muted);font-size:1rem;}
.alert{padding:0.8rem 1.2rem;border-radius:10px;font-family:'Share Tech Mono',monospace;font-size:0.8rem;margin-bottom:1rem;}
.alert.danger{background:rgba(255,23,68,0.1);border:1px solid rgba(255,23,68,0.3);color:#FF6B6B;}
.alert.info{background:rgba(56,189,248,0.1);border:1px solid rgba(56,189,248,0.3);color:#38BDF8;}
.alert.success{background:rgba(34,211,165,0.1);border:1px solid rgba(34,211,165,0.3);color:#22D3A5;}
div[data-testid="stImage"] img{border-radius:10px;border:1px solid var(--border);}
.stButton>button{background:linear-gradient(135deg,var(--fire),var(--ember))!important;color:white!important;border:none!important;border-radius:8px!important;font-family:'Orbitron',monospace!important;font-size:0.75rem!important;letter-spacing:0.1em!important;padding:0.6rem 1.5rem!important;width:100%;transition:opacity 0.2s!important;}
.stButton>button:hover{opacity:0.85!important;}
div[data-testid="stFileUploader"]{background:var(--surface)!important;border:1px dashed var(--border)!important;border-radius:10px!important;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1 class="hero-title">Indoor Fire Detection</h1>
  <p class="hero-sub">DUAL-MODEL FIRE & SMOKE DETECTION SYSTEM // REAL-TIME ANALYSIS</p>
  <div class="hero-badges">
    <span class="badge"> FIRE DETECTION</span>
    <span class="badge smoke"> SMOKE DETECTION</span>
    <span class="badge fake"> FAKE FIRE (SCREEN) FILTER</span>
    <span class="badge safe"> YOLO v11 POWERED</span>
  </div>
</div>
<div class="pipeline">
  <div class="pipe-step">📷 INPUT</div><span class="pipe-arrow">→</span>
  <div class="pipe-step">🔥 Fire/Smoke<br/>YOLO (320px)</div><span class="pipe-arrow">∥</span>
  <div class="pipe-step">📱 Mobile<br/>YOLO (320px)</div><span class="pipe-arrow">→</span>
  <div class="pipe-step">📐 IoU Check</div><span class="pipe-arrow">→</span>
  <div class="pipe-step">🧠 CRITICAL/<br/>NORMAL</div><span class="pipe-arrow">→</span>
  <div class="pipe-step">🎨 Output<br/>(box persist)</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models(fire_path, mobile_path):
    from ultralytics import YOLO
    fire_m   = YOLO(fire_path)
    mobile_m = YOLO(mobile_path)
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    _half = DEVICE == "cuda"
    fire_m(dummy,   imgsz=320, half=_half, verbose=False, device=DEVICE)
    mobile_m(dummy, imgsz=320, half=_half, verbose=False, device=DEVICE)
    return fire_m, mobile_m

# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────
def compute_iou(b1, b2):
    xA,yA = max(b1[0],b2[0]), max(b1[1],b2[1])
    xB,yB = min(b1[2],b2[2]), min(b1[3],b2[3])
    inter  = max(0,xB-xA)*max(0,yB-yA)
    a1=(b1[2]-b1[0])*(b1[3]-b1[1]); a2=(b2[2]-b2[0])*(b2[3]-b2[1])
    return inter/(a1+a2-inter+1e-6)

def containment_ratio(fire_box, screen_box):
    fx1,fy1,fx2,fy2=fire_box; sx1,sy1,sx2,sy2=screen_box
    xA,yA=max(fx1,sx1),max(fy1,sy1); xB,yB=min(fx2,sx2),min(fy2,sy2)
    inter=max(0,xB-xA)*max(0,yB-yA)
    return inter/((fx2-fx1)*(fy2-fy1)+1e-6)

def compute_area_ratio(box, h, w):
    x1,y1,x2,y2=box
    return ((x2-x1)*(y2-y1))/(h*w+1e-6)

def compute_intensity(frame, box):
    x1,y1,x2,y2=box
    roi=frame[y1:y2,x1:x2]
    return float(np.mean(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY))) if roi.size>0 else 0.0

def smooth_box(prev, new, alpha=0.55):
    if prev is None: return list(new)
    return [int(alpha*p+(1-alpha)*n) for p,n in zip(prev,new)]

def classify_fire(area_ratio, intensity, growth, global_g):
    if area_ratio>=0.20 or global_g>60: return "CRITICAL"
    if growth>25 and area_ratio>0.05:   return "CRITICAL"
    if intensity>210 and area_ratio>0.02: return "CRITICAL"
    if area_ratio>0.08:                 return "CRITICAL"
    return "NORMAL"

def update_state(obj, raw_label, area_ratio):
    if obj['state']=="CRITICAL":
        if area_ratio<0.01: obj['state']="NORMAL"; return "NORMAL"
        return "CRITICAL"
    if raw_label=="CRITICAL": obj['state']="CRITICAL"; return "CRITICAL"
    return "NORMAL"

def draw_overlay(frame, box, label, color, conf=None):
    h,w=frame.shape[:2]
    x1,y1,x2,y2=[int(v) for v in box]
    x1,y1=max(0,x1),max(0,y1); x2,y2=min(w-1,x2),min(h-1,y2)
    if x2<=x1 or y2<=y1: return frame
    sub=frame[y1:y2,x1:x2]
    frame[y1:y2,x1:x2]=cv2.addWeighted(sub,0.88,np.full_like(sub,color[::-1]),0.12,0)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
    L=14
    for px,py,dx,dy in[(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,3)
        cv2.line(frame,(px,py),(px,py+dy*L),color,3)
    txt=f"{label} {conf:.2f}" if conf else label
    (tw,th),_=cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.48,1)
    ly=max(y1-th-10,0)
    cv2.rectangle(frame,(x1,ly),(x1+tw+8,y1),color,cv2.FILLED)
    cv2.putText(frame,txt,(x1+4,max(y1-4,th+2)),cv2.FONT_HERSHEY_SIMPLEX,0.48,(0,0,0),1,cv2.LINE_AA)
    return frame

def redraw_last(frame, last_dets):
    """Stamp last-known boxes onto a skipped frame — zero inference cost."""
    for d in last_dets:
        c=d['box']
        if d['type']=='smoke':
            frame=draw_overlay(frame,c,"SMOKE",(180,180,180),d['conf'])
        elif d['type']=='fake':
            frame=draw_overlay(frame,c,"FAKE FIRE",(255,220,0),d['conf'])
        elif d['type'] in('critical','normal'):
            color=(0,30,255) if d['type']=='critical' else (0,220,100)
            frame=draw_overlay(frame,c,f"ID:{d.get('id',0)} {d['label']}",color,d['conf'])
            x1,_,x2,y2=[int(v) for v in c]
            cv2.putText(frame,f"Area:{d.get('area_ratio',0)*100:.1f}% Int:{d.get('intensity',0):.0f}",
                        (x1,min(y2+14,frame.shape[0]-2)),cv2.FONT_HERSHEY_SIMPLEX,0.38,(200,200,200),1,cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────
# CORE INFERENCE — both models run in parallel threads
# ─────────────────────────────────────────────
def _run_model(model, frames, conf, imgsz, half):
    return model(frames, conf=conf, imgsz=imgsz, verbose=False, device=DEVICE, half=half)

def process_batch(frames, fire_model, mobile_model,
                  tracked_objects, next_id_ref,
                  fire_conf=0.50, smoke_conf=0.30, fake_overlap=0.50,
                  imgsz=320):
    if not frames:
        return []

    _half = DEVICE == "cuda"

    # Run both YOLO models simultaneously
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_mob  = ex.submit(_run_model, mobile_model, frames, 0.40, imgsz, _half)
        fut_fire = ex.submit(_run_model, fire_model,   frames, 0.30, imgsz, _half)
        mob_batch  = fut_mob.result()
        fire_batch = fut_fire.result()

    h, w = frames[0].shape[:2]
    results = []

    for frame, mob_res, fire_res in zip(frames, mob_batch, fire_batch):
        dets = []

        mobile_boxes = []
        if mob_res.boxes is not None:
            mobile_boxes = [list(map(int, b.xyxy[0])) for b in mob_res.boxes]

        if fire_res.boxes is None:
            results.append((frame, dets))
            continue

        for box in fire_res.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            coords = list(map(int, box.xyxy[0]))
            x1,y1,x2,y2 = coords

            # SMOKE
            if cls_id == 1:
                if conf >= smoke_conf:
                    frame = draw_overlay(frame, coords, "SMOKE", (180,180,180), conf)
                    dets.append({'type':'smoke','label':'SMOKE','conf':conf,'box':coords,
                                 'area_ratio':compute_area_ratio(coords,h,w)})
                continue

            if conf < fire_conf:
                continue

            # FAKE check
            if any(containment_ratio(coords, m) >= fake_overlap for m in mobile_boxes):
                frame = draw_overlay(frame, coords, "FAKE FIRE", (255,220,0), conf)
                dets.append({'type':'fake','label':'FAKE','conf':conf,'box':coords,
                             'area_ratio':compute_area_ratio(coords,h,w)})
                continue

            # Real fire tracking
            obj_id, best_iou = None, 0.0
            for oid, obj in tracked_objects.items():
                iou = compute_iou(coords, obj['box'])
                if iou > best_iou and iou > 0.3:
                    best_iou, obj_id = iou, oid

            if obj_id is None:
                obj_id = next_id_ref[0]; next_id_ref[0] += 1
                cur_a = (x2-x1)*(y2-y1)
                tracked_objects[obj_id] = {
                    'box':coords,'prev_area':cur_a,'initial_area':cur_a,
                    'state':"NORMAL",'growth_history':[],'global_history':[]
                }

            obj    = tracked_objects[obj_id]
            coords = smooth_box(obj['box'], coords)
            obj['box'] = coords
            x1,y1,x2,y2 = coords

            cur_a  = (x2-x1)*(y2-y1)
            prev_a = obj['prev_area']; init_a = obj['initial_area']
            growth = 0 if prev_a<500 else ((cur_a-prev_a)/(prev_a+1e-6))*100
            global_g = ((cur_a-init_a)/(init_a+1e-6))*100
            obj['prev_area'] = cur_a

            for k,v in[('growth_history',growth),('global_history',global_g)]:
                obj[k].append(v)
                if len(obj[k])>10: obj[k].pop(0)

            growth   = float(np.mean(obj['growth_history']))
            global_g = float(np.mean(obj['global_history']))

            area_r    = compute_area_ratio(coords, h, w)
            intensity = compute_intensity(frame, coords)
            raw_lbl   = classify_fire(area_r, intensity, growth, global_g)
            stable    = update_state(obj, raw_lbl, area_r)

            color = (0,30,255) if stable=="CRITICAL" else (0,220,100)
            frame = draw_overlay(frame, coords, f"ID:{obj_id} {stable}", color, conf)
            cv2.putText(frame, f"Area:{area_r*100:.1f}% Int:{intensity:.0f}",
                        (x1, min(y2+14,h-2)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (200,200,200), 1, cv2.LINE_AA)

            dets.append({'type':stable.lower(),'label':stable,'conf':conf,'box':coords,
                         'area_ratio':area_r,'growth':growth,'intensity':intensity,'id':obj_id})

        results.append((frame, dets))
    return results


def process_frame(frame, fire_model, mobile_model,
                  tracked_objects, next_id_ref,
                  fire_conf=0.50, smoke_conf=0.30, fake_overlap=0.50, imgsz=320):
    out = process_batch([frame], fire_model, mobile_model, tracked_objects, next_id_ref,
                        fire_conf, smoke_conf, fake_overlap, imgsz)
    return out[0] if out else (frame, [])


# ─────────────────────────────────────────────
# MODEL PATHS
# ─────────────────────────────────────────────
FIRE_MODEL_PATH   = "fi.pt"
MOBILE_MODEL_PATH = "mo.pt"

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    if DEVICE == "cuda":
        st.markdown(f'<div class="alert success">⚡ GPU: {torch.cuda.get_device_name(0)}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="alert info">💻 CPU mode — parallel inference active</div>',
                    unsafe_allow_html=True)

    st.markdown('<p class="section-header">⚙ Model Configuration</p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#64748B;
                background:#0D1321;border:1px solid #1E2D45;border-radius:8px;
                padding:0.7rem 1rem;margin-bottom:0.8rem;line-height:2;">
      <span style="color:#FF8C00">FIRE MODEL</span><br><span style="color:#E2E8F0">{FIRE_MODEL_PATH}</span><br><br>
      <span style="color:#FF8C00">MOBILE MODEL</span><br><span style="color:#E2E8F0">{MOBILE_MODEL_PATH}</span>
    </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-header">🎯 Detection Thresholds</p>', unsafe_allow_html=True)
    fire_conf    = st.slider("Fire Confidence",    0.1, 1.0, 0.50, 0.05)
    smoke_conf   = st.slider("Smoke Confidence",   0.1, 1.0, 0.30, 0.05)
    fake_overlap = st.slider("Fake Overlap Ratio", 0.1, 1.0, 0.50, 0.05)

    st.markdown('<p class="section-header">⚡ Speed Settings</p>', unsafe_allow_html=True)
    imgsz = st.select_slider("Inference resolution",
                              options=[160, 224, 256, 320, 416, 512, 640],
                              value=320,
                              help="320 = best speed/accuracy balance. Lower = faster.")
    frame_skip = st.slider("Process every Nth frame", 1, 6, 3,
                            help="Skipped frames reuse last boxes — video stays perfectly smooth")
    batch_size = st.slider("Batch size", 4, 32, 8, 4,
                            help="More frames per inference call = better throughput")
    show_fps   = st.checkbox("Show FPS overlay", value=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.7rem;color:#475569;line-height:1.8;">
    <b style="color:#FF8C00">SPEED TIPS (CPU)</b><br>
    • <b style="color:#22D3A5">320px</b> = 4× faster than 640px<br>
    • <b style="color:#22D3A5">frame_skip=3</b> = only 33% frames inferred<br>
    • Both models run <b style="color:#22D3A5">in parallel</b><br>
    • Skipped frames get <b style="color:#38BDF8">last boxes redrawn</b><br>
    → Target: ~1× real-time on CPU
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODELS
# ─────────────────────────────────────────────
models_loaded = False
fire_model = mobile_model = None

if os.path.exists(FIRE_MODEL_PATH) and os.path.exists(MOBILE_MODEL_PATH):
    with st.spinner("Loading YOLO models…"):
        try:
            fire_model, mobile_model = load_models(FIRE_MODEL_PATH, MOBILE_MODEL_PATH)
            models_loaded = True
            st.markdown('<div class="alert success">✅ Models loaded — parallel inference ready.</div>',
                        unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f'<div class="alert danger">❌ Load failed: {e}</div>', unsafe_allow_html=True)
else:
    missing = [p for p in [FIRE_MODEL_PATH, MOBILE_MODEL_PATH] if not os.path.exists(p)]
    st.markdown(f'<div class="alert info">⚠ Missing: {", ".join(missing)}</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────
st.markdown('<p class="section-header">📥 Input Source</p>', unsafe_allow_html=True)
tab_cam, tab_img, tab_vid = st.tabs(["📷  Live Camera","🖼  Upload Image","🎬  Upload Video"])

if 'stats' not in st.session_state:
    st.session_state.stats = {'fire':0,'smoke':0,'fake':0,'normal':0,'frames':0}

def reset_stats():
    st.session_state.stats = {'fire':0,'smoke':0,'fake':0,'normal':0,'frames':0}

def render_stats(s):
    st.markdown(f"""
    <div class="stats-row">
      <div class="stat-card fire"><div class="stat-num">{s['fire']}</div>
        <div class="stat-label">🔥 FIRE DETECTIONS</div></div>
      <div class="stat-card smoke"><div class="stat-num">{s['smoke']}</div>
        <div class="stat-label">💨 SMOKE DETECTIONS</div></div>
      <div class="stat-card fake"><div class="stat-num">{s['fake']}</div>
        <div class="stat-label">📱 FAKE FIRE FILTERED</div></div>
      <div class="stat-card normal"><div class="stat-num">{s['frames']}</div>
        <div class="stat-label">🎞 FRAMES PROCESSED</div></div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TAB 1 — LIVE CAMERA
# ─────────────────────────────────────────────
with tab_cam:
    st.markdown('<p class="section-header">📷 Live Camera Feed</p>', unsafe_allow_html=True)
    col_ctrl, col_info = st.columns([1,2])
    with col_ctrl:
        cam_idx   = st.selectbox("Camera index",[0,1,2,3],index=0)
        start_btn = st.button("▶  START DETECTION", key="cam_start")
        stop_btn  = st.button("⏹  STOP", key="cam_stop")
    with col_info:
        st.markdown('<div class="alert info">📌 Click <b>START DETECTION</b> to begin.<br>Press <b>STOP</b> to end.</div>',
                    unsafe_allow_html=True)

    cam_ph   = st.empty()
    cam_stat = st.empty()
    cam_log  = st.empty()

    if start_btn and models_loaded:
        reset_stats()
        cap = cv2.VideoCapture(cam_idx)
        tracked_objects={}; next_id_ref=[0]; log_rows=[]; last_dets=[]
        if not cap.isOpened():
            st.error(f"Cannot open camera {cam_idx}")
        else:
            st.session_state['cam_running'] = True
            fc=0; t0=time.time()
            while st.session_state.get('cam_running',True):
                ret, frame = cap.read()
                if not ret: break
                fc += 1
                if fc % frame_skip != 0:
                    ann = redraw_last(frame.copy(), last_dets)
                else:
                    ann, last_dets = process_frame(frame, fire_model, mobile_model,
                                                   tracked_objects, next_id_ref,
                                                   fire_conf, smoke_conf, fake_overlap, imgsz)
                if show_fps:
                    cv2.putText(ann, f"FPS:{fc/(time.time()-t0+1e-6):.1f}",
                                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,200,0), 2)
                cam_ph.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
                for d in last_dets:
                    t=d['type']
                    if t in('critical','normal'): st.session_state.stats['fire']+=1
                    elif t=='smoke': st.session_state.stats['smoke']+=1
                    elif t=='fake':  st.session_state.stats['fake']+=1
                    log_rows.append({'Frame':fc,'Type':d['label'],'Conf':f"{d['conf']:.2f}",
                                     'Area':f"{d.get('area_ratio',0)*100:.1f}%"})
                st.session_state.stats['frames'] = fc
                with cam_stat: render_stats(st.session_state.stats)
                if log_rows:
                    rh="".join(f"<tr><td>{r['Frame']}</td><td><span class='tag {r['Type'].lower()}'>{r['Type']}</span></td>"
                               f"<td>{r['Conf']}</td><td>{r['Area']}</td></tr>" for r in log_rows[-8:])
                    cam_log.markdown(f'<table class="log-table"><thead><tr><th>FRAME</th><th>TYPE</th><th>CONF</th><th>AREA%</th></tr></thead><tbody>{rh}</tbody></table>',
                                     unsafe_allow_html=True)
            cap.release(); st.session_state['cam_running']=False

    if stop_btn: st.session_state['cam_running']=False
    if start_btn and not models_loaded:
        st.markdown('<div class="alert danger">❌ Models not loaded.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TAB 2 — IMAGE UPLOAD
# ─────────────────────────────────────────────
with tab_img:
    st.markdown('<p class="section-header">🖼 Image Analysis</p>', unsafe_allow_html=True)
    uploaded_img = st.file_uploader("Upload image", type=["jpg","jpeg","png","bmp","webp"], key="img_upload")
    if uploaded_img:
        fb   = np.frombuffer(uploaded_img.read(), np.uint8)
        orig = cv2.imdecode(fb, cv2.IMREAD_COLOR)
        c1,c2 = st.columns(2)
        with c1:
            st.markdown('<p class="section-header">Original</p>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), use_container_width=True)
        if models_loaded:
            ann,dets = process_frame(orig.copy(), fire_model, mobile_model,
                                     {}, [0], fire_conf, smoke_conf, fake_overlap, imgsz)
            with c2:
                st.markdown('<p class="section-header">Annotated</p>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_container_width=True)
            s={'fire':0,'smoke':0,'fake':0,'normal':0,'frames':1}
            for d in dets:
                if d['type'] in('critical','normal'): s['fire']+=1
                elif d['type']=='smoke': s['smoke']+=1
                elif d['type']=='fake':  s['fake']+=1
            render_stats(s)
            if dets:
                rows="".join(f"<tr><td>{i+1}</td><td><span class='tag {d['type']}'>{d['label']}</span></td>"
                             f"<td>{d['conf']:.3f}</td><td>{d.get('area_ratio',0)*100:.2f}%</td>"
                             f"<td>{d.get('intensity',0):.0f}</td><td>{d.get('growth',0):.1f}%</td></tr>"
                             for i,d in enumerate(dets))
                st.markdown(f'<table class="log-table"><thead><tr><th>#</th><th>TYPE</th><th>CONF</th>'
                            f'<th>AREA%</th><th>INTENSITY</th><th>GROWTH</th></tr></thead><tbody>{rows}</tbody></table>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="alert success">✅ No fire/smoke detected.</div>', unsafe_allow_html=True)
            _,enc=cv2.imencode(".jpg",ann)
            st.download_button("⬇ Download Annotated Image", enc.tobytes(), "annotated.jpg","image/jpeg")
        else:
            with c2: st.info("Load models to see detections.")

# ─────────────────────────────────────────────
#  TAB 3 — VIDEO UPLOAD
# ─────────────────────────────────────────────
with tab_vid:
    st.markdown('<p class="section-header">🎬 Video Analysis</p>', unsafe_allow_html=True)
    uploaded_vid = st.file_uploader("Upload video", type=["mp4","avi","mov","mkv","webm"], key="vid_upload")

    if uploaded_vid:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_vid.read()); tfile.close()
        vid_path = tfile.name

        cap_info     = cv2.VideoCapture(vid_path)
        total_frames = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_vid      = cap_info.get(cv2.CAP_PROP_FPS)
        width        = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap_info.release()
        duration_s = total_frames / (fps_vid + 1e-6)

        cols = st.columns(4)
        for col,lbl,val in zip(cols,
            ["Total Frames","FPS","Resolution","Duration"],
            [total_frames,f"{fps_vid:.1f}",f"{width}×{height}",f"{duration_s:.1f}s"]):
            col.metric(lbl, val)

        infer_frames = total_frames // max(frame_skip, 1)
        st.markdown(f"""
        <div class="alert info">
        ⚡ Will infer <b>{infer_frames}</b> / {total_frames} frames (every {frame_skip}th) at <b>{imgsz}px</b>.
        Both models run in parallel. Skipped frames get last boxes → smooth output.
        </div>""", unsafe_allow_html=True)

        process_btn = st.button("🚀 PROCESS VIDEO", key="vid_process")
        vid_prog = st.empty(); vid_stat = st.empty(); vid_log = st.empty()

        if process_btn:
            if not models_loaded:
                st.markdown('<div class="alert danger">❌ Models not loaded.</div>', unsafe_allow_html=True)
            else:
                reset_stats()
                raw_path   = tempfile.NamedTemporaryFile(delete=False, suffix="_raw.mp4").name
                final_path = tempfile.NamedTemporaryFile(delete=False, suffix="_out.mp4").name
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(raw_path, fourcc, fps_vid, (width, height))

                tracked_objects={}; next_id_ref=[0]
                log_rows=[]; last_dets=[]
                frame_idx=0; t0=time.time()
                batch_frames=[]; batch_indices=[]

                cap = cv2.VideoCapture(vid_path)
                vid_prog.progress(0.0, text="Starting…")

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_idx += 1

                    if frame_idx % frame_skip != 0:
                        # Skipped frame: draw last boxes instantly, write, continue
                        ann = redraw_last(frame.copy(), last_dets)
                        if show_fps:
                            elapsed = time.time()-t0
                            cv2.putText(ann,
                                f"FPS:{frame_idx/(elapsed+1e-6):.1f}  Fr:{frame_idx}/{total_frames}",
                                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,0), 2)
                        writer.write(ann)
                        continue

                    batch_frames.append(frame)
                    batch_indices.append(frame_idx)

                    if len(batch_frames) < batch_size:
                        continue

                    # Flush full batch
                    results = process_batch(batch_frames, fire_model, mobile_model,
                                            tracked_objects, next_id_ref,
                                            fire_conf, smoke_conf, fake_overlap, imgsz)
                    for (ann, dets), fidx in zip(results, batch_indices):
                        last_dets = dets
                        if show_fps:
                            elapsed = time.time()-t0
                            cv2.putText(ann,
                                f"FPS:{fidx/(elapsed+1e-6):.1f}  Fr:{fidx}/{total_frames}",
                                (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,0), 2)
                        writer.write(ann)
                        for d in dets:
                            tp=d['type']
                            if tp in('critical','normal'): st.session_state.stats['fire']+=1
                            elif tp=='smoke': st.session_state.stats['smoke']+=1
                            elif tp=='fake':  st.session_state.stats['fake']+=1
                            log_rows.append({'Frame':fidx,'Type':d['label'],
                                             'Conf':f"{d['conf']:.2f}",
                                             'Area':f"{d.get('area_ratio',0)*100:.1f}%"})
                        st.session_state.stats['frames'] = fidx

                    batch_frames=[]; batch_indices=[]

                    pct = min(frame_idx/max(total_frames,1), 0.94)
                    elapsed = time.time()-t0
                    eta = (elapsed/max(pct,0.001))*(1-pct)
                    speed = frame_idx/(elapsed+1e-6)
                    vid_prog.progress(pct,
                        text=f"Frame {frame_idx}/{total_frames}  |  "
                             f"{elapsed:.0f}s elapsed  |  ETA {eta:.0f}s  |  "
                             f"{speed:.1f} fps")

                # Flush remaining frames
                if batch_frames:
                    results = process_batch(batch_frames, fire_model, mobile_model,
                                            tracked_objects, next_id_ref,
                                            fire_conf, smoke_conf, fake_overlap, imgsz)
                    for (ann, dets), fidx in zip(results, batch_indices):
                        last_dets = dets
                        writer.write(ann)
                        st.session_state.stats['frames'] = fidx

                cap.release(); writer.release()

                # Re-encode with ffmpeg: GPU (nvenc) → CPU ultrafast fallback
                vid_prog.progress(0.97, text="Encoding…")
                download_path = raw_path
                for cmd in [
                    ["ffmpeg","-y","-i",raw_path,"-vcodec","h264_nvenc",
                     "-preset","p1","-cq","26","-pix_fmt","yuv420p",
                     "-movflags","+faststart",final_path],
                    ["ffmpeg","-y","-i",raw_path,"-vcodec","libx264",
                     "-preset","ultrafast","-crf","23","-pix_fmt","yuv420p",
                     "-movflags","+faststart",final_path],
                ]:
                    try:
                        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
                        download_path = final_path; break
                    except Exception:
                        continue

                vid_prog.progress(1.0, text="✅ Complete!")
                with vid_stat: render_stats(st.session_state.stats)

                if log_rows:
                    rh="".join(f"<tr><td>{r['Frame']}</td>"
                               f"<td><span class='tag {r['Type'].lower()}'>{r['Type']}</span></td>"
                               f"<td>{r['Conf']}</td><td>{r['Area']}</td></tr>" for r in log_rows[-20:])
                    vid_log.markdown(
                        f'<p class="section-header">Detection Log (last 20)</p>'
                        f'<table class="log-table"><thead><tr><th>FRAME</th><th>TYPE</th>'
                        f'<th>CONF</th><th>AREA%</th></tr></thead><tbody>{rh}</tbody></table>',
                        unsafe_allow_html=True)

                elapsed_total = time.time()-t0
                with open(download_path,'rb') as f: vid_bytes=f.read()
                st.download_button(
                    f"⬇ Download ({len(vid_bytes)/1e6:.1f} MB  —  "
                    f"processed {duration_s:.0f}s video in {elapsed_total:.0f}s)",
                    vid_bytes, "fire_detection_output.mp4", "video/mp4"
                )
                for p in [vid_path, raw_path, final_path]:
                    try: os.unlink(p)
                    except: pass
