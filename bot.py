import sys, os, re, json, getpass
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)                      # saari files bot ke folder me
CONFIG_FILE = "config.json"

def _ok_token(t):
    return bool(re.fullmatch(r"\d{6,}:[A-Za-z0-9_-]{20,}", t or ""))

def _ok_owners(o):
    parts = [p.strip() for p in str(o or "").split(",")]
    return bool(parts) and all(p.isdigit() for p in parts)

def ensure_config():
    """Token + owner id: env ya config.json se, nahi to pehli baar puchta hai."""
    cfg = {}
    try:
        cfg = json.load(open(CONFIG_FILE))
    except Exception:
        pass
    token = os.environ.get("BOT_TOKEN") or cfg.get("token", "")
    owners = os.environ.get("OWNER_ID") or str(cfg.get("owner_id", ""))
    if "--reset" in sys.argv:
        token = owners = ""
    if not (_ok_token(token) and _ok_owners(owners)):
        if not sys.stdin.isatty():
            print("Token/Owner ID nahi mila. Pehle ye chalao:  bash run.sh")
            sys.exit(1)
        print("\n=== Pehli baar setup ===")
        while not _ok_token(token):
            token = getpass.getpass("Bot token paste karo (screen pe nahi dikhega): ").strip()
            if not _ok_token(token):
                print("Token galat lag raha hai, dobara try karo.")
        while not _ok_owners(owners):
            owners = input("Owner Telegram ID (sirf number, @userinfobot se milega): ").strip()
            if not _ok_owners(owners):
                print("Sirf number likho (kai owner ho to comma se alag karo).")
        with open(CONFIG_FILE, "w") as f:
            json.dump({"token": token, "owner_id": owners}, f)
        try:
            os.chmod(CONFIG_FILE, 0o600)
        except Exception:
            pass
        print("Saved \u2705 (config.json)\n")
    return token, {int(p) for p in str(owners).split(",")}

TOKEN, OWNERS = ensure_config()
if "--setup" in sys.argv:
    print("Setup ho gaya \u2705")
    sys.exit(0)

import asyncio, io, logging, tempfile, urllib.request
import cv2, numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageEnhance
from nudenet import NudeDetector
from telegram import (InlineKeyboardButton as B, InlineKeyboardMarkup, Update,
                      InputMediaPhoto, InputMediaDocument)
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                          ChatJoinRequestHandler, ContextTypes, MessageHandler, filters)

try:
    import mediapipe as mp
    SEG = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=0)
except Exception as e:
    SEG = None
    print("mediapipe nahi mila, Body mode poori image blur karega:", e)

FILE = "blur_settings.json"
# optional bada model: export NUDENET_MODEL=640m.onnx  (aur NUDENET_RES=640)
MODEL_PATH = os.environ.get("NUDENET_MODEL")
MODEL_RES = int(os.environ.get("NUDENET_RES", "640"))
# bada NudeNet model (320n ke saath ensemble me chalega). Download fail ho to
# 640m.onnx manually bot folder me rakh do (NudeNet GitHub releases se)
MODEL_URL = "https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx"
# optional: EraX YOLO11 model (.pt) ka path, export ERAX_MODEL=erax_nsfw_yolo11m.pt
ERAX_PATH = os.environ.get("ERAX_MODEL")
# optional: Marqo NSFW classifier ka score is se upar ho aur koi part na mile
# to bhi body blur lagega. Kam = zyada tagda (par false positive badhenge)
NSFW_FALLBACK = float(os.environ.get("NSFW_FALLBACK", "0.85"))
DETECT_SIDE = 1600   # detection is size pe hoti hai (4K pe slow na ho)
GROUP_WAIT = 3       # album ke saare photos aane ka wait (seconds)

# ALL-IN-ONE me 4K enhance step chahiye? False = enhance bilkul nahi
ENHANCE = True
# ALL-IN-ONE me normal image (private part nahi) ko bhi enhance karna hai?
# False = normal image bilkul waisi hi wapas
NORMAL_ENHANCE = True

# 0 glass | 1 private area | 2 body blur | 3 ALL-IN-ONE
DEFAULT = {"blur": 70, "grain": 20, "face": 1, "mode": 3, "debug": 0}
MODES = ["GLASS BLUR (poori image)", "PRIVATE AREA BLUR",
         "BODY BLUR (face clear)", "ALL-IN-ONE (enhance+private+body)"]

# part: (threshold, pad_x, pad_y, shape)   threshold kam = zyada pakdega
CENSOR_T = {
    "FEMALE_GENITALIA_EXPOSED": (0.10, 0.50, 0.50, "round"),
    "MALE_GENITALIA_EXPOSED":   (0.10, 0.50, 0.50, "round"),
    "FEMALE_BREAST_EXPOSED":    (0.15, 0.25, 0.25, "ellipse"),
    "BUTTOCKS_EXPOSED":         (0.18, 0.20, 0.20, "ellipse"),
    "ANUS_EXPOSED":             (0.12, 0.55, 0.55, "round"),
    "FEMALE_GENITALIA_COVERED": (0.45, 0.30, 0.30, "round"),
    "MALE_BREAST_EXPOSED":      (0.60, 0.10, 0.10, "ellipse"),  # chahiye to hata do
    # EraX model ke extra classes (sirf ERAX_MODEL set ho tab aate hain)
    "NIPPLE":                   (0.15, 1.00, 1.00, "ellipse"),
    "SEX_ACT":                  (0.30, 0.05, 0.05, "ellipse"),
}
FACE_CLASSES = ("FACE_FEMALE", "FACE_MALE")
# body blur tabhi chalega jab inme se koi part mile (normal image pe blur nahi)
TRIGGER = ("FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
           "FEMALE_BREAST_EXPOSED", "BUTTOCKS_EXPOSED", "ANUS_EXPOSED",
           "NIPPLE", "SEX_ACT")
logging.basicConfig(level=logging.INFO)

FRONT = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
PROFILE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")

# ---------- detectors (ensemble) ----------
def ensure_640m():
    """NudeNet 640m (zyada accurate) - na ho to download try karta hai."""
    path = MODEL_PATH or "640m.onnx"
    if os.path.exists(path) and os.path.getsize(path) > 10_000_000:
        return path
    try:
        print("640m model download ho raha hai...")
        urllib.request.urlretrieve(MODEL_URL, path)
        if os.path.getsize(path) > 10_000_000:
            return path
        os.remove(path)
    except Exception as e:
        print("640m download fail:", e)
    return None

DETECTORS = []
_p640 = ensure_640m()
if _p640:
    try:
        DETECTORS.append(NudeDetector(model_path=_p640, inference_resolution=640))
    except Exception as e:
        print("640m load fail:", e)
DETECTORS.append(NudeDetector())            # 320n, hamesha saath me
print("NudeNet models:", "640m + 320n" if len(DETECTORS) == 2 else "sirf 320n")

# EraX YOLO11 (optional): pip install ultralytics, phir ERAX_MODEL=path/to/.pt
EX = None
ERAX_MAP = {"anus": "ANUS_EXPOSED", "make_love": "SEX_ACT", "nipple": "NIPPLE",
            "penis": "MALE_GENITALIA_EXPOSED", "vagina": "FEMALE_GENITALIA_EXPOSED"}
if ERAX_PATH and os.path.exists(ERAX_PATH):
    try:
        from ultralytics import YOLO
        EX = YOLO(ERAX_PATH)
        print("EraX model ON")
    except Exception as e:
        print("EraX load fail:", e)

def run_erax(pil):
    out = []
    res = EX.predict(pil, conf=0.10, imgsz=640, verbose=False)[0]
    for b in res.boxes:
        name = str(res.names[int(b.cls[0])]).lower()
        cls = ERAX_MAP.get(name)
        if not cls:
            continue
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
        out.append({"class": cls, "score": float(b.conf[0]),
                    "box": [x1, y1, x2 - x1, y2 - y1]})
    return out

# Marqo NSFW classifier (optional): pip install timm torch
CLS = None
try:
    import timm, torch
    CLS = timm.create_model("hf_hub:Marqo/nsfw-image-detection-384", pretrained=True).eval()
    CLS_TF = timm.data.create_transform(
        **timm.data.resolve_model_data_config(CLS), is_training=False)
    _names = list(CLS.pretrained_cfg.get("label_names", []))
    CLS_IDX = _names.index("NSFW") if "NSFW" in _names else 0
    print("NSFW classifier ON")
except Exception as e:
    print("NSFW classifier OFF:", e)

def nsfw_score(pil):
    """0-1 NSFW probability, classifier na ho to None."""
    if CLS is None:
        return None
    try:
        with torch.no_grad():
            p = CLS(CLS_TF(pil.convert("RGB")).unsqueeze(0)).softmax(dim=-1)[0]
        return float(p[CLS_IDX])
    except Exception:
        logging.exception("classifier fail")
        return None

SEM = asyncio.Semaphore(1)  # ek time pe ek heavy job

try:
    S = json.load(open(FILE))
except Exception:
    S = {}

# purani settings migrate (enhance mode hata, mode numbers badle)
if S.get("_v") != 2:
    _MAP = {0: 0, 1: 3, 2: 1, 3: 2, 4: 3}
    for _k, _v in list(S.items()):
        if isinstance(_v, dict) and "mode" in _v:
            _v["mode"] = _MAP.get(_v["mode"], 3)
    S["_v"] = 2
    try:
        json.dump(S, open(FILE, "w"))
    except Exception:
        pass

def get(uid):
    return {**DEFAULT, **S.get(str(uid), {})}

def put(uid, key, val):
    s = get(uid); s[key] = val; S[str(uid)] = s
    json.dump(S, open(FILE, "w"))

# ---------------- face ----------------
def find_faces(pil):
    arr = np.array(pil.convert("L"))
    h, w = arr.shape
    s = min(1.0, 1000 / max(w, h))
    small = cv2.resize(arr, None, fx=s, fy=s) if s < 1 else arr
    small = cv2.equalizeHist(small)
    found = []
    for casc, flip in ((FRONT, False), (PROFILE, False), (PROFILE, True)):
        g = cv2.flip(small, 1) if flip else small
        for (x, y, bw, bh) in casc.detectMultiScale(g, 1.1, 5, minSize=(24, 24)):
            if flip:
                x = g.shape[1] - x - bw
            found.append((x / s, y / s, bw / s, bh / s))
    return found

def glass(data, blur, grain, keep_faces):
    orig = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = orig.size
    p = blur / 100
    img = orig.filter(ImageFilter.GaussianBlur(max(1, p * max(w, h) * 0.05)))
    img = Image.blend(img, Image.new("RGB", (w, h), (255, 255, 255)), 0.03 + 0.12 * p)
    if grain > 0:
        noise = Image.effect_noise((w, h), 40).convert("RGB")
        img = Image.blend(img, noise, 0.30 * grain / 100)
    if keep_faces:
        boxes = find_faces(orig)
        if boxes:
            mask = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(mask)
            for x, y, bw, bh in boxes:
                px, py = bw * 0.2, bh * 0.3
                d.ellipse([x - px, y - py, x + bw + px, y + bh + py], fill=255)
            mask = mask.filter(ImageFilter.GaussianBlur(max(2, min(w, h) * 0.01)))
            img = Image.composite(orig, img, mask)
    out = io.BytesIO(); img.save(out, "JPEG", quality=92)
    return out.getvalue()

# ---------------- body blur (face clear) ----------------
def person_mask(pil):
    """Person ka mask (0-255 L image). mediapipe na ho to None."""
    if SEG is None:
        return None
    arr = np.array(pil)
    m = SEG.process(arr).segmentation_mask
    m = (m > 0.30).astype(np.uint8) * 255
    return Image.fromarray(m, "L")

def body_blur(data, blur, grain, force=False):
    orig = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = orig.size
    minside = min(w, h)

    # 1) body mask
    body = person_mask(orig)
    seg_ok = body is not None
    if body is None:
        body = Image.new("L", (w, h), 255)          # fallback: poori image
    else:
        body = body.filter(ImageFilter.MaxFilter(
            max(3, (int(minside * 0.015) // 2) * 2 + 1)))   # thoda failao

    # 2) NudeNet: faces + private parts (parts ko hamesha body me jodo)
    dets = run_detector(orig)
    triggered = any(
        d["class"] in TRIGGER and float(d["score"]) >= CENSOR_T[d["class"]][0]
        for d in dets)
    if not force and not triggered:
        sc = nsfw_score(orig)           # part nahi mila, classifier se dobara check
        if sc is None or sc < NSFW_FALLBACK:
            return None, 0, seg_ok      # normal image, kuch nahi karna
    bd = ImageDraw.Draw(body)
    fboxes = []
    for d in dets:
        c, sc = d["class"], float(d["score"])
        x, y, bw, bh = d["box"]
        if c in FACE_CLASSES and sc >= 0.30:
            fboxes.append((x, y, bw, bh))
        elif c in CENSOR_T and sc >= CENSOR_T[c][0]:
            _, px, py, _ = CENSOR_T[c]
            bd.ellipse([x - bw * px, y - bh * py, x + bw * (1 + px), y + bh * (1 + py)],
                       fill=255)
    fboxes += find_faces(orig)

    # 3) face ko body se hatao
    face = Image.new("L", (w, h), 0)
    fd = ImageDraw.Draw(face)
    for x, y, bw, bh in fboxes:
        px, py = bw * 0.22, bh * 0.35
        fd.ellipse([x - px, y - py, x + bw + px, y + bh + py], fill=255)
    face = face.filter(ImageFilter.GaussianBlur(max(2, minside * 0.008)))
    body = body.filter(ImageFilter.GaussianBlur(max(2, minside * 0.006)))
    final = Image.fromarray(
        (np.array(body, dtype=np.float32) * (1 - np.array(face, dtype=np.float32) / 255)
         ).astype(np.uint8), "L")

    # 4) blur + grain sirf mask ke andar
    p = blur / 100
    blurred = orig.filter(ImageFilter.GaussianBlur(max(2, p * max(w, h) * 0.05)))
    blurred = Image.blend(blurred, Image.new("RGB", (w, h), (255, 255, 255)), 0.03 + 0.12 * p)
    if grain > 0:
        noise = Image.effect_noise((w, h), 40).convert("RGB")
        blurred = Image.blend(blurred, noise, 0.30 * grain / 100)
    img = Image.composite(blurred, orig, final)
    out = io.BytesIO(); img.save(out, "JPEG", quality=95)
    return out.getvalue(), len(fboxes), seg_ok

# ---------------- private area detection ----------------
def run_detector(pil):
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as t:
        pil.save(t, "JPEG", quality=95)
        path = t.name
    try:
        out = []
        for det in DETECTORS:                  # 640m + 320n
            out += det.detect(path)
        if EX is not None:                     # EraX (optional)
            out += run_erax(pil)
        return out
    finally:
        os.remove(path)

def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0

def nms(items, thr=0.5):
    kept = []
    for it in sorted(items, key=lambda i: -i[1]):
        if all(it[0] != k[0] or iou(it[2], k[2]) < thr for k in kept):
            kept.append(it)
    return kept

def detect_parts(img):
    """Upscale + padding + 2-scale tiles + flip + rotation + contrast pass."""
    w, h = img.size
    if max(w, h) < 1000:
        k = 1000 / max(w, h)
        img = img.resize((round(w * k), round(h * k)), Image.LANCZOS)
    else:
        k = 1.0
    iw, ih = img.size
    pad = int(max(iw, ih) * 0.12)
    canvas = Image.new("RGB", (iw + 2 * pad, ih + 2 * pad), (114, 114, 114))
    canvas.paste(img, (pad, pad))
    W, H = canvas.size

    views = [(0, 0, W, H)]                    # pehla = full view
    for s in (0.62, 0.45):
        tw, th = int(W * s), int(H * s)
        xs = sorted({0, (W - tw) // 2, W - tw})
        ys = sorted({0, (H - th) // 2, H - th})
        views += [(x, y, x + tw, y + th) for x in xs for y in ys]

    found = []
    for i, (x0, y0, x1, y1) in enumerate(views):
        v = canvas.crop((x0, y0, x1, y1)); vw, vh = v.size
        full = (i == 0)
        variants = [v]
        if full:
            variants.append(ImageEnhance.Contrast(v).enhance(1.4))
        for base in variants:
            for rot in ((0, 90, 270) if full else (0,)):
                for flip in (False, True):
                    vv = base
                    if rot == 90:
                        vv = vv.transpose(Image.ROTATE_90)
                    elif rot == 270:
                        vv = vv.transpose(Image.ROTATE_270)
                    if flip:
                        vv = vv.transpose(Image.FLIP_LEFT_RIGHT)
                    rw, rh = vv.size
                    for d in run_detector(vv):
                        x, y, bw, bh = d["box"]
                        if flip:
                            x = rw - x - bw
                        if rot == 90:
                            x, y, bw, bh = vw - y - bh, x, bh, bw
                        elif rot == 270:
                            x, y, bw, bh = y, vh - x - bw, bh, bw
                        found.append((d["class"], float(d["score"]),
                                      [(x + x0 - pad) / k, (y + y0 - pad) / k,
                                       bw / k, bh / k]))
    return nms(found, 0.5)

def censor(data, blur, grain):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    # detection chhoti copy pe (4K image pe fast), blur asli size pe
    s = min(1.0, DETECT_SIDE / max(w, h))
    det_img = img.resize((round(w * s), round(h * s)), Image.LANCZOS) if s < 1 else img
    parts = detect_parts(det_img)
    if s < 1:
        parts = [(c, sc, [x / s, y / s, bw / s, bh / s])
                 for c, sc, (x, y, bw, bh) in parts]
    report = "\n".join(
        f"{'[BLUR] ' if c in CENSOR_T and sc >= CENSOR_T[c][0] else ''}{c}  {sc:.2f}"
        for c, sc, _ in parts if sc >= 0.10)
    targets = [(c, sc, b) for c, sc, b in parts
               if c in CENSOR_T and sc >= CENSOR_T[c][0]]
    if not targets:
        return None, 0, report, 0
    trig = sum(1 for c, sc, _ in targets if c in TRIGGER)
    p = blur / 100
    minside = min(w, h)
    for cls, sc, (x, y, bw, bh) in targets:
        _, padx, pady, shape = CENSOR_T[cls]
        bw = max(bw, minside * 0.06); bh = max(bh, minside * 0.06)
        cx, cy = x + bw / 2, y + bh / 2
        bw *= 1 + 2 * padx; bh *= 1 + 2 * pady
        x0, y0 = max(0, int(cx - bw / 2)), max(0, int(cy - bh / 2))
        x1, y1 = min(w, int(cx + bw / 2)), min(h, int(cy + bh / 2))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        crop = img.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        r = max(4, max(cw, ch) * (0.22 + 0.50 * p))
        crop = crop.filter(ImageFilter.GaussianBlur(r))
        if grain > 0:
            noise = Image.effect_noise((cw, ch), 40).convert("RGB")
            crop = Image.blend(crop, noise, 0.30 * grain / 100)
        m = Image.new("L", (cw, ch), 0)
        md = ImageDraw.Draw(m)
        if shape == "ellipse":
            md.ellipse([0, 0, cw - 1, ch - 1], fill=255)
        else:
            md.rounded_rectangle([0, 0, cw - 1, ch - 1], radius=min(cw, ch) // 3, fill=255)
        m = m.filter(ImageFilter.GaussianBlur(max(2, min(cw, ch) / 10)))
        img.paste(crop, (x0, y0), m)
    out = io.BytesIO(); img.save(out, "JPEG", quality=95)
    return out.getvalue(), len(targets), report, trig

# ---------------- enhance (sirf ALL-IN-ONE ke andar) ----------------
def enhance(data):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    long_side = max(w, h)
    if long_side <= 2000:
        arr = cv2.fastNlMeansDenoisingColored(np.array(img), None, 3, 3, 7, 21)
        img = Image.fromarray(arr)
    if long_side < 3840:
        sc = 3840 / long_side
        img = img.resize((round(w * sc), round(h * sc)), Image.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=3))
    img = ImageEnhance.Contrast(img).enhance(1.05)
    img = ImageEnhance.Color(img).enhance(1.08)
    out = io.BytesIO(); img.save(out, "JPEG", quality=95, subsampling=0)
    return out.getvalue()

# ---------------- ALL-IN-ONE ----------------
def full_pipeline(data, blur, grain):
    """1) enhance  2) private parts blur  3) body blur (face clear)"""
    enh = enhance(data) if ENHANCE else data
    cen, n, rep, trig = censor(enh, blur, grain)
    score = None
    if trig == 0:
        # koi part nahi mila: classifier bole ki image NSFW hai to bhi body blur
        score = nsfw_score(Image.open(io.BytesIO(enh)).convert("RGB"))
        if score is None or score < NSFW_FALLBACK:   # normal image: blur nahi
            return (enh if NORMAL_ENHANCE else data), 0, 0, True, rep, False, score
    res, nf, seg_ok = body_blur(cen if cen else enh, blur, grain, force=True)
    return res, n, nf, seg_ok, rep, True, score

def run_mode(data, s):
    """Hamesha (image bytes, debug info) lautata hai. Kuch na mile to image waisi hi."""
    m = s["mode"]
    if m == 0:
        return glass(data, s["blur"], s["grain"], bool(s["face"])), None
    if m == 1:
        res, n, rep, _ = censor(data, s["blur"], s["grain"])
        return (res or data), (rep or "kuch nahi mila")
    if m == 2:
        res, nf, seg_ok = body_blur(data, s["blur"], s["grain"])
        return (res or data), (f"body blur: {'haan' if res else 'nahi'} | "
                               f"face: {nf} | mediapipe: {'ok' if seg_ok else 'NAHI'}")
    res, n, nf, seg_ok, rep, applied, score = full_pipeline(data, s["blur"], s["grain"])
    sc_txt = "off" if score is None else f"{score:.2f}"
    return res, (f"body blur: {'haan' if applied else 'nahi'} | face: {nf} | "
                 f"nsfw score: {sc_txt} | mediapipe: {'ok' if seg_ok else 'NAHI'}\n"
                 f"{rep or 'kuch nahi mila'}")

# ---------------- UI ----------------
def panel(uid):
    s = get(uid)
    def row(prefix, vals, cur):
        return [B(f"✅{v}" if v == cur else str(v), callback_data=f"{prefix}:{v}") for v in vals]
    bv = list(range(10, 101, 10)); gv = list(range(0, 101, 10))
    mode_btn = B(f"🔁 Mode: {MODES[s['mode']]}",
                 callback_data=f"m:{(s['mode'] + 1) % len(MODES)}")
    face_btn = B("👤 Face safe: ON" if s["face"] else "👤 Face safe: OFF",
                 callback_data=f"f:{0 if s['face'] else 1}")
    dbg_btn = B("🔍 Debug: ON" if s["debug"] else "🔍 Debug: OFF",
                callback_data=f"d:{0 if s['debug'] else 1}")
    kb = [[mode_btn], row("b", bv[:5], s["blur"]), row("b", bv[5:], s["blur"]),
          row("g", gv[:6], s["grain"]), row("g", gv[6:], s["grain"]),
          [face_btn, dbg_btn]]
    text = (f"Mode: {MODES[s['mode']]}\n"
            f"Blur: {s['blur']}%   Grain: {s['grain']}%\n"
            f"Face safe: {'ON' if s['face'] else 'OFF'}   Debug: {'ON' if s['debug'] else 'OFF'}\n\n"
            "Pehla button = mode badlo\n"
            "ALL-IN-ONE = enhance, phir private parts blur, phir body blur (face clear)\n"
            "Normal image (private part nahi) pe blur nahi hota\n"
            "Blur (10-100) aur Grain (0-100) sab modes me chalte hain\n"
            "Face safe sirf Glass Blur mode me\n"
            "Ek baar me kitni bhi images (album) bhejo, line se ek ek hoke ek saath wapas aayengi\n"
            "Image ke sath jo caption bhejoge wahi wapas aayega\n"
            "Debug ON = detection ki info alag message me aayegi")
    return text, InlineKeyboardMarkup(kb)

async def start(u: Update, c: ContextTypes.DEFAULT_TYPE):
    t, kb = panel(u.effective_user.id)
    await u.message.reply_text("Image bhejo.\n\n" + t, reply_markup=kb)

async def settings(u: Update, c: ContextTypes.DEFAULT_TYPE):
    t, kb = panel(u.effective_user.id)
    await u.message.reply_text(t, reply_markup=kb)

async def set_cmd(u: Update, c: ContextTypes.DEFAULT_TYPE):
    try:
        b, g = int(c.args[0]), int(c.args[1])
        assert 10 <= b <= 100 and 0 <= g <= 100
    except Exception:
        return await u.message.reply_text("Aise likho: /set 70 30  (blur 10-100, grain 0-100)")
    put(u.effective_user.id, "blur", b); put(u.effective_user.id, "grain", g)
    await u.message.reply_text(f"Set: Blur {b}%, Grain {g}% ✅")

async def button(u: Update, c: ContextTypes.DEFAULT_TYPE):
    q = u.callback_query
    if q.from_user.id not in OWNERS:
        await q.answer("Ye private bot hai", show_alert=True)
        return
    k, v = q.data.split(":")
    put(q.from_user.id, {"b": "blur", "g": "grain", "f": "face",
                         "m": "mode", "d": "debug"}[k], int(v))
    await q.answer("Saved")
    t, kb = panel(q.from_user.id)
    try:
        await q.edit_message_text(t, reply_markup=kb)
    except Exception:
        pass

# ---------------- bhejna (caption jaisa aaya waisa hi) ----------------
def fit_photo(data):
    """Telegram photo limits: 10MB tak, width+height <= 10000. Zyada ho to chhota karo."""
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        if len(data) <= 9_000_000 and w + h <= 9500:
            return data
        if w + h > 9500:
            k = 9500 / (w + h)
            img = img.resize((int(w * k), int(h * k)), Image.LANCZOS)
        for q in (95, 90, 85, 80, 70):
            out = io.BytesIO(); img.save(out, "JPEG", quality=q)
            if out.tell() <= 9_000_000:
                break
        return out.getvalue()
    except Exception:
        return data

def _bio(it):
    bio = io.BytesIO(it["res"]); bio.name = it["name"]
    return bio

async def send_one(msg, it):
    kw = dict(caption=it["cap"], caption_entities=it["ents"])
    try:
        if it["as_doc"]:
            await msg.reply_document(_bio(it), **kw)
        else:
            await msg.reply_photo(_bio(it), **kw)
    except Exception:
        if it["as_doc"]:
            raise
        logging.exception("photo send fail, document me bhej raha hoon")
        await msg.reply_document(_bio(it), **kw)

async def send_album(msg, chunk):
    media = []
    for it in chunk:
        kw = dict(caption=it["cap"], caption_entities=it["ents"])
        if it["as_doc"]:
            media.append(InputMediaDocument(_bio(it), **kw))
        else:
            media.append(InputMediaPhoto(_bio(it), **kw))
    try:
        await msg.reply_media_group(media)
    except Exception:
        logging.exception("album send fail, ek ek karke bhej raha hoon")
        for it in chunk:
            await send_one(msg, it)

async def send_items(msg, items):
    runs = []                                   # same type ke consecutive items
    for it in items:
        if runs and runs[-1][0] == it["as_doc"]:
            runs[-1][1].append(it)
        else:
            runs.append((it["as_doc"], [it]))
    for _, run in runs:
        for i in range(0, len(run), 10):        # album me max 10
            chunk = run[i:i + 10]
            if len(chunk) == 1:
                await send_one(msg, chunk[0])
            else:
                await send_album(msg, chunk)

async def run_batch(msgs):
    first = msgs[0]
    uid = first.from_user.id
    s = get(uid)
    n = len(msgs)
    wait = await first.reply_text(
        "Ho raha hai, wait karo..." if n == 1 else f"{n} images line se ho rahi hain...")
    items, infos, failed = [], [], 0
    for i, m in enumerate(msgs, 1):
        try:
            if n > 1:
                try:
                    await wait.edit_text(f"Image {i}/{n} ho rahi hai...")
                except Exception:
                    pass
            fobj = m.photo[-1] if m.photo else m.document
            f = await fobj.get_file()
            data = bytes(await f.download_as_bytearray())
            async with SEM:
                res, info = await asyncio.to_thread(run_mode, data, s)
            res = fit_photo(res)                 # hamesha photo, document nahi
            as_doc = False
            name = f"image_{m.message_id}.jpg"
            items.append({"res": res, "as_doc": as_doc, "name": name,
                          "cap": m.caption or None,
                          "ents": m.caption_entities or None})
            if info:
                infos.append(f"#{i}\n{info}")
        except Exception:
            logging.exception("image fail")
            failed += 1
    try:
        await wait.delete()
    except Exception:
        pass
    await send_items(first, items)
    if s["debug"] and infos:
        await first.reply_text(("🔍 Debug:\n" + "\n\n".join(infos))[:4000])
    if failed:
        await first.reply_text(f"{failed} image me error aayi, wo dobara bhej do")

# ---------------- album collect ----------------
GROUPS = {}
TASKS = set()

def spawn(coro):
    t = asyncio.create_task(coro)
    TASKS.add(t)
    t.add_done_callback(TASKS.discard)

async def safe_batch(msgs):
    try:
        await run_batch(msgs)
    except Exception:
        logging.exception("batch fail")

async def flush_group(gid):
    await asyncio.sleep(GROUP_WAIT)
    msgs = sorted(GROUPS.pop(gid, []), key=lambda m: m.message_id)
    if msgs:
        await safe_batch(msgs)

async def collect(u: Update, c: ContextTypes.DEFAULT_TYPE):
    m = u.message
    gid = m.media_group_id
    if gid is None:
        spawn(safe_batch([m]))
        return
    if gid not in GROUPS:
        GROUPS[gid] = []
        spawn(flush_group(gid))
    GROUPS[gid].append(m)

async def approve_join(u: Update, c: ContextTypes.DEFAULT_TYPE):
    """Bot jis channel/group me admin hai wahan join request apne aap approve."""
    r = u.chat_join_request
    try:
        await r.approve()
        logging.info("join approved: user %s -> %s", r.from_user.id, r.chat.title)
    except Exception:
        logging.exception("join approve fail (bot ko 'Invite users' admin right chahiye)")

async def deny(u: Update, c: ContextTypes.DEFAULT_TYPE):
    await u.message.reply_text("\U0001F512 Ye private bot hai, sirf owner use kar sakta hai.")

OWN = filters.User(user_id=list(OWNERS))
app = Application.builder().token(TOKEN).build()
app.add_handler(CommandHandler("start", start, filters=OWN))
app.add_handler(CommandHandler("settings", settings, filters=OWN))
app.add_handler(CommandHandler("set", set_cmd, filters=OWN))
app.add_handler(CallbackQueryHandler(button, pattern=r"^[bgfmd]:"))
app.add_handler(MessageHandler((filters.PHOTO | filters.Document.IMAGE) & OWN, collect))
app.add_handler(ChatJoinRequestHandler(approve_join))
app.add_handler(MessageHandler(filters.ChatType.PRIVATE & ~OWN, deny), group=1)
print("Bot chalu. Owner IDs:", len(OWNERS))
app.run_polling(allowed_updates=Update.ALL_TYPES)
