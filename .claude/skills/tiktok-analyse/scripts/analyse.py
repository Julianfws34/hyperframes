#!/usr/bin/env python3
"""TikTok-/Kurzvideo-Analyse: Link oder Datei rein, Messdaten + Bilder raus.

Aufruf:
  python analyse.py <tiktok-link-oder-datei> --out <ordner> [--no-transcript] [--model small]

Ergebnis im Ordner:
  video.mp4, audio.wav, info.json (falls Link)
  shots/shot_XX.jpg      ein Bild pro Einstellung (Mitte)
  sheet.jpg              Kontaktbogen: 1 Bild pro Sekunde
  hook/hook_XX.jpg       erste 3 Sekunden, 4 Bilder pro Sekunde
  messung.json           Schnitte, Zooms, Lautheit, Audio-Spitzen, Farben, Transkript
  transkript.txt         Text mit Zeitstempeln
Benötigt: ffmpeg/ffprobe, python: numpy, opencv-python-headless, yt-dlp; optional faster-whisper.
"""
import argparse, json, os, shutil, subprocess, sys, re
import numpy as np
import cv2


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def fetch(src, out):
    if os.path.isfile(src):
        dst = os.path.join(out, "video" + os.path.splitext(src)[1])
        shutil.copy(src, dst)
        return dst, {}
    tpl = os.path.join(out, "video.%(ext)s")
    run([sys.executable, "-m", "yt_dlp", "-f", "b[ext=mp4]/b", "-o", tpl,
         "--write-info-json", "--no-playlist", src])
    vid = next(os.path.join(out, f) for f in os.listdir(out)
               if f.startswith("video.") and not f.endswith(".json"))
    info = {}
    ij = os.path.join(out, "video.info.json")
    if os.path.exists(ij):
        raw = json.load(open(ij, encoding="utf-8"))
        keys = ["title", "description", "uploader", "duration", "view_count", "like_count",
                "comment_count", "repost_count", "upload_date", "track", "artist", "tags"]
        info = {k: raw.get(k) for k in keys if raw.get(k) is not None}
        os.replace(ij, os.path.join(out, "info.json"))
    return vid, info


def probe(vid):
    p = json.loads(run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                        "-show_streams", vid]).stdout)
    v = next(s for s in p["streams"] if s["codec_type"] == "video")
    num, den = v["r_frame_rate"].split("/")
    return {"breite": v["width"], "hoehe": v["height"], "fps": round(int(num) / int(den), 3),
            "dauer_s": round(float(p["format"]["duration"]), 2),
            "hat_ton": any(s["codec_type"] == "audio" for s in p["streams"])}


def frames_small(vid, fps, w=160):
    """Alle Bilder in kleiner Auflösung (Graustufen) + Zeitstempel."""
    cap = cv2.VideoCapture(vid)
    out, ts, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h = int(f.shape[0] * w / f.shape[1])
        out.append(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA))
        ts.append(i / fps)
        i += 1
    return out, ts


def detect_cuts(frames, ts, thr=0.35):
    """Harte Schnitte: Histogramm-Abstand + Pixeldifferenz zwischen Nachbarbildern."""
    cuts, prev_h = [], None
    scores = []
    for i, f in enumerate(frames):
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev_h is not None:
            d = cv2.compareHist(prev_h, h, cv2.HISTCMP_BHATTACHARYYA)
            px = np.mean(cv2.absdiff(f, frames[i - 1])) / 255
            scores.append(0.6 * d + 0.4 * px * 2)
        else:
            scores.append(0)
        prev_h = h
    s = np.array(scores)
    med = np.median(s) + 1e-6
    for i in range(1, len(s)):
        # Spitze, deutlich über Umgebung und Grundrauschen
        local = np.median(s[max(0, i - 8):i + 8]) + 1e-6
        if s[i] > thr and s[i] > 3 * local and s[i] > 4 * med:
            if not cuts or ts[i] - cuts[-1] > 0.25:
                cuts.append(round(ts[i], 3))
    return cuts


def detect_zoom(frames, ts, cuts, step=3):
    """Skalierungsänderung pro Einstellung (ORB + Ähnlichkeitstransformation)."""
    orb = cv2.ORB_create(500)
    bounds = [0.0] + cuts + [ts[-1] + 1e-3]
    events = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = [i for i, t in enumerate(ts) if a <= t < b][::step]
        if len(idx) < 3:
            continue
        scale, per = 1.0, []
        for i0, i1 in zip(idx[:-1], idx[1:]):
            g0 = cv2.cvtColor(cv2.resize(frames[i0], None, fx=2, fy=2), cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(cv2.resize(frames[i1], None, fx=2, fy=2), cv2.COLOR_BGR2GRAY)
            k0, d0 = orb.detectAndCompute(g0, None)
            k1, d1 = orb.detectAndCompute(g1, None)
            if d0 is None or d1 is None or len(k0) < 12 or len(k1) < 12:
                continue
            m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
            if len(m) < 12:
                continue
            p0 = np.float32([k0[x.queryIdx].pt for x in m])
            p1 = np.float32([k1[x.trainIdx].pt for x in m])
            M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC)
            if M is None or inl.sum() < 10:
                continue
            sc = float(np.hypot(M[0, 0], M[1, 0]))
            if 0.8 < sc < 1.25:
                scale *= sc
                per.append(sc)
        if per:
            dur = b - a
            kind = "zoom_in" if scale > 1.04 else "zoom_out" if scale < 0.96 else "statisch/pan"
            events.append({"start": round(a, 2), "ende": round(min(b, ts[-1]), 2),
                           "skalierung_gesamt": round(scale, 3), "art": kind,
                           "pro_sekunde": round(scale ** (1 / max(dur, 0.1)), 3)})
    return events


def colours(frames):
    small = np.concatenate([cv2.resize(f, (40, 71)).reshape(-1, 3) for f in frames[::15]])
    data = np.float32(small)
    _, lab, cen = cv2.kmeans(data, 6, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1),
                             3, cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lab.flatten(), minlength=6)
    order = np.argsort(-cnt)
    hsv = cv2.cvtColor(np.uint8(small.reshape(-1, 1, 3)), cv2.COLOR_BGR2HSV)
    return {"palette": ["#%02x%02x%02x" % tuple(int(c) for c in cen[i][::-1]) for i in order],
            "anteil": [round(cnt[i] / cnt.sum(), 2) for i in order],
            "saettigung_mittel": round(float(hsv[..., 1].mean()) / 255, 2),
            "helligkeit_mittel": round(float(hsv[..., 2].mean()) / 255, 2)}


def audio_analysis(wav):
    import wave
    with wave.open(wav) as w:
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    hop = sr // 20  # 50 ms
    n = len(a) // hop
    rms = np.sqrt(np.mean(a[:n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    # Spitzen: kurzer Lautheitssprung > 9 dB über die letzten 0,5 s -> möglicher Soundeffekt/Akzent
    peaks = []
    for i in range(10, n):
        if db[i] - np.median(db[i - 10:i]) > 9 and db[i] > -30:
            t = round(i * 0.05, 2)
            if not peaks or t - peaks[-1] > 0.4:
                peaks.append(t)
    per_sec = [round(float(np.mean(db[i:i + 20])), 1) for i in range(0, n, 20)]
    stille = [round(i * 0.05, 2) for i in range(n) if db[i] < -45]
    return {"lautheit_db_pro_sekunde": per_sec, "akzent_spitzen_s": peaks,
            "stille_anteil": round(len(stille) / max(n, 1), 2)}


def transcribe(wav, model):
    from faster_whisper import WhisperModel
    import wave
    with wave.open(wav) as w:  # 16 kHz mono; als Array übergeben, umgeht PyAV-Versionsprobleme
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    m = WhisperModel(model, device="cpu", compute_type="int8")
    segs, info = m.transcribe(audio, word_timestamps=True, vad_filter=False)
    out, words = [], []
    for s in segs:
        out.append({"start": round(s.start, 2), "ende": round(s.end, 2), "text": s.text.strip()})
        for w in s.words or []:
            words.append({"t": round(w.start, 2), "w": w.word.strip()})
    return {"sprache": info.language, "segmente": out, "woerter": words}


def write_images(vid, out, cuts, dur):
    os.makedirs(os.path.join(out, "shots"), exist_ok=True)
    os.makedirs(os.path.join(out, "hook"), exist_ok=True)
    b = [0.0] + cuts + [dur]
    for i, (a, e) in enumerate(zip(b[:-1], b[1:])):
        run(["ffmpeg", "-v", "error", "-y", "-ss", str((a + e) / 2), "-i", vid, "-frames:v", "1",
             "-vf", "scale=360:-2", os.path.join(out, "shots", f"shot_{i:02d}.jpg")])
    run(["ffmpeg", "-v", "error", "-y", "-t", "3", "-i", vid, "-vf", "fps=4,scale=360:-2",
         os.path.join(out, "hook", "hook_%02d.jpg")])
    cols = 8
    rows = int(np.ceil(dur / cols))
    run(["ffmpeg", "-v", "error", "-y", "-i", vid, "-vf",
         f"fps=1,scale=180:-2,drawtext=text='%{{pts\\:hms}}':x=4:y=4:fontsize=14:fontcolor=yellow:box=1:boxcolor=black@0.6,tile={cols}x{rows}",
         "-frames:v", "1", os.path.join(out, "sheet.jpg")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-transcript", action="store_true")
    ap.add_argument("--model", default="small")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vid, info = fetch(a.src, a.out)
    meta = probe(vid)
    frames, ts = frames_small(vid, meta["fps"])
    cuts = detect_cuts(frames, ts)
    shots = np.diff([0.0] + cuts + [meta["dauer_s"]])
    res = {"quelle": a.src, "info": info, "video": meta,
           "schnitte_s": cuts, "anzahl_einstellungen": len(shots),
           "einstellungslaenge_mittel_s": round(float(shots.mean()), 2),
           "einstellungslaenge_median_s": round(float(np.median(shots)), 2),
           "schnitte_pro_minute": round(len(cuts) / meta["dauer_s"] * 60, 1),
           "schnitte_je_10s": [sum(1 for c in cuts if i <= c < i + 10)
                                for i in range(0, int(meta["dauer_s"]) + 1, 10)],
           "zoom": detect_zoom(frames, ts, cuts), "farben": colours(frames)}
    write_images(vid, a.out, cuts, meta["dauer_s"])
    if meta["hat_ton"]:
        wav = os.path.join(a.out, "audio.wav")
        run(["ffmpeg", "-v", "error", "-y", "-i", vid, "-ac", "1", "-ar", "16000", wav])
        res["audio"] = audio_analysis(wav)
        if not a.no_transcript:
            try:
                tr = transcribe(wav, a.model)
                res["transkript"] = tr
                n = len(tr["woerter"])
                res["woerter_pro_minute"] = round(n / meta["dauer_s"] * 60) if n else 0
                res["hook_text_erste_3s"] = " ".join(w["w"] for w in tr["woerter"] if w["t"] < 3)
                with open(os.path.join(a.out, "transkript.txt"), "w", encoding="utf-8") as f:
                    for s in tr["segmente"]:
                        f.write(f"[{s['start']:6.2f}-{s['ende']:6.2f}] {s['text']}\n")
            except Exception as e:  # Modell nicht ladbar o. ä.
                res["transkript_fehler"] = str(e)[:300]
    with open(os.path.join(a.out, "messung.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    short = {k: v for k, v in res.items() if k not in ("transkript", "audio")}
    print(json.dumps(short, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
