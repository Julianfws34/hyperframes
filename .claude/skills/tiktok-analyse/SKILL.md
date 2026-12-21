---
name: tiktok-analyse
description: Analysiert ein TikTok-/Kurzvideo per Link oder Datei (Hook, Spannungsbogen, Schnitttempo, Zooms, Untertitel, Farben, Ton, CTA, Länge) und leitet eine Vorlage für ein 9:16-HyperFrames-Video ab. Verwenden, sobald ein TikTok-Link (tiktok.com, vm.tiktok.com) eingefügt wird oder ein Kurzvideo ausgewertet werden soll.
---

# TikTok-Analyse

## 1. Messen
```bash
pip install yt-dlp faster-whisper opencv-python-headless numpy   # einmalig; ffmpeg muss installiert sein
python .claude/skills/tiktok-analyse/scripts/analyse.py "<tiktok-link oder datei>" --out <ordner>
```
Lädt das Video (yt-dlp), misst harte Schnitte, Zoom pro Einstellung, Farbpalette, Lautheit/Akzent-Spitzen, erstellt ein Wort-Transkript (Whisper „small“) und Bilder: `sheet.jpg` (1 Bild/s), `hook/` (erste 3 s, 4 Bilder/s), `shots/` (1 Bild pro Einstellung). Alles Messbare steht in `messung.json`.

Cloud-Hinweis: Download braucht freigegebene Hosts (vm.tiktok.com, www.tiktok.com und den Video-CDN-Host, den yt-dlp meldet, z. B. v19-webapp-prime.us.tiktok.com), Whisper braucht huggingface.co und seine CDN-Hosts. Blockiert TikTok trotzdem, auf dem eigenen PC laufen lassen oder die MP4 hochladen und als Datei übergeben.

## 2. Ansehen
Lies `sheet.jpg`, `hook/`-Bilder (als Kachel: `ffmpeg -i hook/hook_%02d.jpg -vf tile=6x2 hook_tile.jpg`) und 1–2 Einzelbilder mit Untertitel. Daraus: Untertitel-Stil (Wörter pro Einblendung, Farbe, Kontur, Position, Animation), sichtbarer CTA, Text-Overlays, Bildstil.

## 3. Bericht `analyse.md` nach festem Raster
1. Hook (0–4 s): Bild, erster Satz, Kamera, Overlay
2. Story-Aufbau: Tabelle Zeit / Phase / Inhalt / Spannungsmittel, Muster der offenen Fragen, Ende
3. Schnitttempo: Anzahl, Ø/Median-Einstellung, Schnitte je 10 s, wo dicht, wo ruhig
4. Zooms: Anteil bewegter Einstellungen, typische Stärke, Akzent-Zooms mit Satz
5. Untertitel-Stil
6. Animations-/Farbstil mit Palette
7. Ton: Wörter/Min., Pausen, Musik, Soundeffekte (Akzent-Spitzen nahe Schnitten; Sprache erzeugt auch Spitzen, also als Schätzung nennen)
8. Call to Action: wo, wie; falls keiner, wo er bei uns hingehört (~45–50 %, nach offener Frage)
9. Länge und Kürzung auf ~60 s

Dann **„Vorlage für unsere HyperFrames-Videos“**: 1080×1920, 30 fps, ~60 s, mit konkreten Werten für Hook, Takt, Zoom-Stärken und Eases, Spannung, CTA-Zeitpunkt und -Text, Untertitel (Farbe, Kontur, Schrift, Größe, Position, Animation), Ton (gleiche ElevenLabs-Stimme, SFX auf Schnitten), Ende/Loop, Look.

Ablage: `/mnt/project-files/tiktok-clips/analysen/<datum>_<kanal>-<thema>/` mit analyse.md, messung.json, transkript.txt, sheet.jpg, hook_tile.jpg, info.json.
