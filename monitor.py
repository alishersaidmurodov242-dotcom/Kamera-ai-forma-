"""3-QADAM: forma va beyjik nazorati + Telegram bot.

Kameradagi har bir odamni topadi, kuzatadi, forma va beyjikni reference/ dagi
namunalar bilan solishtiradi va natijani rasm bilan Telegram botga yuboradi.

    python monitor.py               # birinchi kamera
    python monitor.py --show        # oynada ko'rsatish (q - chiqish)
    python monitor.py --camera kirish_2
"""
import argparse
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

from core.checker import ATTRS, Checker
from core.config import ROOT, get_camera, load_config, rtsp_url
from core.stream import CameraStream
from core.telegram import TelegramBot

NAMES = {"forma": ("👔", "Forma"), "beyjik": ("🪪", "Beyjik")}


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def caption(cam_name, verdicts, n):
    lines = [f"📷 <b>{cam_name}</b> | {datetime.now():%Y-%m-%d %H:%M:%S}"]
    for attr, (ok, score) in verdicts.items():
        icon, title = NAMES[attr]
        lines.append(f"{icon} {title}: {'✅ bor' if ok else '❌ yo‘q'}  <i>({score:.0%})</i>")
    lines.append(f"<i>{n} ta kadr bo'yicha</i>")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default=None)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--report-sec", type=float, default=30)
    args = ap.parse_args()

    cfg = load_config()
    cam = get_camera(cfg, args.camera)
    det = cfg["detector"]
    mon = cfg.get("monitor", {})
    min_h = mon.get("min_box_height", 300)
    every = mon.get("check_every_sec", 0.5)
    votes = mon.get("votes", 3)
    send_mode = mon.get("send", "all")  # all | violations
    pad = mon.get("padding", 0.08)

    log("CLIP modeli yuklanmoqda...")
    checker = Checker(cfg.get("checker", {}))
    for attr, (npos, nneg) in checker.counts.items():
        log(f"namunalar: {attr}: {npos} ta bor, {nneg} ta yo'q (reference/{attr}, reference/{attr}siz)")
        if npos == 0:
            log(f"  ⚠ reference/{attr}/ bo'sh - faqat matnli tavsif bilan tekshiriladi (aniqlik past)")

    stats = {"start": time.time(), "people": 0, "sent": 0, "forma_no": 0, "beyjik_no": 0}

    def status():
        m = (time.time() - stats["start"]) / 60
        return (f"📷 {cam['name']}: {'ulangan' if stream.connected else 'UZILGAN'}\n"
                f"⏱ {m:.0f} daqiqa ishlayapti\n👥 tekshirilgan odamlar: {stats['people']}\n"
                f"👔 formasiz: {stats['forma_no']}\n🪪 beyjiksiz: {stats['beyjik_no']}")

    bot = TelegramBot(cfg.get("telegram", {}), status_fn=status).start()
    model = YOLO(det["model"])
    stream = CameraStream(rtsp_url(cam), cam["name"]).start()
    if not stream.wait_first_frame(20):
        raise SystemExit("Kameradan kadr kelmadi. Avval test_camera.py ni ishlating.")
    bot.send_text(f"▶️ Nazorat boshlandi: <b>{cam['name']}</b>")
    log(f"Nazorat boshlandi ({cam['name']}). To'xtatish: Ctrl+C (yoki oynada q).")

    tracks: dict[int, dict] = {}  # tid -> {checks: [...], last_check, last_seen, best, done}
    out_dir = ROOT / "output" / "natijalar" / cam["name"] / datetime.now().strftime("%Y-%m-%d")
    t_report, frames, last_ts = time.time(), 0, 0.0

    def finalize(tid, tr):
        tr["done"] = True
        n = len(tr["checks"])
        verdicts = {}
        for attr in ATTRS:
            s = sum(c[attr] for c in tr["checks"]) / n
            verdicts[attr] = (s >= checker.threshold, s)
        stats["people"] += 1
        stats["forma_no"] += not verdicts["forma"][0]
        stats["beyjik_no"] += not verdicts["beyjik"][0]
        txt = " | ".join(f"{NAMES[a][1]}: {'BOR' if ok else 'YOQ'} {s:.0%}" for a, (ok, s) in verdicts.items())
        log(f"odam id{tid}: {txt}")
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = "_".join(f"{a}{'1' if ok else '0'}" for a, (ok, _) in verdicts.items())
        cv2.imwrite(str(out_dir / f"{datetime.now():%H%M%S}_id{tid}_{tag}.jpg"), tr["best"])
        violation = not all(ok for ok, _ in verdicts.values())
        if send_mode == "all" or violation:
            bot.send_photo(tr["best"], caption(cam["name"], verdicts, n))
            stats["sent"] += 1

    try:
        while True:
            frame, ts = stream.read()
            if ts == last_ts:
                time.sleep(0.01)
                continue
            last_ts = ts
            frames += 1
            now = time.time()
            H, W = frame.shape[:2]
            res = model.track(frame, persist=True, classes=[0], conf=det["conf"], imgsz=det["imgsz"],
                              device=det["device"], tracker="bytetrack.yaml", verbose=False)[0]
            vis = frame.copy() if args.show else None

            if res.boxes.id is not None:
                for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.int().tolist(), res.boxes.id.int().tolist()):
                    tr = tracks.setdefault(tid, {"checks": [], "last_check": 0, "best": None, "best_h": 0, "done": False})
                    tr["last_seen"] = now
                    bh = y2 - y1
                    big = bh >= min_h
                    if big and not tr["done"] and now - tr["last_check"] >= every:
                        px, py = int((x2 - x1) * pad), int(bh * pad)
                        crop = frame[max(0, y1 - py):min(H, y2 + py), max(0, x1 - px):min(W, x2 + px)].copy()
                        person = frame[y1:y2, x1:x2]
                        v = checker.check(person)
                        tr["checks"].append({a: v[a].score for a in v})
                        tr["last_check"] = now
                        if bh > tr["best_h"]:
                            tr["best"], tr["best_h"] = crop, bh
                        if len(tr["checks"]) >= votes:
                            finalize(tid, tr)
                    if vis is not None:
                        color = (0, 200, 0) if big else (0, 140, 255)
                        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(vis, f"id{tid}{' OK' if tr['done'] else ''}", (x1, y1 - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # ko'rinmay qolgan odamlar: kamida 1 marta tekshirilgan bo'lsa, borini hisoblaymiz
            for tid in [t for t, tr in tracks.items() if now - tr["last_seen"] > 5]:
                tr = tracks.pop(tid)
                if not tr["done"] and tr["checks"]:
                    finalize(tid, tr)

            if now - t_report >= args.report_sec:
                log(f"{'ulangan' if stream.connected else 'UZILGAN'} | AI {frames / (now - t_report):4.1f} kadr/s | "
                    f"kadrda: {len(res.boxes)} | tekshirildi: {stats['people']} | formasiz: {stats['forma_no']} | "
                    f"beyjiksiz: {stats['beyjik_no']} | telegram: {bot.sent} yuborildi, {bot.errors} xato")
                t_report, frames = now, 0

            if vis is not None:
                cv2.imshow(cam["name"], cv2.resize(vis, (1280, int(1280 * H / W))))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        cv2.destroyAllWindows()
        bot.send_text(f"⏹ Nazorat to'xtadi: <b>{cam['name']}</b>\n{status()}")
        time.sleep(2)  # navbatdagi xabarlar ketib ulgursin
        bot.stop()
        log(f"Tugadi. {status()}".replace("\n", " | "))


if __name__ == "__main__":
    main()
