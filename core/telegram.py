"""Telegram bot: rasm + natijani yuboradi, /start va /holat buyruqlariga javob beradi.

Token config.yaml dagi telegram.token da. chat_id yozilmagan bo'lsa ham bo'ladi:
botga /start yozgan har bir chat avtomatik ro'yxatga olinadi (output/telegram_chats.json).
"""
from __future__ import annotations

import json
import queue
import threading
import time

import cv2
import requests

from core.config import ROOT

CHATS_FILE = ROOT / "output" / "telegram_chats.json"


class TelegramBot:
    def __init__(self, cfg: dict, status_fn=None):
        self.token = str(cfg.get("token") or "").strip()
        self.enabled = bool(self.token) and "TOKEN" not in self.token
        self.api = f"https://api.telegram.org/bot{self.token}"
        self.status_fn = status_fn or (lambda: "Ma'lumot yo'q")
        ids = cfg.get("chat_id") or []
        self.chats = {int(c) for c in (ids if isinstance(ids, list) else [ids]) if str(c).strip()}
        self.chats |= self._load_saved()
        self._q: queue.Queue = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self._offset = 0
        self.sent = 0
        self.errors = 0

    # ---------- chatlar ----------
    def _load_saved(self):
        try:
            return {int(c) for c in json.loads(CHATS_FILE.read_text(encoding="utf-8"))}
        except Exception:
            return set()

    def _save(self):
        CHATS_FILE.parent.mkdir(parents=True, exist_ok=True)
        CHATS_FILE.write_text(json.dumps(sorted(self.chats)), encoding="utf-8")

    # ---------- ishga tushirish ----------
    def start(self, poll=True):
        """poll=False - faqat yuborish (bir nechta dastur bitta botni ishlatsa, buyruqlarni faqat bittasi o'qiy oladi)."""
        if not self.enabled:
            print("[telegram] token yozilmagan - xabarlar yuborilmaydi (config.yaml -> telegram.token)")
            return self
        try:
            me = requests.get(f"{self.api}/getMe", timeout=10).json()
            if not me.get("ok"):
                print(f"[telegram] XATO: token noto'g'ri: {me.get('description')}")
                self.enabled = False
                return self
            print(f"[telegram] bot: @{me['result']['username']} | chatlar: {len(self.chats)}")
            if not self.chats:
                print(f"[telegram] Telegramda @{me['result']['username']} ga /start yozing - shunda xabar keladi")
        except requests.RequestException as e:
            print(f"[telegram] internetga ulanib bo'lmadi: {e}")
        threading.Thread(target=self._sender, daemon=True).start()
        if poll:
            threading.Thread(target=self._poller, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    # ---------- yuborish ----------
    def send_text(self, text: str):
        if self.enabled:
            self._put(("text", text, None))

    def send_photo(self, bgr, caption: str):
        if self.enabled:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                self._put(("photo", caption, buf.tobytes()))

    def send_photos(self, images, caption: str):
        """Bir nechta rasm bitta xabarda (albom), izoh birinchi rasm ostida."""
        if self.enabled:
            bufs = [b.tobytes() for ok, b in (cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92]) for im in images) if ok]
            if len(bufs) == 1:
                self._put(("photo", caption, bufs[0]))
            elif bufs:
                self._put(("album", caption, bufs))

    def _put(self, item):
        try:
            self._q.put_nowait(item)
        except queue.Full:
            print("[telegram] navbat to'lib ketdi, xabar tashlab yuborildi")

    def _call(self, method, **kw):
        for attempt in range(3):
            try:
                r = requests.post(f"{self.api}/{method}", timeout=30, **kw)
                j = r.json()
                if j.get("ok"):
                    return j
                if r.status_code == 429:  # juda tez yuborilyapti
                    time.sleep(j.get("parameters", {}).get("retry_after", 3))
                    continue
                print(f"[telegram] {method} xato: {j.get('description')}")
                return None
            except requests.RequestException as e:
                print(f"[telegram] tarmoq xatosi ({attempt + 1}/3): {e}")
                time.sleep(3)
        return None

    def _sender(self):
        while not self._stop.is_set():
            try:
                kind, text, data = self._q.get(timeout=1)
            except queue.Empty:
                continue
            for chat in list(self.chats):
                if kind == "album":
                    media = [{"type": "photo", "media": f"attach://p{j}"} for j in range(len(data))]
                    media[0].update(caption=text, parse_mode="HTML")
                    res = self._call("sendMediaGroup", data={"chat_id": chat, "media": json.dumps(media)},
                                     files={f"p{j}": (f"odam{j}.jpg", b, "image/jpeg") for j, b in enumerate(data)})
                elif kind == "photo":
                    res = self._call("sendPhoto", data={"chat_id": chat, "caption": text, "parse_mode": "HTML"},
                                     files={"photo": ("odam.jpg", data, "image/jpeg")})
                else:
                    res = self._call("sendMessage", data={"chat_id": chat, "text": text, "parse_mode": "HTML"})
                if res:
                    self.sent += 1
                else:
                    self.errors += 1
            time.sleep(0.05)

    # ---------- buyruqlar ----------
    def _poller(self):
        while not self._stop.is_set():
            try:
                r = requests.get(f"{self.api}/getUpdates",
                                 params={"offset": self._offset, "timeout": 25}, timeout=35).json()
            except requests.RequestException:
                time.sleep(5)
                continue
            for u in r.get("result", []):
                self._offset = u["update_id"] + 1
                msg = u.get("message") or {}
                chat = (msg.get("chat") or {}).get("id")
                text = (msg.get("text") or "").strip().lower()
                if not chat:
                    continue
                if text.startswith("/start"):
                    if chat not in self.chats:
                        self.chats.add(chat)
                        self._save()
                        print(f"[telegram] yangi chat qo'shildi: {chat}")
                    self._call("sendMessage", data={
                        "chat_id": chat,
                        "text": "✅ Ulandingiz. Kameradagi har bir odam bo'yicha forma va beyjik natijasi shu yerga keladi.\n"
                                "/holat - hozirgi holat\n/stop - xabarlarni to'xtatish"})
                elif text.startswith("/holat"):
                    self._call("sendMessage", data={"chat_id": chat, "text": self.status_fn()})
                elif text.startswith("/stop"):
                    self.chats.discard(chat)
                    self._save()
                    self._call("sendMessage", data={"chat_id": chat, "text": "Xabarlar to'xtatildi. Qayta yoqish: /start"})
