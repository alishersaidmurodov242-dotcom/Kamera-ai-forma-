# Forma va beyjik nazorati (Hikvision + AI)

Kamera: Hikvision **DS-2CD1023G0-IUF**, 2 MP (1920x1080), 2.8 mm keng linza.

## O'rnatish (bir marta)

```powershell
python -m venv venv
.\venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\pip install -r requirements.txt
copy config.example.yaml config.yaml   # keyin IP va parolni yozing
```

## Kamerani tayyorlash

1. **Quvvat:** PoE switch yoki 12V adapter.
2. **IP topish:** Hikvision **SADP** dasturini o'rnating. Kamera zavod IP si `192.168.1.64`.
   Kompyuteringiz tarmog'i `192.168.68.x`, shuning uchun kamera IP sini SADP orqali
   shu tarmoqdagi bo'sh manzilga o'zgartiring (masalan `192.168.68.200`, mask `255.255.252.0`).
3. **Brauzerda** kamera IP sini oching: Configuration -> Video/Audio:
   - Main stream: **H.264**, 1920x1080, 15 fps, bitrate 4096 Kbps
4. **Joylashuv:** odamlar kameradan **1.5–3 m** masofadan o'tadigan joy (eshik, yo'lak).
   2.8 mm linza keng burchakli: 2 m da beyjik taxminan 35 piksel, 4 m da atigi 17 piksel bo'ladi.
   Kamera ko'krak sohasiga qarasin, 2–2.5 m balandlikda, orqadan yorug'lik (deraza) tushmasin.

## Ishga tushirish

```powershell
.\venv\Scripts\python test_camera.py --show   # 1-qadam: ulanishni tekshirish
.\venv\Scripts\python collect.py --show       # 2-qadam: o'rgatish uchun rasm yig'ish
```

`collect.py` har bir odamni kuzatadi va uning rasmini `dataset/raw/<kamera>/<sana>/` ga saqlaydi.
Yashil ramka: odam yetarlicha yaqin, rasmi saqlanadi. To'q sariq ramka: odam uzoqda, saqlanmaydi.

## Forma va beyjik nazorati + Telegram bot

1. Telegramda **@BotFather** -> `/newbot` -> tokenni `config.yaml` ga yozing:
   ```yaml
   telegram:
     token: "123456:ABC..."
   ```
2. Botingizga `/start` yozing (guruhga qo'shib, guruhda ham yozish mumkin).
3. Namuna rasmlarni `reference/` ga tashlang (qarang: `reference/README.md`).
4. Ishga tushiring:
   ```powershell
   .\venv\Scripts\python monitor.py --show
   ```

**Qoida:** forma = yoqali ko'ylak (oq yoki qora) + qora shim; futbolka, xudi, sviter,
boshqa rangdagi kiyim - formasiz. Beyjik = bo'yinda ko'k tasmali beyjik.

**Qanday ishlaydi:**
- Kadrga yangi kirgan odam darhol (~1 soniyada) 3 ta toza kadr bo'yicha tekshiriladi.
- Faqat **old tomoni bilan, tik turgan, boshqalar to'smagan** kadrlar olinadi
  (orqasi bilan, engashgan, stolda yotgan, kadr chetida - olinmaydi).
- Rasmda **faqat shu odam** qoladi: fon va boshqa odamlar kulrang bilan yopiladi.
- Beyjik: CLIP + ko'k tasmani piksellar bo'yicha qidirish. Forma: CLIP + ko'ylak rangi (oq/qora).
- Bir joyda turgan / qayta ko'ringan odam `repeat_minutes` (30) o'tmaguncha qayta yuborilmaydi.

Natija rasm bilan botga keladi va `output/natijalar/` ga saqlanadi. Bot buyruqlari: `/holat`, `/stop`.
Faqat qoidabuzarlarni yuborish uchun: `monitor.send: violations`.
Botga yubormasdan sinash: `.\venv\Scripts\python monitor.py --no-telegram --show`

Namunalarni sinash: `.\venv\Scripts\python check_image.py output/snapshots/hozir.jpg`

## Reja

- [x] Kameraga ulanish, odamni topish va kuzatish, rasm yig'ish
- [ ] 1500–3000 rasm yig'ish (har xil kun, yorug'lik, kiyim)
- [ ] Belgilash (Roboflow / CVAT): `forma`, `formasiz`, `oqituvchi`, `beyjik`
- [ ] Forma klassifikatori va beyjik detektorini o'rgatish (YOLO11)
- [ ] Asosiy tizim: qaror chiqarish, baza, Telegram ogohlantirish
- [ ] OpenVINO ga o'tkazish (Intel CPU da 2–3 barobar tezroq)
- [ ] Web panel va hisobotlar
