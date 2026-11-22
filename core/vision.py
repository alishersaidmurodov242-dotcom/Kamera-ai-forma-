"""Odamni kadrdan "toza" ajratib olish: segmentatsiya niqobi bo'yicha faqat shu odam qoladi,
fon va boshqa odamlar kulrang bilan yopiladi. Kadr sifatini baholash ham shu yerda."""
from __future__ import annotations

import cv2
import numpy as np

BG = (200, 200, 200)  # odamdan tashqari joy rangi


def box_mask(shape_hw, poly, x0, y0):
    """Kadrdagi poligonni (x0, y0) dan boshlanadigan kesma uchun niqobga aylantiradi."""
    m = np.zeros(shape_hw, np.uint8)
    if poly is not None and len(poly) >= 3:
        pts = (np.asarray(poly) - [x0, y0]).astype(np.int32)
        cv2.fillPoly(m, [pts], 255)
    return m


def isolate(frame, box, poly, others=(), pad=0.08):
    """(toza_rasm, niqob, to'silgan_ulush) qaytaradi. toza_rasm - faqat shu odam, qolgani kulrang.
    others - boshqa odamlarning poligonlari: ular ustiga tushgan joylar ham yopiladi."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    cx1, cy1, cx2, cy2 = max(0, x1 - px), max(0, y1 - py), min(W, x2 + px), min(H, y2 + py)
    crop = frame[cy1:cy2, cx1:cx2]
    hw = crop.shape[:2]
    if poly is None:
        return crop.copy(), np.full(hw, 255, np.uint8), 0.0
    m = box_mask(hw, poly, cx1, cy1)
    k = max(3, int((y2 - y1) * 0.015)) | 1  # niqobni biroz kengaytiramiz (beyjik, qo'l chetlari)
    m = cv2.dilate(m, np.ones((k, k), np.uint8))
    own = int((m > 0).sum()) or 1
    for op in others:  # boshqa odamlar (ular oldinda turgan bo'lsa) - yopamiz
        om = box_mask(hw, op, cx1, cy1)
        m[om > 0] = 0
    cut = 1 - (m > 0).sum() / own  # tanasining qancha qismi boshqa odam ortida qoldi
    alpha = cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0).astype(np.float32)[..., None] / 255
    bg = np.empty_like(crop)
    bg[:] = BG
    clean = (crop * alpha + bg * (1 - alpha)).astype(np.uint8)
    return clean, m, float(cut)


def occlusion(box, other_boxes):
    """Boshqa odamlar ramkasi bu odam ramkasining necha qismini qoplaydi (0..1)."""
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    cover = 0
    for ox1, oy1, ox2, oy2 in other_boxes:
        iw, ih = min(x2, ox2) - max(x1, ox1), min(y2, oy2) - max(y1, oy1)
        if iw > 0 and ih > 0:
            cover += iw * ih
    return min(1.0, cover / area)


def sharpness(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def iou(a, b):
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def shirt_color_ok_fraction(img, mask):
    """Ko'krak qismidagi piksellarning qanchasi oq/qora/kulrang (rangsiz). 0..1.
    Oq va qora ko'ylakda ~0.8+, ko'k/qizil/katak ko'ylakda past bo'ladi."""
    h, w = img.shape[:2]
    ys, ye, xs, xe = int(h * 0.22), int(h * 0.50), int(w * 0.25), int(w * 0.75)
    reg, m = img[ys:ye, xs:xe], mask[ys:ye, xs:xe] > 0
    if m.sum() < 50:
        return 1.0  # baholab bo'lmaydi - rang bo'yicha jazolamaymiz
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1][m].astype(int), hsv[..., 2][m].astype(int)
    achromatic = (s < 60) | (v < 55)
    return float(achromatic.mean())


def lanyard_length(img, mask):
    """Bo'yindan tushgan ko'k tasmani qidiradi. Topilsa uzunligi (odam bo'yiga nisbatan), aks holda 0.
    Tasma - ingichka, uzun (tik yoki qiya) ko'k chiziq. Ko'k futbolka/ko'ylakda ishlamasligi uchun
    ko'krak qismi umuman ko'k bo'lsa 0 qaytaradi."""
    h, w = img.shape[:2]
    y0, y1 = int(h * 0.08), int(h * 0.60)
    hsv = cv2.cvtColor(img[y0:y1], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = ((H >= 95) & (H <= 130) & (S >= 35) & (V >= 40) & (mask[y0:y1] > 0)).astype(np.uint8)
    if blue.mean() >= 0.12:  # ko'k kiyim
        return 0.0
    n, _, st, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
    best = 0.0
    for i in range(1, n):
        _, _, ww, hh, a = st[i]
        L = max(hh, ww)
        # uzun (>=7% bo'y), ingichka (qalinligi <=5% bo'y), siyrak (qiya chiziq) ko'k bo'lak
        if hh >= 0.07 * h and a / (hh * ww) < 0.6 and a / L <= 0.05 * h and a >= L * 1.5:
            best = max(best, hh / h)
    return best


def facing_front(pose_model, img, min_conf=0.5):
    """Odam kameraga old tomoni bilan turganmi (yuzi va ikkala yelkasi ko'rinadi).
    (ha/yo'q, sabab) qaytaradi. Orqasi yoki yoni bilan turganda beyjik va ko'ylak ko'rinmaydi."""
    r = pose_model(img, imgsz=320, verbose=False)[0]
    if not len(r.boxes) or r.keypoints is None or r.keypoints.conf is None:
        return False, "odam topilmadi"
    i = int(r.boxes.conf.argmax())
    k = r.keypoints.conf[i].tolist()  # 0 burun, 1-2 ko'zlar, 5-6 yelkalar
    if k[0] < min_conf or max(k[1], k[2]) < min_conf:
        return False, "yuzi ko'rinmaydi (orqasi bilan)"
    if min(k[5], k[6]) < min_conf:
        return False, "yelkalari ko'rinmaydi"
    return True, ""
