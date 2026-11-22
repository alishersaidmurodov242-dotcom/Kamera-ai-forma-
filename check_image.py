"""Namunalarni sozlash uchun: bitta yoki bir nechta odam rasmini tekshiradi.

    python check_image.py dataset/raw/Xonamiz/2026-11-22/*.jpg
    python check_image.py output/snapshots/hozir.jpg      # butun kadr: odamlar o'zi topiladi
"""
import argparse
import glob

import cv2
import numpy as np

from core.checker import Checker
from core.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    cfg = load_config()
    checker = Checker(cfg.get("checker", {}))
    print("namunalar:", {a: f"{p} bor / {n} yo'q" for a, (p, n) in checker.counts.items()})
    yolo = None
    paths = [p for pat in args.images for p in (glob.glob(pat) or [pat])]
    for path in paths:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"{path}: o'qib bo'lmadi")
            continue
        h, w = img.shape[:2]
        people = [img]
        if w > h:  # butun kadr - avval odamlarni topamiz
            from ultralytics import YOLO
            yolo = yolo or YOLO(cfg["detector"]["model"])
            r = yolo(img, classes=[0], conf=0.4, verbose=False)[0]
            people = [img[y1:y2, x1:x2] for x1, y1, x2, y2 in r.boxes.xyxy.int().tolist()]
        for i, person in enumerate(people):
            v = checker.check(person)
            res = "  ".join(f"{a}: {'BOR' if x.ok else 'YOQ'} {x.score:.0%} [{x.detail}]" for a, x in v.items())
            print(f"{path}{f' #{i}' if len(people) > 1 else ''}: {res}")


if __name__ == "__main__":
    main()
