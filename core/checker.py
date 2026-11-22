"""Forma va beyjikni namuna rasmlar bilan solishtirib tekshiradi (o'rgatishsiz).

CLIP modeli rasmni "ma'no vektori"ga aylantiradi. Odam rasmi:
  * reference/forma, reference/beyjik dagi namunalarga qanchalik o'xshashligi,
  * reference/formasiz, reference/beyjiksiz dagi namunalarga qanchalik o'xshashligi,
  * va matnli tavsif ("bo'yniga beyjik osgan odam") bilan solishtiriladi.

Ikkala tomonda ham namuna bo'lsa, eng ishonchli usul shu: qaysi to'plamga yaqin bo'lsa, shu javob.
Faqat "bor" namunalari bo'lsa, namunaga o'xshashlik va matnli baho birlashtiriladi.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from core.config import ROOT

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}

# Har bir belgi uchun: tekshiriladigan qism (odam ramkasiga nisbatan y1..y2), matnli tavsiflar
ATTRS = {
    "forma": {
        "region": (0.0, 1.0),
        "pos_text": [
            "a person wearing a white long-sleeve collared dress shirt with buttons and dark trousers",
            "a teacher in a formal button-up shirt with a collar, office uniform",
        ],
        "neg_text": [
            "a person wearing a short-sleeve t-shirt",
            "a person wearing a plain white t-shirt without a collar",
            "a person in casual clothes, hoodie, jacket or sweater",
        ],
    },
    "beyjik": {
        "region": (0.12, 0.62),  # ko'krak qismi
        "pos_text": [
            "a person wearing an ID badge on a lanyard around the neck",
            "a name badge card hanging on a person's chest",
        ],
        "neg_text": [
            "a person's chest without any badge or lanyard",
            "a shirt with nothing hanging on it",
        ],
    },
}


@dataclass
class Verdict:
    ok: bool
    score: float  # 0..1, 0.5 dan yuqori = bor
    detail: str


def _read(path: Path):
    if path.suffix.lower() in {".heic", ".heif"}:  # iPhone rasmlari
        import pillow_heif
        from PIL import ImageOps

        pillow_heif.register_heif_opener()
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    # Windows da kirill/lotin bo'lmagan yo'llar uchun imdecode
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def region_crop(person_bgr, region):
    h = person_bgr.shape[0]
    y1, y2 = int(h * region[0]), max(int(h * region[1]), int(h * region[0]) + 2)
    return person_bgr[y1:y2]


class Checker:
    def __init__(self, cfg: dict | None = None):
        import open_clip

        cfg = cfg or {}
        self.ref_dir = ROOT / cfg.get("reference_dir", "reference")
        self.threshold = float(cfg.get("threshold", 0.5))
        self.device = cfg.get("device", "cpu")
        name = cfg.get("clip_model", "ViT-B-32")
        pretrained = cfg.get("clip_pretrained", "laion2b_s34b_b79k")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(name)
        self.text = {}
        self.refs = {}
        for attr, spec in ATTRS.items():
            self.text[attr] = (self._embed_text(spec["pos_text"]), self._embed_text(spec["neg_text"]))
        self.reload_references()

    # ---------- embeddinglar ----------
    @torch.no_grad()
    def _embed_text(self, texts):
        t = self.model.encode_text(self.tokenizer(texts).to(self.device))
        return torch.nn.functional.normalize(t, dim=-1)

    @torch.no_grad()
    def _embed_images(self, bgr_list):
        if not bgr_list:
            return None
        batch = torch.stack([
            self.preprocess(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))) for b in bgr_list
        ]).to(self.device)
        return torch.nn.functional.normalize(self.model.encode_image(batch), dim=-1)

    def _load_folder(self, folder: Path, region, crop_people: bool):
        imgs = []
        if not folder.exists():
            return None, 0
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            im = _read(p)
            if im is None:
                continue
            # Namunadagi odamni topib kesamiz, keyin kameradagidek kerakli qismini olamiz.
            # Odam topilmasa (masalan, faqat beyjikning yaqin rasmi) - butunligicha olamiz.
            if crop_people:
                person = self._largest_person(im)
                if person is not None:
                    im = region_crop(person, region)
            imgs.append(im)
        return self._embed_images(imgs), len(imgs)

    def _largest_person(self, im):
        from ultralytics import YOLO

        if not hasattr(self, "_yolo"):
            self._yolo = YOLO(str(ROOT / "yolo11n.pt"))
        h, w = im.shape[:2]
        s = 1280 / max(h, w)
        small = cv2.resize(im, (int(w * s), int(h * s))) if s < 1 else im
        r = self._yolo(small, classes=[0], conf=0.3, verbose=False)[0]
        if not len(r.boxes):
            return None
        boxes = r.boxes.xyxy.cpu().numpy() / min(s, 1)
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])).astype(int)
        return im[max(0, y1):y2, max(0, x1):x2]

    def reload_references(self):
        self.counts = {}
        for attr, spec in ATTRS.items():
            pos, npos = self._load_folder(self.ref_dir / attr, spec["region"], True)
            neg, nneg = self._load_folder(self.ref_dir / f"{attr}siz", spec["region"], True)
            self.refs[attr] = (pos, neg)
            self.counts[attr] = (npos, nneg)
        return self.counts

    # ---------- tekshirish ----------
    @torch.no_grad()
    def check(self, person_bgr) -> dict[str, Verdict]:
        crops = [region_crop(person_bgr, ATTRS[a]["region"]) for a in ATTRS]
        embs = self._embed_images(crops)
        out = {}
        for i, attr in enumerate(ATTRS):
            e = embs[i : i + 1]
            pos_t, neg_t = self.text[attr]
            # matnli baho: ijobiy tavsiflar ehtimoli (0..1)
            logits = 100.0 * torch.cat([e @ pos_t.T, e @ neg_t.T], dim=1)
            prob = logits.softmax(dim=1)
            text_score = float(prob[0, : pos_t.shape[0]].sum())

            pos_r, neg_r = self.refs[attr]
            top = lambda r: float((e @ r.T).topk(min(3, r.shape[0]), dim=1).values.mean())  # noqa: E731
            # Namuna kam bo'lsa, unga kam ishonamiz: 10+ tadan bo'lsa to'liq vazn
            if pos_r is not None and neg_r is not None:
                sp, sn = top(pos_r), top(neg_r)
                w = 0.75 * min(1.0, min(pos_r.shape[0], neg_r.shape[0]) / 10)
                ref_score = 1 / (1 + np.exp(-(sp - sn) * 40))  # farq -> 0..1
                score = w * ref_score + (1 - w) * text_score
                detail = f"namuna {sp:.2f}/{sn:.2f} (vazn {w:.0%}), matn {text_score:.2f}"
            elif pos_r is not None:
                sp = top(pos_r)
                w = 0.5 * min(1.0, pos_r.shape[0] / 10)
                ref_score = float(np.clip((sp - 0.60) / 0.25, 0, 1))
                score = w * ref_score + (1 - w) * text_score
                detail = f"namuna {sp:.2f} (vazn {w:.0%}), matn {text_score:.2f}"
            else:
                score = text_score
                detail = f"matn {text_score:.2f} (namuna yo'q)"
            out[attr] = Verdict(score >= self.threshold, score, detail)
        return out
