import json
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort


class ChequeOCREngine:
    FIX_ROT = {
        "0": None,
        "90": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "180": cv2.ROTATE_180,
        "270": cv2.ROTATE_90_CLOCKWISE,
    }

    def __init__(self, models_dir: str, num_threads: int = 4):
        mdir = Path(models_dir)
        self.cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        self.orient_classes = {int(k): v for k, v in self.cfg["orient_classes"].items()}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        providers = ["CPUExecutionProvider"]
        self.orient_sess = ort.InferenceSession(str(mdir / "orient.onnx"), opts, providers=providers)
        self.fields_sess = ort.InferenceSession(str(mdir / "fields.onnx"), opts, providers=providers)
        self.digits_sess = ort.InferenceSession(str(mdir / "digits.onnx"), opts, providers=providers)

    @staticmethod
    def _apply_clahe(img_bgr: np.ndarray, clip: float = 2.5) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l2 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _ink_enhance(img_bgr: np.ndarray, clip: float = 2.2) -> np.ndarray:
        """حذف خودکار آبی/قرمز و نقش‌ونگار رنگی کاغذ با حفظ جوهر مشکی/خاکستری چاپگر"""
        v = np.max(img_bgr, axis=2)
        v_eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(v)
        return cv2.cvtColor(v_eq, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _prep_classify(img_bgr: np.ndarray, size: int) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        scale = size / min(h, w)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        y0, x0 = (nh - size) // 2, (nw - size) // 2
        crop = resized[y0:y0 + size, x0:x0 + size]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.expand_dims(rgb.transpose(2, 0, 1), axis=0)

    @staticmethod
    def _letterbox(img_bgr: np.ndarray, size: int):
        h, w = img_bgr.shape[:2]
        r = min(size / h, size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.expand_dims(rgb.transpose(2, 0, 1), axis=0)
        return tensor, r, left, top

    @staticmethod
    def _run_yolo_detect(sess: ort.InferenceSession, img_bgr: np.ndarray, imgsz: int, conf_th: float, iou_th: float):
        h, w = img_bgr.shape[:2]
        inp, r, pad_x, pad_y = ChequeOCREngine._letterbox(img_bgr, imgsz)
        inp_name = sess.get_inputs()[0].name
        out = sess.run(None, {inp_name: inp})[0][0].T

        boxes_xywh = out[:, :4]
        scores_mat = out[:, 4:]
        nc = scores_mat.shape[1]

        detections = []
        for cls_id in range(nc):
            cls_scores = scores_mat[:, cls_id]
            mask = cls_scores >= conf_th
            if not np.any(mask):
                continue
            b = boxes_xywh[mask]
            s = cls_scores[mask]

            x1 = np.clip((b[:, 0] - b[:, 2] / 2.0 - pad_x) / r, 0, w)
            y1 = np.clip((b[:, 1] - b[:, 3] / 2.0 - pad_y) / r, 0, h)
            x2 = np.clip((b[:, 0] + b[:, 2] / 2.0 - pad_x) / r, 0, w)
            y2 = np.clip((b[:, 1] + b[:, 3] / 2.0 - pad_y) / r, 0, h)

            nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
            idxs = cv2.dnn.NMSBoxes(nms_boxes, s.tolist(), conf_th, iou_th)
            if len(idxs) > 0:
                for i in np.array(idxs).flatten():
                    detections.append(([float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])], cls_id, float(s[i])))
        detections.sort(key=lambda t: t[2], reverse=True)
        return detections

    @staticmethod
    def _iou(a, b) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
        ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (aa + ab - inter)

    def _dedup_field_boxes(self, dets):
        kept = []
        for det in sorted(dets, key=lambda d: d[2], reverse=True):
            if all(self._iou(det[0], k[0]) < 0.45 for k in kept):
                kept.append(det)
        return kept

    def _locate_fields(self, upright: np.ndarray):
        h, _ = upright.shape[:2]

        def split_by_geometry(box_list):
            sayadi_box, nid_box = None, None
            upper = [d for d in box_list if ((d[0][1] + d[0][3]) / 2.0) < 0.52 * h]
            lower = [d for d in box_list if ((d[0][1] + d[0][3]) / 2.0) >= 0.52 * h]
            if upper:
                u0 = [d for d in upper if d[1] == 0]
                sayadi_box = (u0[0] if u0 else upper[0])[0]
            if lower:
                l1 = [d for d in lower if d[1] == 1]
                nid_box = (l1[0] if l1 else lower[0])[0]
            return sayadi_box, nid_box

        dets = self._dedup_field_boxes(
            self._run_yolo_detect(self.fields_sess, upright, self.cfg["fields_imgsz"], conf_th=0.15, iou_th=0.45)
        )
        sayadi_box, nid_box = split_by_geometry(dets)

        if sayadi_box is None or nid_box is None:
            for alt_img in (self._ink_enhance(upright, clip=2.2), self._apply_clahe(upright, clip=2.8)):
                dets2 = self._dedup_field_boxes(
                    self._run_yolo_detect(self.fields_sess, alt_img, self.cfg["fields_imgsz"], conf_th=0.06, iou_th=0.45)
                )
                s2, n2 = split_by_geometry(dets2)
                if sayadi_box is None:
                    sayadi_box = s2
                if nid_box is None:
                    nid_box = n2
                if sayadi_box is not None and nid_box is not None:
                    break

        return sayadi_box, nid_box

    @staticmethod
    def validate_national_id(code: str):
        if not code.isdigit():
            return False, code
        if len(code) == 11:
            c = int(code[10])
            d = int(code[9]) + 2
            weights = [29, 27, 23, 19, 17, 29, 27, 23, 19, 17]
            s = sum((int(code[i]) + d) * weights[i] for i in range(10)) % 11
            s = 0 if s == 10 else s
            return (s == c), code
        if 8 <= len(code) <= 10:
            code10 = code.zfill(10)
            if len(set(code10)) == 1:
                return False, code10
            check = int(code10[9])
            s = sum(int(code10[i]) * (10 - i) for i in range(9)) % 11
            ok = (s < 2 and check == s) or (s >= 2 and check == 11 - s)
            return ok, code10
        return False, code

    def _extract_lines(self, crop_bgr: np.ndarray, conf_primary: float = 0.35, conf_alt: float = 0.12):
        ch, _ = crop_bgr.shape[:2]
        raw = self._run_yolo_detect(self.digits_sess, crop_bgr, self.cfg["digits_imgsz"], conf_alt, 0.45)

        slots = []
        for xyxy, cls_id, conf in raw:
            cls_s = str(cls_id)
            matched = False
            for s in slots:
                if self._iou(xyxy, s["box"]) > 0.50:
                    if all(c[0] != cls_s for c in s["cands"]):
                        s["cands"].append((cls_s, conf))
                    matched = True
                    break
            if not matched and conf >= conf_primary:
                slots.append({
                    "box": xyxy,
                    "xc": (xyxy[0] + xyxy[2]) / 2.0,
                    "yc": (xyxy[1] + xyxy[3]) / 2.0,
                    "bh": xyxy[3] - xyxy[1],
                    "cands": [(cls_s, conf)],
                })

        if not slots:
            return []

        non_zero_h = [s["bh"] for s in slots if s["cands"][0][0] != "0"]
        med_h = float(np.median(non_zero_h)) if non_zero_h else float(np.median([s["bh"] for s in slots]))

        clusters = []
        for s in sorted(slots, key=lambda x: x["yc"]):
            placed = False
            for cl in clusters:
                if abs(s["yc"] - np.mean([x["yc"] for x in cl])) <= max(med_h * 0.65, ch * 0.16):
                    cl.append(s)
                    placed = True
                    break
            if not placed:
                clusters.append([s])

        lines = []
        for cl in clusters:
            filtered = [
                s for s in cl
                if (0.14 if s["cands"][0][0] == "0" else 0.40) * med_h <= s["bh"] <= 1.90 * med_h
            ]
            if not filtered:
                continue
            filtered.sort(key=lambda s: s["xc"])
            text = "".join(s["cands"][0][0] for s in filtered)
            min_c = min((s["cands"][0][1] for s in filtered), default=0.0)
            mean_y = float(np.mean([s["yc"] for s in filtered]))
            lines.append((text, min_c, filtered, mean_y))
        return lines

    def _read_digits(self, crop_bgr: np.ndarray, conf_primary: float = 0.35, conf_alt: float = 0.12):
        ch, _ = crop_bgr.shape[:2]
        lines = self._extract_lines(crop_bgr, conf_primary=conf_primary, conf_alt=conf_alt)
        if not lines:
            return "", 0.0, []
        valid_l = [l for l in lines if len(l[2]) >= 5] or lines
        best = min(valid_l, key=lambda l: abs(l[3] - ch / 2.0) / max(1, len(l[2])))
        return best[0], best[1], best[2]

    def _repair_nid(self, slots):
        base = "".join(s["cands"][0][0] for s in slots)
        ok, fixed = self.validate_national_id(base)
        if ok:
            return fixed, True, False
        for idx, s in sorted(enumerate(slots), key=lambda t: t[1]["cands"][0][1]):
            if len(s["cands"]) > 1 and s["cands"][1][1] >= 0.15:
                cand = base[:idx] + s["cands"][1][0] + base[idx + 1:]
                ok2, fixed2 = self.validate_national_id(cand)
                if ok2:
                    return fixed2, True, True
        return fixed, False, False

    @staticmethod
    def _crop_with_pad(img: np.ndarray, box, pad_l: float, pad_r: float, pad_y: float) -> np.ndarray:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        cx1 = max(0, int(x1 - bw * pad_l))
        cy1 = max(0, int(y1 - bh * pad_y))
        cx2 = min(w, int(x2 + bw * pad_r))
        cy2 = min(h, int(y2 + bh * pad_y))
        return img[cy1:cy2, cx1:cx2]

    def _decode_sayadi_multipass(self, upright: np.ndarray, box, min_conf_goal: float):
        passes = [
            (0.02, 0.03, 0.06, "raw",   0.35),
            (0.04, 0.09, 0.08, "raw",   0.30),
            (0.04, 0.09, 0.08, "ink",   0.26),
            (0.04, 0.09, 0.08, "clahe", 0.24),
            (0.00, 0.01, 0.04, "raw",   0.45),
        ]
        best = {"value": None, "valid": False, "min_conf": 0.0, "needs_review": True}
        for pl, pr, py, mode, conf_p in passes:
            crop = self._crop_with_pad(upright, box, pl, pr, py)
            if mode == "ink":
                crop = self._ink_enhance(crop)
            elif mode == "clahe":
                crop = self._apply_clahe(crop)
            num, min_c, _ = self._read_digits(crop, conf_primary=conf_p)
            valid = (len(num) == 16)
            cand = {
                "value": num,
                "valid": valid,
                "min_conf": round(min_c, 3),
                "needs_review": not (valid and min_c >= min_conf_goal),
            }
            if valid and min_c >= min_conf_goal:
                return cand
            if (cand["valid"] and not best["valid"]) or (
                cand["valid"] == best["valid"] and cand["min_conf"] > best["min_conf"]
            ):
                best = cand
        return best

    def _decode_nid_multipass(self, upright: np.ndarray, box, min_conf_goal: float):
        passes = [
            (0.03, 0.05, 0.07, "raw",   0.35),
            (0.04, 0.06, 0.08, "ink",   0.28),
            (0.05, 0.06, 0.09, "clahe", 0.25),
            (0.01, 0.02, 0.05, "raw",   0.45),
        ]
        best = {"value": None, "valid": False, "min_conf": 0.0, "repaired": False, "needs_review": True}
        best_score = -1.0
        for pl, pr, py, mode, conf_p in passes:
            crop = self._crop_with_pad(upright, box, pl, pr, py)
            if mode == "ink":
                crop = self._ink_enhance(crop)
            elif mode == "clahe":
                crop = self._apply_clahe(crop)
            _, min_c, slots = self._read_digits(crop, conf_primary=conf_p)
            fixed, valid, rep = self._repair_nid(slots)
            cand = {
                "value": fixed,
                "valid": valid,
                "min_conf": round(min_c, 3),
                "repaired": rep,
                "needs_review": not (valid and not rep and min_c >= min_conf_goal),
            }
            if valid and not rep and min_c >= min_conf_goal:
                return cand
            score = (1.0 if valid else 0.0) + min_c - (0.10 if rep else 0.0)
            if score > best_score:
                best_score = score
                best = cand
        return best

    def _fallback_nid_anchored(self, upright: np.ndarray, sayadi_box, min_conf_goal: float):
        """اسکن نوارهای باریکِ هم‌مقیاس در ناحیه استاندارد کد ملی (متصل به مختصات کادر صیادی)"""
        h, w = upright.shape[:2]
        if sayadi_box is None:
            return {"value": None, "valid": False, "min_conf": 0.0, "repaired": False, "needs_review": True}

        sx1, sy1, sx2, sy2 = sayadi_box
        sw, sh = max(10.0, sx2 - sx1), max(10.0, sy2 - sy1)
        x1 = max(0, int(sx1 + 1.35 * sw))
        x2 = min(w, int(sx1 + 2.65 * sw))
        strip_h = int(sh * 1.45)

        best = {"value": None, "valid": False, "min_conf": 0.0, "repaired": False, "needs_review": True}
        best_score = -1.0

        # اسکن عمودی با نوارهای باریک در ارتفاع استاندارد کد ملی (بالای خط شبا)
        for y_mult in (5.0, 5.7, 6.4, 7.1, 7.8):
            yc = sy1 + y_mult * sh
            y1 = max(0, int(yc - strip_h / 2))
            y2 = min(h, int(yc + strip_h / 2))
            if (y2 - y1) < 16 or (x2 - x1) < 40:
                continue
            strip = upright[y1:y2, x1:x2]
            for proc in (self._ink_enhance(strip, clip=2.2), strip):
                _, min_c, slots = self._read_digits(proc, conf_primary=0.28)
                if 8 <= len(slots) <= 11:
                    fixed, valid, rep = self._repair_nid(slots)
                    score = (1.0 if valid else 0.0) + min_c - (0.10 if rep else 0.0)
                    if valid and score > best_score:
                        best_score = score
                        best = {
                            "value": fixed,
                            "valid": True,
                            "min_conf": round(min_c, 3),
                            "repaired": rep,
                            "needs_review": not (not rep and min_c >= min_conf_goal),
                        }
                        if not rep and min_c >= min_conf_goal:
                            return best
        return best

    def process(self, img_bgr: np.ndarray, min_digit_conf: float = 0.65) -> dict:
        t0 = time.perf_counter()

        oinp = self._prep_classify(img_bgr, self.cfg["orient_imgsz"])
        ologits = self.orient_sess.run(None, {self.orient_sess.get_inputs()[0].name: oinp})[0][0]
        angle = self.orient_classes[int(np.argmax(ologits))]
        rot_flag = self.FIX_ROT[angle]
        upright = img_bgr if rot_flag is None else cv2.rotate(img_bgr, rot_flag)

        sayadi_box, nid_box = self._locate_fields(upright)

        sayadi = (
            self._decode_sayadi_multipass(upright, sayadi_box, min_digit_conf)
            if sayadi_box is not None
            else {"value": None, "valid": False, "min_conf": 0.0, "needs_review": True}
        )
        if nid_box is not None:
            nid = self._decode_nid_multipass(upright, nid_box, min_digit_conf)
        else:
            nid = self._fallback_nid_anchored(upright, sayadi_box, min_digit_conf)

        return {
            "rotation": angle,
            "sayadi_id": sayadi,
            "national_id": nid,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
