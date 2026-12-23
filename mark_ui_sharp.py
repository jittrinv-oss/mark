#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mark_ui_sharp.py v1.8 — โปรแกรมตรวจมาร์ค + "ตัวตรวจคมชัด" (sharp_check.py)
ไม่แก้ไฟล์เดิม: ต่อยอดจาก mark_ui_kiosk -> mark_ui_plus -> mark_ui
v1.8: ใช้ sharp_final (ตัวตัดสินสุดท้าย) — ชิ้นงานดีไม่ขึ้นส้ม/แดง, ขีด/เส้นหายจริงยังเจอ
      ภาพผล = พื้นขาวสะอาด + ตัวดำ (ไม่มีลาย) วาดกรอบ OK/NG เอง
      ครอบรูป Test: ช่องกล้องสดแสดงเฉพาะส่วนที่ครอบ, ภาพผลขยายเต็มช่อง (ไม่ใช่ภาพเล็ก)
      ช่อง "NG เมื่อหาย ≥ %" แทน "match ขั้นต่ำ %" (ค่าเริ่ม 20)
v1.7: เพิ่ม sharp_guard (SNI ขีดล่างหาย / ขาตัวอักษรหาย ต้องเจอ + กรอบเขียวตรงตัวอักษร)
      ไม่แก้ sharp_loose v3
v1.6: แก้ ERR "align() takes 4 positional arguments but 5 were given" (ใช้ sharp_loose v2)
      ERR -> แสดงสาเหตุเต็มในแถบสถานะ + ภาพ Test ในช่องผล (ไม่เป็นช่องดำ)
      ชื่อหน้าต่างบอกเวอร์ชันตัวตรวจจริง (เช็คได้ว่า Pi ใช้ไฟล์ใหม่)
v1.5: ไม่มีถ่ายใหม่ / ✂ ครอบรูป Test (+จำกรอบ) / match ขั้นต่ำ % / กรอบ OK อัตโนมัติ / ไม่มีม่วง
"""
from mi_log import log_exc, unique_path
import os
import subprocess
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk
import cv2
import mark_ui
import sharp_final  # noqa: F401  จุดเริ่มต้นเดียวของตัวตรวจ (โหลด sharp_check + fix + loose + guard ตามลำดับเอง)
import sharp_check as SC  # SC.inspect / SC.load_config = ของ sharp_final แล้ว
try:
    from mark_ui_kiosk import KioskApp as Base, maximize
except Exception:
    log_exc("mark_ui_sharp: import mark_ui_kiosk")
    maximize = None
    try:
        from mark_ui_plus import AppPlus as Base
    except Exception:
        log_exc("mark_ui_sharp: import mark_ui_plus")
        from mark_ui import App as Base

SHARP_VER = "v1.8"
IDLE_GREY = "#9aa5b1"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def open_camera_hi(index, backend_id=None, width=1920, height=1080):
    try:                                    # camera.py v2 (2K จริง)
        import camera
        if hasattr(camera, "RES_CANDIDATES"):
            return camera.open_camera(index, backend_id)
    except Exception:
        log_exc("mark_ui_sharp.py:open_camera_hi")
    backs = [backend_id] if backend_id is not None else (
        [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform == "win32" else [cv2.CAP_V4L2])
    for bid in backs:
        for (w, h) in [(2560, 1440), (1920, 1080), (1280, 720)]:
            cap = cv2.VideoCapture(index, bid)
            if not cap.isOpened():
                cap.release()
                break
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            fr = None
            for _ in range(30):
                ok, f = cap.read()
                if ok and f is not None and f.size and f.mean() > 1:
                    fr = f
                    break
            if fr is not None and fr.shape[1] >= min(w, 1280):
                return cap, (fr.shape[1], fr.shape[0])
            cap.release()
    return mark_ui._orig_open_camera(index, backend_id)


if not hasattr(mark_ui, "_orig_open_camera"):
    mark_ui._orig_open_camera = mark_ui.open_camera
    mark_ui.open_camera = open_camera_hi


def safe_model(name):
    try:
        from mark_ui_plus import safe_model_name
        return safe_model_name(name)
    except Exception:
        return name or "_ไม่ระบุโมเดล"


def apply_crop(img, box):
    if img is None or not box:
        return img
    h, w = img.shape[:2]
    x0, x1 = sorted((int(box[0] * w), int(box[2] * w)))
    y0, y1 = sorted((int(box[1] * h), int(box[3] * h)))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return img
    return img[y0:y1, x0:x1].copy()


class CropDialog(tk.Toplevel):
    """ลากกรอบครอบรูป -> on_done(box สัดส่วน, จำกรอบ, ตรวจเลย)"""

    def __init__(self, app, img, on_done, keep=False):
        super().__init__(app)
        self.title("ครอบรูป Test — ลากกรอบครอบเฉพาะมาร์ค")
        sw, sh = app.winfo_screenwidth(), app.winfo_screenheight()
        self.geometry(f"{int(sw * 0.8)}x{int(sh * 0.8)}+{int(sw * 0.1)}+{int(sh * 0.05)}")
        self.img, self.on_done, self.box, self.s = img, on_done, None, 1.0
        self.keep = tk.BooleanVar(value=keep)
        bar = tk.Frame(self)
        bar.pack(fill="x")
        ttk.Button(bar, text="✔ ใช้กรอบ + ตรวจ", command=lambda: self._done(True)).pack(side="left", padx=4, pady=4)
        ttk.Button(bar, text="ใช้กรอบ", command=lambda: self._done(False)).pack(side="left", padx=4)
        ttk.Button(bar, text="ล้างกรอบ", command=self._clear).pack(side="left", padx=4)
        ttk.Checkbutton(bar, text="จำกรอบ ใช้กับภาพกล้องถัดไปอัตโนมัติ", variable=self.keep).pack(side="left", padx=10)
        ttk.Button(bar, text="ยกเลิก", command=self.destroy).pack(side="right", padx=4)
        self.cv = tk.Canvas(self, bg="#1f2a36", cursor="cross", highlightthickness=0)
        self.cv.pack(fill="both", expand=True)
        self.cv.bind("<Configure>", lambda e: self._draw())
        self.cv.bind("<ButtonPress-1>", lambda e: setattr(self, "p0", (e.x, e.y)))
        self.cv.bind("<B1-Motion>", self._move)
        self.cv.bind("<ButtonRelease-1>", self._up)
        self.p0 = None
        self.transient(app)
        self.grab_set()

    def _draw(self):
        self.cv.delete("all")
        self._ph, self.s = mark_ui.to_photo(self.img, self.cv.winfo_width(), self.cv.winfo_height())
        if self._ph:
            self.cv.create_image(0, 0, anchor="nw", image=self._ph)
        if self.box:
            h, w = self.img.shape[:2]
            self.cv.create_rectangle(self.box[0] * w * self.s, self.box[1] * h * self.s,
                                     self.box[2] * w * self.s, self.box[3] * h * self.s,
                                     outline="#ffd60a", width=4)

    def _move(self, e):
        if self.p0:
            self._set(self.p0, (e.x, e.y))
            self._draw()

    def _up(self, e):
        if self.p0:
            self._set(self.p0, (e.x, e.y))
            self.p0 = None
            self._draw()

    def _set(self, a, b):
        h, w = self.img.shape[:2]
        fx = lambda v: min(1.0, max(0.0, v / (w * self.s)))
        fy = lambda v: min(1.0, max(0.0, v / (h * self.s)))
        x0, x1 = sorted((fx(a[0]), fx(b[0])))
        y0, y1 = sorted((fy(a[1]), fy(b[1])))
        self.box = [x0, y0, x1, y1] if (x1 - x0) * w > 20 and (y1 - y0) * h > 20 else None

    def _clear(self):
        self.box = None
        self._draw()

    def _done(self, run):
        box, keep = self.box, self.keep.get()
        self.destroy()
        self.on_done(box, keep, run)


class SharpApp(Base):
    def __init__(self):
        self.use_sharp = None
        self._crop_keep = None
        self._crop_src_shape = None
        self._sharp_last = None
        super().__init__()
        from quadrant_detail import bind_details
        bind_details(self)
        self.title(mark_ui.APP + f"  (+ ตัวตรวจคมชัด {SHARP_VER} / {getattr(SC, 'FINAL_VERSION', '?')})")
        cfg = SC.load_config()
        self.use_sharp = tk.BooleanVar(value=True)
        self.match_pct = tk.IntVar(value=int(round(100 * float(cfg.get("f_part_area", 0.20)))))
        self._crop_keep = cfg.get("test_crop")
        for name, val in (("show_ok", True),):
            v = self.__dict__.get(name)
            if isinstance(v, tk.Variable):
                v.set(val)
        try:
            self.p["check_extra"].set(False)
        except Exception:
            log_exc("mark_ui_sharp.py:__init__")
        bar = tk.Frame(self, bg=mark_ui.CARD)
        ttk.Checkbutton(bar, text="ใช้ตัวตรวจคมชัด", variable=self.use_sharp).pack(side="left", padx=(10, 6))
        tk.Label(bar, text="NG เมื่อหาย ≥ %", bg=mark_ui.CARD, font=mark_ui.F(9, "bold")).pack(side="left", padx=(8, 2))
        ttk.Spinbox(bar, from_=5, to=80, increment=5, textvariable=self.match_pct, width=5,
                    command=self._save_match).pack(side="left")
        ttk.Button(bar, text="✂ ครอบรูป Test", command=self.open_crop).pack(side="left", padx=6)
        self.crop_lbl = tk.Label(bar, text="", bg=mark_ui.CARD, fg="#1d5a93", font=mark_ui.F(9))
        self.crop_lbl.pack(side="left", padx=2)
        ttk.Button(bar, text="ตั้งค่าคมชัด", command=self.open_cfg).pack(side="left", padx=6)
        nbs = [w for w in self.winfo_children() if isinstance(w, ttk.Notebook)]
        if nbs:
            bar.pack(fill="x", padx=6, before=nbs[0])
        else:
            bar.pack(fill="x", padx=6)
        self._crop_label()
        # v1.8: กล้องสด + จำกรอบครอบรูป -> ช่อง Test แสดงเฉพาะส่วนที่ครอบ
        pn = self.__dict__.get("pn_test")
        if pn is not None and hasattr(pn, "set"):
            _orig_set = pn.set

            def _set_test(img, _o=_orig_set):
                lf = self.__dict__.get("live_frame")
                if (self._crop_keep and getattr(self, "live", False) and img is not None
                        and lf is not None and img is lf):
                    img = apply_crop(img, self._crop_keep)
                _o(img)
            pn.set = _set_test

        from modern_ui import install
        install(self)

    # ---------------------------------------------------------- match / ครอบรูป
    def _save_match(self):
        try:
            v = max(0, min(100, int(self.match_pct.get())))
        except (tk.TclError, ValueError):
            return
        cfg = SC.load_config()
        cfg["f_part_area"] = v / 100.0
        SC.save_config(cfg)

    def _crop_label(self):
        self.crop_lbl.config(text="(จำกรอบครอบรูปอยู่)" if self._crop_keep else "")

    def open_crop(self):
        from tkinter import messagebox
        img = self.__dict__.get("live_frame") if getattr(self, "live", False) else None
        if img is None:
            img = self.test_img
        if img is None:
            messagebox.showwarning(mark_ui.APP, "ยังไม่มีภาพ Test — เปิดกล้อง หรือเลือกไฟล์ก่อน")
            return
        img = img.copy()

        def done(box, keep, run):
            cfg = SC.load_config()
            self._crop_keep = box if (keep and box) else None
            self._crop_src_shape = img.shape[:2] if self._crop_keep else None
            cfg["test_crop"] = self._crop_keep
            SC.save_config(cfg)
            self._crop_label()
            if not box:
                return
            out = apply_crop(img, box)
            self.test_img = out
            self.test_path.set("<ครอบรูปแล้ว>")
            pn = self.__dict__.get("pn_test")
            if pn is not None and not getattr(self, "live", False):
                pn.set(out)
            self.status.set(f"ครอบรูปแล้ว {out.shape[1]}x{out.shape[0]}"
                            + (" — จำกรอบไว้ใช้กับภาพกล้องถัดไป" if self._crop_keep else ""))
            if run:
                self.run_inspect(out)
        CropDialog(self, img, done, keep=bool(self._crop_keep))

    def _auto_crop(self, test):
        if not self._crop_keep or test is None:
            return test
        src = self._crop_src_shape
        if src is None:
            lf = self.__dict__.get("live_frame")
            src = lf.shape[:2] if lf is not None else None
        if src is not None and tuple(test.shape[:2]) != tuple(src):
            return test                         # ภาพที่ครอบแล้ว -> ไม่ครอบซ้ำ
        return apply_crop(test, self._crop_keep)

    def open_cfg(self):
        SC.load_config()
        try:
            if sys.platform == "win32":
                os.startfile(SC.CONFIG_FILE)
            else:
                subprocess.Popen(["xdg-open", SC.CONFIG_FILE])
        except Exception as ex:
            self.status.set(f"เปิดไฟล์ไม่ได้: {ex} — ไฟล์อยู่ที่ {SC.CONFIG_FILE}")

    def _big(self, text, color):
        if hasattr(super(), "_big"):
            return super()._big(text, color)
        lbl = self.__dict__.get("big_verdict")
        if lbl is not None:
            lbl.config(text=text, bg=color)

    def _show_result_img(self, img, title):
        pn = self.__dict__.get("pn_result")
        if pn is None or img is None:
            return
        try:
            if hasattr(pn, "title_var"):
                pn.title_var.set(title)
            pn.set(img)
        except Exception:
            log_exc("mark_ui_sharp.py:_show_result_img")

    def _clear_result(self, img=None):
        self._input_revision = self.__dict__.get("_input_revision", 0) + 1
        self._sharp_last = None
        self.report = self.overlay = self.aligned = None
        tree = self.__dict__.get("tree")
        if tree is not None:
            tree.delete(*tree.get_children())
        summary = self.__dict__.get("summary")
        if summary is not None:
            summary.config(text="New input - inspection pending")
        try:
            self._big("—", IDLE_GREY)
        except Exception:
            log_exc("mark_ui_sharp.py:_clear_result")
        if img is not None:
            self._show_result_img(img, "ผลตรวจ : ยังไม่ได้ตรวจ — กด ▶ ตรวจสอบ")

    def _show_test(self, img, path, title):
        super()._show_test(img, path, title)
        self._clear_result(img)
        if self.master_img is not None and not self.busy:
            self.after_idle(self.run_inspect)

    def _set_master(self, img, keep_full=False):
        super()._set_master(img, keep_full=keep_full)
        if "_sharp_last" in self.__dict__:
            self._clear_result(self.test_img)

    def _deliver_sharp_result(self, result, revision):
        if revision != self.__dict__.get("_input_revision", 0):
            self.busy = False
            self.after_idle(self.run_inspect)
            return
        self._sharp_done(result)

    def _deliver_sharp_error(self, error, test, revision):
        if revision != self.__dict__.get("_input_revision", 0):
            self.busy = False
            self.after_idle(self.run_inspect)
            return
        self._sharp_err(error, test)

    def test_from_pdf(self, path=None):
        from tkinter import filedialog, messagebox
        if self.master_img is None:
            messagebox.showwarning(mark_ui.APP, "เลือก Master ก่อน")
            return
        p = path or filedialog.askopenfilename(title="เลือก PDF สำหรับ Test", filetypes=[("PDF", "*.pdf")])
        if not p:
            return
        self.status.set("กำลังหามาร์คใน PDF … บน Pi อาจใช้ 1-2 นาที")
        self._big("…", IDLE_GREY)
        self.update_idletasks()
        try:
            from pdf_autofind import find_mark_in_pdf
            r = find_mark_in_pdf(p, self.master_img)
        except Exception as ex:
            self._clear_result()
            messagebox.showerror(mark_ui.APP, f"หามาร์คใน PDF ไม่สำเร็จ:\n{ex}")
            return
        self._show_test(r["test"], p, "Test (จาก PDF — มาร์คเต็ม ปรับทิศแล้ว)")
        msg = f"พบมาร์คใน PDF: กลับด้าน={'ใช่' if r['mirrored'] else 'ไม่'}  หมุน {r['angle']}°  จุดอ้างอิง {r['inliers']}"
        if r.get("layout_note"):
            msg += "  |  " + r["layout_note"]
        self.status.set(msg + "  — กด ▶ ตรวจสอบ")

    # ---------------------------------------------------------- กล้อง / ตรวจ
    def cam_grab(self):
        cap = getattr(self, "cap", None)
        if not getattr(self, "live", False) or cap is None or self.use_sharp is None or not self.use_sharp.get():
            return super().cam_grab()
        cfg = SC.load_config()
        frames = []
        for _ in range(max(1, int(cfg.get("multi_frames", 5)))):
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
        img, scores = SC.best_frame(frames, cfg.get("frame_mode", "best"))
        if img is None:
            return super().cam_grab()
        if self._crop_keep:
            self._crop_src_shape = img.shape[:2]
        self.test_img = img
        self.test_path.set(f"<จากกล้อง {len(frames)} เฟรม>")
        self._grab_note = f"เลือกเฟรมคมสุด {max(scores):.0f} จาก {len(frames)} เฟรม"
        self.run_inspect(self.test_img)

    def run_inspect(self, frame=None):
        if self.use_sharp is None or not self.use_sharp.get():
            self._sharp_last = None
            return super().run_inspect(frame)
        test = frame if frame is not None else self.test_img
        if self.busy or test is None or self.master_img is None:
            return super().run_inspect(frame)
        crop_note = ""
        t2 = self._auto_crop(test)
        if t2 is not test:
            crop_note = f"ครอบรูปตามกรอบที่จำไว้ {t2.shape[1]}x{t2.shape[0]}"
            test = t2
        self._save_match()
        cfg = SC.load_config()
        master = self.master_img.copy()
        ign = list(getattr(self, "ignores", []) or [])
        model = self.__dict__.get("model")
        mname = safe_model(model.get() if model is not None else "")
        dbg = unique_path(os.path.join(BASE_DIR, "results", mname, time.strftime("%Y%m%d"),
                                       time.strftime("%H%M%S") + "_debug")) if cfg.get("debug_save") else None
        self.busy = True
        self._big("…", IDLE_GREY)
        self.status.set("ตัวตรวจคมชัด กำลังตรวจ …")
        self._raw_test = test.copy()
        self._raw_master = master
        self._pol_msg = ""
        self._crop_note = crop_note

        revision = self.__dict__.get("_input_revision", 0)
        def work():
            try:
                r = SC.inspect(master, test, cfg, ign, dbg, True)
                self.after(0, lambda rr=r, rev=revision: self._deliver_sharp_result(rr, rev))
            except Exception as ex:
                traceback.print_exc()
                self.after(0, lambda e=ex, t=test, rev=revision: self._deliver_sharp_error(e, t, rev))
        threading.Thread(target=work, daemon=True).start()

    def refresh_result(self):
        """v1.8: ภาพผลของตัวตรวจคมชัด = ภาพพื้นขาวของ sharp_final + กรอบ (ติ๊ก 'แสดงกรอบ OK' ได้)"""
        last = self._sharp_last
        if last is not None and self.__dict__.get("report") is last.get("report"):
            view = last.get("display", last.get("aligned"))
            show = True
            sv = self.__dict__.get("show_ok")
            if isinstance(sv, tk.Variable):
                show = bool(sv.get())
            try:
                img = SC.final_draw(view, last["report"]["elements"], show)
            except Exception:
                img = last.get("overlay")
            self._show_result_img(img, f"ผลตรวจ : {last['report'].get('verdict', '')}")
            return
        return super().refresh_result()

    def _sharp_err(self, ex, test=None):
        self.busy = False
        self._big("ERR", "#cc2b2b")
        if test is not None:
            self._show_result_img(test, f"ผลตรวจ : ERR — {ex}")
        self.status.set(f"ตัวตรวจคมชัดผิดพลาด: {type(ex).__name__}: {ex} — ปิดติ๊ก 'ใช้ตัวตรวจคมชัด' เพื่อใช้ตัวตรวจเดิม")

    def _sharp_done(self, r):
        self.busy = False
        notes = list(r.get("notes", []))
        for n in (getattr(self, "_crop_note", ""), getattr(self, "_grab_note", "")):
            if n:
                notes.insert(0, n)
        self._grab_note = self._crop_note = ""
        if r.get("debug_dir"):
            notes.append("debug: " + os.path.relpath(r["debug_dir"], BASE_DIR))
        self._pre_msgs = [f"ตัวตรวจคมชัด {SHARP_VER}"] + notes
        self._sharp_last = r
        try:
            super()._on_result((r["report"], r["overlay"], r["aligned"]))
        except Exception as ex:
            traceback.print_exc()
            self._sharp_err(ex, r.get("overlay"))
            return
        self.refresh_result()


def main():
    app = SharpApp()
    if maximize is not None:
        fs = {"on": "--fullscreen" in sys.argv}
        app.bind("<F11>", lambda e: (fs.__setitem__("on", not fs["on"]), app.attributes("-fullscreen", fs["on"])))
        app.bind("<Escape>", lambda e: (fs.__setitem__("on", False), app.attributes("-fullscreen", False)))
        app.after(300, lambda: maximize(app))
        app.after(2500, lambda: maximize(app))
    app.mainloop()


if __name__ == "__main__":
    main()
