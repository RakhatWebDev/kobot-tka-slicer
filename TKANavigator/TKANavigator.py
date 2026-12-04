# -*- coding: utf-8 -*-
"""
Кобот TKA — Навигация (без КТ).
Модуль 3D Slicer (5.8+): навигация тотального эндопротезирования колена по точкам зонда,
оптическая камера AimPosition (AIMOOE). Порядок по образцу ROSA Knee без КТ:
камера → инструменты → опорные маркеры → центр головки → точки бедра → точки голени →
ось и мягкие ткани → план → проверка резов → отчёт.
План считается теми же функциями, что и в модуле «Кобот TKA — Планирование» (TKAPlannerLib.core).
"""

import datetime
import json

import os
import sys
import time

import numpy as np
import qt
import slicer
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleWidget,
                                           ScriptedLoadableModuleLogic)

HERE = os.path.dirname(os.path.abspath(__file__))
PLANNER_DIR = os.path.join(os.path.dirname(HERE), "TKAPlanner")
for p in (HERE, PLANNER_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import importlib  # noqa: E402
from TKAPlannerLib import core  # noqa: E402
from TKANavLib import aimsdk, tracking as tr, navcore as nc, viz, link as _link  # noqa: E402
# «Reload» в Slicer перечитывает только этот файл — подмодули перечитываем сами
for _m in (aimsdk, tr, nc, viz, _link):
    importlib.reload(_m)
CameraLink = _link.CameraLink

STEPS = [
    ("camera", "1  Пациент и камера"),
    ("tools", "2  Инструменты"),
    ("refs", "3  Опорные маркеры"),
    ("hip", "4  Центр головки"),
    ("femur", "5  Точки бедра"),
    ("tibia", "6  Точки голени"),
    ("kin", "7  Ось и мягкие ткани"),
    ("plan", "8  План"),
    ("cuts", "9  Проверка резов"),
    ("report", "10 Отчёт"),
]
ROLES = [("probe", "Зонд"), ("femurRef", "Опорный маркер бедра"), ("tibiaRef", "Опорный маркер голени")]
CUTS = [("femur_distal", "Бедро — дистальный"), ("femur_anterior", "Бедро — передний"),
        ("femur_posterior", "Бедро — задний"), ("femur_anterior_chamfer", "Бедро — передний скос"),
        ("femur_posterior_chamfer", "Бедро — задний скос"), ("tibia_proximal", "Голень — проксимальный")]
COL = dict(femur=(0.95, 0.82, 0.45), tibia=(0.45, 0.80, 0.98), probe=(1.0, 0.35, 0.75),
           hip=(0.95, 0.35, 0.30), axis=(0.95, 0.30, 0.30), metal=(0.80, 0.82, 0.86),
           insert=(0.55, 0.78, 0.95), cutF=(1.0, 0.82, 0.15), cutT=(0.25, 0.85, 1.0), balls=(0.9, 0.9, 0.9))
PAINT_STEP = 1.5      # мм между точками закраски
STYLE = """
QPushButton#step { text-align:left; padding:4px 8px; border:1px solid #3a4655; border-radius:3px; background:#1d2530; color:#c9d3de; }
QPushButton#step:checked { background:#1f6f8b; color:white; border-color:#2a93b8; font-weight:bold; }
QPushButton#primary { background:#1f6f8b; color:white; padding:6px; border-radius:3px; font-weight:bold; }
QPushButton#rec:checked { background:#a3342b; color:white; font-weight:bold; }
QLabel#hint { background:#1a2a36; color:#d6e6f2; padding:6px; border-left:3px solid #2a93b8; }
QLabel#big { font-size:22px; font-weight:bold; }
QLabel#status { background:#11161d; color:#d6e6f2; padding:4px; font-family:monospace; }
QLabel#warn { color:#ffb454; }
"""


def setting(key, default=""):
    v = qt.QSettings().value("TKANavigator/" + key)
    return default if v is None else str(v)


def set_setting(key, value):
    qt.QSettings().setValue("TKANavigator/" + key, str(value))


def jsonable(o):
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return np.round(o, 4).tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def f1(x, unit=""):
    if x is None:
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "—" if x != x else f"{x:.1f}{unit}"


class TKANavigator(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Кобот TKA — Навигация (без КТ)"
        parent.categories = ["Кобот TKA"]
        parent.dependencies = ["Markups"]
        parent.contributors = ["Лаборатория ЦТМ, Satbayev University"]
        parent.helpText = ("Навигация TKA без КТ по точкам зонда с оптической камерой AimPosition: центр головки "
                           "по вращению ноги, точки и поверхности бедра и голени, ось и мягкие ткани, план, "
                           "проверка резов. Исследовательский прототип, не для клинического применения.")
        parent.acknowledgementText = "Порядок шагов по образцу ROSA Knee (режим без КТ)."


class TKANavigatorLogic(ScriptedLoadableModuleLogic):
    pass


# =============================================================================================
class TKANavigatorWidget(ScriptedLoadableModuleWidget):
    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self.link = None
        self.tracker = tr.Tracker()
        self.state = nc.new_state(setting("side", "L"))
        self.plan = core.default_plan()
        self.res, self.dd, self.gapm, self.axes = None, None, None, None
        self.patient = dict(name="", id="")
        self.step = "camera"
        self.job = None              # текущее действие: dict(kind=...)
        self.mft_last = None         # последняя поза голени относительно бедра
        self.dirty = True
        self.session_dir = ""
        self.tipcheck = None
        self.cut_pts = {}
        self._last_draw = 0.0
        self._spin_lock = False

    # ------------------------------------------------------------------ интерфейс
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        try:
            lib = os.path.join(PLANNER_DIR, "Resources", "Implants")
            if core.LIB is None or core.LIB.get("folder") != lib:
                core.load_implant_library(lib)
        except Exception as e:
            print("TKANavigator: библиотека имплантов не загружена:", e)
        root = qt.QWidget()
        root.setStyleSheet(STYLE)
        lay = qt.QVBoxLayout(root)
        self.layout.addWidget(root)

        self.status = qt.QLabel("Камера не подключена")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        grid = qt.QGridLayout()
        self.step_btns = {}
        for i, (key, title) in enumerate(STEPS):
            b = qt.QPushButton(title)
            b.setObjectName("step")
            b.setCheckable(True)
            b.connect("clicked()", lambda k=key: self.go(k))
            grid.addWidget(b, i // 2, i % 2)
            self.step_btns[key] = b
        lay.addLayout(grid)

        self.stack = qt.QStackedWidget()
        lay.addWidget(self.stack)
        self.pages = {}
        for key, _ in STEPS:
            w = qt.QWidget()
            pl = qt.QVBoxLayout(w)
            getattr(self, "build_" + key)(pl)
            pl.addStretch(1)
            sc = qt.QScrollArea()
            sc.setWidgetResizable(True)
            sc.setWidget(w)
            self.stack.addWidget(sc)
            self.pages[key] = sc

        nav = qt.QHBoxLayout()
        b1 = qt.QPushButton("◀ Назад")
        b1.connect("clicked()", lambda: self.move(-1))
        b2 = qt.QPushButton("Далее ▶")
        b2.setObjectName("primary")
        b2.connect("clicked()", lambda: self.move(1))
        nav.addWidget(b1)
        nav.addWidget(b2)
        lay.addLayout(nav)
        self.msg = qt.QLabel("")
        self.msg.setWordWrap(True)
        lay.addWidget(self.msg)

        self.timer = qt.QTimer()
        self.timer.setInterval(15)
        self.timer.connect("timeout()", self.tick)
        # педаль: по умолчанию Пробел (ножные педали обычно настраиваются на любую клавишу)
        self.shortcut = qt.QShortcut(qt.QKeySequence(setting("pedalKey", "Space")), slicer.util.mainWindow())
        self.shortcut.setContext(qt.Qt.ApplicationShortcut)
        self.shortcut.connect("activated()", self.on_pedal)
        self.shortcut.setEnabled(False)
        self.active = False
        slicer.app.connect("focusChanged(QWidget*,QWidget*)", self.on_focus)
        self.load_tool_library()
        self.go("camera")

    def enter(self):
        self.active = True
        self.shortcut.setEnabled(True)
        self.timer.start()

    def exit(self):
        # трекинг продолжает работать (важно для двух одинаковых маркеров), педаль отключается
        self.active = False
        self.shortcut.setEnabled(False)

    def on_focus(self, old, new):
        typing = new is not None and any(new.inherits(c) for c in ("QLineEdit", "QTextEdit", "QAbstractSpinBox",
                                                                    "QPlainTextEdit"))
        self.shortcut.setEnabled(self.active and not typing)

    def cleanup(self):
        self.timer.stop()
        if self.link:
            self.link.close()

    # ---------- мелкие помощники
    def hint(self, lay, text):
        l = qt.QLabel(text)
        l.setObjectName("hint")
        l.setWordWrap(True)
        lay.addWidget(l)
        return l

    def section(self, lay, title):
        l = qt.QLabel(f"<b>{title}</b>")
        lay.addWidget(l)
        return l

    def button(self, lay, text, cb, kind=None, checkable=False):
        b = qt.QPushButton(text)
        if kind:
            b.setObjectName(kind)
        b.setCheckable(checkable)
        b.connect("clicked()", cb)
        lay.addWidget(b)
        return b

    def row(self, lay, *widgets):
        h = qt.QHBoxLayout()
        for w in widgets:
            h.addWidget(w)
        lay.addLayout(h)
        return h

    def set_msg(self, text, warn=False):
        self.msg.setText(("⚠ " if warn else "") + text)
        self.msg.setStyleSheet("color:#ffb454" if warn else "")

    def go(self, key):
        self.stop_job()
        self.step = key
        for k, b in self.step_btns.items():
            b.setChecked(k == key)
        self.stack.setCurrentWidget(self.pages[key])
        f = getattr(self, "enter_" + key, None)
        if f:
            f()
        self.dirty = True
        self.center_view()

    def center_view(self):
        """Камера 3D-вида: на шагах камеры — на шары (взгляд со стороны камеры), дальше — на колено спереди."""
        try:
            if self.step in ("camera", "tools"):
                M = self.markers()
                if len(M):
                    viz.center_3d(M.mean(0), direction=(0, 0, -1), up=(0, -1, 0), dist=900)
                return
            f = self.state["femur"]
            W = self.view_W()
            c = tr.apply(W, f["knee"]) if nc._has(f, "knee") else np.zeros(3)
            if not np.allclose(W, np.eye(4)):
                viz.center_3d(c, direction=(0, 1, 0.25), up=(0, 0, 1), dist=500)
        except Exception as e:
            print("Вид не центрирован:", e)

    def move(self, d):
        keys = [k for k, _ in STEPS]
        i = keys.index(self.step) + d
        if 0 <= i < len(keys):
            self.go(keys[i])

    # =========================================================== 1. пациент и камера
    def build_camera(self, lay):
        self.hint(lay, "Камера — на расстоянии 1,5–2 м, напротив хирурга, видит колено и бедро целиком. "
                       "После подключения камеру и таз пациента не двигать до конца определения центра головки.")
        self.section(lay, "Пациент")
        form = qt.QFormLayout()
        self.ed_name = qt.QLineEdit()
        self.ed_id = qt.QLineEdit()
        self.cb_side = qt.QComboBox()
        self.cb_side.addItems(["Левое колено", "Правое колено"])
        self.cb_side.setCurrentIndex(0 if self.state["side"] == "L" else 1)
        self.cb_side.connect("currentIndexChanged(int)", self.on_side)
        self.ed_surgeon = qt.QLineEdit(str(qt.QSettings().value("TKAPlanner/currentUser") or ""))
        form.addRow("ФИО:", self.ed_name)
        form.addRow("ID:", self.ed_id)
        form.addRow("Сторона:", self.cb_side)
        form.addRow("Хирург:", self.ed_surgeon)
        lay.addLayout(form)

        self.section(lay, "Камера AimPosition")
        form = qt.QFormLayout()
        self.ed_dll = qt.QLineEdit(setting("dll", ""))
        self.ed_dll.setPlaceholderText("папка AimToolBox (AimPosition3.1.2.dll, libusb0.dll, wpcap.dll)")
        bdll = qt.QPushButton("…")
        bdll.setMaximumWidth(30)
        bdll.connect("clicked()", self.on_pick_dll)
        h = qt.QHBoxLayout()
        h.addWidget(self.ed_dll)
        h.addWidget(bdll)
        form.addRow("DLL:", h)
        self.cb_iface = qt.QComboBox()
        self.cb_iface.addItems(["USB", "Ethernet"])
        self.cb_iface.setCurrentIndex(1 if setting("iface", "usb") == "ethernet" else 0)
        self.ed_ip = qt.QLineEdit(setting("ip", "192.168.31.10"))
        form.addRow("Подключение:", self.cb_iface)
        form.addRow("IP (Ethernet):", self.ed_ip)
        lay.addLayout(form)
        h = qt.QHBoxLayout()
        self.button(h, "Подключить камеру", self.on_connect, "primary")
        self.button(h, "Отключить", self.on_disconnect)
        lay.addLayout(h)
        h = qt.QHBoxLayout()
        self.b_laser = self.button(h, "Лазер", lambda: self.link and self.link.command(
            cmd="laser", on=self.b_laser.isChecked()), checkable=True)
        self.button(h, "Экспозиция по расстоянию", self.on_exposure)
        lay.addLayout(h)
        h = qt.QHBoxLayout()
        self.b_record = self.button(h, "● Записывать сеанс камеры", self.on_record, "rec", checkable=True)
        self.button(h, "Проиграть запись…", self.on_replay)
        lay.addLayout(h)
        self.lbl_dev = qt.QLabel("")
        self.lbl_dev.setWordWrap(True)
        lay.addWidget(self.lbl_dev)
        self.hint(lay, "Если камера не подключается: установите драйвер AimooeUSB (инструкция AIMOOE, "
                       "Windows 10/11), закройте AimToolBox — прибор может держать только одна программа.")

    def on_side(self, i):
        self.state["side"] = "L" if i == 0 else "R"
        set_setting("side", self.state["side"])
        self.invalidate()

    def on_pick_dll(self):
        d = qt.QFileDialog.getExistingDirectory(None, "Папка с AimPosition3.1.2.dll", self.ed_dll.text)
        if d:
            self.ed_dll.setText(d)

    def ensure_link(self):
        if self.link is None:
            self.link = CameraLink(on_log=lambda s: self.set_msg(s))
        return self.link

    def on_connect(self):
        set_setting("dll", self.ed_dll.text)
        iface = "ethernet" if self.cb_iface.currentIndex == 1 else "usb"
        set_setting("iface", iface)
        set_setting("ip", self.ed_ip.text)
        try:
            self.ensure_link().start(self.ed_dll.text.strip(), iface,
                                     self.ed_ip.text.strip() if iface == "ethernet" else "")
            self.timer.start()
            self.set_msg("Подключение к камере…")
        except Exception as e:
            self.set_msg(f"Не удалось запустить мост: {e}", True)

    def on_disconnect(self):
        if self.link:
            self.link.stop()
        self.set_msg("Камера отключена")

    def on_exposure(self):
        if not self.link:
            return
        M = self.markers()
        mm = int(np.median(M[:, 2])) if len(M) else 1500
        self.link.command(cmd="exposure", mm=mm)
        self.set_msg(f"Экспозиция настроена на {mm} мм")

    def on_record(self):
        if not self.link:
            self.b_record.setChecked(False)
            return
        if self.b_record.isChecked():
            d = self.ensure_session_dir()
            p = os.path.join(d, "камера_" + datetime.datetime.now().strftime("%H%M%S") + ".jsonl")
            self.link.command(cmd="record", path=p)
        else:
            self.link.command(cmd="stop_record")

    def on_replay(self):
        p = qt.QFileDialog.getOpenFileName(None, "Запись сеанса камеры", self.session_root(), "Запись (*.jsonl)")
        if p:
            self.ensure_link().start(replay=p)
            self.timer.start()

    # =========================================================== 2. инструменты
    def build_tools(self, lay):
        self.hint(lay, "Каждому инструменту — описание геометрии шаров. Новый инструмент: положите его "
                       "неподвижно перед камерой (других инструментов в поле зрения нет) и нажмите «Запомнить». "
                       "Два одинаковых опорных маркера используют одно описание — модуль различит их по положению.")
        form = qt.QFormLayout()
        self.role_cb = {}
        for role, title in ROLES:
            cb = qt.QComboBox()
            cb.connect("currentIndexChanged(int)", lambda i, r=role: self.on_role_tool(r))
            self.role_cb[role] = cb
            form.addRow(title + ":", cb)
        lay.addLayout(form)
        h = qt.QHBoxLayout()
        self.button(h, "Запомнить новый инструмент", self.on_learn)
        self.button(h, "Импорт .aimtool…", self.on_import_tool)
        lay.addLayout(h)
        self.button(lay, "Папка инструментов…", self.on_tools_dir)
        self.section(lay, "Калибровка кончика зонда (пивот)")
        self.hint(lay, "Поставьте кончик зонда в лунку (калибровочный блок или любая неподвижная лунка) и "
                       "вращайте зонд конусом ±20–30°, не отрывая кончик, 8 секунд. Кнопка или педаль (Пробел).")
        self.b_pivot = self.button(lay, "● Калибровать кончик", self.on_pivot, "rec", checkable=True)
        self.lbl_pivot = qt.QLabel("")
        self.lbl_pivot.setWordWrap(True)
        lay.addWidget(self.lbl_pivot)
        self.section(lay, "Проверка кончика")
        h = qt.QHBoxLayout()
        self.button(h, "Запомнить точку", self.on_tip_mark)
        self.lbl_tipcheck = qt.QLabel("Коснитесь лунки, запомните, затем коснитесь той же лунки с другим наклоном")
        self.lbl_tipcheck.setWordWrap(True)
        lay.addLayout(h)
        lay.addWidget(self.lbl_tipcheck)

    def tools_dir(self):
        d = setting("toolsDir", tr.tools_dir_default())
        os.makedirs(d, exist_ok=True)
        return d

    def load_tool_library(self):
        self.library = {}
        for fn in sorted(os.listdir(self.tools_dir())):
            p = os.path.join(self.tools_dir(), fn)
            try:
                if fn.lower().endswith(".json"):
                    t = tr.ToolDef.from_dict(json.load(open(p, encoding="utf-8")))
                elif fn.lower().endswith(".aimtool") and not os.path.exists(p[:-8] + ".json"):
                    t = tr.load_aimtool(p)
                else:
                    continue
                self.library[t.name] = t
            except Exception as e:
                print("Инструмент не прочитан:", fn, e)
        names = sorted(self.library)
        for role, _ in ROLES:
            cb = self.role_cb[role]
            want = setting("tool_" + role, "")
            cb.blockSignals(True)
            cb.clear()
            cb.addItem("— не выбран —")
            cb.addItems(names)
            if want in names:
                cb.setCurrentIndex(names.index(want) + 1)
            cb.blockSignals(False)
            self.on_role_tool(role, quiet=True)

    def save_tool(self, t):
        p = os.path.join(self.tools_dir(), t.name + ".json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(t.to_dict(), f, ensure_ascii=False, indent=1)
        try:
            tr.save_aimtool(t, os.path.join(self.tools_dir(), t.name + ".aimtool"))
        except Exception:
            pass

    def on_role_tool(self, role, quiet=False):
        name = self.role_cb[role].currentText
        if name not in self.library:
            self.tracker.roles.pop(role, None)
            self.tracker.state.pop(role, None)
            return
        set_setting("tool_" + role, name)
        t = self.library[name]
        self.tracker.set_tool(role, t)
        self.state["tools"][role] = t.to_dict()
        if not quiet:
            self.set_msg(f"{dict(ROLES)[role]}: {name} ({t.n} шара" + (", кончик откалиброван" if t.has_tip() else "")
                         + ")")

    def on_tools_dir(self):
        d = qt.QFileDialog.getExistingDirectory(None, "Папка инструментов", self.tools_dir())
        if d:
            set_setting("toolsDir", d)
            self.load_tool_library()

    def on_import_tool(self):
        p = qt.QFileDialog.getOpenFileName(None, "Файл инструмента AIMOOE", "", "AimTool (*.aimtool)")
        if not p:
            return
        try:
            t = tr.load_aimtool(p)
            self.save_tool(t)
            self.load_tool_library()
            self.set_msg(f"Импортирован {t.name}: {t.n} шаров")
        except Exception as e:
            self.set_msg(f"Не прочитан: {e}", True)

    def on_learn(self):
        name = qt.QInputDialog.getText(None, "Новый инструмент", "Название (например, RFS-B4C0-334):")
        if not name:
            return
        n = qt.QInputDialog.getInt(None, "Новый инструмент", "Сколько шаров на инструменте?", 4, 3, 12)
        self.job = dict(kind="learn", name=name.strip(), n=int(n), frames=[], until=time.time() + 3.0)
        self.set_msg(f"Запоминаю «{name}» — держите неподвижно 3 секунды…")

    def finish_learn(self):
        j, self.job = self.job, None
        try:
            t, rep = tr.learn_tool(j["frames"], j["n"], j["name"])
        except Exception as e:
            self.set_msg(str(e), True)
            return
        old = self.library.get(t.name)
        if old is not None and old.has_tip() and old.n == t.n:
            self.set_msg("Внимание: старый кончик сброшен — откалибруйте зонд заново", True)
        self.save_tool(t)
        self.load_tool_library()
        warn = " Шары слишком близко — возможна путаница." if rep["min_dist"] < 20 else ""
        self.set_msg(f"Инструмент «{t.name}» сохранён: {rep['frames']} кадров, разброс {rep['spread']:.2f} мм, "
                     f"мин. расстояние между шарами {rep['min_dist']:.0f} мм.{warn}")

    def on_pivot(self):
        if self.b_pivot.isChecked():
            if "probe" not in self.tracker.roles:
                self.b_pivot.setChecked(False)
                self.set_msg("Сначала выберите инструмент для зонда", True)
                return
            self.job = dict(kind="pivot", poses=[], until=time.time() + 8.0)
            self.set_msg("Вращайте зонд в лунке…")
        else:
            self.finish_pivot()

    def finish_pivot(self):
        j, self.job = self.job, None
        self.b_pivot.setChecked(False)
        if not j or j.get("kind") != "pivot":
            return
        try:
            loc, world, rms, spread = tr.pivot_calibration(j["poses"])
        except Exception as e:
            self.set_msg(f"Калибровка не удалась: {e}", True)
            return
        ok = rms <= 0.8 and spread >= 20
        txt = (f"Кончик: ({loc[0]:.1f}; {loc[1]:.1f}; {loc[2]:.1f}) мм от центра шаров, длина {np.linalg.norm(loc):.1f} мм · "
               f"ошибка {rms:.2f} мм · размах {spread:.0f}° · кадров {len(j['poses'])}")
        if not ok:
            self.lbl_pivot.setText(txt + "<br><span style='color:#ffb454'>Не принято: нужна ошибка ≤ 0,8 мм и размах ≥ 20°. "
                                         "Повторите, вращая шире и не отрывая кончик.</span>")
            return
        name = self.tracker.roles["probe"]
        t = self.library[name]
        t.tip = loc
        self.save_tool(t)
        self.state["tools"]["probe"] = t.to_dict()
        self.state["probeCal"] = dict(rms=rms, spread=spread, at=datetime.datetime.now().isoformat(timespec="seconds"))
        self.lbl_pivot.setText(txt + " — <b>принято</b>")
        self.set_msg("Кончик зонда откалиброван")

    def on_tip_mark(self):
        p = self.tracker.tip("probe")
        if p is None:
            self.set_msg("Зонд не виден или кончик не откалиброван", True)
            return
        self.tipcheck = p
        self.set_msg("Точка запомнена — коснитесь той же лунки с другим наклоном")

    # =========================================================== 3. опорные маркеры
    def build_refs(self, lay):
        self.hint(lay, "Бедро: два пина 3,2 мм бикортикально, ~10 см выше суставной щели, переднемедиально. "
                       "Голень: два пина ~10 см ниже бугристости. Маркеры развернуть к камере. "
                       "Оба маркера одинаковые — поэтому присваиваем по очереди: закройте маркер голени рукой "
                       "и нажмите «Это бедро»; затем откройте и нажмите «Это голень».")
        h = qt.QHBoxLayout()
        self.button(h, "Это бедро", lambda: self.on_claim("femurRef"), "primary")
        self.button(h, "Это голень", lambda: self.on_claim("tibiaRef"), "primary")
        lay.addLayout(h)
        h = qt.QHBoxLayout()
        self.button(h, "Сбросить бедро", lambda: self.tracker.forget("femurRef"))
        self.button(h, "Сбросить голень", lambda: self.tracker.forget("tibiaRef"))
        lay.addLayout(h)
        self.lbl_refs = qt.QLabel("")
        self.lbl_refs.setObjectName("big")
        lay.addWidget(self.lbl_refs)
        self.hint(lay, "Если маркер надолго пропал из вида, а потом оба появились далеко от прежних мест, "
                       "модуль может перепутать их — тогда сбросьте и присвойте заново. Надёжнее — маркеры разной "
                       "геометрии.")

    def on_claim(self, role):
        if role not in self.tracker.roles:
            self.set_msg("На шаге 2 не выбран инструмент для этого маркера", True)
            return
        ok, why = self.tracker.claim(role)
        self.set_msg(("Бедро" if role == "femurRef" else "Голень") + ": " + why, not ok)

    # =========================================================== 4. центр головки
    def build_hip(self, lay):
        self.hint(lay, "Камера и таз неподвижны. Возьмите ногу за колено и медленно опишите круг "
                       "(сгибание–отведение–разгибание–приведение) с размахом 20–30°, 10–15 секунд, без толчков "
                       "в тазобедренный сустав. Педаль (Пробел) — старт/стоп.")
        self.b_hip = self.button(lay, "● Запись вращения", self.on_hip, "rec", checkable=True)
        self.lbl_hip = qt.QLabel("")
        self.lbl_hip.setWordWrap(True)
        lay.addWidget(self.lbl_hip)

    def on_hip(self):
        if self.b_hip.isChecked():
            self.job = dict(kind="hip", poses=[], until=time.time() + 25.0)
            self.set_msg("Вращайте ногу…")
        else:
            self.finish_hip()

    def finish_hip(self):
        j, self.job = self.job, None
        self.b_hip.setChecked(False)
        if not j or j.get("kind") != "hip":
            return
        try:
            h = nc.hip_center(j["poses"])
        except Exception as e:
            self.set_msg(f"Центр головки не найден: {e}", True)
            return
        dist = None
        if nc._has(self.state["femur"], "knee"):
            dist = float(np.linalg.norm(np.asarray(h["hip"]) - np.asarray(self.state["femur"]["knee"])))
        txt = (f"Ошибка {h['rms']:.1f} мм · размах {h['spread']:.0f}° · кадров {h['n']}"
               + (f" · длина бедра {dist:.0f} мм" if dist else ""))
        if not h["ok"]:
            self.lbl_hip.setText(txt + "<br><span style='color:#ffb454'>Не принято: нужна ошибка < 3 мм и размах > 15°. "
                                       "Повторите — плавнее и шире, таз не должен смещаться.</span>")
            return
        self.state["hip"] = h["hip"]
        self.state["hipQ"] = dict(rms=h["rms"], spread=h["spread"], n=h["n"])
        self.lbl_hip.setText(txt + " — <b>принято</b>")
        self.set_msg("Центр головки бедра определён")
        self.invalidate()

    # =========================================================== 5–6. точки
    def build_points(self, lay, bone):
        steps = nc.FEM_STEPS if bone == "femur" else nc.TIB_STEPS
        self.hint(lay, ("Колено согнуто 90°. " if bone == "femur" else "") +
                  "Точка: поставьте кончик и нажмите педаль (Пробел) — точка берётся, когда зонд неподвижен. "
                  "Поверхность: педаль — начать, ведите кончик по кости, педаль — закончить.")
        lw = qt.QListWidget()
        lw.setMinimumHeight(220)
        for key, title, tip, kind in steps:
            it = qt.QListWidgetItem(title)
            it.setData(qt.Qt.UserRole, key)
            lw.addItem(it)
        lw.connect("currentRowChanged(int)", lambda i, b=bone: self.on_item(b))
        lay.addWidget(lw)
        tip = qt.QLabel("")
        tip.setObjectName("hint")
        tip.setWordWrap(True)
        lay.addWidget(tip)
        h = qt.QHBoxLayout()
        bt = self.button(h, "Взять точку", lambda b=bone: self.on_pedal_points(b), "primary")
        self.button(h, "Удалить", lambda b=bone: self.on_delete_item(b))
        lay.addLayout(h)
        live = qt.QLabel("")
        live.setObjectName("big")
        lay.addWidget(live)
        setattr(self, "lw_" + bone, lw)
        setattr(self, "tip_" + bone, tip)
        setattr(self, "bt_" + bone, bt)
        setattr(self, "live_" + bone, live)
        lw.setCurrentRow(0)

    def build_femur(self, lay):
        self.build_points(lay, "femur")

    def build_tibia(self, lay):
        self.build_points(lay, "tibia")

    def items(self, bone):
        return nc.FEM_STEPS if bone == "femur" else nc.TIB_STEPS

    def cur_item(self, bone):
        lw = getattr(self, "lw_" + bone)
        i = lw.currentRow
        return self.items(bone)[i] if 0 <= i < len(self.items(bone)) else None

    def on_item(self, bone):
        it = self.cur_item(bone)
        if not it:
            return
        key, title, tip, kind = it
        getattr(self, "tip_" + bone).setText(f"<b>{title}</b><br>{tip}")
        getattr(self, "bt_" + bone).setText("Взять точку" if kind == "pt" else "● Закрашивать")
        self.stop_job()

    def refresh_items(self, bone):
        lw = getattr(self, "lw_" + bone)
        data = self.state[bone]
        for i, (key, title, tip, kind) in enumerate(self.items(bone)):
            v = data.get(key)
            if kind == "pt":
                mark = "✓ " if v is not None else "○ "
                txt = mark + title
            else:
                n = len(v) if v else 0
                txt = ("✓ " if n >= 30 else ("◐ " if n else "○ ")) + f"{title}  [{n} точ.]"
            lw.item(i).setText(txt)

    def enter_femur(self):
        self.refresh_items("femur")
        self.on_item("femur")

    def enter_tibia(self):
        self.refresh_items("tibia")
        self.on_item("tibia")

    def ref_role(self, bone):
        return "femurRef" if bone == "femur" else "tibiaRef"

    def tip_in(self, bone):
        return self.tracker.in_frame(self.tracker.tip("probe"), self.ref_role(bone))

    def on_pedal_points(self, bone):
        it = self.cur_item(bone)
        if not it:
            return
        key, title, tip, kind = it
        if self.job and self.job.get("kind") == "paint":
            self.stop_job()
            return
        if kind == "pt":
            self.job = dict(kind="capture", bone=bone, key=key, s=tr.Sampler(20, 0.6), until=time.time() + 4.0)
            self.set_msg(f"{title}: держите зонд неподвижно…")
        else:
            self.state[bone].setdefault(key, [])
            if self.state[bone][key] and qt.QMessageBox.question(
                    None, "Поверхность", f"«{title}» уже закрашена ({len(self.state[bone][key])} точ.). Добавить к ним?\n"
                                         "Нет — начать заново.", qt.QMessageBox.Yes | qt.QMessageBox.No) == qt.QMessageBox.No:
                self.state[bone][key] = []
            self.job = dict(kind="paint", bone=bone, key=key, last=None)
            getattr(self, "bt_" + bone).setText("■ Закончить")
            self.set_msg(f"{title}: ведите кончик по поверхности…")

    def on_delete_item(self, bone):
        it = self.cur_item(bone)
        if it:
            self.state[bone].pop(it[0], None)
            self.refresh_items(bone)
            self.invalidate()

    def advance(self, bone):
        lw = getattr(self, "lw_" + bone)
        data = self.state[bone]
        n = len(self.items(bone))
        for d in range(1, n + 1):
            i = (lw.currentRow + d) % n
            key, _, _, kind = self.items(bone)[i]
            if data.get(key) is None or (kind == "paint" and not data.get(key)):
                lw.setCurrentRow(i)
                return
        self.set_msg(("Бедро" if bone == "femur" else "Голень") + ": все точки собраны")

    # =========================================================== 7. ось и мягкие ткани
    def build_kin(self, lay):
        self.hint(lay, "1) Полностью разогните ногу, держите неподвижно и нажмите «Снять разгибание» — по этой позе "
                       "голень переносится в систему бедра для плана. 2) «Запись движения»: при 0°, 30°, 60°, 90° "
                       "приложите вальгусную нагрузку (раскрывает медиальный отдел) и варусную (латеральный), "
                       "затем проведите ногу по всей амплитуде.")
        self.lbl_kin = qt.QLabel("—")
        self.lbl_kin.setObjectName("big")
        lay.addWidget(self.lbl_kin)
        h = qt.QHBoxLayout()
        self.button(h, "Снять разгибание", self.on_ext, "primary")
        self.b_rom = self.button(h, "● Запись движения", self.on_rom, "rec", checkable=True)
        self.button(h, "Очистить", self.on_clear_kin)
        lay.addLayout(h)
        self.tbl_kin = qt.QTableWidget(len(nc.FLEX_BINS), 5)
        self.tbl_kin.setHorizontalHeaderLabels(["Сгибание", "Макс. варус", "Макс. вальгус", "Промежуток М", "Промежуток Л"])
        self.tbl_kin.verticalHeader().setVisible(False)
        self.tbl_kin.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        self.tbl_kin.setMinimumHeight(190)
        lay.addWidget(self.tbl_kin)
        self.hint(lay, "Промежуток — расстояние между будущей поверхностью бедренного компонента и срезом голени минус "
                       "платформа и вкладыш по текущему плану: > 0 — отдел свободен на столько мм, < 0 — туго. "
                       "Берётся максимум при нагрузке. Цель — одинаково в разгибании и сгибании, 0…2 мм.")

    def enter_kin(self):
        self.ensure_plan(quiet=True)
        self.update_kin_table()

    def rel_pose(self):
        Mf, Mt = self.tracker.pose("femurRef"), self.tracker.pose("tibiaRef")
        if Mf is None or Mt is None:
            return None
        return tr.inv_pose(Mf) @ Mt

    def on_ext(self):
        self.job = dict(kind="ext", poses=[], until=time.time() + 3.0)
        self.set_msg("Разгибание: держите ногу неподвижно…")

    def on_rom(self):
        if self.b_rom.isChecked():
            if not self.can_kin():
                self.b_rom.setChecked(False)
                return
            self.job = dict(kind="rom", last=None)
            self.set_msg("Запись движения…")
        else:
            self.stop_job()

    def on_clear_kin(self):
        self.state["kin"] = []
        self.update_kin_table()

    def can_kin(self):
        miss = [k for k in ("knee", "medEpi", "latEpi") if not nc._has(self.state["femur"], k)]
        miss += [k for k in ("medMal", "latMal", "plateau") if not nc._has(self.state["tibia"], k)]
        if self.state.get("hip") is None:
            miss.append("центр головки")
        if miss:
            self.set_msg("Для углов не хватает: " + ", ".join(miss), True)
            return False
        return True

    def kin_sample(self, Mft):
        if self.axes is None:
            self.axes = nc.bone_axes(self.state)
        k = nc.kinematics_rel(self.state, Mft, self.axes)
        s = dict(flex=k["flex"], varus=k["varus"], rot=k["rot"], M=np.round(Mft, 4).tolist())
        if self.res is not None:
            g = nc.gaps_rel(self.res, self.dd, self.gapm, Mft)
            s["gapM"], s["gapL"] = g["M"], g["L"]
        return s

    def regap(self):
        if self.res is None:
            return
        for s in self.state["kin"]:
            g = nc.gaps_rel(self.res, self.dd, self.gapm, np.asarray(s["M"]))
            s["gapM"], s["gapL"] = g["M"], g["L"]

    def update_kin_table(self):
        rows = nc.gap_table(self.state["kin"])
        for i, r in enumerate(rows):
            vals = [r["title"], f1(r.get("varMax"), "°") if r["n"] else "—", f1(r.get("valMax"), "°") if r["n"] else "—",
                    f1(r.get("gapM"), " мм") if r["n"] else "—", f1(r.get("gapL"), " мм") if r["n"] else "—"]
            for j, v in enumerate(vals):
                self.tbl_kin.setItem(i, j, qt.QTableWidgetItem(v))

    # =========================================================== 8. план
    def build_plan(self, lay):
        self.hint(lay, "План считается теми же правилами, что и в модуле планирования по КТ (measured resection, "
                       "AIMOOE): резекция бедра от самого выступающего мыщелка, голени — от более высокого плато.")
        h = qt.QHBoxLayout()
        self.button(h, "Авто: функциональное (±3°)", lambda: self.on_auto("FA"), "primary")
        self.button(h, "Авто: механическое (0°)", lambda: self.on_auto("MA"))
        lay.addLayout(h)
        self.spins = {}
        g = qt.QGridLayout()
        defs = [("fem", "vv", "Бедро: варус(+)/вальгус(−), °", -6, 6, 0.5), ("fem", "flex", "Бедро: сгибание, °", -3, 10, 0.5),
                ("fem", "rot", "Бедро: ротация наружу(+), °", -6, 10, 0.5), ("fem", "D", "Бедро: дистальная резекция, мм", 0, 16, 0.5),
                ("fem", "P", "Бедро: задняя резекция, мм", 0, 16, 0.5), ("fem", "ml", "Бедро: сдвиг латерально(+), мм", -6, 6, 0.5),
                ("tib", "vv", "Голень: варус(+)/вальгус(−), °", -6, 6, 0.5), ("tib", "slope", "Голень: задний наклон, °", 0, 10, 0.5),
                ("tib", "rot", "Голень: ротация, °", -15, 15, 0.5), ("tib", "R", "Голень: резекция от высокого плато, мм", 0, 18, 0.5),
                ("tib", "ml", "Голень: сдвиг латерально(+), мм", -6, 6, 0.5), ("tib", "ap", "Голень: сдвиг вперёд(+), мм", -6, 6, 0.5)]
        for i, (b, k, title, lo, hi, st) in enumerate(defs):
            s = qt.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setSingleStep(st)
            s.setDecimals(1)
            s.connect("valueChanged(double)", lambda v, b=b, k=k: self.on_spin(b, k, v))
            g.addWidget(qt.QLabel(title), i, 0)
            g.addWidget(s, i, 1)
            self.spins[(b, k)] = s
        r = len(defs)
        self.cb_fsize, self.cb_tsize, self.cb_ins, self.cb_rotref = qt.QComboBox(), qt.QComboBox(), qt.QComboBox(), qt.QComboBox()
        self.cb_fsize.addItems([core.size_name("fem", i) for i in range(len(core.FEM_SIZES))])
        self.cb_tsize.addItems([core.size_name("tib", i) for i in range(len(core.TIB_SIZES))])
        self.cb_ins.addItems([f"{x} мм" for x in core.INSERTS])
        self.cb_rotref.addItems(["TEA", "PCA"])
        for j, (lab, cb, cbk) in enumerate([("Размер бедра", self.cb_fsize, ("fem", "size")),
                                             ("Размер голени", self.cb_tsize, ("tib", "size")),
                                             ("Вкладыш", self.cb_ins, ("tib", "ins")),
                                             ("Ротация бедра от", self.cb_rotref, ("fem", "rotRef"))]):
            cb.connect("currentIndexChanged(int)", lambda i, kk=cbk: self.on_combo(kk, i))
            g.addWidget(qt.QLabel(lab), r + j, 0)
            g.addWidget(cb, r + j, 1)
        lay.addLayout(g)
        self.lbl_plan = qt.QLabel("")
        self.lbl_plan.setWordWrap(True)
        self.lbl_plan.setTextFormat(qt.Qt.RichText)
        lay.addWidget(self.lbl_plan)

    def enter_plan(self):
        if self.ensure_plan() and self.res is not None:
            self.show_plan_text()

    def invalidate(self):
        self.res = None
        self.axes = None
        self.dirty = True

    def ensure_plan(self, quiet=False):
        miss = nc.missing(self.state)
        if miss:
            if not quiet:
                self.lbl_plan.setText("<span style='color:#ffb454'>Не хватает: " + ", ".join(miss) + "</span>")
            return False
        if self.res is None:
            self.recompute()
        return self.res is not None

    def recompute(self):
        try:
            res, d = nc.compute(core, self.state, self.plan)
        except Exception as e:
            self.res = None
            self.lbl_plan.setText(f"<span style='color:#ffb454'>Ошибка расчёта: {e}</span>")
            return
        self.res, self.dd = res, d
        if res is None:
            self.lbl_plan.setText("<span style='color:#ffb454'>План не рассчитан — проверьте поверхности мыщелков и плато</span>")
            return
        self.gapm = nc.gap_model(res, d)
        self.axes = nc.bone_axes(self.state)
        self.regap()
        self.sync_spins()
        self.show_plan_text()
        self.draw_plan()
        self.update_kin_table()

    def sync_spins(self):
        self._spin_lock = True
        for (b, k), s in self.spins.items():
            s.setValue(float(self.plan[b].get(k, 0.0) or 0.0))
        self.cb_fsize.setCurrentIndex(int(self.plan["fem"]["size"] or 0))
        self.cb_tsize.setCurrentIndex(int(self.plan["tib"]["size"] or 0))
        self.cb_ins.setCurrentIndex(int(self.plan["tib"]["ins"] or 0))
        self.cb_rotref.setCurrentIndex(1 if self.plan["fem"].get("rotRef") == "PCA" else 0)
        self._spin_lock = False

    def on_spin(self, b, k, v):
        if self._spin_lock:
            return
        self.plan[b][k] = float(v)
        if self.ensure_plan(quiet=True):
            self.recompute()

    def on_combo(self, kk, i):
        if self._spin_lock:
            return
        b, k = kk
        self.plan[b][k] = ("TEA", "PCA")[i] if k == "rotRef" else int(i)
        if self.ensure_plan(quiet=True):
            self.recompute()

    def on_auto(self, mode):
        if nc.missing(self.state):
            self.ensure_plan()
            return
        try:
            p, res, log = nc.auto(core, self.state, self.plan, mode)
        except Exception as e:
            self.set_msg(f"Автоплан не удался: {e}", True)
            return
        self.plan = p
        self.recompute()
        self.set_msg(" · ".join(log))

    def gap_summary(self):
        rows = {r["angle"]: r for r in nc.gap_table(self.state["kin"])}
        e, f = rows.get(0, {}), rows.get(90, {})
        return e, f

    def show_plan_text(self):
        res = self.res
        fe, te, s = res["fem"], res["tib"], res["sum"]
        e, f = self.gap_summary()
        pre = res["pre"]

        def tr_(a, b):
            return f"<tr><td>{a}</td><td><b>{b}</b></td></tr>"
        rows = [
            tr_("Бедро: размер", core.size_name("fem", fe["size"]) + f" (кость AP {f1(fe['boneAP'], ' мм')})"),
            tr_("Дистально М / Л", f"{f1(fe['depth']['dM'])} / {f1(fe['depth']['dL'])} мм"),
            tr_("Сзади М / Л", f"{f1(fe['depth']['pM'])} / {f1(fe['depth']['pL'])} мм"),
            tr_("Ротация к TEA / PCA", f"{f1(fe['rotTEA'], '°')} / {f1(fe['rotPCA'], '°')}"),
            tr_("Передний кортекс", "—" if fe["notch"] != fe["notch"] else
                (f"пропил {fe['notch']:.1f} мм" if fe["notch"] > 0 else f"запас {-fe['notch']:.1f} мм")),
            tr_("Голень: размер", core.size_name("tib", te["size"]) + f" · вкладыш {te['ins']} мм"
                + ("" if res["nav"]["rimSizing"] else " (без контура плато — размер не проверен)")),
            tr_("Плато М / Л", f"{f1(te['depth']['M'])} / {f1(te['depth']['L'])} мм"),
            tr_("HKA до → после", f"{f1(pre.get('HKA'), '°')} → {f1(res['postHKA'], '°')}"),
            tr_("mLDFA / MPTA", f"{f1(pre.get('mLDFA'), '°')} / {f1(pre.get('MPTA'), '°')}"),
            tr_("Резецируемая кость, разгибание М / Л", f"{f1(s['extM'])} / {f1(s['extL'])} мм (имплант {f1(s['implExt'])})"),
            tr_("Резецируемая кость, сгибание М / Л", f"{f1(s['flexM'])} / {f1(s['flexL'])} мм (имплант {f1(s['implFlex'])})"),
            tr_("Промежуток 0°, нагрузка М / Л", f"{f1(e.get('gapM'))} / {f1(e.get('gapL'))} мм"),
            tr_("Промежуток 90°, нагрузка М / Л", f"{f1(f.get('gapM'))} / {f1(f.get('gapL'))} мм"),
        ]
        warn = res["warnings"][:]
        if e.get("gapM") is not None and f.get("gapM") is not None:
            for c, nm in (("M", "медиально"), ("L", "латерально")):
                a, b = e.get("gap" + c), f.get("gap" + c)
                if a is not None and b is not None and abs(a - b) > 2:
                    warn.append(f"По нагрузочным пробам {nm}: разгибание {a:.1f}, сгибание {b:.1f} мм — разница {abs(a - b):.1f} мм")
        w = "".join(f"<li>{x}</li>" for x in warn) or "<li>нет</li>"
        self.lbl_plan.setText(f"<table cellspacing=4>{''.join(rows)}</table><b>Предупреждения</b><ul>{w}</ul>")

    # =========================================================== 9. проверка резов
    def build_cuts(self, lay):
        self.hint(lay, "Кончик к плоскости: поставьте зонд на поверхность направителя или кости — число показывает, "
                       "на сколько мм кончик выше (+, в удаляемой кости) или ниже (−) плановой плоскости. "
                       "Проверка готового реза: «Собрать точки» и проведите кончиком по всей поверхности реза "
                       "(не меньше 3 точек, лучше 30+), затем «Оценить».")
        self.cb_cut = qt.QComboBox()
        for k, t in CUTS:
            self.cb_cut.addItem(t, k)
        self.cb_cut.connect("currentIndexChanged(int)", lambda i: self.draw_plan())
        lay.addWidget(self.cb_cut)
        self.lbl_cut = qt.QLabel("—")
        self.lbl_cut.setObjectName("big")
        lay.addWidget(self.lbl_cut)
        h = qt.QHBoxLayout()
        self.b_cutpts = self.button(h, "● Собрать точки", self.on_cut_points, "rec", checkable=True)
        self.button(h, "Оценить рез", self.on_cut_eval, "primary")
        lay.addLayout(h)
        self.tbl_cuts = qt.QTableWidget(0, 6)
        self.tbl_cuts.setHorizontalHeaderLabels(["Рез", "Глубина", "Угол 1", "Угол 2", "Плоскостность", "Точек"])
        self.tbl_cuts.verticalHeader().setVisible(False)
        self.tbl_cuts.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        self.tbl_cuts.setMinimumHeight(160)
        lay.addWidget(self.tbl_cuts)
        self.hint(lay, "Глубина: + — срезано больше плана. Угол 1: для дистального и голени — варус(+)/вальгус, "
                       "для переднего/заднего — ротация; угол 2 — сгибание/наклон.")

    def enter_cuts(self):
        self.ensure_plan(quiet=True)
        self.fill_cut_table()

    def cut_key(self):
        return self.cb_cut.itemData(self.cb_cut.currentIndex)

    def on_cut_points(self):
        if self.b_cutpts.isChecked():
            if self.res is None and not self.ensure_plan(quiet=True):
                self.b_cutpts.setChecked(False)
                self.set_msg("Нет плана", True)
                return
            k = self.cut_key()
            self.cut_pts[k] = []
            self.job = dict(kind="cutpaint", cut=k, bone="femur" if k.startswith("femur") else "tibia", last=None)
        else:
            self.stop_job()

    def on_cut_eval(self):
        k = self.cut_key()
        P = self.cut_pts.get(k) or []
        if len(P) < 3 or self.res is None:
            self.set_msg("Нужно минимум 3 точки и рассчитанный план", True)
            return
        try:
            r = nc.check_cut(self.res, self.dd, k, P)
        except Exception as e:
            self.set_msg(str(e), True)
            return
        r["at"] = datetime.datetime.now().isoformat(timespec="seconds")
        r["points"] = np.round(np.asarray(P), 2).tolist()
        self.state["checks"] = [c for c in self.state["checks"] if c["name"] != k] + [r]
        self.fill_cut_table()
        self.set_msg(f"{dict(CUTS)[k]}: глубина {r['depth']:+.1f} мм, {r['dev_names'][0]} {r['dev1']:+.1f}°, "
                     f"{r['dev_names'][1]} {r['dev2']:+.1f}°, неровность {r['flat']:.1f} мм")

    def fill_cut_table(self):
        ch = self.state["checks"]
        self.tbl_cuts.setRowCount(len(ch))
        for i, r in enumerate(ch):
            vals = [dict(CUTS).get(r["name"], r["name"]), f"{r['depth']:+.1f} мм", f"{r['dev1']:+.1f}°",
                    f"{r['dev2']:+.1f}°", f"{r['flat']:.1f} мм", str(r["n"])]
            for j, v in enumerate(vals):
                self.tbl_cuts.setItem(i, j, qt.QTableWidgetItem(v))

    # =========================================================== 10. отчёт и сеанс
    def build_report(self, lay):
        self.hint(lay, "Сеанс (все точки, позы, проверки) сохраняется в папку пациента и открывается снова. "
                       "План — в том же формате JSON, что и модуль планирования (плоскости резов в системе "
                       "виртуальной RAS бедра).")
        h = qt.QHBoxLayout()
        self.button(h, "Сохранить сеанс", self.on_save_session, "primary")
        self.button(h, "Открыть сеанс…", self.on_open_session)
        lay.addLayout(h)
        h = qt.QHBoxLayout()
        self.button(h, "Сохранить план (JSON + PDF)", self.on_export)
        self.button(h, "Открыть папку", lambda: qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(self.ensure_session_dir())))
        lay.addLayout(h)
        self.lbl_report = qt.QLabel("")
        self.lbl_report.setWordWrap(True)
        lay.addWidget(self.lbl_report)

    def session_root(self):
        d = setting("sessions", os.path.join(os.path.expanduser("~"), "Documents", "KoboTKA", "Навигация"))
        os.makedirs(d, exist_ok=True)
        return d

    def ensure_session_dir(self):
        if not self.session_dir:
            pid = (self.ed_id.text or self.ed_name.text or "пациент").strip().replace(" ", "_")
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            self.session_dir = os.path.join(self.session_root(), f"NAV_{pid}_{self.state['side']}_{stamp}")
        os.makedirs(self.session_dir, exist_ok=True)
        return self.session_dir

    def session_payload(self):
        return jsonable(dict(format="kobot-tka-nav-session", version=1,
                             saved_at=datetime.datetime.now().isoformat(timespec="seconds"),
                             patient=dict(name=self.ed_name.text, id=self.ed_id.text),
                             surgeon=self.ed_surgeon.text, state=self.state,
                             plan={k: v for k, v in self.plan.items()}))

    def on_save_session(self):
        d = self.ensure_session_dir()
        p = os.path.join(d, "сеанс.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.session_payload(), f, ensure_ascii=False, indent=1)
        self.lbl_report.setText("Сеанс сохранён: " + p)

    def on_open_session(self):
        p = qt.QFileDialog.getOpenFileName(None, "Сеанс навигации", self.session_root(), "Сеанс (*.json)")
        if not p:
            return
        try:
            s = json.load(open(p, encoding="utf-8"))
            self.state = nc.new_state()
            self.state.update(s["state"])
            self.plan = s.get("plan") or core.default_plan()
            self.ed_name.setText(s.get("patient", {}).get("name", ""))
            self.ed_id.setText(s.get("patient", {}).get("id", ""))
            self.ed_surgeon.setText(s.get("surgeon", ""))
            self.cb_side.setCurrentIndex(0 if self.state["side"] == "L" else 1)
            for role, td in self.state.get("tools", {}).items():
                t = tr.ToolDef.from_dict(td)
                self.tracker.set_tool(role, t)
            self.session_dir = os.path.dirname(p)
            self.invalidate()
            self.ensure_plan(quiet=True)
            self.lbl_report.setText("Открыт сеанс " + p + " — опорные маркеры нужно присвоить заново (шаг 3)")
        except Exception as e:
            self.set_msg(f"Сеанс не открыт: {e}", True)

    def on_export(self):
        if not self.ensure_plan():
            self.set_msg("План не рассчитан", True)
            return
        d = self.ensure_session_dir()
        dd = self.dd
        reg = {}
        pat = dict(name=self.ed_name.text, id=self.ed_id.text)
        out = core.plan_json(self.plan, self.res, dd["fem"], dd["tib"], reg, self.state["side"], pat,
                             dict(source="навигация без КТ"))
        out["coordinate_system"] = "виртуальная LPS бедренного маркера (RAS→LPS), мм"
        out["navigation"] = jsonable(dict(
            virtual_ras_from_femur_ref=dd["W"], tibia_ref_to_ras_extension=dd["Wt"],
            hip=self.state.get("hipQ"), probe=self.state.get("probeCal"),
            gaps=nc.gap_table(self.state["kin"]), cut_checks=self.state["checks"]))
        out["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        out["hash"] = core.plan_hash(out)
        pj = os.path.join(d, "план_навигация.json")
        with open(pj, "w", encoding="utf-8") as f:
            json.dump(jsonable(out), f, ensure_ascii=False, indent=1)
        txt = "Сохранено: " + pj
        try:
            from TKAPlannerLib import report
            imgs = report.capture_views(["1"], d)
            pdf = os.path.join(d, "план_навигация.pdf")
            report.write_pdf(pdf, self.res, self.plan, self.state["side"], pat, self.ed_surgeon.text,
                             out["hash"], "", imgs)
            txt += "<br>" + pdf
        except Exception as e:
            txt += f"<br>PDF не создан: {e}"
        self.on_save_session()
        self.lbl_report.setText(txt)

    # =========================================================== педаль и цикл
    def on_pedal(self):
        if self.step in ("femur", "tibia"):
            self.on_pedal_points(self.step)
        elif self.step == "tools":
            self.b_pivot.setChecked(not self.b_pivot.isChecked())
            self.on_pivot()
        elif self.step == "hip":
            self.b_hip.setChecked(not self.b_hip.isChecked())
            self.on_hip()
        elif self.step == "kin":
            self.b_rom.setChecked(not self.b_rom.isChecked())
            self.on_rom()
        elif self.step == "cuts":
            self.b_cutpts.setChecked(not self.b_cutpts.isChecked())
            self.on_cut_points()

    def stop_job(self):
        j, self.job = self.job, None
        if not j:
            return
        k = j["kind"]
        if k == "paint":
            b = j["bone"]
            getattr(self, "bt_" + b).setText("● Закрашивать")
            n = len(self.state[b].get(j["key"]) or [])
            self.set_msg(f"Закраска остановлена: {n} точ.")
            self.refresh_items(b)
            self.invalidate()
            self.dirty = True
            if n >= 30:
                self.advance(b)
        elif k == "pivot":
            self.job = j
            self.finish_pivot()
        elif k == "hip":
            self.job = j
            self.finish_hip()
        elif k == "rom":
            self.b_rom.setChecked(False)
            self.set_msg(f"Записано поз: {len(self.state['kin'])}")
        elif k == "cutpaint":
            self.b_cutpts.setChecked(False)
            self.set_msg(f"Точек на резе: {len(self.cut_pts.get(j['cut'], []))}")

    def markers(self):
        if self.link is None or not self.link.alive():
            return np.zeros((0, 3))
        f = self.link.frame
        return np.asarray(f.get("m", []), float).reshape(-1, 3)

    def tick(self):
        if self.link is None:
            return
        try:
            self._tick()
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status.setText(f"Ошибка цикла: {e}")

    def _tick(self):
        fr = self.link.poll()
        if fr is not None:
            M = np.asarray(fr.get("m", []), float).reshape(-1, 3)
            self.tracker.update(M)
            try:
                self.on_frame(fr, M)
            except Exception as e:
                self.set_msg(f"Ошибка обработки кадра: {e}", True)
                import traceback
                traceback.print_exc()
                self.job = None
        now = time.time()
        if now - self._last_draw > 0.05:
            self._last_draw = now
            self.update_status()
            self.draw_live()

    def on_frame(self, fr, M):
        j = self.job
        if j is None:
            return
        k = j["kind"]
        now = time.time()
        if k == "learn":
            j["frames"].append(M)
            if now > j["until"]:
                self.finish_learn()
        elif k == "pivot":
            P = self.tracker.pose("probe", 0.05)
            if P is not None:
                j["poses"].append(P)
            if now > j["until"]:
                self.stop_job()
        elif k == "hip":
            P = self.tracker.pose("femurRef", 0.05)
            if P is not None:
                j["poses"].append(P)
            if len(j["poses"]) % 30 == 0 and len(j["poses"]) >= 30:
                try:
                    _, _, rms, spread = tr.pivot_calibration(j["poses"][-600:])
                    self.lbl_hip.setText(f"Идёт запись: кадров {len(j['poses'])}, размах {spread:.0f}°, ошибка {rms:.1f} мм")
                except Exception:
                    pass
            if now > j["until"]:
                self.stop_job()
        elif k == "capture":
            p = self.tip_in(j["bone"])
            if p is not None:
                j["s"].add(p)
                if j["s"].still():
                    self.state[j["bone"]][j["key"]] = j["s"].mean().tolist()
                    self.job = None
                    self.refresh_items(j["bone"])
                    self.set_msg("Точка взята")
                    self.invalidate()
                    self.advance(j["bone"])
                    return
            if now > j["until"]:
                self.job = None
                self.set_msg("Точка не взята: зонд или опорный маркер не виден, либо зонд двигался", True)
        elif k in ("paint", "cutpaint"):
            p = self.tip_in(j["bone"])
            if p is None:
                return
            if j["last"] is None or np.linalg.norm(p - j["last"]) >= PAINT_STEP:
                j["last"] = p
                if k == "paint":
                    self.state[j["bone"]].setdefault(j["key"], []).append(np.round(p, 3).tolist())
                    if len(self.state[j["bone"]][j["key"]]) % 10 == 0:
                        self.refresh_items(j["bone"])
                else:
                    self.cut_pts.setdefault(j["cut"], []).append(np.round(p, 3).tolist())
                self.dirty = True
        elif k == "ext":
            Mft = self.rel_pose()
            if Mft is not None:
                j["poses"].append(Mft)
            if len(j["poses"]) >= 30:
                T = np.array([P[:3, 3] for P in j["poses"][-30:]])
                if np.linalg.norm(T[:15].mean(0) - T[15:].mean(0)) < 0.8 and \
                        np.max(np.linalg.norm(T - T.mean(0), axis=1)) < 4.0:
                    self.state["ext"] = nc.mean_pose(j["poses"][-30:]).tolist()
                    self.job = None
                    self.invalidate()
                    extra = ""
                    if self.can_kin():
                        kk = nc.kinematics_rel(self.state, np.asarray(self.state["ext"]))
                        extra = f": сгибание {kk['flex']:.1f}°, {('варус' if kk['varus'] > 0 else 'вальгус')} {abs(kk['varus']):.1f}°"
                    self.set_msg("Поза разгибания снята" + extra)
                    return
            if now > j["until"]:
                self.job = None
                self.set_msg("Разгибание не снято: оба маркера должны быть видны, нога неподвижна", True)
        elif k == "rom":
            Mft = self.rel_pose()
            if Mft is None:
                return
            if j["last"] is None or np.linalg.norm(Mft[:3, 3] - j["last"][:3, 3]) > 0.7 or \
                    np.degrees(np.arccos(np.clip((np.trace(Mft[:3, :3] @ j["last"][:3, :3].T) - 1) / 2, -1, 1))) > 0.5:
                j["last"] = Mft
                self.state["kin"].append(self.kin_sample(Mft))
                if len(self.state["kin"]) % 15 == 0:
                    self.update_kin_table()

    # =========================================================== статус и отрисовка
    def update_status(self):
        L = self.link
        if L is None or not L.alive(1.0):
            err = (L.last_error if L else "") or ""
            self.status.setText("Камера: нет данных" + (f" — {err}" if err else "") +
                                (" (мост запущен)" if L and L.running() else ""))
            return
        f = L.frame
        st = f.get("st", {})
        n = f.get("n", 0)
        parts = [f"{'ЗАПИСЬ ▶ ' if L.replay else ''}Камера {L.fps:.0f} Гц · шаров {n}"]
        if st:
            parts.append(f"CPU {st.get('tcpu', 0):.0f}°")
        if f.get("bg") not in (0, None):
            parts.append("⚠ засветка фона")
        if f.get("edge", 0) >= 1:
            parts.append("⚠ край поля зрения")
        roles = []
        for role, title in ROLES:
            if role not in self.tracker.roles:
                continue
            s = self.tracker.state.get(role, {})
            vis = self.tracker.visible(role)
            short = {"probe": "Зонд", "femurRef": "Бедро", "tibiaRef": "Голень"}[role]
            roles.append(f"{short} {'✓' if vis else '✗'}" + (f" {s.get('rms', 0):.2f}" if vis else ""))
        free = len(self.tracker.unassigned)
        txt = " · ".join(parts) + "\n" + "   ".join(roles) + (f"   неприсвоенных маркеров: {free}" if free else "")
        self.status.setText(txt)
        if L.device and not self.lbl_dev.text:
            dv = L.device
            self.lbl_dev.setText(f"Прибор: {dv.get('model', '')} {dv.get('hardware', '')} · прошивка "
                                 f"{dv.get('firmware', '—')} · API {dv.get('api', '')}")
        # подписи шагов
        if self.step == "refs":
            fv, tv = self.tracker.visible("femurRef"), self.tracker.visible("tibiaRef")
            self.lbl_refs.setText(f"Бедро: {'виден' if fv else 'не виден'}   ·   Голень: {'виден' if tv else 'не виден'}")
        elif self.step in ("femur", "tibia"):
            b = self.step
            ok_p, ok_r = self.tracker.visible("probe"), self.tracker.visible(self.ref_role(b))
            txt = ("Зонд ✓" if ok_p else "Зонд ✗") + "   " + ("Маркер ✓" if ok_r else "Маркер ✗")
            if self.job and self.job.get("kind") == "paint":
                txt += f"   ● закраска: {len(self.state[b].get(self.job['key']) or [])} точ."
            getattr(self, "live_" + b).setText(txt)
        elif self.step == "kin":
            Mft = self.rel_pose()
            if Mft is not None and self.can_kin_quiet():
                if self.axes is None:
                    self.axes = nc.bone_axes(self.state)
                k = nc.kinematics_rel(self.state, Mft, self.axes)
                vv = "варус" if k["varus"] > 0 else "вальгус"
                txt = f"Сгибание {k['flex']:.0f}°   {vv} {abs(k['varus']):.1f}°"
                if self.res is not None:
                    g = nc.gaps_rel(self.res, self.dd, self.gapm, Mft)
                    txt += f"\nПромежуток М {f1(g['M'])}  Л {f1(g['L'])} мм"
                self.lbl_kin.setText(txt)
            else:
                self.lbl_kin.setText("Оба маркера должны быть видны")
        elif self.step == "tools" and self.tipcheck is not None:
            p = self.tracker.tip("probe")
            if p is not None:
                self.lbl_tipcheck.setText(f"Расстояние до запомненной точки: {np.linalg.norm(p - self.tipcheck):.2f} мм "
                                          "(норма ≤ 0,5 мм)")
        elif self.step == "cuts" and self.res is not None:
            k = self.cut_key()
            bone = "femur" if k.startswith("femur") else "tibia"
            p = self.tip_in(bone)
            if p is not None:
                d = nc.tip_to_plane(self.res, self.dd, k, p)
                self.lbl_cut.setText(f"Кончик до плоскости: {d:+.1f} мм")
            else:
                self.lbl_cut.setText("Зонд или маркер кости не виден")
            if self.job and self.job.get("kind") == "cutpaint":
                self.lbl_cut.setText(self.lbl_cut.text + f"   ● точек {len(self.cut_pts.get(k, []))}")
        elif self.step == "hip" and self.job and self.job.get("kind") == "hip" and len(self.job["poses"]) < 30:
            self.lbl_hip.setText(f"Идёт запись: кадров {len(self.job['poses'])}")

    def can_kin_quiet(self):
        f, t = self.state["femur"], self.state["tibia"]
        return (self.state.get("hip") is not None and all(nc._has(f, k) for k in ("knee", "medEpi", "latEpi"))
                and all(nc._has(t, k) for k in ("medMal", "latMal", "plateau")))

    def view_W(self):
        """Система бедренного маркера → вид (виртуальная RAS, когда хватает точек)."""
        f = self.state["femur"]
        if self.state.get("hip") is not None and all(nc._has(f, k) for k in ("knee", "postM", "postL", "medEpi", "latEpi")):
            try:
                return nc.virtual_ras(self.state)
            except Exception:
                pass
        return np.eye(4)

    def draw_live(self):
        W = self.view_W()
        viz.set_transform("Бедро_вид", W)
        Mft = self.rel_pose()
        if Mft is not None:
            self.mft_last = Mft
        elif self.mft_last is None and self.state.get("ext") is not None:
            self.mft_last = np.asarray(self.state["ext"])
        viz.set_transform("Голень_вид", W @ (self.mft_last if self.mft_last is not None else np.eye(4)))
        if self.res is not None:
            viz.set_transform("Голень_план", W @ (self.mft_last if self.mft_last is not None else np.asarray(self.state["ext"]))
                              @ tr.inv_pose(self.dd["Wt"]))
        # зонд
        tip = self.tracker.tip("probe")
        Mf = self.tracker.pose("femurRef")
        Mt = self.tracker.pose("tibiaRef")
        to_view = None
        if Mf is not None:
            to_view = W @ tr.inv_pose(Mf)
        elif Mt is not None and self.mft_last is not None:
            to_view = W @ self.mft_last @ tr.inv_pose(Mt)
        if tip is not None and to_view is not None:
            Mp = self.tracker.pose("probe")
            a = tr.apply(to_view, tip)
            b = tr.apply(to_view, Mp[:3, 3])
            viz.sphere("Зонд_кончик", a, 1.5, COL["probe"])
            viz.line("Зонд", a, a + (b - a) / (np.linalg.norm(b - a) + 1e-9) * 60, COL["probe"], 0.8)
            viz.set_visible("Зонд_кончик", True)
            viz.set_visible("Зонд", True)
        else:
            viz.set_visible("Зонд_кончик", False)
            viz.set_visible("Зонд", False)
        if self.step in ("camera", "tools"):
            M = self.markers()
            if len(M):
                viz.points_model("Шары_камеры", M, COL["balls"], 3.0)
                viz.set_visible("Шары_камеры", True)
        else:
            viz.set_visible("Шары_камеры", False)
        if self.dirty:
            self.dirty = False
            self.draw_points()

    def draw_points(self):
        f, t = self.state["femur"], self.state["tibia"]
        titles = {k: tt for k, tt, _, _ in nc.FEM_STEPS + nc.TIB_STEPS}
        items = [(titles.get(k, k), p) for k, p in f.items() if p is not None and np.asarray(p).ndim == 1]
        if self.state.get("hip") is not None:
            items.append(("Центр головки", self.state["hip"]))
            viz.sphere("Головка", self.state["hip"], 22, COL["hip"], 0.25, "Бедро_вид")
        viz.landmarks("Бедро_точки", items, COL["femur"], "Бедро_вид")
        viz.landmarks("Голень_точки", [(titles.get(k, k), p) for k, p in t.items()
                                         if p is not None and np.asarray(p).ndim == 1], COL["tibia"], "Голень_вид")
        for bone, steps, tname in (("femur", nc.FEM_STEPS, "Бедро_вид"), ("tibia", nc.TIB_STEPS, "Голень_вид")):
            for key, title, _, kind in steps:
                if kind != "paint":
                    continue
                P = self.state[bone].get(key)
                if P:
                    viz.points_model(f"{bone}_{key}", P, COL[bone], 0.9, tname)
                else:
                    viz.remove(f"{bone}_{key}")
        if self.state.get("hip") is not None and nc._has(f, "knee"):
            viz.line("Ось_бедра", self.state["hip"], f["knee"], COL["axis"], 0.7, "Бедро_вид")
        if all(nc._has(t, k) for k in ("medMal", "latMal", "plateau")):
            mM, mL = np.asarray(t["medMal"]), np.asarray(t["latMal"])
            viz.line("Ось_голени", mM + nc.ANKLE_MEDIAL_FRACTION * (mL - mM), t["plateau"], COL["axis"], 0.7, "Голень_вид")
        for k in self.cut_pts:
            P = self.cut_pts[k]
            if P:
                viz.points_model("Рез_точки_" + k, P, (1, 1, 1), 0.7,
                                 "Бедро_вид" if k.startswith("femur") else "Голень_вид")

    def draw_plan(self):
        if self.res is None:
            return
        try:
            comp = core.component_meshes(self.res)
            viz.mesh("Имплант_бедро", *comp["femoral"], COL["metal"], 0.85)
            viz.mesh("Имплант_платформа", *comp["tray"], COL["metal"], 0.85, "Голень_план")
            viz.mesh("Имплант_вкладыш", *comp["insert"], COL["insert"], 0.85, "Голень_план")
        except Exception as e:
            print("Импланты не построены:", e)
        sel = self.cut_key() if hasattr(self, "cb_cut") else None
        for c in core.cut_planes(self.res):
            fem = c["bone"] == "femur"
            col = COL["cutF"] if fem else COL["cutT"]
            op = 0.55 if c["name"] == sel else 0.15
            hint = self.res["fem"]["mi"] if fem else self.res["tib"]["mt"]
            viz.plane_patch("Плоскость_" + c["name"], c["point"], c["normal"], (80, 50), col, op,
                            None if fem else "Голень_план", hint)


class TKANavigatorTest(object):
    pass
