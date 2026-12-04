# -*- coding: utf-8 -*-
"""
Кобот TKA — Планирование.
Модуль 3D Slicer (5.8+): предоперационное планирование тотального эндопротезирования
коленного сустава по КТ протокола Mako (таз + колено + голеностоп).
Порядок шагов повторяет AIMOOE: КТ → 3D → ось бедра → ось голени → точки регистрации
бедра и голени → имплант → сводный план.
"""
import os
import json
import datetime
import numpy as np
import vtk
import qt
import ctk
import slicer
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleWidget,
                                           ScriptedLoadableModuleLogic, ScriptedLoadableModuleTest)
from slicer.util import VTKObservationMixin

from TKAPlannerLib import core, scene, report, ai, vtkgeom

STEPS = [
    ("patient", "1  Пациент и КТ"),
    ("recon",   "2  3D-реконструкция"),
    ("femax",   "3  Ось бедра"),
    ("tibax",   "4  Ось голени"),
    ("femreg",  "5  Регистрация: бедро"),
    ("tibreg",  "6  Регистрация: голень"),
    ("implant", "7  Имплант"),
    ("summary", "8  Сводный план"),
]
N = dict(femLM=scene.PREFIX + "Бедро_ориентиры", tibLM=scene.PREFIX + "Голень_ориентиры",
         femReg=scene.PREFIX + "Бедро_регистрация", tibReg=scene.PREFIX + "Голень_регистрация",
         femur=scene.PREFIX + "Бедро", tibia=scene.PREFIX + "Голень",
         femProx=scene.PREFIX + "Бедро_проксимально", tibDist=scene.PREFIX + "Голень_дистально",
         femBridge=scene.PREFIX + "Диафиз_бедра_достроено", tibBridge=scene.PREFIX + "Диафиз_голени_достроено",
         femComp=scene.PREFIX + "Имплант_бедро", tray=scene.PREFIX + "Имплант_платформа",
         insert=scene.PREFIX + "Имплант_вкладыш", hip=scene.PREFIX + "Сфера_головки",
         place=scene.PREFIX + "Постановка", femAxis=scene.PREFIX + "Ось_бедра", tibAxis=scene.PREFIX + "Ось_голени",
         tea=scene.PREFIX + "Линия_TEA", pca=scene.PREFIX + "Линия_PCA", akagi=scene.PREFIX + "Ось_Акаги",
         platCircle=scene.PREFIX + "Круг_плато",
         femAfter=scene.PREFIX + "Бедро_после_резекции", tibAfter=scene.PREFIX + "Голень_после_резекции")
CUT_TITLES = dict(femur_distal="Дистальный", femur_posterior="Задний", femur_anterior="Передний",
                  femur_posterior_chamfer="Задний скос", femur_anterior_chamfer="Передний скос",
                  tibia_proximal="Голень")
CUT_COLORS = dict(femur=(1.0, 0.82, 0.15), tibia=(0.25, 0.85, 1.0))
PLAT_COLOR = (1.0, 0.55, 0.15)


def cut_node_name(name):
    return scene.PREFIX + "Рез_" + CUT_TITLES.get(name, name).replace(" ", "_")


# ---------- настройки и пользователи (хранятся в настройках Slicer на этом компьютере)
def setting(key, default=""):
    v = qt.QSettings().value("TKAPlanner/" + key)
    return default if v is None else str(v)


def set_setting(key, value):
    qt.QSettings().setValue("TKAPlanner/" + key, str(value))


def load_users():
    try:
        u = json.loads(setting("users", "[]"))
        return u if isinstance(u, list) else []
    except Exception:
        return []


def current_user():
    name = setting("currentUser", "")
    for u in load_users():
        if u.get("name") == name:
            return u
    return {"name": name, "role": "", "clinic": ""} if name else None
AXIS_LINES = ("femAxis", "tibAxis", "tea", "pca", "akagi")
# Цвета как у AIMOOE: механическая ось — красная, TEA — зелёная, PCA — жёлтая; ось Акаги — голубая
LINE_COLORS = dict(femAxis=(0.95, 0.30, 0.30), tibAxis=(0.95, 0.30, 0.30), tea=(0.30, 0.90, 0.40),
                   pca=(1.0, 0.85, 0.20), akagi=(0.30, 0.80, 1.0))

# Участки сегментации, как в AIMOOE: (ключ, название, серия КТ, модель, кость, обязательный)
REGIONS = [
    ("femProx", "Бедро проксимально", "hip", "femProx", "femur", False),
    ("femDist", "Бедро дистально", "knee", "femur", "femur", True),
    ("tibProx", "Голень проксимально", "knee", "tibia", "tibia", True),
    ("tibDist", "Голень дистально", "ankle", "tibDist", "tibia", False),
]
ROLE_TITLE = {"hip": "таз", "knee": "колено", "ankle": "голеностоп"}

STYLE = """
QPushButton#step { text-align:left; padding:5px 8px; border:1px solid #3a4655; border-radius:3px; background:#1d2530; color:#c9d3de; }
QPushButton#step:checked { background:#1f6f8b; color:white; border-color:#2a93b8; font-weight:bold; }
QPushButton#step:disabled { color:#5d6875; background:#161b22; }
QPushButton#primary { background:#1f6f8b; color:white; padding:6px; border-radius:3px; font-weight:bold; }
QPushButton#primary:disabled { background:#2a3440; color:#6c7784; }
QLabel#hint { background:#1a2a36; color:#d6e6f2; padding:6px; border-left:3px solid #2a93b8; }
QLabel#metric { font-size:15px; font-weight:bold; }
QLabel#warn { color:#ffb454; }
"""


class TKAPlanner(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Кобот TKA — Планирование"
        parent.categories = ["Кобот TKA"]
        parent.dependencies = ["Markups", "Segmentations", "DICOM"]
        parent.contributors = ["Лаборатория ЦТМ, Satbayev University"]
        parent.helpText = ("Предоперационное планирование TKA по КТ протокола Mako (таз, колено, голеностоп): "
                           "оси, точки регистрации, импланты, сводный план. Исследовательский прототип, "
                           "не для клинического применения.")
        parent.acknowledgementText = "Порядок шагов по образцу интерфейса AIMOOE."
        slicer.app.connect("startupCompleted()", _register_layout)


def _register_layout():
    try:
        scene.register_plan_layout()
    except Exception:
        pass


# =============================================================================================
class TKAPlannerLogic(ScriptedLoadableModuleLogic):
    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)
        self.res = None
        lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Resources", "Implants")
        try:
            if core.LIB is not None and core.LIB.get("folder") == lib_dir:
                pass
            elif core.load_implant_library(lib_dir) is None:
                print("TKAPlanner: библиотека имплантов не найдена в", lib_dir, "— используется условная линейка")
        except Exception as e:
            print("TKAPlanner: не удалось загрузить библиотеку имплантов:", e)

    # ---------- состояние
    def param(self):
        return self.getParameterNode()

    def state(self):
        s = scene.load_state(self.param())
        s.setdefault("side", None)
        s.setdefault("plan", core.default_plan())
        s.setdefault("noHip", False)
        s.setdefault("noAnkle", False)
        s.setdefault("approved", None)
        s.setdefault("surgeon", "")
        s.setdefault("bridge", True)
        # план, сохранённый для другой системы имплантов: углы и вкладыш сохраняем, размеры и резекции — заново
        if s["plan"].get("implantSystem") != core.IMPLANT_SYSTEM:
            old = s["plan"]
            s["plan"] = core.default_plan()
            for b, keys in (("fem", ("vv", "flex", "rot", "rotRef")), ("tib", ("vv", "slope", "rot", "ins"))):
                for k in keys:
                    if k in old.get(b, {}):
                        s["plan"][b][k] = old[b][k]
            s["approved"] = None
            s["implantConfirmed"] = False
            self.save(s)
        return s

    def save(self, s):
        scene.save_state(self.param(), s)

    def volume(self, role):
        return self.param().GetNodeReference("vol_" + role)

    def set_volume(self, role, node):
        self.param().SetNodeReferenceID("vol_" + role, node.GetID() if node else None)

    # ---------- узлы
    def _cached(self, key, make):
        n = getattr(self, "_node_" + key, None)
        if n is None or not slicer.mrmlScene.IsNodePresent(n):
            n = make()
            setattr(self, "_node_" + key, n)
        return n

    def lm_nodes(self):
        f = self._cached("femLM", lambda: scene.landmark_node(N["femLM"], core.FEM_LM, (0.62, 0.45, 0.95)))
        t = self._cached("tibLM", lambda: scene.landmark_node(N["tibLM"], core.TIB_LM, (0.20, 0.80, 0.85)))
        return f, t

    def reg_nodes(self):
        f = self._cached("femReg", lambda: scene.landmark_node(N["femReg"], core.REG_POINTS["femur"], (1.0, 0.85, 0.2)))
        t = self._cached("tibReg", lambda: scene.landmark_node(N["tibReg"], core.REG_POINTS["tibia"], (1.0, 0.85, 0.2)))
        return f, t

    def bone(self, which):
        return scene.node_by_name(N[which], "vtkMRMLModelNode")

    def bone_pts(self, which):
        return scene.model_points(self.bone(which))

    def landmarks(self):
        f, t = self.lm_nodes()
        s = self.state()
        fem, tib = scene.get_points(f), scene.get_points(t)
        fem.pop("hip" if s["noHip"] else "shaftP", None)
        tib.pop("ankle" if s["noAnkle"] else "shaftD", None)
        return fem, tib

    # ---------- 3D-модели
    def source_polydata(self, src):
        """src: 'seg|<id узла>|<id сегмента>' или 'model|<id узла>'."""
        kind, *ids = src.split("|")
        node = slicer.mrmlScene.GetNodeByID(ids[0])
        if node is None:
            return None, None
        if node.GetParentTransformNode() is not None:
            raise ValueError(f"«{node.GetName()}» находится под трансформацией. Примените её (Transforms → Harden) и повторите.")
        if kind == "seg":
            d = node.GetDisplayNode()
            vis3d = d.GetVisibility3D() if d else None
            node.CreateClosedSurfaceRepresentation()
            pd = scene.segment_polydata(node, ids[1])
            if d is not None and vis3d is not None:
                d.SetVisibility3D(vis3d)
            return pd, node
        pd = vtk.vtkPolyData()
        pd.DeepCopy(node.GetPolyData())
        return pd, node

    def build_parts(self, sources):
        """sources: {ключ участка: строка источника или ''}. Возвращает построенные модели."""
        built = {}
        for key, title, role, model, bone, required in REGIONS:
            src = sources.get(key) or ""
            if not src:
                old = scene.node_by_name(N[model], "vtkMRMLModelNode")
                if old is not None and not required:
                    slicer.mrmlScene.RemoveNode(old)
                continue
            pd, node = self.source_polydata(src)
            if pd is None or pd.GetNumberOfPoints() == 0:
                if not required:
                    old = scene.node_by_name(N[model], "vtkMRMLModelNode")
                    if old is not None:
                        slicer.mrmlScene.RemoveNode(old)
                    continue
                raise ValueError(f"«{title}»: источник пустой")
            m = scene.set_bone_model(N[model], scene.clean_bone(pd), scene.COLORS[bone])
            scene.set_views(m.GetDisplayNode(), [])
            built[key] = m
            if node is not None and node.GetDisplayNode():
                if node.IsA("vtkMRMLSegmentationNode"):
                    node.GetDisplayNode().SetVisibility3D(False)
                else:
                    node.GetDisplayNode().SetVisibility(False)
        self.res = None
        return built

    # ---------- достройка диафиза (только визуализация)
    def build_bridges(self):
        """Полупрозрачные трубки между участками. В расчётах не участвуют. Возвращает {кость: промежуток, мм}."""
        gaps = {}
        for key, upper, lower, bone in (("femBridge", "femProx", "femur", "femur"),
                                        ("tibBridge", "tibia", "tibDist", "tibia")):
            old = scene.node_by_name(N[key], "vtkMRMLModelNode")
            Pu = scene.model_points(scene.node_by_name(N[upper], "vtkMRMLModelNode"))
            Pl = scene.model_points(scene.node_by_name(N[lower], "vtkMRMLModelNode"))
            r = core.bridge_shaft(Pu, Pl) if self.state().get("bridge", True) else None
            if r is None:
                if old is not None:
                    slicer.mrmlScene.RemoveNode(old)
                continue
            V, T, gap = r
            m = scene.get_or_create("vtkMRMLModelNode", N[key])
            m.SetAndObservePolyData(scene.polydata_from_mesh(V, T))
            m.SetSelectable(False)          # на трубку нельзя поставить точку
            if m.GetDisplayNode() is None:
                m.CreateDefaultDisplayNodes()
            d = m.GetDisplayNode()
            d.SetColor(*scene.COLORS[bone])
            d.SetOpacity(0.4)
            d.SetVisibility2D(False)
            d.SetBackfaceCulling(False)
            scene.set_views(d, [scene.main_view_id()])
            gaps[bone] = gap
        return gaps

    # ---------- центр головки
    def refine_hip(self):
        fnode, _ = self.lm_nodes()
        i = scene.index_of(fnode, "hip")
        if not scene.is_defined(fnode, i):
            return None
        p = scene.get_points(fnode)["hip"]
        r = None
        prox = scene.model_points(scene.node_by_name(N["femProx"], "vtkMRMLModelNode"))
        if prox is not None:
            r = core.hip_center_from_points(core.near(prox, p, 45), p)
        if r is None:
            vol = self.volume("hip") or self.volume("knee")
            if vol is None:
                return None
            arr = slicer.util.arrayFromVolume(vol)
            r = core.hip_center_from_volume(arr, scene.ijk_to_ras(vol), p)
        if r is None:
            return None
        c, rad, rms, n = r
        scene.set_point(fnode, "hip", c)
        s = self.state()
        s["hipR"] = float(rad)
        self.save(s)
        self.show_hip_sphere(c, rad)
        return r

    def show_hip_sphere(self, c, r):
        src = vtk.vtkSphereSource()
        src.SetCenter(*c)
        src.SetRadius(r)
        src.SetThetaResolution(48)
        src.SetPhiResolution(32)
        src.Update()
        m = scene.get_or_create("vtkMRMLModelNode", N["hip"])
        m.SetAndObservePolyData(src.GetOutput())
        if m.GetDisplayNode() is None:
            m.CreateDefaultDisplayNodes()
        d = m.GetDisplayNode()
        d.SetColor(*scene.COLORS["hip"])
        d.SetOpacity(0.35)
        d.SetVisibility2D(True)
        d.SetSliceIntersectionThickness(2)

    # ---------- оси (линии)
    def update_axis_lines(self, F, T, fem=None, tib=None):
        """Линии на срезах и в 3D: механические оси, TEA, PCA, ось Акаги.
        Линия проецируется на все срезы (пунктир там, где она вне плоскости среза)."""
        fem, tib = fem or {}, tib or {}
        fa = (F.get("hip") if F.get("hip") is not None else F["K"] + F["z"] * 430) if F["ok"] else None
        tb = (T.get("ankle") if T.get("ankle") is not None else T["K"] - T["z"] * 380) if T["ok"] else None

        def ext(a, b, k=1.25):     # линию по мыщелкам немного продлеваем, чтобы её было видно за точками
            if a is None or b is None:
                return None, None
            c, d = (np.asarray(a) + np.asarray(b)) / 2, (np.asarray(b) - np.asarray(a)) / 2
            return c - d * k, c + d * k
        lines = {"femAxis": (fa, F.get("K") if F["ok"] else None),
                 "tibAxis": (T.get("K") if T["ok"] else None, tb),
                 "tea": ext(fem.get("medEpi"), fem.get("latEpi")),
                 "pca": ext(fem.get("medPost"), fem.get("latPost")),
                 "akagi": ext(tib.get("pcl"), tib.get("tub"), 1.15)}
        for key, (a, b) in lines.items():
            node = scene.node_by_name(N[key], "vtkMRMLMarkupsLineNode")
            if a is None or b is None:
                if node:
                    node.GetDisplayNode().SetVisibility(False)
                continue
            if node is None:
                node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", N[key])
                node.CreateDefaultDisplayNodes()
                d = node.GetDisplayNode()
                d.SetPropertiesLabelVisibility(False)
                d.SetPointLabelsVisibility(False)
                d.SetSelectedColor(*LINE_COLORS[key])
                d.SetColor(*LINE_COLORS[key])
                d.SetLineThickness(0.25)
                d.SetGlyphScale(0.1)
                try:
                    d.SetSliceProjection(True)
                    d.SetSliceProjectionUseFiducialColor(True)
                    d.SetSliceProjectionOpacity(0.9)
                except AttributeError:
                    pass
                node.SetLocked(True)
                node.SetSelectable(False)
            node.RemoveAllControlPoints()
            node.AddControlPointWorld(vtk.vtkVector3d(*a))
            node.AddControlPointWorld(vtk.vtkVector3d(*b))
            node.GetDisplayNode().SetVisibility(True)

    # ---------- круг плато
    def update_plateau_circle(self, T, below):
        node = scene.node_by_name(N["platCircle"], "vtkMRMLMarkupsClosedCurveNode")
        pc = core.plateau_circle(self.bone_pts("tibia"), T, below=below) if T.get("ok") else None
        if pc is None:
            if node is not None:
                node.GetDisplayNode().SetVisibility(False)
            return None
        scene.set_closed_curve(N["platCircle"], core.circle_points(pc["center"], pc["m"], pc["a"], pc["radius"]), PLAT_COLOR)
        return pc

    # ---------- кость после резекции (обрезанная плоскостями резов, с закрытыми срезами)
    def update_resected(self, res):
        if res is None:
            return
        fe, te = res["fem"], res["tib"]
        key = repr([round(float(x), 2) for x in (fe["cD"], fe["uP"], fe["uA"], fe["mc"], te["cT"],
                                                *fe["zi"], *fe["ai"], *te["zt"])]
                   + [(b.GetID(), b.GetPolyData().GetNumberOfPoints()) if b and b.GetPolyData() else None
                      for b in (self.bone("femur"), self.bone("tibia"))])
        if key == getattr(self, "_resectedKey", None) and scene.node_by_name(N["femAfter"], "vtkMRMLModelNode"):
            return
        K = core.resection_keep_planes(res)
        fem_views = [scene.main_view_id()] + list(scene.FEM_VIEWS) + scene.slice_view_ids()
        tib_views = [scene.main_view_id()] + list(scene.TIB_VIEWS) + scene.slice_view_ids()
        for bone, name, views in (("femur", "femAfter", fem_views), ("tibia", "tibAfter", tib_views)):
            src = self.bone(bone)
            if src is None or src.GetPolyData() is None:
                continue
            pd = vtkgeom.resected_polydata(src.GetPolyData(), K[bone]["planes"], K[bone]["top"])
            m = scene.get_or_create("vtkMRMLModelNode", N[name])
            m.SetAndObservePolyData(pd)
            m.SetSelectable(False)
            if m.GetDisplayNode() is None:
                m.CreateDefaultDisplayNodes()
            d = m.GetDisplayNode()
            d.SetColor(*scene.COLORS[bone])
            d.SetScalarVisibility(False)
            d.SetVisibility2D(True)
            d.SetSliceIntersectionThickness(2)
            scene.set_views(d, views)
        self._resectedKey = key

    def hide_resected(self):
        for name in ("femAfter", "tibAfter"):
            m = scene.node_by_name(N[name], "vtkMRMLModelNode")
            if m is not None and m.GetDisplayNode():
                m.GetDisplayNode().SetVisibility(False)

    # ---------- линии резов на сводном виде
    def update_cut_lines(self, res, show=True):
        for c in core.cut_planes(res) if (res is not None and show) else []:
            bone = self.bone(c["bone"])
            if bone is None or bone.GetPolyData() is None:
                continue
            pd = scene.cut_contour(bone.GetPolyData(), c["point"], c["normal"], c["keep"], c["center"], 75.0)
            scene.set_line_model(cut_node_name(c["name"]), pd, CUT_COLORS[c["bone"]], [scene.main_view_id()])
        if res is None or not show:
            self.hide_cut_lines()

    def hide_cut_lines(self):
        for name in CUT_TITLES:
            m = scene.node_by_name(cut_node_name(name), "vtkMRMLModelNode")
            if m is not None and m.GetDisplayNode():
                m.GetDisplayNode().SetVisibility(False)

    # ---------- план
    def compute(self):
        s = self.state()
        fem, tib = self.landmarks()
        Pf, Pt = self.bone_pts("femur"), self.bone_pts("tibia")
        if Pf is None or Pt is None or not s["side"]:
            self.res = None
            return None
        try:
            self.res = core.compute_plan(s["plan"], fem, tib, s["side"], Pf, Pt)
        except Exception as e:
            print("TKAPlanner: ошибка расчёта плана:", e)
            self.res = None
        self.save(s)  # размеры могли выбраться автоматически
        if self.res is not None:
            self.update_components(self.res, Pf, Pt)
        return self.res

    def update_components(self, res, Pf, Pt):
        cm = core.component_meshes(res)
        fem_views = [scene.main_view_id()] + list(scene.FEM_VIEWS) + scene.slice_view_ids()
        tib_views = [scene.main_view_id()] + list(scene.TIB_VIEWS) + scene.slice_view_ids()
        scene.set_component(N["femComp"], *cm["femoral"], scene.COLORS["metal"], fem_views)
        scene.set_component(N["tray"], *cm["tray"], scene.COLORS["metal"], tib_views)
        scene.set_component(N["insert"], *cm["insert"], scene.COLORS["insert"], tib_views)
        scene.color_resection(self.bone("femur"), core.femur_resected_mask(Pf, res["fem"]), scene.COLORS["femur"])
        scene.color_resection(self.bone("tibia"), core.tibia_resected_mask(Pt, res["tib"], res["T"]), scene.COLORS["tibia"])

    def plan_payload(self):
        s = self.state()
        fem, tib = self.landmarks()
        fr, tr = self.reg_nodes()
        reg = dict(femur=scene.get_points(fr), tibia=scene.get_points(tr))
        series = {r: (self.volume(r).GetName() if self.volume(r) else None) for r in ("knee", "hip", "ankle")}
        patient = scene.patient_info(self.volume("knee"))
        patient.pop("frame_of_reference", None)
        return core.plan_json(s["plan"], self.res, fem, tib, reg, s["side"], patient, series)


# =============================================================================================
class TKAPlannerWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.step = "patient"
        self.active = None          # (узел, ключ) — точка, которая ставится сейчас
        self.toolbar = None
        self._timer = qt.QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.connect("timeout()", self.refresh_live)
        self._busy = False

    # ------------------------------------------------------------------ построение интерфейса
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.logic = TKAPlannerLogic()
        self.layout.setSpacing(6)
        root = qt.QWidget()
        root.setStyleSheet(STYLE)
        rl = qt.QVBoxLayout(root)
        rl.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(root)

        hdr = qt.QFrame()
        hdr.setStyleSheet("QFrame#hdr{background:#131b24;border:1px solid #2a3644;border-radius:3px}")
        hdr.setObjectName("hdr")
        hl = qt.QHBoxLayout(hdr)
        hl.setContentsMargins(8, 4, 6, 4)
        logo = qt.QLabel("КОБОТ TKA")
        logo.setStyleSheet("color:#4fc3e8;font-weight:bold;font-size:14px;letter-spacing:1px")
        hl.addWidget(logo)
        hl.addStretch(1)
        self.userLabel = qt.QLabel("Врач не выбран")
        self.userLabel.setStyleSheet("color:#c9d3de")
        hl.addWidget(self.userLabel)
        bu = qt.QPushButton("Сменить")
        bu.setToolTip("Войти под другим врачом")
        bu.connect("clicked()", self.on_login)
        hl.addWidget(bu)
        rl.addWidget(hdr)

        self.patientLabel = qt.QLabel("Пациент не выбран")
        self.patientLabel.setWordWrap(True)
        self.patientLabel.setStyleSheet("font-weight:bold;font-size:13px")
        rl.addWidget(self.patientLabel)

        grid = qt.QGridLayout()
        grid.setSpacing(3)
        self.stepButtons = {}
        self.stepGroup = qt.QButtonGroup()
        self.stepGroup.setExclusive(True)
        for i, (key, title) in enumerate(STEPS):
            b = qt.QPushButton(title)
            b.setObjectName("step")
            b.setCheckable(True)
            b.connect("clicked()", lambda k=key: self.go(k))
            self.stepGroup.addButton(b)
            self.stepButtons[key] = b
            grid.addWidget(b, i // 2, i % 2)
        rl.addLayout(grid)
        grp = qt.QLabel("Планирование · шаги 1–8     Операционная — следующий модуль")
        grp.setStyleSheet("color:#7d8a98;font-size:10px")
        rl.addWidget(grp)

        self.stack = qt.QStackedWidget()
        rl.addWidget(self.stack)
        self.pages = {}
        for key, _ in STEPS:
            w = qt.QWidget()
            lay = qt.QVBoxLayout(w)
            lay.setContentsMargins(0, 6, 0, 0)
            getattr(self, "build_" + key)(lay)
            lay.addStretch(1)
            self.pages[key] = w
            self.stack.addWidget(w)

        self.msg = qt.QLabel("")
        self.msg.setWordWrap(True)
        self.msg.setObjectName("hint")
        rl.addWidget(self.msg)
        nav = qt.QHBoxLayout()
        self.backBtn = qt.QPushButton("← Назад")
        self.nextBtn = qt.QPushButton("Далее →")
        self.nextBtn.setObjectName("primary")
        self.backBtn.connect("clicked()", lambda: self.move(-1))
        self.nextBtn.connect("clicked()", lambda: self.move(1))
        nav.addWidget(self.backBtn)
        nav.addWidget(self.nextBtn)
        rl.addLayout(nav)
        self.layout.addStretch(1)

        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.on_scene_closed)
        self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndImportEvent, self.on_scene_loaded)

    def enter(self):
        self.init_scene()
        self.make_toolbar()
        self.go(self.step)
        self.update_user_label()
        if current_user() is None and not getattr(self, "_loginAsked", False):
            self._loginAsked = True
            qt.QTimer.singleShot(300, self.on_login)

    def exit(self):
        self.stop_placing()
        self.summary_view(None, False)
        if self.toolbar:
            self.toolbar.hide()

    def cleanup(self):
        self.removeObservers()
        if self.toolbar:
            self.toolbar.deleteLater()
            self.toolbar = None
            self.tbInfo = None          # иначе update_patient_label обратится к удалённому QLabel

    def make_toolbar(self):
        """Шаги сверху, как вкладки AIMOOE."""
        mw = slicer.util.mainWindow()
        if self.toolbar is None:
            self.toolbar = qt.QToolBar("Кобот TKA — шаги")
            self.toolbar.setObjectName("TKAStepsToolbar")
            self.toolbar.setStyleSheet(STYLE)
            self.tbButtons = {}
            for key, title in STEPS:
                b = qt.QPushButton(title)
                b.setObjectName("step")
                b.setCheckable(True)
                b.connect("clicked()", lambda k=key: self.go(k))
                self.toolbar.addWidget(b)
                self.tbButtons[key] = b
            sp = qt.QWidget()
            sp.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Preferred)
            self.toolbar.addWidget(sp)
            self.tbInfo = qt.QLabel("")
            self.tbInfo.setStyleSheet("color:#c9d3de;padding:0 8px")
            self.toolbar.addWidget(self.tbInfo)
            mw.addToolBarBreak()
            mw.addToolBar(self.toolbar)
        self.toolbar.show()

    # ---------- вход врача (профиль на этом компьютере, без пароля)
    def on_login(self):
        users = load_users()
        cur = current_user() or {}
        dlg = qt.QDialog(slicer.util.mainWindow())
        dlg.setWindowTitle("Кобот TKA — вход")
        dlg.setMinimumWidth(380)
        v = qt.QVBoxLayout(dlg)
        t = qt.QLabel("Кобот TKA · Планирование")
        t.setStyleSheet("font-size:15px;font-weight:bold;color:#4fc3e8")
        v.addWidget(t)
        form = qt.QFormLayout()
        name = qt.QComboBox()
        name.setEditable(True)
        name.addItems([u.get("name", "") for u in users])
        name.setCurrentText(cur.get("name", ""))
        role = qt.QLineEdit(cur.get("role", ""))
        role.setPlaceholderText("например, травматолог-ортопед")
        clinic = qt.QLineEdit(cur.get("clinic", ""))
        def fill(text):
            u = next((u for u in users if u.get("name") == text), None)
            if u:
                role.setText(u.get("role", ""))
                clinic.setText(u.get("clinic", ""))
        name.connect("currentTextChanged(QString)", fill)
        form.addRow("Врач (ФИО):", name)
        form.addRow("Должность:", role)
        form.addRow("Клиника:", clinic)
        v.addLayout(form)
        note = qt.QLabel("Профиль хранится в настройках Slicer на этом компьютере. Имя попадает в утверждение плана и в отчёт.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8fa3b5;font-size:10px")
        v.addWidget(note)
        bb = qt.QDialogButtonBox(qt.QDialogButtonBox.Ok | qt.QDialogButtonBox.Cancel)
        bb.button(qt.QDialogButtonBox.Ok).setText("Войти")
        bb.button(qt.QDialogButtonBox.Cancel).setText("Отмена")
        bb.connect("accepted()", dlg.accept)
        bb.connect("rejected()", dlg.reject)
        v.addWidget(bb)
        if not dlg.exec_():
            return
        n = name.currentText.strip()
        if not n:
            return
        u = dict(name=n, role=role.text.strip(), clinic=clinic.text.strip())
        users = [x for x in users if x.get("name") != n] + [u]
        set_setting("users", json.dumps(users, ensure_ascii=False))
        set_setting("currentUser", n)
        s = self.logic.state()
        if not s.get("approved"):
            s["surgeon"] = n
            self.logic.save(s)
            self.surgeon.setText(n)
        self.update_user_label()
        self.update_patient_label()

    def update_user_label(self):
        u = current_user()
        self.userLabel.setText(("👤 " + u["name"] + (f" · {u['role']}" if u.get("role") else "")) if u else "Врач не выбран")

    # ---------- страницы
    def section(self, lay, title):
        l = qt.QLabel(title)
        l.setStyleSheet("font-weight:bold;margin-top:6px;color:#9fc7dc")
        lay.addWidget(l)

    def hint(self, lay, text):
        l = qt.QLabel(text)
        l.setWordWrap(True)
        l.setStyleSheet("color:#98a4b0")
        lay.addWidget(l)
        return l

    def build_patient(self, lay):
        self.hint(lay, "КТ по протоколу Mako: тонкие срезы колена и короткие серии таза и голеностопа "
                       "за один заход. Загрузите папку или откройте базу DICOM.")
        row = qt.QHBoxLayout()
        b1 = qt.QPushButton("Загрузить папку DICOM…")
        b1.connect("clicked()", self.on_import_folder)
        b2 = qt.QPushButton("База DICOM")
        b2.connect("clicked()", lambda: slicer.util.selectModule("DICOM"))
        row.addWidget(b1)
        row.addWidget(b2)
        lay.addLayout(row)
        form = qt.QFormLayout()
        self.volSel = {}
        for role, title in (("knee", "Колено (тонкие срезы)"), ("hip", "Тазобедренный"), ("ankle", "Голеностоп")):
            c = slicer.qMRMLNodeComboBox()
            c.nodeTypes = ["vtkMRMLScalarVolumeNode"]
            c.addEnabled = False
            c.removeEnabled = False
            c.noneEnabled = True
            c.showHidden = False
            c.setMRMLScene(slicer.mrmlScene)
            c.connect("currentNodeChanged(vtkMRMLNode*)", lambda n, r=role: self.on_volume(r, n))
            form.addRow(title + ":", c)
            self.volSel[role] = c
        lay.addLayout(form)
        b3 = qt.QPushButton("Определить серии автоматически")
        b3.connect("clicked()", self.on_auto_volumes)
        lay.addWidget(b3)
        self.section(lay, "Оперируемое колено")
        row = qt.QHBoxLayout()
        self.sideL = qt.QRadioButton("Левое")
        self.sideR = qt.QRadioButton("Правое")
        self.sideL.connect("toggled(bool)", lambda on: on and self.on_side("L"))
        self.sideR.connect("toggled(bool)", lambda on: on and self.on_side("R"))
        row.addWidget(self.sideL)
        row.addWidget(self.sideR)
        lay.addLayout(row)
        self.volInfo = qt.QLabel("")
        self.volInfo.setWordWrap(True)
        self.volInfo.setStyleSheet("font-family:monospace;font-size:11px")
        lay.addWidget(self.volInfo)

        # список пациентов: сохранённые планы (папки «Всё в папку…»)
        box = ctk.ctkCollapsibleButton()
        box.text = "Пациенты · сохранённые планы"
        bl = qt.QVBoxLayout(box)
        row = qt.QHBoxLayout()
        self.plansRootLabel = qt.QLabel("")
        self.plansRootLabel.setWordWrap(True)
        self.plansRootLabel.setStyleSheet("color:#98a4b0;font-size:11px")
        row.addWidget(self.plansRootLabel, 1)
        b = qt.QPushButton("Папка…")
        b.setToolTip("Папка, где лежат сохранённые планы (подпапки TKA_…)")
        b.connect("clicked()", self.on_plans_root)
        row.addWidget(b)
        b = qt.QPushButton("Обновить")
        b.connect("clicked()", self.refresh_plans)
        row.addWidget(b)
        bl.addLayout(row)
        self.plansFilter = qt.QLineEdit()
        self.plansFilter.setPlaceholderText("Поиск по имени или ID")
        self.plansFilter.connect("textChanged(QString)", lambda t: self.fill_plans())
        bl.addWidget(self.plansFilter)
        t = qt.QTableWidget(0, 6)
        t.setHorizontalHeaderLabels(["Пациент", "ID", "Колено", "Сохранён", "Статус", "Врач"])
        t.verticalHeader().hide()
        t.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        t.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        t.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        t.horizontalHeader().setStretchLastSection(True)
        t.setMinimumHeight(170)
        t.connect("cellDoubleClicked(int,int)", lambda r, c: self.on_open_plan_scene())
        bl.addWidget(t)
        self.plansTable = t
        g = qt.QGridLayout()
        for i, (name, fn, tip) in enumerate((
                ("Открыть сцену (.mrb)", self.on_open_plan_scene, "Всё как было при сохранении: КТ, модели, точки, план. Текущая сцена закроется."),
                ("Применить план к текущей КТ", self.on_apply_plan_json, "Загрузить точки и параметры из JSON в уже открытую КТ этого пациента."),
                ("Открыть план JSON…", self.on_load_json_file, "Выбрать файл плана вручную."),
                ("Показать папку", self.on_show_plan_folder, ""))):
            b = qt.QPushButton(name)
            b.setToolTip(tip)
            b.connect("clicked()", fn)
            g.addWidget(b, i // 2, i % 2)
        bl.addLayout(g)
        self.hint(bl, "Двойной щелчок — открыть сцену. Планы ищутся в выбранной папке и её подпапках "
                      "(туда сохраняет кнопка «Всё в папку…» на шаге 8).")
        lay.addWidget(box)

    def build_recon(self, lay):
        self.hint(lay, "Как в AIMOOE — четыре участка: бедро проксимально (серия таза), бедро дистально и голень "
                       "проксимально (серия колена), голень дистально (серия голеностопа). Сегментация делается в Slicer; "
                       "здесь для каждого участка выбираете сегмент или модель.")
        g = qt.QGridLayout()
        g.setSpacing(3)
        self.regionUi = {}
        for r, (key, title, role, model, bone, required) in enumerate(REGIONS):
            st = qt.QLabel("○")
            st.setFixedWidth(18)
            st.setStyleSheet("font-size:15px")
            name = qt.QLabel(f"{title}{'' if required else ' *'}")
            name.setToolTip(f"Серия: {ROLE_TITLE[role]}")
            combo = qt.QComboBox()
            combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
            combo.connect("activated(int)", lambda i, k=key: self.on_source_chosen(k))
            btn = qt.QPushButton("Сегментировать")
            btn.setToolTip(f"Открыть Segment Editor на серии «{ROLE_TITLE[role]}» с сегментом «{title}»")
            btn.connect("clicked()", lambda k=key: self.on_segment_region(k))
            g.addWidget(st, r, 0)
            g.addWidget(name, r, 1)
            g.addWidget(combo, r, 2)
            g.addWidget(btn, r, 3)
            self.regionUi[key] = (st, combo, btn)
        st = qt.QLabel("○")
        st.setStyleSheet("font-size:15px")
        g.addWidget(st, len(REGIONS), 0)
        g.addWidget(qt.QLabel("Готово"), len(REGIONS), 1)
        self.reconDone = st
        g.setColumnStretch(2, 1)
        lay.addLayout(g)
        self.hint(lay, "* — по желанию: без проксимального бедра центр головки ищется по порогу на КТ таза, "
                       "без дистальной голени центр голеностопа ставится только по срезам.")
        row = qt.QHBoxLayout()
        ba = qt.QPushButton("Подобрать автоматически")
        ba.connect("clicked()", lambda: self.auto_sources(force=True))
        bl = qt.QPushButton("Загрузить STL…")
        bl.connect("clicked()", self.on_load_stl)
        row.addWidget(ba)
        row.addWidget(bl)
        lay.addLayout(row)
        self.bridgeChk = qt.QCheckBox("Достроить диафиз между участками (только для вида, не КТ)")
        self.bridgeChk.setChecked(True)
        self.bridgeChk.connect("toggled(bool)", self.on_bridge_toggled)
        lay.addWidget(self.bridgeChk)
        bb = qt.QPushButton("Построить 3D-модели")
        bb.setObjectName("primary")
        bb.connect("clicked()", self.on_build_models)
        lay.addWidget(bb)
        self.reconInfo = qt.QLabel("")
        self.reconInfo.setWordWrap(True)
        self.reconInfo.setStyleSheet("font-family:monospace;font-size:11px")
        lay.addWidget(self.reconInfo)
        self.build_ai(lay)

    def build_ai(self, lay):
        """ИИ-сегментация: своя модель nnU-Net v2 или TotalSegmentator; экспорт набора для обучения."""
        box = ctk.ctkCollapsibleButton()
        box.text = "ИИ-сегментация (нейросеть)"
        box.collapsed = True
        bl = qt.QVBoxLayout(box)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Модель:"))
        self.aiBackend = qt.QComboBox()
        self.aiBackend.addItems(["Своя модель nnU-Net v2", "TotalSegmentator (расширение Slicer)"])
        self.aiBackend.setCurrentIndex(1 if ai.get("backend") == "totalseg" else 0)
        self.aiBackend.connect("currentIndexChanged(int)", self.on_ai_backend)
        row.addWidget(self.aiBackend, 1)
        bl.addLayout(row)
        # nnU-Net
        self.aiNn = qt.QWidget()
        form = qt.QFormLayout(self.aiNn)
        form.setContentsMargins(0, 0, 0, 0)
        self.aiEdits = {}
        def path_row(key, title, tip, folder=True):
            w = qt.QWidget()
            h = qt.QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            e = qt.QLineEdit(ai.get(key))
            e.setToolTip(tip)
            e.connect("editingFinished()", lambda k=key, ed=e: ai.put(k, ed.text.strip()))
            b = qt.QPushButton("…")
            b.setFixedWidth(28)
            def pick(k=key, ed=e):
                d = (qt.QFileDialog.getExistingDirectory(slicer.util.mainWindow(), title, ed.text) if folder else
                     qt.QFileDialog.getOpenFileName(slicer.util.mainWindow(), title, ed.text))
                if d:
                    ed.setText(d)
                    ai.put(k, d)
            b.connect("clicked()", pick)
            h.addWidget(e, 1)
            h.addWidget(b)
            form.addRow(title + ":", w)
            self.aiEdits[key] = e
        path_row("results", "Папка моделей", "nnUNet_results — папка, где лежит DatasetXXX_…/nnUNetTrainer__nnUNetPlans__3d_fullres")
        for key, title, tip in (("dataset", "Dataset", "Номер или имя: 501 или Dataset501_KoboKnee"),
                                ("config", "Конфигурация", "3d_fullres, 3d_lowres, 2d"),
                                ("folds", "Folds", "0 или «0 1 2 3 4» или all"),
                                ("labels", "Метки", "Какая метка — какая кость, например: 1=бедро, 2=голень")):
            e = qt.QLineEdit(ai.get(key))
            e.setToolTip(tip)
            e.connect("editingFinished()", lambda k=key, ed=e: ai.put(k, ed.text.strip()))
            form.addRow(title + ":", e)
            self.aiEdits[key] = e
        path_row("python", "Python с nnU-Net", "Пусто — Python самого Slicer. Или python.exe из вашего окружения (conda/venv) с nnunetv2 и CUDA.",
                 folder=False)
        w = qt.QWidget()
        h = qt.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        self.aiDevice = qt.QComboBox()
        self.aiDevice.addItems(["cuda", "cpu", "mps"])
        self.aiDevice.setCurrentText(ai.get("device") or "cuda")
        self.aiDevice.connect("currentTextChanged(QString)", lambda t: ai.put("device", t))
        h.addWidget(self.aiDevice)
        self.aiFast = qt.QCheckBox("Быстро (без TTA)")
        self.aiFast.setChecked(ai.get("fast") == "true")
        self.aiFast.connect("toggled(bool)", lambda on: ai.put("fast", "true" if on else "false"))
        h.addWidget(self.aiFast)
        form.addRow("Устройство:", w)
        bi = qt.QPushButton("Установить nnU-Net в Slicer")
        bi.setToolTip("PyTorch и nnunetv2 в Python Slicer (несколько ГБ). Не нужно, если указан свой Python.")
        bi.connect("clicked()", self.on_ai_install)
        form.addRow("", bi)
        bl.addWidget(self.aiNn)
        # TotalSegmentator
        self.aiTs = qt.QWidget()
        tl = qt.QVBoxLayout(self.aiTs)
        tl.setContentsMargins(0, 0, 0, 0)
        self.aiCpu = qt.QCheckBox("Считать на процессоре (без видеокарты, медленно)")
        self.aiCpu.setChecked(ai.get("cpu") == "true")
        self.aiCpu.connect("toggled(bool)", lambda on: ai.put("cpu", "true" if on else "false"))
        tl.addWidget(self.aiCpu)
        self.hint(tl, "Бедро — задача total (сторона учитывается). Голень есть только в задаче appendicular_bones: "
                      "нужна бесплатная академическая лицензия TotalSegmentator. Для коммерческого кобота лучше своя модель.")
        bl.addWidget(self.aiTs)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Серии:"))
        self.aiRoles = {}
        for role in ("knee", "hip", "ankle"):
            c = qt.QCheckBox(ROLE_TITLE[role])
            c.setChecked(True)
            row.addWidget(c)
            self.aiRoles[role] = c
        row.addStretch(1)
        bl.addLayout(row)
        b = qt.QPushButton("Сегментировать нейросетью")
        b.setObjectName("primary")
        b.setToolTip("Четыре участка по сериям КТ, затем сразу строятся 3D-модели. Результат проверьте и при необходимости "
                     "поправьте в Segment Editor.")
        b.connect("clicked()", self.on_ai_segment)
        bl.addWidget(b)
        b = qt.QPushButton("Экспорт для обучения nnU-Net…")
        b.setToolTip("Текущие сегменты участков и серии КТ → набор nnU-Net v2 (imagesTr/labelsTr, dataset.json). "
                     "Метки: 1 — бедро, 2 — голень. Имена файлов обезличены.")
        b.connect("clicked()", self.on_ai_export)
        bl.addWidget(b)
        self.aiInfo = qt.QLabel("")
        self.aiInfo.setWordWrap(True)
        self.aiInfo.setStyleSheet("color:#98a4b0;font-size:11px")
        bl.addWidget(self.aiInfo)
        lay.addWidget(box)
        self.on_ai_backend(self.aiBackend.currentIndex)

    def build_lm_page(self, lay, bone):
        items = core.FEM_LM if bone == "femur" else core.TIB_LM
        lst = qt.QListWidget()
        lst.setMinimumHeight(190)
        lst.connect("itemClicked(QListWidgetItem*)", lambda it, b=bone: self.on_lm_clicked(b, it))
        lay.addWidget(lst)
        opt = qt.QCheckBox("Нет КТ таза — ось по диафизу бедра + вальгус 6°" if bone == "femur"
                           else "Нет КТ голеностопа — ось по диафизу голени")
        opt.connect("toggled(bool)", lambda on, b=bone: self.on_no_region(b, on))
        lay.addWidget(opt)
        row = qt.QHBoxLayout()
        bp = qt.QPushButton("Поставить точку")
        bp.connect("clicked()", lambda b=bone: self.place_selected(b))
        bd = qt.QPushButton("Удалить точку")
        bd.connect("clicked()", lambda b=bone: self.delete_selected(b))
        row.addWidget(bp)
        row.addWidget(bd)
        lay.addLayout(row)
        row = qt.QHBoxLayout()
        bauto = qt.QPushButton("Расставить все точки автоматически")
        bauto.setObjectName("primary")
        bauto.setToolTip("Начальная расстановка по 3D-моделям. Затем проверьте каждую точку кнопкой «Проверить следующую».")
        bauto.connect("clicked()", lambda b=bone: self.on_auto_all(b))
        bnext = qt.QPushButton("Проверить следующую ▶")
        bnext.connect("clicked()", lambda b=bone: self.on_next_point(b))
        row.addWidget(bauto)
        row.addWidget(bnext)
        lay.addLayout(row)
        ba = qt.QPushButton("Найти мыщелки автоматически" if bone == "femur" else "Найти центры плато автоматически")
        ba.connect("clicked()", lambda b=bone: self.on_auto_lm(b))
        lay.addWidget(ba)
        if bone == "femur":
            bh = qt.QPushButton("Уточнить центр головки по сфере")
            bh.connect("clicked()", self.on_refine_hip)
            lay.addWidget(bh)
        hint = qt.QLabel("")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        guide = qt.QLabel()
        guide.setAlignment(qt.Qt.AlignCenter)
        guide.setFixedHeight(210)
        guide.setStyleSheet("background:white;border:1px solid #3a4655")
        guide.hide()
        lay.addWidget(guide)
        setattr(self, bone + "Guide", guide)
        if bone == "femur":
            row = qt.QHBoxLayout()
            row.addWidget(qt.QLabel("Радиус сферы головки:"))
            bm = qt.QPushButton("−")
            bp = qt.QPushButton("+")
            self.hipRLabel = qt.QLabel("—")
            self.hipRLabel.setAlignment(qt.Qt.AlignCenter)
            self.hipRLabel.setMinimumWidth(60)
            for b, d in ((bm, -0.5), (bp, 0.5)):
                b.setFixedWidth(30)
                b.setAutoRepeat(True)
                b.connect("clicked()", lambda d=d: self.on_hip_radius(d))
            row.addWidget(bm)
            row.addWidget(self.hipRLabel)
            row.addWidget(bp)
            lay.addLayout(row)
            self.hint(lay, "Как у AIMOOE: подгоните окружность к контуру головки на всех трёх срезах — "
                           "радиус кнопками −/+, центр перетаскиванием точки «Центр головки бедра».")
        else:
            self.section(lay, "Круг плато")
            row = qt.QHBoxLayout()
            row.addWidget(qt.QLabel("Уровень ниже вершины плато:"))
            bm = qt.QPushButton("−")
            bp = qt.QPushButton("+")
            self.platLevelLabel = qt.QLabel("6 мм")
            self.platLevelLabel.setAlignment(qt.Qt.AlignCenter)
            self.platLevelLabel.setMinimumWidth(50)
            for b, d in ((bm, -1.0), (bp, 1.0)):
                b.setFixedWidth(30)
                b.connect("clicked()", lambda d=d: self.on_plat_level(d))
            row.addWidget(bm)
            row.addWidget(self.platLevelLabel)
            row.addWidget(bp)
            lay.addLayout(row)
            bc = qt.QPushButton("Центр голени → в центр круга")
            bc.setToolTip("Поставить точку «центр голени» в центр круга плато (на поверхность плато)")
            bc.connect("clicked()", self.on_plateau_to_circle)
            lay.addWidget(bc)
            self.hint(lay, "Оранжевая окружность — контур плато в плоскости, перпендикулярной оси голени. "
                           "Её центр — ориентир для центра голени; диаметр — для размера платформы.")
        self.section(lay, "Показатели")
        met = qt.QLabel("")
        met.setWordWrap(True)
        met.setStyleSheet("font-family:monospace;font-size:12px")
        lay.addWidget(met)
        setattr(self, bone + "List", lst)
        setattr(self, bone + "Opt", opt)
        setattr(self, bone + "Hint", hint)
        setattr(self, bone + "Metrics", met)

    def build_femax(self, lay):
        self.build_lm_page(lay, "femur")

    def build_tibax(self, lay):
        self.build_lm_page(lay, "tibia")

    def build_reg_page(self, lay, bone):
        self.hint(lay, "Пять точек, которых хирург коснётся зондом для грубой регистрации в операционной. "
                       "Выбирайте места, доступные из разреза и хорошо узнаваемые на кости.")
        lst = qt.QListWidget()
        lst.setMinimumHeight(120)
        lst.connect("itemClicked(QListWidgetItem*)", lambda it, b=bone: self.on_reg_clicked(b, it))
        lay.addWidget(lst)
        row = qt.QHBoxLayout()
        bs = qt.QPushButton("Предложить автоматически")
        bs.connect("clicked()", lambda b=bone: self.on_suggest_reg(b))
        bp = qt.QPushButton("Поставить точку")
        bp.connect("clicked()", lambda b=bone: self.place_reg_selected(b))
        row.addWidget(bs)
        row.addWidget(bp)
        lay.addLayout(row)
        setattr(self, bone + "RegList", lst)

    def build_femreg(self, lay):
        self.build_reg_page(lay, "femur")

    def build_tibreg(self, lay):
        self.build_reg_page(lay, "tibia")

    def build_implant(self, lay):
        self.nudge = {}
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Выравнивание:"))
        self.alignMode = qt.QComboBox()
        self.alignMode.addItems(["Функциональное (HKA 180 ± 3°)", "Механическое (HKA 180°)"])
        row.addWidget(self.alignMode)
        lay.addLayout(row)
        bauto = qt.QPushButton("Подобрать план автоматически")
        bauto.setObjectName("primary")
        bauto.setToolTip("Размер без пропила кортекса, резы по толщине импланта, ротация и выравнивание "
                         "для ровных промежутков, вкладыш. Потом можно поправить кнопками −/+.")
        bauto.connect("clicked()", self.on_auto_plan)
        lay.addWidget(bauto)
        self.autoLog = qt.QLabel("")
        self.autoLog.setWordWrap(True)
        self.autoLog.setObjectName("hint")
        self.autoLog.hide()
        lay.addWidget(self.autoLog)
        rows_f = [("vv", "Варус (+) / вальгус (−)", "°", 0.5), ("flex", "Сгибание", "°", 0.5),
                  ("rot", "Наружная ротация", "°", 0.5), ("D", "Дистальная резекция", "мм", 0.5),
                  ("P", "Задняя резекция (сдвиг вперёд)", "мм", 0.5), ("ml", "Сдвиг в сторону (+ лат.)", "мм", 0.5),
                  ("size", "Размер", "", 1)]
        rows_t = [("vv", "Варус (+) / вальгус (−)", "°", 0.5), ("slope", "Задний наклон", "°", 0.5),
                  ("rot", "Наружная ротация", "°", 0.5), ("R", "Резекция", "мм", 0.5),
                  ("ap", "Сдвиг вперёд (+) / назад", "мм", 0.5), ("ml", "Сдвиг в сторону (+ лат.)", "мм", 0.5),
                  ("size", "Размер", "", 1), ("ins", "Вкладыш", "мм", 1)]
        for bone, title, rows in (("fem", "Бедренный компонент", rows_f), ("tib", "Тибиальный компонент", rows_t)):
            self.section(lay, title)
            g = qt.QGridLayout()
            g.setSpacing(2)
            for r, (key, name, unit, step) in enumerate(rows):
                g.addWidget(qt.QLabel(name), r, 0)
                bm = qt.QPushButton("−")
                bp = qt.QPushButton("+")
                for b in (bm, bp):
                    b.setFixedWidth(30)
                    b.setAutoRepeat(True)
                    b.setAutoRepeatDelay(400)
                    b.setAutoRepeatInterval(120)
                val = qt.QLabel("—")
                val.setAlignment(qt.Qt.AlignCenter)
                val.setMinimumWidth(64)
                val.setStyleSheet("font-family:monospace;font-weight:bold")
                bm.connect("clicked()", lambda b=bone, k=key, s=step: self.on_nudge(b, k, -s))
                bp.connect("clicked()", lambda b=bone, k=key, s=step: self.on_nudge(b, k, s))
                g.addWidget(bm, r, 1)
                g.addWidget(val, r, 2)
                g.addWidget(bp, r, 3)
                self.nudge[(bone, key)] = (val, bm, bp)
            lay.addLayout(g)
            if bone == "fem":
                row = qt.QHBoxLayout()
                row.addWidget(qt.QLabel("Ротация относительно:"))
                self.rotRef = qt.QComboBox()
                self.rotRef.addItems(["TEA (надмыщелковая ось)", "PCA (задние мыщелки)"])
                self.rotRef.connect("currentIndexChanged(int)", self.on_rot_ref)
                row.addWidget(self.rotRef)
                lay.addLayout(row)
        self.section(lay, "Резекции, мм")
        self.resLabel = qt.QLabel("")
        self.resLabel.setStyleSheet("font-family:monospace;font-size:12px")
        lay.addWidget(self.resLabel)
        self.section(lay, "Вид")
        # слои складываются: кость (целая / после резекции / нет) + импланты + удаляемая кость
        self.vBone, self.vImpl, self.vRemoved = "whole", True, True
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Кость:"))
        self.boneBtns = {}
        self._boneGroup = qt.QButtonGroup()
        self._boneGroup.setExclusive(True)
        for mode, name in (("whole", "Целая"), ("after", "После резекции"), ("none", "Скрыть")):
            b = qt.QPushButton(name)
            b.setCheckable(True)
            b.setChecked(mode == self.vBone)
            b.connect("clicked()", lambda m=mode: self.set_view(bone=m))
            self._boneGroup.addButton(b)
            row.addWidget(b)
            self.boneBtns[mode] = b
        lay.addLayout(row)
        row = qt.QHBoxLayout()
        self.implChk = qt.QCheckBox("Импланты")
        self.implChk.setChecked(True)
        self.implChk.connect("toggled(bool)", lambda on: self.set_view(impl=on))
        self.removedChk = qt.QCheckBox("Удаляемая кость (красным)")
        self.removedChk.setChecked(True)
        self.removedChk.connect("toggled(bool)", lambda on: self.set_view(removed=on))
        row.addWidget(self.implChk)
        row.addWidget(self.removedChk)
        row.addStretch(1)
        lay.addLayout(row)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Быстро:"))
        for name, kw, tip in (("Всё", dict(bone="whole", impl=True, removed=True), "Целая кость, удаляемая часть красным, импланты"),
                              ("Импланты", dict(bone="none", impl=True, removed=False), "Только импланты"),
                              ("Резекция", dict(bone="after", impl=False, removed=False), "Кость после резекции без имплантов"),
                              ("Удаляемое", dict(bone="none", impl=False, removed=True), "Только удаляемая кость"),
                              ("Посадка", dict(bone="after", impl=True, removed=False), "Кость после резекции с имплантами")):
            b = qt.QPushButton(name)
            b.setToolTip(tip)
            b.connect("clicked()", lambda kw=kw: self.set_view(**kw))
            row.addWidget(b)
        lay.addLayout(row)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Прозрачность кости"))
        self.opacity = ctk.ctkSliderWidget()
        self.opacity.minimum, self.opacity.maximum, self.opacity.singleStep = 10, 100, 5
        self.opacity.value = 80
        self.opacity.connect("valueChanged(double)", self.on_opacity)
        row.addWidget(self.opacity)
        lay.addLayout(row)
        row = qt.QHBoxLayout()
        br = qt.QPushButton("Сбросить план")
        br.connect("clicked()", self.on_reset_plan)
        row.addWidget(br)
        lay.addLayout(row)
        self.planWarn = qt.QLabel("")
        self.planWarn.setObjectName("warn")
        self.planWarn.setWordWrap(True)
        lay.addWidget(self.planWarn)

    def build_summary(self, lay):
        """Как экран AIMOOE «整体计划»: данные пациента и импланта, размеры, таблицы плана, утверждение с замком."""
        def kv_table(rows):
            t = qt.QTableWidget(len(rows), 2)
            t.horizontalHeader().hide()
            t.verticalHeader().hide()
            t.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
            t.horizontalHeader().setStretchLastSection(True)
            t.setShowGrid(False)
            t.setFixedHeight(22 * len(rows) + 4)
            for r, name in enumerate(rows):
                it = qt.QTableWidgetItem(name)
                it.setForeground(qt.QBrush(qt.QColor("#8fa3b5")))
                t.setItem(r, 0, it)
                t.setRowHeight(r, 22)
            t.setColumnWidth(0, 150)
            return t
        self.section(lay, "Данные пациента")
        self.caseRows = ["ID пациента", "Имя", "ID исследования", "Дата исследования", "Описание исследования",
                         "Номер серии", "Описание серии", "Колено"]
        self.caseTable = kv_table(self.caseRows)
        lay.addWidget(self.caseTable)
        self.section(lay, "Имплант")
        self.implRows = ["Модель", "Тип", "Сторона"]
        self.implTable = kv_table(self.implRows)
        lay.addWidget(self.implTable)
        row = qt.QHBoxLayout()
        self.femSizeTile = qt.QLabel("Бедро\n—")
        self.tibSizeTile = qt.QLabel("Голень\n—")
        for w in (self.femSizeTile, self.tibSizeTile):
            w.setAlignment(qt.Qt.AlignCenter)
            w.setStyleSheet("background:#1f6f8b;color:white;font-weight:bold;font-size:14px;padding:6px;border-radius:3px")
            row.addWidget(w)
        lay.addLayout(row)
        self.section(lay, "План")
        self.sumTable = qt.QTableWidget()
        self.sumTable.setColumnCount(3)
        self.sumTable.setHorizontalHeaderLabels(["Параметр", "До операции", "План"])
        self.sumTable.verticalHeader().hide()
        self.sumTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.sumTable.setMinimumHeight(330)
        self.sumTable.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.sumTable)
        row = qt.QHBoxLayout()
        row.addWidget(qt.QLabel("Вид:"))
        self.sumLayers = ("after", True, False)          # по умолчанию — посадка: кость после резекции + импланты
        self.sumViewBtns = []
        grp = qt.QButtonGroup()
        grp.setExclusive(True)
        for name, lay_, tip in (("Посадка", ("after", True, False), "Кость после резекции с имплантами"),
                                ("До операции", ("whole", False, False), "Целые кости без имплантов"),
                                ("Резекция", ("after", False, False), "Кость после резекции без имплантов"),
                                ("Удаляемое", ("whole", True, True), "Целая кость, удаляемая часть красным, импланты")):
            b = qt.QPushButton(name)
            b.setCheckable(True)
            b.setChecked(lay_ == self.sumLayers)
            b.setToolTip(tip)
            b.connect("clicked()", lambda l=lay_: self.on_sum_layers(l))
            grp.addButton(b)
            row.addWidget(b)
        self._sumGroup = grp
        lay.addLayout(row)
        self.cutChk = qt.QCheckBox("Линии резов на 3D-виде (жёлтые — бедро, голубые — голень)")
        self.cutChk.setChecked(True)
        self.cutChk.connect("toggled(bool)", lambda on: self.step == "summary" and self.logic.update_cut_lines(self.logic.res, on))
        lay.addWidget(self.cutChk)
        self.sumWarn = qt.QLabel("")
        self.sumWarn.setObjectName("warn")
        self.sumWarn.setWordWrap(True)
        lay.addWidget(self.sumWarn)
        form = qt.QFormLayout()
        self.surgeon = qt.QLineEdit()
        self.surgeon.connect("editingFinished()", self.on_surgeon)
        form.addRow("Хирург:", self.surgeon)
        lay.addLayout(form)
        row = qt.QHBoxLayout()
        self.approveBtn = qt.QPushButton("Утвердить план")
        self.approveBtn.setObjectName("primary")
        self.approveBtn.connect("clicked()", self.on_approve)
        self.unlockBtn = qt.QPushButton("🔒 Снять блокировку")
        self.unlockBtn.setToolTip("Разблокировать утверждённый план для правки")
        self.unlockBtn.connect("clicked()", self.on_unlock)
        row.addWidget(self.approveBtn, 2)
        row.addWidget(self.unlockBtn, 1)
        lay.addLayout(row)
        self.approvedLabel = qt.QLabel("")
        self.approvedLabel.setWordWrap(True)
        lay.addWidget(self.approvedLabel)
        self.section(lay, "Экспорт (после утверждения)")
        g = qt.QGridLayout()
        self.exportBtns = []
        for i, (name, fn) in enumerate((("Всё в папку…", self.export_all), ("План JSON…", self.export_json),
                                        ("Отчёт PDF…", self.export_pdf), ("STL костей и имплантов…", self.export_stl),
                                        ("Сцена Slicer .mrb…", self.export_mrb))):
            b = qt.QPushButton(name)
            b.connect("clicked()", fn)
            g.addWidget(b, i // 2, i % 2)
            self.exportBtns.append(b)
        lay.addLayout(g)

    # ------------------------------------------------------------------ сцена
    def init_scene(self):
        self.logic.lm_nodes()
        self.logic.reg_nodes()
        pn = scene.node_by_name(N["place"], "vtkMRMLMarkupsFiducialNode")
        if pn is None:
            pn = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", N["place"])
            pn.CreateDefaultDisplayNodes()
            pn.SetHideFromEditors(True)
        self.placeNode = pn
        self.removeObservers(self.on_placed)
        self.removeObservers(self.on_point_modified)
        self.addObserver(pn, slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self.on_placed)
        for node in self.logic.lm_nodes() + self.logic.reg_nodes():
            self.addObserver(node, slicer.vtkMRMLMarkupsNode.PointModifiedEvent, self.on_point_modified)
        scene.register_plan_layout()
        s = self.logic.state()
        for role, c in self.volSel.items():
            c.blockSignals(True)
            c.setCurrentNode(self.logic.volume(role))
            c.blockSignals(False)
        for rb, v in ((self.sideL, "L"), (self.sideR, "R")):
            rb.blockSignals(True)
            rb.setAutoExclusive(False)
            rb.setChecked(s["side"] == v)
            rb.setAutoExclusive(True)
            rb.blockSignals(False)
        self.femurOpt.blockSignals(True)
        self.femurOpt.setChecked(s["noHip"])
        self.femurOpt.blockSignals(False)
        self.tibiaOpt.blockSignals(True)
        self.tibiaOpt.setChecked(s["noAnkle"])
        self.tibiaOpt.blockSignals(False)
        self.surgeon.setText(s.get("surgeon", ""))
        self.bridgeChk.blockSignals(True)
        self.bridgeChk.setChecked(s.get("bridge", True))
        self.bridgeChk.blockSignals(False)
        self.rotRef.blockSignals(True)
        self.rotRef.setCurrentIndex(1 if s["plan"]["fem"].get("rotRef") == "PCA" else 0)
        self.rotRef.blockSignals(False)

    def on_scene_closed(self, *a):
        self.stop_placing()
        self.logic.res = None
        self.step = "patient"
        for key in N:
            setattr(self.logic, "_node_" + key, None)
        if self.parent.isEntered:
            qt.QTimer.singleShot(0, lambda: (self.init_scene(), self.go("patient")))

    def on_scene_loaded(self, *a):
        """После загрузки .mrb оставить узлы из файла (последние добавленные), пустые — удалить."""
        for key, cls in (("femLM", "vtkMRMLMarkupsFiducialNode"), ("tibLM", "vtkMRMLMarkupsFiducialNode"),
                         ("femReg", "vtkMRMLMarkupsFiducialNode"), ("tibReg", "vtkMRMLMarkupsFiducialNode"),
                         ("place", "vtkMRMLMarkupsFiducialNode"), ("femur", "vtkMRMLModelNode"),
                         ("tibia", "vtkMRMLModelNode"), ("femProx", "vtkMRMLModelNode"),
                         ("tibDist", "vtkMRMLModelNode"), ("femBridge", "vtkMRMLModelNode"),
                         ("tibBridge", "vtkMRMLModelNode"), ("femComp", "vtkMRMLModelNode"), ("tray", "vtkMRMLModelNode"),
                         ("insert", "vtkMRMLModelNode"), ("hip", "vtkMRMLModelNode"),
                         ("platCircle", "vtkMRMLMarkupsClosedCurveNode")):
            same = [n for n in slicer.util.getNodesByClass(cls) if n.GetName() == N[key]]
            for n in same[:-1]:
                slicer.mrmlScene.RemoveNode(n)
            setattr(self.logic, "_node_" + key, None)
        self.logic.res = None
        if self.parent.isEntered:
            self.init_scene()
            self.go(self.step)

    # ------------------------------------------------------------------ шаги
    def step_ready(self):
        """Какие шаги доступны и какие выполнены."""
        s = self.logic.state()
        fem, tib = self.logic.landmarks()
        has_vol = self.logic.volume("knee") is not None and s["side"] is not None
        has_models = self.logic.bone("femur") is not None and self.logic.bone("tibia") is not None
        fem_need = ["shaftP" if s["noHip"] else "hip", "knee", "medEpi", "latEpi"] + list(core.FEM_AUTO)
        tib_need = ["plateau", "shaftD" if s["noAnkle"] else "ankle", "tub", "pcl"] + list(core.TIB_AUTO)
        fem_ok = all(k in fem for k in fem_need)
        tib_ok = all(k in tib for k in tib_need)
        fr, tr = self.logic.reg_nodes()
        freg_ok = len(scene.get_points(fr)) == 5
        treg_ok = len(scene.get_points(tr)) == 5
        plan_ok = fem_ok and tib_ok and has_models
        done = dict(patient=has_vol, recon=has_models, femax=fem_ok, tibax=tib_ok, femreg=freg_ok, tibreg=treg_ok,
                    implant=plan_ok and bool(s.get("implantConfirmed")), summary=bool(s.get("approved")))
        enabled = dict(patient=True, recon=has_vol, femax=has_models, tibax=has_models, femreg=has_models,
                       tibreg=has_models, implant=plan_ok, summary=plan_ok)
        return enabled, done

    def update_step_buttons(self):
        en, done = self.step_ready()
        for key, title in STEPS:
            for bdict in (self.stepButtons, getattr(self, "tbButtons", {})):
                b = bdict.get(key)
                if b is None:
                    continue
                b.setEnabled(en[key])
                b.setText(("✓ " if done[key] else "") + title)
                b.setChecked(key == self.step)
        keys = [k for k, _ in STEPS]
        i = keys.index(self.step)
        self.backBtn.setEnabled(i > 0)
        nxt = keys[i + 1] if i + 1 < len(keys) else None
        self.nextBtn.setEnabled(bool(nxt and en[nxt] and (done[self.step] or self.step == "implant")))
        self.nextBtn.setText("Далее →" if nxt else "Готово")

    def move(self, d):
        keys = [k for k, _ in STEPS]
        i = keys.index(self.step) + d
        if 0 <= i < len(keys):
            if self.step == "implant" and d > 0:
                s = self.logic.state()
                s["implantConfirmed"] = True
                self.logic.save(s)
            self.go(keys[i])

    def go(self, key):
        en, _ = self.step_ready()
        if not en.get(key, False):
            key = "patient"
        self.stop_placing()
        if key != "summary":
            self.summary_view(None, False)
        self.step = key
        self.stack.setCurrentWidget(self.pages[key])
        self.set_msg("")
        getattr(self, "enter_" + key)()
        self.update_patient_label()
        self.update_step_buttons()

    def set_msg(self, text):
        self.msg.setText(text)
        self.msg.setVisible(bool(text))

    def update_patient_label(self):
        s = self.logic.state()
        p = scene.patient_info(self.logic.volume("knee"))
        side = {"L": "левое колено", "R": "правое колено"}.get(s["side"], "сторона не указана")
        name = p.get("name") or (self.logic.volume("knee").GetName() if self.logic.volume("knee") else "Пациент не выбран")
        lock = "   🔒 план утверждён" if s.get("approved") else ""
        self.patientLabel.setText(f"{name} · {side}{lock}")
        if getattr(self, "tbInfo", None) is not None:
            u = current_user()
            parts = [f"Пациент: {name}"]
            if p.get("id"):
                parts.append(f"ID {p['id']}")
            parts.append(side)
            parts.append(f"Врач: {u['name']}" if u else "Врач не выбран")
            self.tbInfo.setText("   ·   ".join(parts) + lock)

    # ------------------------------------------------------------------ видимость
    def show_models(self, femur=True, tibia=True, components=False, hip=True, reg=None, lm=True, parts=True):
        bridge = self.logic.state().get("bridge", True)
        for key, vis in (("femProx", femur and parts), ("tibDist", tibia and parts),
                         ("femBridge", femur and parts and bridge), ("tibBridge", tibia and parts and bridge)):
            m = scene.node_by_name(N[key], "vtkMRMLModelNode")
            if m and m.GetDisplayNode():
                m.GetDisplayNode().SetVisibility(vis)
        for key, vis in (("femur", femur), ("tibia", tibia)):
            m = self.logic.bone(key)
            if m and m.GetDisplayNode():
                m.GetDisplayNode().SetVisibility(vis)
                m.GetDisplayNode().SetThresholdEnabled(False)
                if not components:
                    m.GetDisplayNode().SetScalarVisibility(False)
                    m.GetDisplayNode().SetOpacity(1.0)
        for key in ("femComp", "tray", "insert"):
            m = scene.node_by_name(N[key], "vtkMRMLModelNode")
            if m and m.GetDisplayNode():
                m.GetDisplayNode().SetVisibility(components)
        m = scene.node_by_name(N["hip"], "vtkMRMLModelNode")
        if m and m.GetDisplayNode():
            m.GetDisplayNode().SetVisibility(hip)
        f, t = self.logic.lm_nodes()
        for n in (f, t):
            n.GetDisplayNode().SetVisibility(lm)
        fr, tr = self.logic.reg_nodes()
        fr.GetDisplayNode().SetVisibility(reg == "femur")
        tr.GetDisplayNode().SetVisibility(reg == "tibia")
        for key in AXIS_LINES:
            n = scene.node_by_name(N[key], "vtkMRMLMarkupsLineNode")
            if n and n.GetDisplayNode():
                n.GetDisplayNode().SetVisibility(lm)
        n = scene.node_by_name(N["platCircle"], "vtkMRMLMarkupsClosedCurveNode")
        if n and n.GetDisplayNode():
            n.GetDisplayNode().SetVisibility(lm and self.step == "tibax")
        self.logic.hide_cut_lines()
        self.logic.hide_resected()

    def set_layout(self, lid):
        slicer.app.layoutManager().setLayout(lid)

    def show_volume(self, role):
        vol = self.logic.volume(role) or self.logic.volume("knee")
        if vol is not None:
            slicer.util.setSliceViewerLayers(background=vol, foreground=None, label=None, fit=False)

    def jump_to(self, p):
        if p is not None:
            slicer.modules.markups.logic().JumpSlicesToLocation(float(p[0]), float(p[1]), float(p[2]), True, -1)

    def center_on_volume(self, role):
        vol = self.logic.volume(role)
        if vol is None:
            return
        b = [0.0] * 6
        vol.GetRASBounds(b)
        self.jump_to([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])

    def reset_3d(self, tag="1"):
        lm = slicer.app.layoutManager()
        for i in range(lm.threeDViewCount):
            w = lm.threeDWidget(i)
            if w.mrmlViewNode().GetSingletonTag() == tag:
                w.threeDView().resetFocalPoint()
                w.threeDView().resetCamera()

    # ------------------------------------------------------------------ шаг 1: пациент
    def enter_patient(self):
        self.set_layout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        self.show_volume("knee")
        self.update_vol_info()
        self.refresh_plans()

    def on_import_folder(self):
        d = qt.QFileDialog.getExistingDirectory(slicer.util.mainWindow(), "Папка с DICOM пациента")
        if not d:
            return
        with slicer.util.tryWithErrorDisplay("Не удалось загрузить DICOM", waitCursor=True):
            vols = scene.import_dicom_folder(d)
            self.set_msg(f"Загружено серий: {len(vols)}")
            self.on_auto_volumes()

    def on_auto_volumes(self):
        knee, hip, ankle = scene.auto_assign_volumes()
        for role, v in (("knee", knee), ("hip", hip), ("ankle", ankle)):
            self.volSel[role].setCurrentNode(v)
        side = scene.guess_side([knee, hip, ankle])
        s = self.logic.state()
        if side and not s["side"]:
            (self.sideL if side == "L" else self.sideR).setChecked(True)
            self.set_msg(f"Сторона определена по описанию серии: {'левое' if side == 'L' else 'правое'} колено. Проверьте.")
        if knee is None:
            self.set_msg("Серии КТ не найдены. Загрузите папку DICOM.")

    def on_volume(self, role, node):
        if slicer.mrmlScene.IsClosing() or slicer.mrmlScene.IsImporting():
            return
        self.logic.set_volume(role, node)
        if role == "knee" and node is not None:
            self.show_volume("knee")
        self.update_vol_info()
        self.update_patient_label()
        self.update_step_buttons()

    # ---------- список пациентов
    def plans_root(self):
        return setting("plansRoot", "")

    def on_plans_root(self):
        d = qt.QFileDialog.getExistingDirectory(slicer.util.mainWindow(), "Папка с сохранёнными планами", self.plans_root())
        if d:
            set_setting("plansRoot", d)
            self.refresh_plans()

    def refresh_plans(self):
        root = self.plans_root()
        self.plansRootLabel.setText(root or "Папка не выбрана — нажмите «Папка…»")
        self._plans = []
        if root and os.path.isdir(root):
            base = root.rstrip("\\/").count(os.sep)
            for dirpath, dirs, files in os.walk(root):
                if dirpath.count(os.sep) - base >= 3:
                    dirs[:] = []
                for f in files:
                    if f.lower().endswith(".json"):
                        r = core.plan_file_summary(os.path.join(dirpath, f))
                        if r:
                            r["mtime"] = os.path.getmtime(r["path"])
                            self._plans.append(r)
        self._plans.sort(key=lambda r: -r["mtime"])
        self.fill_plans()

    def fill_plans(self):
        t = self.plansTable
        q = (self.plansFilter.text or "").strip().lower()
        rows = [r for r in getattr(self, "_plans", []) if not q or q in str(r["name"]).lower() or q in str(r["id"]).lower()]
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            saved = str(r["saved"])[:16].replace("T", " ") if r["saved"] else datetime.datetime.fromtimestamp(r["mtime"]).strftime("%Y-%m-%d %H:%M")
            vals = [r["name"], r["id"], {"L": "левое", "R": "правое"}.get(r["side"], "—"), saved,
                    ("🔒 утверждён" if r["approved"] else "черновик"), r["surgeon"] or ""]
            for c, v in enumerate(vals):
                it = qt.QTableWidgetItem(str(v))
                it.setToolTip(r["path"])
                if c == 0:
                    it.setData(qt.Qt.UserRole, r["path"])
                t.setItem(i, c, it)
        t.resizeColumnsToContents()

    def selected_plan(self):
        r = self.plansTable.currentRow()
        it = self.plansTable.item(r, 0) if r >= 0 else None
        if it is None:
            self.set_msg("Выберите план в списке.")
            return None
        return it.data(qt.Qt.UserRole)

    def on_show_plan_folder(self):
        p = self.selected_plan()
        if p:
            qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(os.path.dirname(p)))

    def on_open_plan_scene(self):
        p = self.selected_plan()
        if not p:
            return
        folder = os.path.dirname(p)
        stem = os.path.splitext(os.path.basename(p))[0]
        mrb = os.path.join(folder, stem + ".mrb")
        if not os.path.exists(mrb):
            cands = [f for f in os.listdir(folder) if f.lower().endswith(".mrb")]
            mrb = os.path.join(folder, cands[0]) if cands else None
        if not mrb:
            self.set_msg("Рядом с планом нет сцены .mrb. Откройте КТ пациента и нажмите «Применить план к текущей КТ».")
            return
        if not slicer.util.confirmOkCancelDisplay("Текущая сцена будет закрыта (несохранённые изменения пропадут). Открыть план?"):
            return
        with slicer.util.tryWithErrorDisplay("Не удалось открыть сцену", waitCursor=True):
            slicer.mrmlScene.Clear(0)
            slicer.util.loadScene(mrb)
            self.set_msg(f"Открыт сохранённый план: {os.path.basename(mrb)}")

    def on_load_json_file(self):
        p = qt.QFileDialog.getOpenFileName(slicer.util.mainWindow(), "План Кобот TKA", self.plans_root(), "План (*.json)")
        if p:
            self.apply_plan_file(p)

    def on_apply_plan_json(self):
        p = self.selected_plan()
        if p:
            self.apply_plan_file(p)

    def apply_plan_file(self, path):
        """Точки, точки регистрации и параметры плана из JSON — в уже открытую КТ."""
        with slicer.util.tryWithErrorDisplay("Не удалось применить план", waitCursor=True):
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
            r = core.plan_from_json(d)
            if self.logic.volume("knee") is None:
                raise ValueError("Сначала откройте КТ этого пациента (шаг 1). Или откройте сцену .mrb — в ней всё сразу.")
            cur = scene.patient_info(self.logic.volume("knee"))
            fid = (r["patient"] or {}).get("id")
            if fid and cur.get("id") and fid != cur.get("id"):
                if not slicer.util.confirmYesNoDisplay(f"ID пациента в плане ({fid}) не совпадает с открытой КТ ({cur.get('id')}). Всё равно применить?"):
                    return
            s = self.logic.state()
            if s.get("approved") and not slicer.util.confirmYesNoDisplay(
                    "Текущий план утверждён. Заменить его планом из файла (утверждение будет снято)?"):
                return
            ex = r["extra"]
            s["side"] = r["side"] or s["side"]
            s["plan"] = r["plan"]
            s["noHip"] = bool(ex.get("noHip", "shaftP" in r["fem"]))
            s["noAnkle"] = bool(ex.get("noAnkle", "shaftD" in r["tib"]))
            if ex.get("hipR"):
                s["hipR"] = float(ex["hipR"])
            if ex.get("surgeon"):
                s["surgeon"] = ex["surgeon"]
            if ex.get("platLevel"):
                s["platLevel"] = float(ex["platLevel"])
            s["approved"] = None
            s["implantConfirmed"] = True
            self.logic.save(s)
            f, t = self.logic.lm_nodes()
            fr, tr = self.logic.reg_nodes()
            if s["noHip"]:
                scene.add_optional_point(f, "shaftP", "Центр диафиза бедра")
            if s["noAnkle"]:
                scene.add_optional_point(t, "shaftD", "Центр диафиза голени")
            for node in (f, t, fr, tr):
                node.SetLocked(False)
            for node, pts in ((f, r["fem"]), (t, r["tib"]), (fr, r["reg"].get("femur", {})), (tr, r["reg"].get("tibia", {}))):
                for k in scene.get_points(node):      # точки, которых нет в файле, — снять (не оставлять от прошлого плана)
                    if k not in pts:
                        scene.unset_point(node, k)
                for k, p in pts.items():
                    scene.set_point(node, k, p)
            self._lastHip = None
            self.init_scene()
            note = {True: "контрольная сумма совпадает", False: "⚠ файл изменён после сохранения (контрольная сумма не совпадает)",
                    None: "без контрольной суммы"}[r["hash_ok"]]
            # утверждение не переносится: после пересчёта на открытой КТ план надо проверить и утвердить заново
            ap = r["approved"] or {}
            if ap:
                note += f"; в файле план был утверждён {ap.get('at', '')} ({ap.get('surgeon') or 'хирург не указан'}) — проверьте и утвердите заново"
            has_models = self.logic.bone("femur") is not None and self.logic.bone("tibia") is not None
            self.go("summary" if has_models else "recon")
            self.set_msg(f"План загружен ({note})."
                         + ("" if has_models else " Постройте 3D-модели на шаге 2 — точки и параметры уже на месте."))

    def on_side(self, side):
        s = self.logic.state()
        if s["side"] != side:
            s["side"] = side
            s["plan"] = core.default_plan()
            s["approved"] = None
            self.logic.save(s)
        self.update_vol_info()
        self.update_patient_label()
        self.update_step_buttons()

    def update_vol_info(self):
        lines = []
        fors = set()
        for role, title in (("knee", "Колено"), ("hip", "Таз"), ("ankle", "Голеностоп")):
            v = self.logic.volume(role)
            if v is None:
                lines.append(f"{title:<11} —")
                continue
            i = scene.volume_summary(v)
            lines.append(f"{title:<11} z {i['z0']:7.1f}…{i['z1']:7.1f} мм  шаг {i['dz']:.2f}  срезов {i['n']}")
            fr = scene.dicom_value(v, "0020,0052")
            if fr:
                fors.add(fr)
        if len(fors) > 1:
            lines.append("⚠ Серии в разных системах координат (Frame of Reference) — пациент двигался "
                         "или это разные исследования. Центры головки и голеностопа будут неточны.")
        if self.logic.volume("hip") is None:
            lines.append("Нет серии таза — ось бедра будет по диафизу (≈).")
        if self.logic.volume("ankle") is None:
            lines.append("Нет серии голеностопа — ось голени будет по диафизу (≈).")
        self.volInfo.setText("\n".join(lines))

    # ------------------------------------------------------------------ шаг 2: 3D
    def enter_recon(self):
        self.set_layout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        self.show_volume("knee")
        self.show_models(components=False, lm=False)
        self.fill_sources()
        self.auto_sources(force=False)
        self.update_recon_info()

    def source_candidates(self):
        """Все сегменты всех сегментаций и все модели (кроме наших TKA_*) в сцене."""
        out = []
        for seg in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
            sg = seg.GetSegmentation()
            for i in range(sg.GetNumberOfSegments()):
                sid = sg.GetNthSegmentID(i)
                out.append((f"seg|{seg.GetID()}|{sid}", f"{seg.GetName()} › {sg.GetSegment(sid).GetName()}"))
        for m in slicer.util.getNodesByClass("vtkMRMLModelNode"):
            if m.GetName().startswith(scene.PREFIX) or m.GetHideFromEditors() or m.GetPolyData() is None:
                continue
            if m.GetPolyData().GetNumberOfPoints() < 100:
                continue
            out.append((f"model|{m.GetID()}", f"Модель: {m.GetName()}"))
        return out

    def fill_sources(self):
        s = self.logic.state()
        srcs = s.get("sources", {})
        cands = self.source_candidates()
        for key, (st, combo, btn) in self.regionUi.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("— нет —", "")
            for data, label in cands:
                combo.addItem(label, data)
            i = combo.findData(srcs.get(key, ""))
            combo.setCurrentIndex(max(i, 0))
            combo.blockSignals(False)

    def current_sources(self):
        return {k: (combo.itemData(combo.currentIndex) or "") for k, (st, combo, btn) in self.regionUi.items()}

    def on_source_chosen(self, key):
        s = self.logic.state()
        s["sources"] = self.current_sources()
        self.logic.save(s)
        self.update_recon_info()

    def auto_sources(self, force=False):
        """Подбор по названиям (прокс/дист, бедро/голень), затем по положению относительно серий КТ."""
        import re
        cands = self.source_candidates()
        cur = self.current_sources()
        taken = set() if force else {v for v in cur.values() if v}
        if not cands or (not force and all(cur[k] for k, *_ in REGIONS if k in ("femDist", "tibProx"))):
            return
        pats = {"femProx": (r"прокс|prox", r"бедр|fem"), "femDist": (r"дист|dist", r"бедр|fem"),
                "tibProx": (r"прокс|prox", r"голен|tib|больш"), "tibDist": (r"дист|dist", r"голен|tib|больш")}
        pick = {}
        for key, (a, b) in pats.items():
            for data, label in cands:
                low = label.lower()
                if re.search(a, low) and re.search(b, low) and data not in pick.values() and data not in taken:
                    pick[key] = data
                    break
        # по положению: центр по высоте внутри диапазона серии
        geo = []
        for data, label in cands:
            if data in pick.values() or data in taken:
                continue
            try:
                pd, _ = self.logic.source_polydata(data)
            except ValueError:
                continue
            if pd is None or pd.GetNumberOfPoints() < 500:
                continue
            b = pd.GetBounds()
            geo.append((data, label.lower(), (b[4] + b[5]) / 2, (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4])))
        def in_range(role, z):
            v = self.logic.volume(role)
            if v is None:
                return False
            i = scene.volume_summary(v)
            return i["z0"] - 5 <= z <= i["z1"] + 5
        for role, key in (("hip", "femProx"), ("ankle", "tibDist")):
            if key not in pick:
                c = [g for g in geo if in_range(role, g[2])]
                if c:
                    best = max(c, key=lambda g: g[3])
                    pick[key] = best[0]
                    geo.remove(best)
        knee = sorted([g for g in geo if in_range("knee", g[2]) or self.logic.volume("knee") is None],
                      key=lambda g: -g[3])[:2]
        if len(knee) == 2 and "femDist" not in pick and "tibProx" not in pick:
            hi, lo = sorted(knee, key=lambda g: -g[2])
            pick["femDist"], pick["tibProx"] = hi[0], lo[0]
        elif knee and ("femDist" in pick) != ("tibProx" in pick):
            pick["tibProx" if "femDist" in pick else "femDist"] = knee[0][0]
        for key, data in pick.items():
            if force or not cur.get(key):
                combo = self.regionUi[key][1]
                i = combo.findData(data)
                if i >= 0:
                    combo.setCurrentIndex(i)
        s = self.logic.state()
        s["sources"] = self.current_sources()
        self.logic.save(s)
        self.update_recon_info()

    def on_load_stl(self):
        files = qt.QFileDialog.getOpenFileNames(slicer.util.mainWindow(), "STL костей", "", "Модели (*.stl *.obj *.vtk *.ply)")
        for f in files:
            slicer.util.loadModel(f)
        if files:
            self.fill_sources()
            self.auto_sources(force=False)

    def on_segment_region(self, key):
        """Сегментация участка: своя сегментация на каждую серию КТ (таз, колено, голеностоп)."""
        title, role = next((t, r) for k, t, r, *_ in REGIONS if k == key)
        vol = self.logic.volume(role)
        if vol is None:
            self.set_msg(f"Нет серии «{ROLE_TITLE[role]}» — выберите её на шаге 1.")
            return
        name = f"Сегментация · {ROLE_TITLE[role]}"
        seg = scene.node_by_name(name, "vtkMRMLSegmentationNode")
        if seg is None:
            seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
            seg.CreateDefaultDisplayNodes()
            seg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
        sg = seg.GetSegmentation()
        sid = sg.GetSegmentIdBySegmentName(title)
        if not sid:
            bone = next(b for k, t, r, m, b, req in REGIONS if k == key)
            sid = sg.AddEmptySegment("", title, scene.COLORS[bone])
        combo = self.regionUi[key][1]
        self.fill_sources()
        i = combo.findData(f"seg|{seg.GetID()}|{sid}")
        if i >= 0:
            combo.setCurrentIndex(i)
            self.on_source_chosen(key)
        slicer.util.setSliceViewerLayers(background=vol, fit=True)
        slicer.util.selectModule("SegmentEditor")
        try:
            ed = slicer.modules.segmenteditor.widgetRepresentation().self().editor
            ed.setSegmentationNode(seg)
            ed.setSourceVolumeNode(vol)
            ed.setCurrentSegmentID(sid)
        except Exception:
            pass

    # ---------- ИИ-сегментация
    def on_ai_backend(self, i):
        ai.put("backend", "totalseg" if i == 1 else "nnunet")
        self.aiNn.setVisible(i == 0)
        self.aiTs.setVisible(i == 1)
        if i == 1:
            self.aiInfo.setText("" if ai.totalseg_available() else
                                "Расширение TotalSegmentator не установлено: View → Extensions Manager → TotalSegmentator.")
        else:
            py = ai.get("python")
            self.aiInfo.setText(f"Python: {py}" if py else
                                ("nnU-Net установлен в Slicer." if ai.nnunet_in_slicer() else
                                 "nnU-Net в Slicer не установлен — нажмите «Установить» или укажите свой Python."))

    def on_ai_install(self):
        if not slicer.util.confirmOkCancelDisplay("Будут скачаны и установлены PyTorch и nnunetv2 (несколько ГБ). Продолжить?"):
            return
        with slicer.util.tryWithErrorDisplay("Не удалось установить nnU-Net", waitCursor=True):
            if ai.install_nnunet():
                self.on_ai_backend(0)
                self.set_msg("nnU-Net установлен.")

    def on_ai_segment(self):
        s = self.logic.state()
        if s.get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        if not s["side"]:
            self.set_msg("Укажите оперируемое колено на шаге 1.")
            return
        for key, e in getattr(self, "aiEdits", {}).items():
            ai.put(key, e.text.strip())
        backend = "totalseg" if self.aiBackend.currentIndex == 1 else "nnunet"
        roles = [r for r in ("knee", "hip", "ankle") if self.aiRoles[r].isChecked() and self.logic.volume(r) is not None]
        if not roles:
            self.set_msg("Нет выбранных серий КТ.")
            return
        picked, notes, ok = {}, [], False
        with slicer.util.tryWithErrorDisplay("ИИ-сегментация не удалась", waitCursor=True):
            for role in roles:
                vol = self.logic.volume(role)
                wanted = [(k, t, b) for k, t, r, m, b, req in REGIONS if r == role]
                if backend == "nnunet":
                    masks = ai.nnunet_masks(vol)
                else:
                    masks, errs = ai.totalseg_masks(vol, s["side"], {b for k, t, b in wanted})
                    notes += errs
                out = {}
                for key, title, bone in wanted:
                    m = masks.get(bone)
                    if m is None or not m.any():
                        notes.append(f"{title}: нейросеть не нашла кость")
                        continue
                    out[title] = (ai.side_filter(m, vol, s["side"]), scene.COLORS[bone])
                if not out:
                    continue
                seg, ids = ai.write_segments(vol, f"ИИ · {ROLE_TITLE[role]}", out)
                for key, title, bone in wanted:
                    if title in ids:
                        picked[key] = f"seg|{seg.GetID()}|{ids[title]}"
            if not picked:
                raise RuntimeError("Ни один участок не получен.\n" + "\n".join(notes))
            self.fill_sources()
            for key, data in picked.items():
                combo = self.regionUi[key][1]
                i = combo.findData(data)
                if i >= 0:
                    combo.setCurrentIndex(i)
            s = self.logic.state()
            s["sources"] = self.current_sources()
            self.logic.save(s)
            self.update_recon_info()
            ok = True
        if ok and picked:
            src = self.current_sources()
            if src.get("femDist") and src.get("tibProx"):
                self.on_build_models()
            self.aiInfo.setText(f"Получено участков: {len(picked)}." + (" " + "; ".join(notes) if notes else "")
                                + " Проверьте контуры на срезах; поправить можно кнопкой «Сегментировать».")

    def on_ai_export(self):
        src = self.current_sources()
        cases = []
        pid = scene.patient_info(self.logic.volume("knee")).get("id") or (
            self.logic.volume("knee").GetName() if self.logic.volume("knee") else "")
        for role in ("knee", "hip", "ankle"):
            vol = self.logic.volume(role)
            if vol is None:
                continue
            labels = {}
            for key, title, r, model, bone, req in REGIONS:
                if r != role or not src.get(key, "").startswith("seg|"):
                    continue
                _, nid, sid = src[key].split("|")
                node = slicer.mrmlScene.GetNodeByID(nid)
                if node is None:
                    continue
                m = slicer.util.arrayFromSegmentBinaryLabelmap(node, sid, vol)
                if m is not None and m.any():
                    v = 1 if bone == "femur" else 2
                    labels[v] = (labels[v] | (m > 0)) if v in labels else (m > 0)
            if labels:
                cases.append((ai.case_id(pid, role), vol, labels))
        if not cases:
            self.set_msg("Нет сегментов участков (нужны сегменты, а не STL-модели).")
            return
        root = qt.QFileDialog.getExistingDirectory(slicer.util.mainWindow(), "Папка nnUNet_raw", setting("nnRaw", ""))
        if not root:
            return
        set_setting("nnRaw", root)
        with slicer.util.tryWithErrorDisplay("Не удалось сохранить набор", waitCursor=True):
            ds, n = ai.export_training(root, setting("nnDatasetId", "501"), setting("nnDatasetName", "KoboTKA"), cases)
            self.set_msg(f"Добавлено случаев: {len(cases)}. Всего в наборе: {n}. Папка: {ds}")

    def on_build_models(self):
        if self.logic.state().get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        src = self.current_sources()
        with slicer.util.tryWithErrorDisplay("Не удалось построить модели", waitCursor=True):
            if not src["femDist"] or not src["tibProx"]:
                raise ValueError("Выберите хотя бы «Бедро дистально» и «Голень проксимально»")
            used = [v for v in src.values() if v]
            if len(used) != len(set(used)):
                raise ValueError("Один и тот же сегмент выбран для двух участков")
            s = self.logic.state()
            s["sources"] = src
            self.logic.save(s)
            self.logic.build_parts(src)
            self.logic.build_bridges()
            self.show_models(components=False, lm=False)
            self.reset_3d()
            self.update_recon_info()
            self.update_step_buttons()

    def on_bridge_toggled(self, on):
        s = self.logic.state()
        s["bridge"] = bool(on)
        self.logic.save(s)
        if self.logic.bone("femur") is not None:
            self.logic.build_bridges()
            self.show_models(components=False, lm=False)
        self.update_recon_info()

    def update_recon_info(self):
        src = self.current_sources() if hasattr(self, "regionUi") else {}
        lines = []
        for key, title, role, model, bone, required in REGIONS:
            st = self.regionUi[key][0]
            m = scene.node_by_name(N[model], "vtkMRMLModelNode")
            if m is not None and m.GetPolyData() is not None and m.GetPolyData().GetNumberOfPoints():
                st.setText("✓")
                st.setStyleSheet("font-size:15px;color:#3fcf7a")
                b = [0.0] * 6
                m.GetRASBounds(b)
                lines.append(f"{title:<21} {m.GetPolyData().GetNumberOfCells():>7,} треуг.  "
                             f"{scene.model_volume_cm3(m):5.0f} см³  z {b[4]:.0f}…{b[5]:.0f}".replace(",", " "))
            else:
                st.setText("○" if src.get(key) or required else "–")
                st.setStyleSheet("font-size:15px;color:#7d8a98")
        ok = self.logic.bone("femur") is not None and self.logic.bone("tibia") is not None
        self.reconDone.setText("✓" if ok else "○")
        self.reconDone.setStyleSheet("font-size:15px;color:%s" % ("#3fcf7a" if ok else "#7d8a98"))
        for key, title in (("femBridge", "бедро"), ("tibBridge", "голень")):
            m = scene.node_by_name(N[key], "vtkMRMLModelNode")
            if m is not None and m.GetPolyData() is not None:
                b = [0.0] * 6
                m.GetRASBounds(b)
                lines.append(f"Достроено (не КТ), {title}: ~{b[5] - b[4] - 3:.0f} мм")
        self.reconInfo.setText("\n".join(lines) if lines else "Модели ещё не построены.")

    # ------------------------------------------------------------------ шаги 3–4: оси
    def lm_items(self, bone):
        s = self.logic.state()
        items = list(core.FEM_LM if bone == "femur" else core.TIB_LM)
        if bone == "femur" and s["noHip"]:
            items[0] = ("shaftP", "Центр диафиза бедра, проксимально", "Как можно выше по диафизу на КТ колена.")
        if bone == "tibia" and s["noAnkle"]:
            items[1] = ("shaftD", "Центр диафиза голени, дистально", "Как можно ниже по диафизу на КТ колена.")
        return items

    def lm_node(self, bone):
        f, t = self.logic.lm_nodes()
        return f if bone == "femur" else t

    def enter_femax(self):
        self.enter_axis("femur")

    def enter_tibax(self):
        self.enter_axis("tibia")

    def enter_axis(self, bone):
        self.set_layout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        self.show_models(components=False, hip=True, reg=None, lm=True)
        node = self.lm_node(bone)
        s = self.logic.state()
        if bone == "femur" and s["noHip"]:
            scene.add_optional_point(node, "shaftP", "Центр диафиза бедра")
        if bone == "tibia" and s["noAnkle"]:
            scene.add_optional_point(node, "shaftD", "Центр диафиза голени")
        node.SetLocked(bool(s.get("approved")))
        self.refresh_lm_list(bone)
        pts = scene.get_points(node)
        nxt = next((k for k, *_ in self.lm_items(bone) if k not in pts and k not in (core.FEM_AUTO + core.TIB_AUTO)), None)
        if nxt and not s.get("approved"):
            self.start_placing(node, nxt, bone)
        else:
            self.show_volume("knee")
            self.jump_to(pts.get("knee" if bone == "femur" else "plateau"))
        self.refresh_live()

    def refresh_lm_list(self, bone):
        lst = getattr(self, bone + "List")
        node = self.lm_node(bone)
        pts = scene.get_points(node)
        cur = lst.currentItem().data(qt.Qt.UserRole) if lst.currentItem() else (self.active[1] if self.active else None)
        lst.blockSignals(True)
        lst.clear()
        for key, name, hint in self.lm_items(bone):
            auto = key in core.FEM_AUTO + core.TIB_AUTO
            mark = "●" if key in pts else ("○")
            it = qt.QListWidgetItem(f"{mark}  {name}{'  (авто)' if auto and key not in pts else ''}")
            it.setData(qt.Qt.UserRole, key)
            if self.active and self.active[1] == key and self.active[0] is node:
                it.setBackground(qt.QBrush(qt.QColor("#1f6f8b")))
                it.setForeground(qt.QBrush(qt.QColor("white")))
            lst.addItem(it)
            if key == cur:
                lst.setCurrentItem(it)
        lst.blockSignals(False)

    def on_lm_clicked(self, bone, item):
        key = item.data(qt.Qt.UserRole)
        self.show_guide(bone, key)
        node = self.lm_node(bone)
        pts = scene.get_points(node)
        if key in pts:
            self.jump_to(pts[key])
            self.show_volume(self.region_of(key))
        if not self.logic.state().get("approved"):
            self.start_placing(node, key, bone)

    def place_selected(self, bone):
        it = getattr(self, bone + "List").currentItem()
        if it is not None:
            self.start_placing(self.lm_node(bone), it.data(qt.Qt.UserRole), bone)

    def delete_selected(self, bone):
        it = getattr(self, bone + "List").currentItem()
        if it is None or self.logic.state().get("approved"):
            return
        key = it.data(qt.Qt.UserRole)
        scene.unset_point(self.lm_node(bone), key)
        if key == "hip":
            m = scene.node_by_name(N["hip"], "vtkMRMLModelNode")
            if m:
                slicer.mrmlScene.RemoveNode(m)
            self._lastHip = None
        self.refresh_lm_list(bone)
        self.schedule()

    def region_of(self, key):
        return {"hip": "hip", "ankle": "ankle"}.get(key, "knee")

    def on_no_region(self, bone, on):
        if self.logic.state().get("approved"):
            opt = getattr(self, bone + "Opt")
            opt.blockSignals(True)
            opt.setChecked(not on)
            opt.blockSignals(False)
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        s = self.logic.state()
        s["noHip" if bone == "femur" else "noAnkle"] = bool(on)
        self.logic.save(s)
        self.enter_axis(bone)
        self.update_step_buttons()

    def on_auto_all(self, bone):
        """Как в AIMOOE: все точки ставятся сразу, хирург проходит по списку и поправляет."""
        if self.logic.state().get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        s = self.logic.state()
        node = self.lm_node(bone)
        have = scene.get_points(node)
        replace = True
        if have:
            replace = slicer.util.confirmYesNoDisplay(
                "Часть точек уже поставлена. Заменить их автоматическими?\n«Нет» — заполнить только пустые.")
        with slicer.util.tryWithErrorDisplay("Не удалось расставить точки", waitCursor=True):
            fem_pts, tib_pts = self.logic.landmarks()
            if bone == "femur":
                prox = scene.model_points(scene.node_by_name(N["femProx"], "vtkMRMLModelNode"))
                out = core.auto_femur_landmarks(s["side"], prox, self.logic.bone_pts("femur"))
                if s["noHip"]:
                    out.pop("hip", None)
                if "hip" not in out and "hip" not in have and not s["noHip"]:
                    self.set_msg("Центр головки не найден автоматически (нет модели «Бедро проксимально»). Поставьте его вручную на серии таза.")
            else:
                dist = scene.model_points(scene.node_by_name(N["tibDist"], "vtkMRMLModelNode"))
                out = core.auto_tibia_landmarks(s["side"], self.logic.bone_pts("tibia"), dist, fem_pts)
                if s["noAnkle"]:
                    out.pop("ankle", None)
                if "ankle" in tib_pts and not replace:
                    out.pop("ankle", None)
            n = 0
            for k, p in out.items():
                if replace or k not in have:
                    scene.set_point(node, k, p)
                    n += 1
            if bone == "femur" and "hip" in out and (replace or "hip" not in have):
                self.logic.refine_hip()
            self.stop_placing()
            self.refresh_lm_list(bone)
            self.schedule()
            self._reviewIdx = -1
            missing = [nm for k, nm, h in self.lm_items(bone) if k not in scene.get_points(node)]
            msg = f"Поставлено точек: {n}. Начальное приближение — проверьте каждую кнопкой «Проверить следующую ▶»."
            if missing:
                msg += " Не найдены: " + ", ".join(missing) + " — поставьте вручную."
            getattr(self, bone + "Hint").setText(msg)

    def show_guide(self, bone, key):
        lbl = getattr(self, bone + "Guide", None)
        if lbl is None:
            return
        side = self.logic.state().get("side") or "L"
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Resources", "Guides")
        path = os.path.join(d, f"{key}.png" if side == "L" else f"{key}_R.png")
        if not os.path.exists(path):
            lbl.hide()
            return
        pm = qt.QPixmap(path)
        lbl.setPixmap(pm.scaled(200, 200, qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation))
        lbl.show()

    def update_hip_sphere(self, fem):
        """Сфера головки следует за точкой (перетаскивание центра), радиус — из состояния."""
        s = self.logic.state()
        hip = fem.get("hip")
        r = s.get("hipR")
        if hasattr(self, "hipRLabel"):
            self.hipRLabel.setText(f"{r:.1f} мм" if r else "—")
        if hip is None or not r:
            return
        last = getattr(self, "_lastHip", None)
        if last is not None and np.allclose(last[0], hip, atol=0.05) and abs(last[1] - r) < 1e-6:
            return
        self._lastHip = (np.array(hip), r)
        self.logic.show_hip_sphere(hip, r)

    def on_hip_radius(self, d):
        s = self.logic.state()
        if s.get("approved"):
            return
        fem, _ = self.logic.landmarks()
        if "hip" not in fem:
            self.set_msg("Сначала поставьте центр головки бедра.")
            return
        s["hipR"] = float(min(max((s.get("hipR") or 24.0) + d, 12.0), 35.0))
        self.logic.save(s)
        self.update_hip_sphere(fem)

    def on_plat_level(self, d):
        s = self.logic.state()
        s["platLevel"] = float(min(max(s.get("platLevel", 6.0) + d, 2.0), 15.0))
        self.logic.save(s)
        self.schedule()

    def on_plateau_to_circle(self):
        s = self.logic.state()
        if s.get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        pc = getattr(self, "_platCircle", None)
        if pc is None:
            self.set_msg("Круг плато ещё не построен: нужны центр голени и центр голеностопа (или диафиза).")
            return
        scene.set_point(self.lm_node("tibia"), "plateau", pc["top"])
        self.refresh_lm_list("tibia")
        self.schedule()

    def on_next_point(self, bone):
        """Перейти к следующей точке списка: срезы и 3D показывают её, подсказка — что проверить."""
        items = self.lm_items(bone)
        node = self.lm_node(bone)
        pts = scene.get_points(node)
        self._reviewIdx = (getattr(self, "_reviewIdx", -1) + 1) % len(items)
        key, name, hint = items[self._reviewIdx]
        self.show_guide(bone, key)
        lst = getattr(self, bone + "List")
        lst.setCurrentRow(self._reviewIdx)
        self.stop_placing()
        if key in pts:
            self.show_volume(self.region_of(key))
            self.jump_to(pts[key])
            getattr(self, bone + "Hint").setText(
                f"{self._reviewIdx + 1}/{len(items)}  {name}. {hint} Если точка не на месте — перетащите её мышью "
                "на срезе или в 3D, либо нажмите «Поставить точку».")
        else:
            self.start_placing(node, key, bone)

    def on_auto_lm(self, bone):
        if self.logic.state().get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        s = self.logic.state()
        fem, tib = self.logic.landmarks()
        if bone == "femur":
            Pf = self.logic.bone_pts("femur")
            out = core.auto_femur_points(fem, s["side"], Pf) if Pf is not None else {}
            if not out:
                self.set_msg("Сначала поставьте центр головки (или диафиза), центр бедра в колене и оба надмыщелка.")
                return
        else:
            Pt = self.logic.bone_pts("tibia")
            out = core.auto_tibia_points(tib, fem, s["side"], Pt) if Pt is not None else {}
            if not out:
                self.set_msg("Сначала поставьте центр голени, голеностоп (или диафиз), бугристость и ЗКС.")
                return
        node = self.lm_node(bone)
        for k, p in out.items():
            scene.set_point(node, k, p)
        self.set_msg("Точки найдены автоматически — проверьте их на срезах и в 3D, при необходимости перетащите.")
        self.refresh_lm_list(bone)
        self.schedule()

    def on_refine_hip(self):
        if self.logic.state().get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        r = self.logic.refine_hip()
        if r is None:
            self.set_msg("Не удалось уточнить: кликните ближе к центру головки на серии таза.")
        else:
            self.set_msg(f"Центр головки уточнён по сфере: радиус {r[1]:.1f} мм, отклонение {r[2]:.1f} мм.")
        self.schedule()

    # ---------- постановка точек (через временный узел: клик → точка переносится в нужный слот)
    def start_placing(self, node, key, bone):
        self.active = (node, key, bone)
        self.placeNode.RemoveAllControlPoints()
        sel = slicer.app.applicationLogic().GetSelectionNode()
        sel.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")
        sel.SetActivePlaceNodeID(self.placeNode.GetID())
        inter = slicer.app.applicationLogic().GetInteractionNode()
        inter.SetPlaceModePersistence(0)
        inter.SetCurrentInteractionMode(inter.Place)
        region = self.region_of(key)
        self.show_volume(region)
        pts = scene.get_points(node)
        if key in pts:
            self.jump_to(pts[key])
        elif region != "knee":
            self.center_on_volume(region)
        is_lm = node in self.logic.lm_nodes()
        src = self.lm_items(bone) if is_lm else [(k, n, "") for k, n in core.REG_POINTS[bone]]
        items = {k: (n, h) for k, n, h in src}
        name, h = items.get(key, (key, ""))
        text = f"Поставьте: {name}. {h}".strip()
        if is_lm:
            self.show_guide(bone, key)
        hint = getattr(self, bone + "Hint", None) if is_lm else None
        if hint is not None:
            hint.setText(text)
        else:
            self.set_msg(text)
        if is_lm:
            self.refresh_lm_list(bone)
        else:
            self.refresh_reg_list(bone)

    def stop_placing(self):
        self.active = None
        try:
            inter = slicer.app.applicationLogic().GetInteractionNode()
            inter.SetCurrentInteractionMode(inter.ViewTransform)
        except Exception:
            pass

    def on_placed(self, caller, event):
        qt.QTimer.singleShot(0, self._consume_placed)

    def _consume_placed(self):
        pn = self.placeNode
        if pn.GetNumberOfControlPoints() == 0:
            return
        p = [0.0, 0.0, 0.0]
        pn.GetNthControlPointPositionWorld(pn.GetNumberOfControlPoints() - 1, p)
        pn.RemoveAllControlPoints()
        if self.active is None:
            return
        node, key, bone = self.active
        scene.set_point(node, key, p)
        if key == "hip":
            r = self.logic.refine_hip()
            self.femurHint.setText(f"Центр головки уточнён по сфере: радиус {r[1]:.1f} мм, отклонение {r[2]:.1f} мм. Проверьте сферу на срезах."
                                   if r else "Сфера не найдена — точка оставлена там, где вы кликнули. Кликните ближе к центру головки.")
        is_lm = node in self.logic.lm_nodes()
        pts = scene.get_points(node)
        if is_lm:
            order = [k for k, *_ in self.lm_items(bone)]
            auto = core.FEM_AUTO + core.TIB_AUTO
            nxt = next((k for k in order if k not in pts and k not in auto), None)
            if nxt is None and all(k in pts for k in order if k not in auto) and not any(k in pts for k in auto):
                self.on_auto_lm(bone)
                self.stop_placing()
            elif nxt:
                self.start_placing(node, nxt, bone)
            else:
                self.stop_placing()
            self.refresh_lm_list(bone)
        else:
            order = [k for k, _ in core.REG_POINTS[bone]]
            nxt = next((k for k in order if k not in pts), None)
            if nxt:
                self.start_placing(node, nxt, bone)
            else:
                self.stop_placing()
            self.refresh_reg_list(bone)
        self.schedule()

    def on_point_modified(self, caller, event):
        self.schedule()

    def schedule(self):
        self._timer.start()

    def refresh_live(self):
        """Живой пересчёт показателей после изменения точек."""
        if self._busy:
            return
        self._busy = True
        try:
            s = self.logic.state()
            fem, tib = self.logic.landmarks()
            if s["side"]:
                F, T = core.compute_frames(fem, tib, s["side"])
                m = core.metrics(fem, tib, s["side"])
                ax = " ≈" if m.get("approx") else ""
                f = report.f1
                if self.step in ("femax", "tibax"):
                    self.logic.update_axis_lines(F, T, fem, tib)
                    # крупно в углу 3D-вида, как у AIMOOE
                    big = [f"mLDFA {f(m.get('mLDFA'), '°')}", f"TEA–PCA {f(m.get('TEA_PCA'), '°')}"] if self.step == "femax" \
                        else [f"MPTA {f(m.get('MPTA'), '°')}"]
                    big.append(f"HKA {f(m.get('HKA'), '°')}{ax}")
                    scene.set_corner_text("1", {3: "\n".join(big)})
                    self.update_hip_sphere(fem)
                ft = [f"mLDFA          {f(m.get('mLDFA'), '°')}",
                      f"TEA–PCA        {f(m.get('TEA_PCA'), '°')}",
                      f"Длина бедра    {f(m.get('femLen'), ' мм')}",
                      f"HKA            {core.fmt_hka(m.get('HKA'), m.get('varus', 0)) if 'HKA' in m else '—'}{ax}"]
                if F["ok"] and not F.get("sideOk", True):
                    ft.append("⚠ Надмыщелки не соответствуют стороне — проверьте сторону или точки")
                self._platCircle = None
                if self.step == "tibax":
                    lev = s.get("platLevel", 6.0)
                    self.platLevelLabel.setText(f"{lev:.0f} мм")
                    self._platCircle = self.logic.update_plateau_circle(T, lev)
                pc = self._platCircle
                tt = [f"MPTA           {f(m.get('MPTA'), '°')}",
                      f"Длина голени   {f(m.get('tibLen'), ' мм')}",
                      f"Ротация голени {f(m.get('tibRot'), '°')} (Акаги к AP бедра)",
                      f"HKA            {core.fmt_hka(m.get('HKA'), m.get('varus', 0)) if 'HKA' in m else '—'}{ax}",
                      f"Длина конечн.  {f(m.get('len'), ' мм')}"]
                if pc is not None:
                    tt.append(f"Круг плато     Ø {2 * pc['radius']:.1f} мм (М-Л {pc['ML']:.0f} × П-З {pc['AP']:.0f})")
                    tt.append(f"Центр круга → центр голени {np.linalg.norm(pc['top'] - tib['plateau']):.1f} мм"
                              if "plateau" in tib else "")
                self.femurMetrics.setText("\n".join(ft))
                self.tibiaMetrics.setText("\n".join(tt))
            if self.step in ("femax", "tibax"):
                self.refresh_lm_list("femur" if self.step == "femax" else "tibia")
            if self.step in ("femreg", "tibreg"):
                self.refresh_reg_list("femur" if self.step == "femreg" else "tibia")
            if self.step == "implant":
                self.update_plan_views()
            self.update_step_buttons()
        finally:
            self._busy = False

    # ------------------------------------------------------------------ шаги 5–6: точки регистрации
    def reg_node(self, bone):
        f, t = self.logic.reg_nodes()
        return f if bone == "femur" else t

    def enter_femreg(self):
        self.enter_reg("femur")

    def enter_tibreg(self):
        self.enter_reg("tibia")

    def enter_reg(self, bone):
        self.set_layout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
        self.show_models(femur=(bone == "femur"), tibia=(bone == "tibia"), components=False, hip=False, reg=bone, lm=False,
                         parts=False)
        node = self.reg_node(bone)
        node.SetLocked(bool(self.logic.state().get("approved")))
        self.reset_3d()
        self.refresh_reg_list(bone)
        if not scene.get_points(node):
            self.set_msg("Нажмите «Предложить автоматически» или кликните точку в списке и затем на модели.")

    def refresh_reg_list(self, bone):
        lst = getattr(self, bone + "RegList")
        node = self.reg_node(bone)
        pts = scene.get_points(node)
        cur = lst.currentItem().data(qt.Qt.UserRole) if lst.currentItem() else (self.active[1] if self.active else None)
        lst.blockSignals(True)
        lst.clear()
        for i, (key, name) in enumerate(core.REG_POINTS[bone]):
            it = qt.QListWidgetItem(f"{'●' if key in pts else '○'}  {i + 1}. {name}")
            it.setData(qt.Qt.UserRole, key)
            if self.active and self.active[0] is node and self.active[1] == key:
                it.setBackground(qt.QBrush(qt.QColor("#1f6f8b")))
                it.setForeground(qt.QBrush(qt.QColor("white")))
            lst.addItem(it)
            if key == cur:
                lst.setCurrentItem(it)
        lst.blockSignals(False)

    def on_reg_clicked(self, bone, item):
        if self.logic.state().get("approved"):
            return
        self.start_placing(self.reg_node(bone), item.data(qt.Qt.UserRole), bone)

    def place_reg_selected(self, bone):
        it = getattr(self, bone + "RegList").currentItem()
        if it is not None:
            self.on_reg_clicked(bone, it)

    def on_suggest_reg(self, bone):
        if self.logic.state().get("approved"):
            return
        s = self.logic.state()
        fem, tib = self.logic.landmarks()
        out = scene.suggest_registration(bone, fem, tib, s["side"], self.logic.bone_pts("femur"), self.logic.bone_pts("tibia"))
        if not out:
            self.set_msg("Сначала завершите оси бедра и голени (шаги 3–4).")
            return
        node = self.reg_node(bone)
        for k, p in out.items():
            scene.set_point(node, k, p)
        self.set_msg("Точки предложены — перетащите их на модели, если нужно.")
        self.refresh_reg_list(bone)
        self.update_step_buttons()

    # ------------------------------------------------------------------ шаг 7: имплант
    # ---------- стрелки на видах, как у AIMOOE: ↺ ↻ поворот, ↑ ↓ ← → сдвиг — в направлениях экрана
    VIEW_ANGLE = {"TKA1": ("fem", "vv"), "TKA2": ("fem", "flex"), "TKA3": ("fem", "rot"),
                  "TKA4": ("tib", "vv"), "TKA5": ("tib", "slope"), "TKA6": ("tib", "rot")}

    def install_view_pads(self):
        if not hasattr(self, "_pads"):
            self._pads = {}
        lm = slicer.app.layoutManager()
        for i in range(lm.threeDViewCount):
            w = lm.threeDWidget(i)
            tag = w.mrmlViewNode().GetSingletonTag()
            if tag not in self.VIEW_ANGLE:
                continue
            pad = self._pads.get(tag)
            try:
                if pad is not None and pad.parent() is not None:
                    continue
            except Exception:
                pass
            try:
                bar = w.threeDController().barLayout()
            except Exception as e:
                print("TKAPlanner: не удалось добавить стрелки на вид", tag, e)
                continue
            pad = qt.QWidget()
            hl = qt.QHBoxLayout(pad)
            hl.setContentsMargins(4, 0, 0, 0)
            hl.setSpacing(1)
            bone, key = self.VIEW_ANGLE[tag]
            tips = {"ccw": "Повернуть против часовой", "cw": "Повернуть по часовой",
                    "up": "Сдвинуть вверх (по экрану)", "down": "Сдвинуть вниз", "left": "Сдвинуть влево",
                    "right": "Сдвинуть вправо"}
            for act, sym in (("ccw", "↺"), ("cw", "↻"), ("up", "↑"), ("down", "↓"), ("left", "←"), ("right", "→")):
                b = qt.QToolButton()
                b.setText(sym)
                b.setToolTip(tips[act] + " на 0,5")
                b.setAutoRepeat(True)
                b.setAutoRepeatDelay(400)
                b.setAutoRepeatInterval(150)
                b.setStyleSheet("QToolButton{font-size:13px;min-width:20px;padding:0 2px;}")
                b.connect("clicked()", lambda t=tag, a=act: self.on_view_arrow(t, a))
                hl.addWidget(b)
            bar.addWidget(pad)
            self._pads[tag] = pad

    def on_view_arrow(self, tag, action):
        res = self.logic.res
        if res is None or self.step != "implant":
            return
        bone, key = self.VIEW_ANGLE[tag]
        vn = scene.view_node(tag)
        cam = slicer.modules.cameras.logic().GetViewActiveCameraNode(vn) if vn else None
        if cam is None:
            return
        vc = cam.GetCamera()   # vtkCamera: getters возвращают кортежи
        fp, pos, up = vc.GetFocalPoint(), vc.GetPosition(), vc.GetViewUp()
        fr = (dict(m=res["fem"]["mi"], a=res["fem"]["ai"], z=res["fem"]["zi"]) if bone == "fem"
              else dict(m=res["tib"]["mt"], a=res["tib"]["at"], z=res["tib"]["zt"]))
        d = core.view_nudge(bone, key, fr, np.array(fp) - np.array(pos), np.array(up), action)
        if d:
            self.apply_deltas(bone, d)

    def enter_implant(self):
        scene.register_plan_layout()
        self.set_layout(scene.PLAN_LAYOUT_ID)
        slicer.app.processEvents()
        scene.style_plan_views()
        self.install_view_pads()
        res = self.logic.compute()
        if res is None:
            self.set_msg("Не удалось рассчитать план — проверьте точки осей и модели.")
            return
        fem_views = [scene.main_view_id()] + list(scene.FEM_VIEWS) + scene.slice_view_ids()
        tib_views = [scene.main_view_id()] + list(scene.TIB_VIEWS) + scene.slice_view_ids()
        scene.set_views(self.logic.bone("femur").GetDisplayNode(), fem_views)
        scene.set_views(self.logic.bone("tibia").GetDisplayNode(), tib_views)
        self.show_models(components=True, hip=False, reg=None, lm=False, parts=False)
        self.apply_view()
        self.setup_cameras(res)
        self.update_plan_views()

    def setup_cameras(self, res):
        F, T = res["F"], res["T"]
        Kf = F["K"] + F["z"] * 12
        Kt = T["K"] - T["z"] * 12
        scene.set_camera("TKA1", Kf, F["a"], F["z"])
        scene.set_camera("TKA2", Kf, F["m"], F["z"])
        scene.set_camera("TKA3", F["K"], -F["z"], F["a"])
        scene.set_camera("TKA4", Kt, T["a"], T["z"])
        scene.set_camera("TKA5", Kt, T["m"], T["z"])
        scene.set_camera("TKA6", T["K"], T["z"], T["a"])

    def on_nudge(self, bone, key, step):
        self.apply_deltas(bone, {key: step})

    def apply_deltas(self, bone, deltas):
        s = self.logic.state()
        if s.get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        p = s["plan"][bone]
        for key, step in deltas.items():
            if key == "size":
                sizes = core.FEM_SIZES if bone == "fem" else core.TIB_SIZES
                p["size"] = int(min(max((p["size"] or 0) + int(step), 0), len(sizes) - 1))
            elif key == "ins":
                p["ins"] = int(min(max(p["ins"] + int(step), 0), len(core.INSERTS) - 1))
            else:
                lo, hi = {"vv": (-10, 10), "flex": (-10, 15), "rot": (-10, 10), "slope": (-5, 15), "D": (0, 16),
                          "P": (0, 16), "R": (0, 16), "ml": (-10, 10), "ap": (-10, 10)}[key]
                p[key] = round(min(max(p.get(key, 0.0) + step, lo), hi), 2)
        s["implantConfirmed"] = False
        self.logic.save(s)
        self.logic.compute()
        self.update_plan_views()
        self.update_step_buttons()

    def on_auto_plan(self):
        s = self.logic.state()
        if s.get("approved"):
            self.set_msg("План утверждён. Чтобы изменить, снимите утверждение на шаге 8.")
            return
        fem, tib = self.logic.landmarks()
        Pf, Pt = self.logic.bone_pts("femur"), self.logic.bone_pts("tibia")
        mode = "FA" if self.alignMode.currentIndex == 0 else "MA"
        with slicer.util.tryWithErrorDisplay("Не удалось подобрать план", waitCursor=True):
            plan, res, log = core.auto_plan(s["plan"], fem, tib, s["side"], Pf, Pt, mode)
            if res is None:
                raise ValueError(log[0] if log else "План не рассчитан")
            s = self.logic.state()
            s["plan"] = plan
            s["implantConfirmed"] = False
            self.logic.save(s)
            self.logic.compute()
            self.update_plan_views()
            self.update_step_buttons()
            left = self.logic.res["warnings"] if self.logic.res else []
            tail = ("\nОсталось предупреждений: " + str(len(left)) +
                    " — это особенности анатомии (разная высота мыщелков), их решают балансом мягких тканей "
                    "или ручной правкой.") if left else "\nПредупреждений нет."
            self.autoLog.setText("Подобрано автоматически:\n• " + "\n• ".join(log) + tail)
            self.autoLog.show()

    def on_rot_ref(self, i):
        s = self.logic.state()
        if s.get("approved"):
            self.rotRef.blockSignals(True)
            self.rotRef.setCurrentIndex(1 if s["plan"]["fem"].get("rotRef") == "PCA" else 0)
            self.rotRef.blockSignals(False)
            return
        s["plan"]["fem"]["rotRef"] = "PCA" if i == 1 else "TEA"
        self.logic.save(s)
        if self.step == "implant":
            self.logic.compute()
            self.update_plan_views()

    def on_reset_plan(self):
        s = self.logic.state()
        if s.get("approved"):
            return
        s["plan"] = core.default_plan()
        s["implantConfirmed"] = False
        self.logic.save(s)
        self.rotRef.setCurrentIndex(0)
        self.enter_implant()

    def set_view(self, bone=None, impl=None, removed=None):
        if bone is not None:
            self.vBone = bone
        if impl is not None:
            self.vImpl = bool(impl)
        if removed is not None:
            self.vRemoved = bool(removed)
        for m, b in self.boneBtns.items():
            b.setChecked(m == self.vBone)
        for chk, v in ((self.implChk, self.vImpl), (self.removedChk, self.vRemoved)):
            chk.blockSignals(True)
            chk.setChecked(v)
            chk.blockSignals(False)
        self.apply_view()

    def apply_view(self):
        """Слои вида шага 7: кость целая / после резекции / нет, импланты, удаляемая кость."""
        if self.step != "implant":
            return
        self.apply_layers(self.vBone, self.vImpl, self.vRemoved, self.opacity.value / 100.0)

    def apply_layers(self, vbone, vimpl, vremoved, op):
        if vbone == "after":
            with slicer.util.WaitCursor():
                try:
                    self.logic.update_resected(self.logic.res)
                except Exception as e:
                    print("TKAPlanner: не удалось построить кость после резекции:", e)
        for key, after in (("femur", "femAfter"), ("tibia", "tibAfter")):
            m = self.logic.bone(key)
            d = m.GetDisplayNode() if m else None
            if d is not None:
                if vbone == "whole":
                    d.SetVisibility(True)
                    d.SetThresholdEnabled(False)
                    d.SetScalarVisibility(vremoved)
                    d.SetOpacity(op)
                elif vremoved:      # только удаляемая часть: поверх кости после резекции или одна
                    d.SetVisibility(True)
                    d.SetScalarVisibility(True)
                    d.SetThresholdEnabled(True)
                    d.SetThresholdRange(0.5, 1.5)
                    d.SetOpacity(0.45 if vbone == "after" else op)
                else:
                    d.SetVisibility(False)
            r = scene.node_by_name(N[after], "vtkMRMLModelNode")
            if r is not None and r.GetDisplayNode():
                r.GetDisplayNode().SetVisibility(vbone == "after")
                r.GetDisplayNode().SetOpacity(op)
        for key in ("femComp", "tray", "insert"):
            c = scene.node_by_name(N[key], "vtkMRMLModelNode")
            if c and c.GetDisplayNode():
                c.GetDisplayNode().SetVisibility(vimpl)

    def on_opacity(self, v):
        self.apply_view()

    def update_plan_views(self):
        res = self.logic.res
        s = self.logic.state()
        if res is None:
            return
        f = report.f1
        pf, pt = s["plan"]["fem"], s["plan"]["tib"]
        for (bone, key), (lab, bm, bp) in self.nudge.items():
            p = pf if bone == "fem" else pt
            if key == "size":
                txt = core.size_name(bone, p["size"] or 0)
            elif key == "ins":
                txt = f"{core.INSERTS[p['ins']]} мм"
            else:
                txt = (f"{p.get(key, 0.0):+.1f}" if key in ("vv", "flex", "rot", "slope", "ml", "ap")
                       else f"{p[key]:.1f}")
            lab.setText(txt)
            locked = bool(s.get("approved"))
            bm.setEnabled(not locked)
            bp.setEnabled(not locked)
        self.rotRef.setEnabled(not s.get("approved"))
        fe, te, sm = res["fem"], res["tib"], res["sum"]
        left_is_med = s["side"] == "L"   # вид спереди: у левого колена медиальная сторона слева
        def ml(mv, lv, w=5):
            a, b = (mv, lv) if left_is_med else (lv, mv)
            return f"{a:>{w}} {b:>{w}}"
        hdr = ml("M", "L")
        self.resLabel.setText(
            f"                 {hdr}\n"
            f"Бедро дист.      {ml(f(fe['depth']['dM']), f(fe['depth']['dL']))}\n"
            f"Бедро задн.      {ml(f(fe['depth']['pM']), f(fe['depth']['pL']))}\n"
            f"Голень           {ml(f(te['depth']['M']), f(te['depth']['L']))}\n"
            f"Разгибание Σ     {ml(f(sm['extM']), f(sm['extL']))}   имплант {f(sm['implExt'])}\n"
            f"Сгибание Σ       {ml(f(sm['flexM']), f(sm['flexL']))}   имплант {f(sm['implFlex'])}\n"
            f"HKA  {core.fmt_hka(res['pre'].get('HKA'), res['pre'].get('varus', 0))} → {core.fmt_hka(res['postHKA'], res['postVarus'])}\n"
            f"Ротация к TEA {f(fe['rotTEA'], '°')}   к PCA {f(fe['rotPCA'], '°')}")
        self.planWarn.setText("\n".join("⚠ " + w for w in res["warnings"]))
        # числа на видах, как у AIMOOE: крупно резекции по компартментам, серым — суммы
        L, R = (2, 3) if left_is_med else (3, 2)   # верхние углы: M, L
        Lb, Rb = (0, 1) if left_is_med else (1, 0)  # нижние углы
        scene.set_corner_text("TKA1", {L: f"M {f(fe['depth']['dM'])}", R: f"L {f(fe['depth']['dL'])}",
                                       Lb: f"Σ {f(sm['extM'])}", Rb: f"Σ {f(sm['extL'])}"})
        scene.set_corner_text("TKA2", {2: f"Задн. M {f(fe['depth']['pM'])}  L {f(fe['depth']['pL'])}",
                                       3: f"Сгиб. {f(pf['flex'], '°')}", 0: f"Размер {core.size_name('fem', fe['size'])}",
                                       1: f"Варус {f(pf['vv'], '°')}"})
        scene.set_corner_text("TKA3", {2: f"Рот. TEA {f(fe['rotTEA'], '°')}", 3: f"PCA {f(fe['rotPCA'], '°')}",
                                       0: f"Σ сгиб. M {f(sm['flexM'])}", 1: f"L {f(sm['flexL'])}"})
        scene.set_corner_text("TKA4", {L: f"M {f(te['depth']['M'])}", R: f"L {f(te['depth']['L'])}",
                                       Lb: f"Варус {f(pt['vv'], '°')}", Rb: f"Вкладыш {te['ins']} мм"})
        scene.set_corner_text("TKA5", {2: f"Наклон {f(pt['slope'], '°')}", 3: f"Размер {core.size_name('tib', te['size'])}",
                                       0: f"HKA {f(res['postHKA'], '°')}", 1: ""})
        scene.set_corner_text("TKA6", {2: f"Рот. {f(pt['rot'], '°')}", 3: f"Свес {f(te['overML'])} мм",
                                       0: "", 1: ""})
        self.apply_view()

    # ------------------------------------------------------------------ шаг 8: сводка
    def enter_summary(self):
        s = self.logic.state()
        u = current_user()
        if u and not s.get("surgeon") and not s.get("approved"):
            s["surgeon"] = u["name"]
            self.logic.save(s)
            self.surgeon.setText(u["name"])
        self.set_layout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
        res = self.logic.compute()
        for key in ("femur", "tibia"):
            m = self.logic.bone(key)
            if m:
                scene.set_views(m.GetDisplayNode(), [])
                scene.set_bone_view_mode(m, "all")
        for key in ("femComp", "tray", "insert"):
            m = scene.node_by_name(N[key], "vtkMRMLModelNode")
            if m:
                scene.set_views(m.GetDisplayNode(), [])
        # вся нога, как у AIMOOE: участки, достроенный диафиз, импланты
        self.show_models(components=True, hip=False, reg=None, lm=False, parts=True)
        for key in ("femur", "tibia"):
            m = self.logic.bone(key)
            if m:
                m.GetDisplayNode().SetScalarVisibility(False)
                m.GetDisplayNode().SetOpacity(1.0)
        self.summary_view(res, True)
        self.apply_layers(*self.sumLayers, 1.0)
        self.fill_summary(res)

    def on_sum_layers(self, layers):
        self.sumLayers = layers
        if self.step == "summary":
            self.apply_layers(*layers, 1.0)

    def summary_view(self, res, on):
        """Тёмный фон, вид спереди на всю ногу, таблицы плана в углу 3D-вида."""
        vn = scene.view_node("1")
        if vn is None:
            return
        if on:
            if not hasattr(self, "_bg"):
                self._bg = (vn.GetBackgroundColor(), vn.GetBackgroundColor2(), vn.GetAxisLabelsVisible())
            vn.SetBackgroundColor(0.0, 0.0, 0.0)
            vn.SetBackgroundColor2(0.05, 0.07, 0.10)
            vn.SetBoxVisible(False)
            vn.SetAxisLabelsVisible(False)
            if res is not None:
                pts = [p for p in (scene.model_points(scene.node_by_name(N[k], "vtkMRMLModelNode"))
                                   for k in ("femProx", "femur", "tibia", "tibDist")) if p is not None]
                P = np.vstack(pts)
                lo, hi = P.min(0), P.max(0)
                c = (lo + hi) / 2
                h = float(hi[2] - lo[2])
                cam = slicer.modules.cameras.logic().GetViewActiveCameraNode(vn)
                if cam is not None:
                    a = res["F"]["a"]
                    cam.SetFocalPoint(*c)
                    cam.SetPosition(*(c + a * max(900.0, h * 1.9)))
                    cam.SetViewUp(0, 0, 1)
                    cam.ResetClippingRange()
                s = self.logic.state()
                scene.set_corner_text("1", {2: report.overlay_text(res, s["plan"])})
                self.logic.update_cut_lines(res, self.cutChk.isChecked())
        else:
            self.logic.hide_cut_lines()
            scene.set_corner_text("1", {})
            if hasattr(self, "_bg"):
                vn.SetBackgroundColor(*self._bg[0])
                vn.SetBackgroundColor2(*self._bg[1])
                vn.SetAxisLabelsVisible(self._bg[2])
                del self._bg
                vn.SetBoxVisible(True)

    def fill_summary(self, res):
        s = self.logic.state()
        p = scene.patient_info(self.logic.volume("knee"))
        side = {"L": "левое", "R": "правое"}.get(s["side"], "—")
        vals = [p.get("id"), p.get("name"), p.get("study_id"), p.get("study_date"), p.get("study_desc"),
                p.get("series_number"), p.get("series"), side]
        for r, v in enumerate(vals):
            self.caseTable.setItem(r, 1, qt.QTableWidgetItem(v or "—"))
        for r, v in enumerate((s["plan"].get("implantSystem", core.IMPLANT_SYSTEM),
                               "Тотальный эндопротез коленного сустава", side)):
            it = qt.QTableWidgetItem(v)
            it.setToolTip(v)
            self.implTable.setItem(r, 1, it)
        t = self.sumTable
        t.setRowCount(0)
        if res is None:
            return
        self.femSizeTile.setText(f"Бедро\n{core.size_name('fem', res['fem']['size'])}")
        self.tibSizeTile.setText(f"Голень\n{core.size_name('tib', res['tib']['size'])} · вкладыш {res['tib']['ins']} мм")
        rows = report.summary_rows(res, s["plan"], s["side"])
        last = None
        for sec, name, pre, post in rows:
            if sec != last:
                r = t.rowCount
                t.insertRow(r)
                it = qt.QTableWidgetItem(sec)
                f = it.font()
                f.setBold(True)
                it.setFont(f)
                it.setBackground(qt.QBrush(qt.QColor("#243240")))
                it.setForeground(qt.QBrush(qt.QColor("white")))
                t.setItem(r, 0, it)
                t.setSpan(r, 0, 1, 3)
                last = sec
            r = t.rowCount
            t.insertRow(r)
            for c, v in enumerate((name, pre, post)):
                t.setItem(r, c, qt.QTableWidgetItem(v))
        t.resizeColumnsToContents()
        self.sumWarn.setText("\n".join("⚠ " + w for w in res["warnings"]) or "Предупреждений нет.")
        ap = s.get("approved")
        self.approveBtn.setEnabled(not ap)
        self.approveBtn.setText("План утверждён" if ap else "Утвердить план")
        self.unlockBtn.setEnabled(bool(ap))
        for b in self.exportBtns:
            b.setEnabled(bool(ap))
        self.approvedLabel.setText(f"🔒 Утверждён {ap['at']} · {ap.get('surgeon') or 'хирург не указан'} · "
                                   f"контрольная сумма {ap['hash']}" if ap else
                                   "План не утверждён. Экспорт станет доступен после утверждения.")

    def on_surgeon(self):
        s = self.logic.state()
        s["surgeon"] = self.surgeon.text
        self.logic.save(s)

    def on_approve(self):
        if self.logic.res is None:
            return
        s = self.logic.state()
        s["surgeon"] = self.surgeon.text
        self.logic.save(s)
        payload = self.logic.plan_payload()
        h = core.plan_hash(payload)
        s["approved"] = dict(hash=h, at=datetime.datetime.now().strftime("%d.%m.%Y %H:%M"), surgeon=s["surgeon"])
        s["implantConfirmed"] = True
        self.logic.save(s)
        for n in self.logic.lm_nodes() + self.logic.reg_nodes():
            n.SetLocked(True)
        self.fill_summary(self.logic.res)
        self.update_patient_label()
        self.update_step_buttons()
        self.set_msg("План утверждён и заблокирован. Сохраните его кнопкой «Всё в папку…».")

    def on_unlock(self):
        s = self.logic.state()
        s["approved"] = None
        self.logic.save(s)
        for n in self.logic.lm_nodes() + self.logic.reg_nodes():
            n.SetLocked(False)
        self.fill_summary(self.logic.res)
        self.update_patient_label()
        self.update_step_buttons()

    # ---------- экспорт
    def ask_dir(self):
        d = qt.QFileDialog.getExistingDirectory(slicer.util.mainWindow(), "Папка для сохранения плана", self.plans_root())
        return d or None

    def base_name(self):
        if getattr(self, "_fixedBase", None):
            return self._fixedBase
        p = scene.patient_info(self.logic.volume("knee"))
        s = self.logic.state()
        name = (p.get("id") or p.get("name") or "patient").replace(" ", "_")
        name = "".join(ch for ch in name if ch.isalnum() or ch in "_-")
        return f"TKA_{name}_{s['side'] or ''}_{datetime.datetime.now():%Y%m%d_%H%M}"

    def export_json(self, folder=None):
        folder = folder or self.ask_dir()
        if not folder or self.logic.res is None:
            return None
        payload = self.logic.plan_payload()
        s = self.logic.state()
        u = current_user() or {}
        payload["approved"] = s.get("approved")
        payload["hash"] = core.plan_hash(payload)
        payload["saved_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        payload["extra"] = dict(hipR=s.get("hipR"), noHip=s["noHip"], noAnkle=s["noAnkle"], surgeon=s.get("surgeon", ""),
                                user=u.get("name", ""), clinic=u.get("clinic", ""), platLevel=s.get("platLevel", 6.0))
        path = os.path.join(folder, self.base_name() + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        self.set_msg(f"План сохранён: {path}")
        return path

    def export_pdf(self, folder=None):
        folder = folder or self.ask_dir()
        if not folder or self.logic.res is None:
            return None
        s = self.logic.state()
        tmp = slicer.util.tempDirectory("TKA_report")
        prev = self.step
        with slicer.util.tryWithErrorDisplay("Не удалось сформировать PDF", waitCursor=True):
            self.go("implant")
            slicer.app.processEvents()
            imgs = report.capture_views(list(scene.FEM_VIEWS + scene.TIB_VIEWS), tmp)
            self.go(prev)
            ap = s.get("approved") or {}
            path = os.path.join(folder, self.base_name() + ".pdf")
            report.write_pdf(path, self.logic.res, s["plan"], s["side"], scene.patient_info(self.logic.volume("knee")),
                             s.get("surgeon", ""), ap.get("hash"), ap.get("at"), imgs,
                             clinic=(current_user() or {}).get("clinic", ""))
            self.set_msg(f"Отчёт сохранён: {path}")
            return path

    def export_stl(self, folder=None):
        folder = folder or self.ask_dir()
        if not folder:
            return None
        base = self.base_name()
        out = []
        try:
            self.logic.update_resected(self.logic.res)
        except Exception as e:
            print("TKAPlanner: кость после резекции не построена:", e)
        for key, suffix in (("femur", "бедро"), ("tibia", "голень"), ("femProx", "бедро_прокс"), ("tibDist", "голень_дист"),
                            ("femAfter", "бедро_после_резекции"), ("tibAfter", "голень_после_резекции"),
                            ("femComp", "имплант_бедро"),
                            ("tray", "имплант_платформа"), ("insert", "имплант_вкладыш")):
            m = scene.node_by_name(N[key], "vtkMRMLModelNode")
            if m is None or m.GetPolyData() is None:
                continue
            p = os.path.join(folder, f"{base}_{suffix}.stl")
            slicer.util.saveNode(m, p)
            out.append(p)
        if self.step != "implant":
            self.logic.hide_resected()
        self.set_msg(f"STL сохранены ({len(out)} файлов, координаты LPS): {folder}")
        return out

    def export_mrb(self, folder=None):
        folder = folder or self.ask_dir()
        if not folder:
            return None
        p = os.path.join(folder, self.base_name() + ".mrb")
        with slicer.util.tryWithErrorDisplay("Не удалось сохранить сцену", waitCursor=True):
            slicer.util.saveScene(p)
            self.set_msg(f"Сцена сохранена: {p}")
        return p

    def export_all(self):
        folder = self.ask_dir()
        if not folder:
            return
        if not self.logic.state().get("approved"):
            if not slicer.util.confirmYesNoDisplay("План не утверждён. Сохранить как черновик?"):
                return
        self._fixedBase = None
        self._fixedBase = self.base_name()
        try:
            sub = os.path.join(folder, self._fixedBase)
            os.makedirs(sub, exist_ok=True)
            self.export_json(sub)
            self.export_pdf(sub)
            self.export_stl(sub)
            self.export_mrb(sub)
            if not self.plans_root():
                set_setting("plansRoot", folder)
            self.set_msg(f"Всё сохранено в папку: {sub}")
        finally:
            self._fixedBase = None


# =============================================================================================
class TKAPlannerTest(ScriptedLoadableModuleTest):
    """Проверка расчётов на синтетической кости (без DICOM)."""

    def runTest(self):
        slicer.mrmlScene.Clear()
        self.test_core()

    def test_core(self):
        self.delayDisplay("Проверка ядра расчётов")
        rng = np.random.default_rng(1)
        # синтетические «кости»: цилиндры с утолщением-мыщелками
        def bone(z0, z1, r, cz, sign):
            th = rng.uniform(0, 2 * np.pi, 20000)
            z = rng.uniform(z0, z1, 20000)
            rr = r + 12 * np.clip((sign * (cz - z)) / 30.0 + 1, 0, 1)
            return np.c_[rr * np.cos(th), rr * np.sin(th), z]
        Pf = bone(-480, -400, 14, -470, -1)
        Pt = bone(-560, -485, 14, -490, 1)
        fem = dict(hip=[0, 0, -60], knee=[0, 5, -470], medEpi=[-35, 0, -455], latEpi=[35, 0, -455])
        tib = dict(plateau=[0, 0, -487], ankle=[0, 0, -850], tub=[5, 30, -510], pcl=[0, -20, -490])
        fem.update(core.auto_femur_points(fem, "R", Pf))
        tib.update(core.auto_tibia_points(tib, fem, "R", Pt))
        res = core.compute_plan(core.default_plan(), fem, tib, "R", Pf, Pt)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["postHKA"], 180.0, places=3)
        self.delayDisplay("Ядро расчётов: OK")
