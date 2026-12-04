# -*- coding: utf-8 -*-
"""Работа со сценой Slicer: узлы, модели, точки, раскраска, камеры. Требует Slicer."""
import json
import re
import numpy as np
import vtk
import slicer
from vtk.util import numpy_support as ns

from . import core

PREFIX = "TKA_"
COLORS = dict(femur=(0.93, 0.88, 0.76), tibia=(0.76, 0.86, 0.92), metal=(0.78, 0.80, 0.84),
              insert=(0.47, 0.72, 0.96), cut=(1.0, 0.52, 0.18), hip=(0.35, 0.85, 0.55))
FEM_VIEWS = ("TKA1", "TKA2", "TKA3")
TIB_VIEWS = ("TKA4", "TKA5", "TKA6")
PLAN_LAYOUT_ID = 50501
PLAN_LAYOUT = """
<layout type="vertical" split="true">
 <item><layout type="horizontal">
  <item><view class="vtkMRMLViewNode" singletontag="TKA1"><property name="viewlabel" action="default">Б1</property></view></item>
  <item><view class="vtkMRMLViewNode" singletontag="TKA2"><property name="viewlabel" action="default">Б2</property></view></item>
  <item><view class="vtkMRMLViewNode" singletontag="TKA3"><property name="viewlabel" action="default">Б3</property></view></item>
 </layout></item>
 <item><layout type="horizontal">
  <item><view class="vtkMRMLViewNode" singletontag="TKA4"><property name="viewlabel" action="default">Г1</property></view></item>
  <item><view class="vtkMRMLViewNode" singletontag="TKA5"><property name="viewlabel" action="default">Г2</property></view></item>
  <item><view class="vtkMRMLViewNode" singletontag="TKA6"><property name="viewlabel" action="default">Г3</property></view></item>
 </layout></item>
</layout>"""
VIEW_TITLES = {"TKA1": "Бедро · спереди", "TKA2": "Бедро · сбоку", "TKA3": "Бедро · снизу",
               "TKA4": "Голень · спереди", "TKA5": "Голень · сбоку", "TKA6": "Голень · сверху"}


# ------------------------------------------------------------------ шрифт с кириллицей для текста в 3D/срезах
_FONT = None


def font_file():
    """Системный TTF с кириллицей (встроенные шрифты VTK её не содержат)."""
    global _FONT
    if _FONT is None:
        import os
        cands = [r"C:/Windows/Fonts/segoeui.ttf", r"C:/Windows/Fonts/arial.ttf", r"C:/Windows/Fonts/tahoma.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]
        _FONT = next((c for c in cands if os.path.exists(c)), "")
    return _FONT


def apply_font(text_property):
    f = font_file()
    if f and text_property is not None:
        text_property.SetFontFamily(vtk.VTK_FONT_FILE)
        text_property.SetFontFile(f)
    return bool(f)


# ------------------------------------------------------------------ общие
def node_by_name(name, cls=None):
    n = slicer.mrmlScene.GetFirstNodeByName(name)
    if n is not None and cls and not n.IsA(cls):
        return None
    return n


def get_or_create(cls, name):
    n = node_by_name(name, cls)
    if n is None:
        n = slicer.mrmlScene.AddNewNodeByClass(cls, name)
    return n


def ijk_to_ras(volume):
    m = vtk.vtkMatrix4x4()
    volume.GetIJKToRASMatrix(m)
    return slicer.util.arrayFromVTKMatrix(m)


# ------------------------------------------------------------------ DICOM
def dicom_value(volume, tag):
    try:
        uids = (volume.GetAttribute("DICOM.instanceUIDs") or "").split()
        if not uids or slicer.dicomDatabase is None:
            return ""
        f = slicer.dicomDatabase.fileForInstance(uids[0])
        return slicer.dicomDatabase.fileValue(f, tag) or ""
    except Exception:
        return ""


def patient_info(volume):
    if volume is None:
        return {}
    name = dicom_value(volume, "0010,0010").replace("^", " ").strip()
    return dict(name=name, id=dicom_value(volume, "0010,0020"), birth=dicom_value(volume, "0010,0030"),
                sex=dicom_value(volume, "0010,0040"), study_date=dicom_value(volume, "0008,0020"),
                institution=dicom_value(volume, "0008,0080"), series=dicom_value(volume, "0008,103E"),
                study_id=dicom_value(volume, "0020,0010") or dicom_value(volume, "0008,0050"),
                study_desc=dicom_value(volume, "0008,1030"), series_number=dicom_value(volume, "0020,0011"),
                frame_of_reference=dicom_value(volume, "0020,0052"))


def guess_side(volumes):
    text = " ".join(filter(None, sum([[v.GetName(), dicom_value(v, "0008,103E"), dicom_value(v, "0008,1030"),
                                       dicom_value(v, "0010,0010")] for v in volumes if v], []))).upper()
    if re.search(r"LEV|LEFT|ЛЕВ|(^|[^A-Z])L([^A-Z]|$)|\bLT\b", text):
        return "L"
    if re.search(r"PRAV|RIGHT|ПРАВ|(^|[^A-Z])R([^A-Z]|$)|\bRT\b", text):
        return "R"
    return None


def volume_summary(v):
    b = [0.0] * 6
    v.GetRASBounds(b)
    sp = v.GetSpacing()
    dims = v.GetImageData().GetDimensions() if v.GetImageData() else (0, 0, 0)
    return dict(z0=b[4], z1=b[5], dz=sp[2], dxy=sp[0], n=dims[2], name=v.GetName())


def auto_assign_volumes():
    """Колено — серия с самыми тонкими срезами; таз — самая верхняя; голеностоп — самая нижняя."""
    vols = [v for v in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
            if v.GetImageData() is not None and v.GetImageData().GetDimensions()[2] >= 5
            and not v.IsA("vtkMRMLLabelMapVolumeNode")]
    if not vols:
        return None, None, None
    info = {v.GetID(): volume_summary(v) for v in vols}
    knee = min(vols, key=lambda v: (round(info[v.GetID()]["dz"], 2), -info[v.GetID()]["n"]))
    rest = [v for v in vols if v is not knee]
    kz = (info[knee.GetID()]["z0"] + info[knee.GetID()]["z1"]) / 2
    hip = max((v for v in rest if info[v.GetID()]["z0"] > kz), key=lambda v: info[v.GetID()]["z1"], default=None)
    ankle = min((v for v in rest if info[v.GetID()]["z1"] < kz), key=lambda v: info[v.GetID()]["z0"], default=None)
    return knee, hip, ankle


def import_dicom_folder(folder):
    """Импорт папки в базу DICOM Slicer и загрузка её серий. Возвращает список томов."""
    from DICOMLib import DICOMUtils
    if slicer.dicomDatabase is None or not slicer.dicomDatabase.isOpen:
        slicer.util.selectModule("DICOM")
        slicer.util.selectModule("TKAPlanner")
    if slicer.dicomDatabase is None:
        raise RuntimeError("База DICOM не открыта. Откройте модуль DICOM и выберите папку базы.")
    DICOMUtils.importDicom(folder)
    folder_n = folder.replace("\\", "/").rstrip("/").lower()
    uids = []
    for p in slicer.dicomDatabase.patients():
        for st in slicer.dicomDatabase.studiesForPatient(p):
            for se in slicer.dicomDatabase.seriesForStudy(st):
                files = slicer.dicomDatabase.filesForSeries(se, 1)
                if files and files[0].replace("\\", "/").lower().startswith(folder_n):
                    uids.append(se)
    loaded = DICOMUtils.loadSeriesByUID(uids) if uids else []
    return [slicer.mrmlScene.GetNodeByID(i) for i in loaded if slicer.mrmlScene.GetNodeByID(i) is not None]


# ------------------------------------------------------------------ сегментация → модели
def guess_segments(seg_node):
    seg = seg_node.GetSegmentation()
    ids = [seg.GetNthSegmentID(i) for i in range(seg.GetNumberOfSegments())]
    fem = tib = None
    for sid in ids:
        name = seg.GetSegment(sid).GetName().lower()
        if fem is None and re.search(r"fem|бедр", name):
            fem = sid
        elif tib is None and re.search(r"tib|голен|больше", name):
            tib = sid
    if fem and tib:
        return fem, tib
    seg_node.CreateClosedSurfaceRepresentation()
    stats = []
    for sid in ids:
        pd = segment_polydata(seg_node, sid)
        if pd is None or pd.GetNumberOfPoints() < 100:
            continue
        b = pd.GetBounds()
        stats.append((sid, (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]), (b[4] + b[5]) / 2))
    stats.sort(key=lambda s: -s[1])
    if len(stats) >= 2:
        a, b = stats[0], stats[1]
        return (a[0], b[0]) if a[2] > b[2] else (b[0], a[0])
    return fem, tib


def segment_polydata(seg_node, sid):
    pd = vtk.vtkPolyData()
    try:
        ok = seg_node.GetClosedSurfaceRepresentation(sid, pd)
        if ok is False or pd.GetNumberOfPoints() == 0:
            raise RuntimeError
    except Exception:
        rep = seg_node.GetClosedSurfaceInternalRepresentation(sid)
        if rep is None:
            return None
        pd.DeepCopy(rep)
    return pd


def clean_bone(pd, max_tris=300000):
    """Одна крупнейшая связная часть, прореживание, нормали."""
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputData(pd)
    conn.SetExtractionModeToLargestRegion()
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(conn.GetOutputPort())
    tri.Update()
    out = tri.GetOutput()
    n = out.GetNumberOfCells()
    if n > max_tris:
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(out)
        dec.SetTargetReduction(1.0 - max_tris / float(n))
        dec.Update()
        out = dec.GetOutput()
    nrm = vtk.vtkPolyDataNormals()
    nrm.SetInputData(out)
    nrm.SplittingOff()
    nrm.ConsistencyOn()
    nrm.AutoOrientNormalsOn()
    nrm.Update()
    res = vtk.vtkPolyData()
    res.DeepCopy(nrm.GetOutput())
    return res


def set_bone_model(name, pd, color):
    m = get_or_create("vtkMRMLModelNode", name)
    m.SetAndObservePolyData(pd)
    if m.GetDisplayNode() is None:
        m.CreateDefaultDisplayNodes()
    d = m.GetDisplayNode()
    d.SetColor(*color)
    d.SetVisibility2D(True)
    d.SetSliceIntersectionThickness(2)
    return m


def model_points(model):
    if model is None or model.GetPolyData() is None or model.GetPolyData().GetPoints() is None:
        return None
    return ns.vtk_to_numpy(model.GetPolyData().GetPoints().GetData()).astype(float)


def model_volume_cm3(model):
    mp = vtk.vtkMassProperties()
    mp.SetInputData(model.GetPolyData())
    return mp.GetVolume() / 1000.0


# ------------------------------------------------------------------ точки
def landmark_node(name, items, color):
    """Узел с фиксированным списком точек (метки = подписи), изначально не поставленных."""
    node = node_by_name(name, "vtkMRMLMarkupsFiducialNode")
    if node is None:
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
        node.CreateDefaultDisplayNodes()
        for key, label, *_ in items:
            i = node.AddControlPoint(vtk.vtkVector3d(0, 0, 0), label)
            node.SetNthControlPointDescription(i, key)
            node.UnsetNthControlPointPosition(i)
    d = node.GetDisplayNode()
    d.SetSelectedColor(*color)
    d.SetColor(*color)
    d.SetGlyphScale(2.2)
    d.SetTextScale(2.6)
    d.SetPointLabelsVisibility(True)
    try:
        if not apply_font(d.GetTextProperty()):
            # без шрифта с кириллицей подписи стали бы квадратиками — показываем номера
            for i in range(node.GetNumberOfControlPoints()):
                node.SetNthControlPointLabel(i, str(i + 1))
    except AttributeError:
        pass
    node.SetMaximumNumberOfControlPoints(node.GetNumberOfControlPoints())
    return node


def add_optional_point(node, key, label):
    for i in range(node.GetNumberOfControlPoints()):
        if node.GetNthControlPointDescription(i) == key:
            return i
    node.SetMaximumNumberOfControlPoints(-1)
    i = node.AddControlPoint(vtk.vtkVector3d(0, 0, 0), label)
    node.SetNthControlPointDescription(i, key)
    node.UnsetNthControlPointPosition(i)
    node.SetMaximumNumberOfControlPoints(node.GetNumberOfControlPoints())
    return i


def index_of(node, key):
    for i in range(node.GetNumberOfControlPoints()):
        if node.GetNthControlPointDescription(i) == key:
            return i
    return -1


def is_defined(node, i):
    return i >= 0 and node.GetNthControlPointPositionStatus(i) == node.PositionDefined


def get_points(node):
    out = {}
    if node is None:
        return out
    for i in range(node.GetNumberOfControlPoints()):
        key = node.GetNthControlPointDescription(i)
        if is_defined(node, i):
            p = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(i, p)
            out[key] = np.array(p)
    return out


def set_point(node, key, p):
    i = index_of(node, key)
    if i < 0:
        return
    node.SetNthControlPointPositionWorld(i, float(p[0]), float(p[1]), float(p[2]))  # статус → PositionDefined


def unset_point(node, key):
    i = index_of(node, key)
    if i >= 0:
        node.UnsetNthControlPointPosition(i)


def snap_to_mesh(P, p):
    return P[int(np.argmin(np.linalg.norm(P - p, axis=1)))]


def suggest_registration(bone, fem, tib, side, Pf, Pt):
    F, T = core.compute_frames(fem, tib, side)
    out = {}
    if bone == "femur" and F["ok"] and Pf is not None:
        K, z, a, m = F["K"], F["z"], F["a"], F["m"]
        if "medDist" in fem:
            out["r1"] = fem["medDist"]
        if "latDist" in fem:
            out["r2"] = fem["latDist"]
        P = core.near(Pf, K, 80)
        h = (P - K) @ z
        sel = (h > 25) & (h < 40) & (np.abs((P - K) @ m) < 12)
        if sel.any():
            Q = P[sel]
            out["r3"] = Q[int(np.argmax(Q @ a))]
        out["r4"], out["r5"] = fem.get("medEpi"), fem.get("latEpi")
        out = {k: snap_to_mesh(Pf, v) for k, v in out.items() if v is not None}
    if bone == "tibia" and T["ok"] and Pt is not None:
        K, z, a, m = T["K"], T["z"], T["a"], T["m"]
        top = core.auto_tibia_points(tib, fem, side, Pt)
        out["r1"] = tib.get("medPlat", top.get("medPlat"))
        out["r2"] = tib.get("latPlat", top.get("latPlat"))
        out["r3"] = tib.get("tub")
        P = core.near(Pt, K, 70)
        h = (P - K) @ z
        band = P[(h < -15) & (h > -28)]
        if len(band):
            out["r4"] = band[int(np.argmax(band @ core.nrm(a - m)))]
            out["r5"] = band[int(np.argmax(band @ core.nrm(a + m)))]
        out = {k: snap_to_mesh(Pt, v) for k, v in out.items() if v is not None}
    return out


# ------------------------------------------------------------------ модели имплантов и раскраска
def polydata_from_mesh(V, T):
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(V, dtype=float), deep=1))
    cells = vtk.vtkCellArray()
    for a, b, c in T:
        cells.InsertNextCell(3)
        cells.InsertCellPoint(int(a))
        cells.InsertCellPoint(int(b))
        cells.InsertCellPoint(int(c))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    n = vtk.vtkPolyDataNormals()
    n.SetInputData(pd)
    n.SetFeatureAngle(35)
    n.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(n.GetOutput())
    return out


def set_component(name, V, T, color, views, opacity=1.0):
    m = get_or_create("vtkMRMLModelNode", name)
    m.SetAndObservePolyData(polydata_from_mesh(V, T))
    if m.GetDisplayNode() is None:
        m.CreateDefaultDisplayNodes()
    d = m.GetDisplayNode()
    d.SetColor(*color)
    d.SetOpacity(opacity)
    d.SetSpecular(0.6)
    d.SetPower(40)
    d.SetVisibility2D(True)
    d.SetSliceIntersectionThickness(2)
    set_views(d, views)
    return m


def resection_color_node():
    c = node_by_name(PREFIX + "ЦветаРезекции", "vtkMRMLColorTableNode")
    if c is None:
        c = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLColorTableNode", PREFIX + "ЦветаРезекции")
        c.SetTypeToUser()
        c.SetNumberOfColors(2)
        c.SetColor(0, "кость", 1, 1, 1, 1)
        c.SetColor(1, "удаляется", *COLORS["cut"], 1)
        c.SetHideFromEditors(True)
    return c


def color_resection(model, mask, base_color):
    pd = model.GetPolyData()
    arr = ns.numpy_to_vtk(mask.astype(np.float32), deep=1)
    arr.SetName("Resected")
    pd.GetPointData().RemoveArray("Resected")
    pd.GetPointData().AddArray(arr)
    pd.Modified()
    ct = resection_color_node()
    ct.SetColor(0, "кость", *base_color, 1)
    d = model.GetDisplayNode()
    d.SetActiveScalarName("Resected")
    d.SetAndObserveColorNodeID(ct.GetID())
    d.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
    d.SetScalarRange(0, 1)
    d.SetScalarVisibility(True)
    d.SetColor(*base_color)


def set_bone_view_mode(model, mode):
    """mode: all | implants | resected | after"""
    d = model.GetDisplayNode() if model else None
    if d is None:
        return
    d.SetVisibility(mode != "implants")
    if mode == "resected":
        d.SetThresholdEnabled(True)
        d.SetThresholdRange(0.5, 1.5)
    elif mode == "after":
        d.SetThresholdEnabled(True)
        d.SetThresholdRange(-0.5, 0.5)
    else:
        d.SetThresholdEnabled(False)


# ------------------------------------------------------------------ виды и камеры
def view_node(tag):
    for vn in slicer.util.getNodesByClass("vtkMRMLViewNode"):
        if vn.GetSingletonTag() == tag:
            return vn
    return None


def main_view_id():
    vn = view_node("1")
    return vn.GetID() if vn else "vtkMRMLViewNode1"


def slice_view_ids():
    return [n.GetID() for n in slicer.util.getNodesByClass("vtkMRMLSliceNode")]


def set_views(display, tags_or_ids):
    display.RemoveAllViewNodeIDs()
    for t in tags_or_ids:
        if t.startswith("vtkMRML"):
            display.AddViewNodeID(t)
        else:
            vn = view_node(t)
            if vn:
                display.AddViewNodeID(vn.GetID())


def register_plan_layout():
    lm = slicer.app.layoutManager()
    ln = lm.layoutLogic().GetLayoutNode()
    if not ln.IsLayoutDescription(PLAN_LAYOUT_ID):
        ln.AddLayoutDescription(PLAN_LAYOUT_ID, PLAN_LAYOUT)


def style_plan_views():
    for tag, title in VIEW_TITLES.items():
        vn = view_node(tag)
        if vn is None:
            continue
        vn.SetBoxVisible(False)
        vn.SetAxisLabelsVisible(False)
        vn.SetRenderMode(slicer.vtkMRMLViewNode.Orthographic)
        vn.SetBackgroundColor(0.07, 0.09, 0.12)
        vn.SetBackgroundColor2(0.12, 0.15, 0.19)
        vn.SetLayoutLabel(title)
        vn.SetOrientationMarkerType(slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeNone)


def threed_view(tag):
    lm = slicer.app.layoutManager()
    for i in range(lm.threeDViewCount):
        w = lm.threeDWidget(i)
        if w.mrmlViewNode().GetSingletonTag() == tag:
            return w.threeDView()
    return None


def set_camera(tag, center, direction, view_up, scale=55.0):
    vn = view_node(tag)
    if vn is None:
        return
    cam = slicer.modules.cameras.logic().GetViewActiveCameraNode(vn)
    if cam is None:
        return
    c = np.asarray(center, float)
    pos = c + np.asarray(direction, float) * 500.0
    cam.SetFocalPoint(*c)
    cam.SetPosition(*pos)
    cam.SetViewUp(*view_up)
    cam.GetCamera().SetParallelScale(scale)
    cam.ResetClippingRange()


def set_corner_text(tag, texts):
    v = threed_view(tag)
    if v is None:
        return
    ca = v.cornerAnnotation()
    for pos in range(4):
        ca.SetText(pos, texts.get(pos, ""))
    ca.SetMaximumFontSize(18)
    ca.SetMinimumFontSize(10)
    ca.GetTextProperty().SetColor(0.95, 0.96, 0.98)
    apply_font(ca.GetTextProperty())
    v.forceRender()


def clear_corner_texts():
    for tag in FEM_VIEWS + TIB_VIEWS:
        set_corner_text(tag, {})


# ------------------------------------------------------------------ сохранение в сцене
def save_state(param, state):
    param.SetParameter("TKAState", json.dumps(state, ensure_ascii=False))


def load_state(param):
    s = param.GetParameter("TKAState")
    try:
        return json.loads(s) if s else {}
    except Exception:
        return {}


# ------------------------------------------------------------------ линии резов и круг плато
def cut_contour(pd, point, normal, keep=(), center=None, radius=75.0, tube=0.6):
    """Линия пересечения поверхности кости с плоскостью реза, обрезанная до рабочей части плоскости."""
    plane = vtk.vtkPlane()
    plane.SetOrigin(*[float(x) for x in point])
    plane.SetNormal(*[float(x) for x in normal])
    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(pd)
    cutter.Update()
    out = cutter.GetOutput()
    for o, n in keep:
        pl = vtk.vtkPlane()
        pl.SetOrigin(*[float(x) for x in o])
        pl.SetNormal(*[float(x) for x in n])
        c = vtk.vtkClipPolyData()
        c.SetClipFunction(pl)
        c.SetInputData(out)
        c.Update()
        out = c.GetOutput()
    if center is not None:
        sp = vtk.vtkSphere()
        sp.SetCenter(*[float(x) for x in center])
        sp.SetRadius(float(radius))
        c = vtk.vtkClipPolyData()
        c.SetClipFunction(sp)
        c.InsideOutOn()
        c.SetInputData(out)
        c.Update()
        out = c.GetOutput()
    if tube and out.GetNumberOfPoints() > 1:
        # vtkCutter/vtkClipPolyData дают отдельные двухточечные отрезки — склеиваем в полилинии,
        # иначе трубка рвётся на стыках и сыплет предупреждениями о совпадающих точках
        cl = vtk.vtkCleanPolyData()
        cl.SetInputData(out)
        st = vtk.vtkStripper()
        st.SetInputConnection(cl.GetOutputPort())
        st.JoinContiguousSegmentsOn()
        st.Update()
        out = st.GetOutput()
        t = vtk.vtkTubeFilter()
        t.SetInputData(out)
        t.SetRadius(tube)
        t.SetNumberOfSides(8)
        t.Update()
        out = t.GetOutput()
    res = vtk.vtkPolyData()
    res.DeepCopy(out)
    return res


def set_line_model(name, pd, color, views):
    m = get_or_create("vtkMRMLModelNode", name)
    m.SetAndObservePolyData(pd)
    m.SetSelectable(False)
    if m.GetDisplayNode() is None:
        m.CreateDefaultDisplayNodes()
    d = m.GetDisplayNode()
    d.SetColor(*color)
    d.SetScalarVisibility(False)
    d.SetOpacity(1.0)
    d.SetAmbient(0.6)
    d.SetDiffuse(0.5)
    d.SetVisibility2D(False)
    set_views(d, views)
    d.SetVisibility(True)
    return m


def set_closed_curve(name, pts, color):
    """Замкнутая линия (круг плато): видна в 3D и проецируется на срезы."""
    node = node_by_name(name, "vtkMRMLMarkupsClosedCurveNode")
    if node is None:
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", name)
        node.CreateDefaultDisplayNodes()
        d = node.GetDisplayNode()
        d.SetPropertiesLabelVisibility(False)
        d.SetPointLabelsVisibility(False)
        d.SetGlyphScale(0.01)
        d.SetLineThickness(0.3)
        try:
            d.SetSliceProjection(True)
            d.SetSliceProjectionUseFiducialColor(True)
            d.SetSliceProjectionOpacity(0.9)
        except AttributeError:
            pass
        try:
            node.SetCurveTypeToLinear()
        except AttributeError:
            pass
        node.SetLocked(True)
        node.SetSelectable(False)
    d = node.GetDisplayNode()
    d.SetColor(*color)
    d.SetSelectedColor(*color)
    slicer.util.updateMarkupsControlPointsFromArray(node, np.asarray(pts, float))
    d.SetVisibility(True)
    return node
