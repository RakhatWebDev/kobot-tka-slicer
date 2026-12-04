# -*- coding: utf-8 -*-
"""Узлы сцены Slicer для навигации: облака точек, ориентиры, зонд, импланты, плоскости резов."""
import numpy as np
import vtk
import slicer
from vtk.util import numpy_support as ns

PREFIX = "NAV_"


def node(name, cls):
    n = slicer.mrmlScene.GetFirstNodeByName(PREFIX + name)
    if n is None or not n.IsA(cls):
        n = slicer.mrmlScene.AddNewNodeByClass(cls, PREFIX + name)
    return n


def remove(name):
    n = slicer.mrmlScene.GetFirstNodeByName(PREFIX + name)
    while n is not None:
        slicer.mrmlScene.RemoveNode(n)
        n = slicer.mrmlScene.GetFirstNodeByName(PREFIX + name)


def remove_all():
    for cls in ("vtkMRMLModelNode", "vtkMRMLMarkupsFiducialNode", "vtkMRMLLinearTransformNode"):
        for n in list(slicer.util.getNodesByClass(cls)):
            if n.GetName().startswith(PREFIX):
                slicer.mrmlScene.RemoveNode(n)


def to_vtk_matrix(M):
    m = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            m.SetElement(i, j, float(M[i][j]))
    return m


def set_transform(name, M):
    t = node(name, "vtkMRMLLinearTransformNode")
    t.SetMatrixTransformToParent(to_vtk_matrix(M))
    return t


def parent(n, tname):
    t = slicer.mrmlScene.GetFirstNodeByName(PREFIX + tname) if tname else None
    n.SetAndObserveTransformNodeID(t.GetID() if t else None)


def _model(name, pd, color, opacity=1.0, tname=None):
    m = node(name, "vtkMRMLModelNode")
    m.SetAndObservePolyData(pd)
    if m.GetDisplayNode() is None:
        m.CreateDefaultDisplayNodes()
    d = m.GetDisplayNode()
    d.SetColor(*color)
    d.SetOpacity(opacity)
    d.SetVisibility(True)
    d.SetVisibility2D(False)
    parent(m, tname)
    return m


def points_model(name, P, color, radius=0.9, tname=None):
    P = np.asarray(P, float).reshape(-1, 3)
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(P), deep=1))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    s = vtk.vtkSphereSource()
    s.SetRadius(radius)
    s.SetThetaResolution(8)
    s.SetPhiResolution(6)
    g = vtk.vtkGlyph3D()
    g.SetInputData(pd)
    g.SetSourceConnection(s.GetOutputPort())
    g.ScalingOff()
    g.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(g.GetOutput())
    return _model(name, out, color, 1.0, tname)


def sphere(name, c, r, color, opacity=1.0, tname=None):
    s = vtk.vtkSphereSource()
    s.SetCenter(*[float(v) for v in c])
    s.SetRadius(r)
    s.SetThetaResolution(24)
    s.SetPhiResolution(16)
    s.Update()
    return _model(name, s.GetOutput(), color, opacity, tname)


def line(name, a, b, color, radius=1.0, tname=None):
    ls = vtk.vtkLineSource()
    ls.SetPoint1(*[float(v) for v in a])
    ls.SetPoint2(*[float(v) for v in b])
    tb = vtk.vtkTubeFilter()
    tb.SetInputConnection(ls.GetOutputPort())
    tb.SetRadius(radius)
    tb.SetNumberOfSides(12)
    tb.CappingOn()
    tb.Update()
    return _model(name, tb.GetOutput(), color, 1.0, tname)


def plane_patch(name, point, normal, size, color, opacity=0.45, tname=None, uhint=None):
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    u = np.asarray(uhint if uhint is not None else [1.0, 0, 0], float)
    u = u - (u @ n) * n
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    p = np.asarray(point, float)
    su, sv = (size, size) if np.isscalar(size) else size
    ps = vtk.vtkPlaneSource()
    ps.SetOrigin(*(p - u * su / 2 - v * sv / 2))
    ps.SetPoint1(*(p + u * su / 2 - v * sv / 2))
    ps.SetPoint2(*(p - u * su / 2 + v * sv / 2))
    ps.Update()
    m = _model(name, ps.GetOutput(), color, opacity, tname)
    m.GetDisplayNode().SetBackfaceCulling(False)
    return m


def mesh(name, V, T, color, opacity=1.0, tname=None):
    pts = vtk.vtkPoints()
    pts.SetData(ns.numpy_to_vtk(np.ascontiguousarray(V, dtype=float), deep=1))
    cells = vtk.vtkCellArray()
    for a, b, c in np.asarray(T, int):
        cells.InsertNextCell(3)
        cells.InsertCellPoint(int(a))
        cells.InsertCellPoint(int(b))
        cells.InsertCellPoint(int(c))
    pd = vtk.vtkPolyData()
    pd.SetPoints(pts)
    pd.SetPolys(cells)
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputData(pd)
    nm.SetFeatureAngle(35)
    nm.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(nm.GetOutput())
    m = _model(name, out, color, opacity, tname)
    m.GetDisplayNode().SetSpecular(0.6)
    m.GetDisplayNode().SetPower(40)
    return m


def landmarks(name, items, color, tname=None, scale=2.5):
    """items: [(label, point)] — подписанные точки (заблокированы, не двигаются мышью)."""
    f = node(name, "vtkMRMLMarkupsFiducialNode")
    f.RemoveAllControlPoints()
    for lab, p in items:
        i = f.AddControlPoint(vtk.vtkVector3d(*[float(v) for v in p]))
        f.SetNthControlPointLabel(i, lab)
    f.SetLocked(True)
    if f.GetDisplayNode() is None:
        f.CreateDefaultDisplayNodes()
    d = f.GetDisplayNode()
    d.SetSelectedColor(*color)
    d.SetColor(*color)
    d.SetGlyphScale(scale)
    d.SetTextScale(2.5)
    d.SetVisibility(True)
    parent(f, tname)
    return f


def set_visible(name, on):
    n = slicer.mrmlScene.GetFirstNodeByName(PREFIX + name)
    if n is not None and n.GetDisplayNode() is not None:
        n.GetDisplayNode().SetVisibility(bool(on))


def center_3d(center, direction=(0, -1, 0.15), up=(0, 0, 1), dist=420):
    lm = slicer.app.layoutManager()
    if lm is None or lm.threeDViewCount == 0:
        return
    w = lm.threeDWidget(0)
    v = w.threeDView()
    cam = slicer.modules.cameras.logic().GetViewActiveCameraNode(w.mrmlViewNode()).GetCamera()
    c = np.asarray(center, float)
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    cam.SetFocalPoint(*c)
    cam.SetPosition(*(c + d * dist))
    cam.SetViewUp(*up)
    v.renderWindow().GetRenderers().GetFirstRenderer().ResetCameraClippingRange()
    v.forceRender()
