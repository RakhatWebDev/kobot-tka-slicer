# -*- coding: utf-8 -*-
"""Геометрия на VTK без Slicer (можно проверять вне Slicer)."""
import vtk


def _plane(o, n):
    p = vtk.vtkPlane()
    p.SetOrigin(*[float(x) for x in o])
    p.SetNormal(*[float(x) for x in n])
    return p


def clip_keep(pd, o, n):
    """Оставить часть сетки, где n·(x−o) ≥ 0 (без крышки)."""
    c = vtk.vtkClipPolyData()
    c.SetClipFunction(_plane(o, n))
    c.SetInputData(pd)
    c.Update()
    return c.GetOutput()


def resected_polydata(pd, planes, top=None):
    """Кость после резекции: сетка, обрезанная плоскостями, с закрытыми срезами.
    planes: [(origin, normal)] — нормаль смотрит в оставшуюся кость.
    top: (origin, normal) — граница зоны резов; выше неё кость остаётся как есть (без внутренней крышки)."""
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(pd)
    tri.Update()
    src = tri.GetOutput()
    lower, upper = src, None
    if top is not None:
        o, n = top
        upper = clip_keep(src, o, [-x for x in n])
    pc = vtk.vtkPlaneCollection()
    for o, n in planes:
        pc.AddItem(_plane(o, n))
    if top is not None:
        pc.AddItem(_plane(*top))
    cl = vtk.vtkClipClosedSurface()
    cl.SetInputData(lower)
    cl.SetClippingPlanes(pc)
    cl.SetGenerateFaces(1)
    cl.SetGenerateOutline(0)
    if top is not None:
        cl.SetScalarModeToLabels()
        cl.SetActivePlaneId(len(planes))      # крышка по границе зоны помечается отдельно и удаляется
    cl.Update()
    out = cl.GetOutput()
    if out.GetNumberOfCells() == 0:          # сетка не замкнута — обрезаем без крышек
        out = src
        for o, n in planes:
            out = clip_keep(out, o, n) if top is None else out
        if top is not None:
            low = clip_keep(src, *top)
            for o, n in planes:
                low = clip_keep(low, o, n)
            app = vtk.vtkAppendPolyData()
            app.AddInputData(low)
            app.AddInputData(upper)
            app.Update()
            out = app.GetOutput()
        top = None
    if top is not None:
        th = vtk.vtkThreshold()
        th.SetInputData(out)
        th.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_CELLS, out.GetCellData().GetScalars().GetName())
        th.SetLowerThreshold(-0.5)
        th.SetUpperThreshold(1.5)
        th.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_BETWEEN)
        gs = vtk.vtkGeometryFilter()
        gs.SetInputConnection(th.GetOutputPort())
        gs.Update()
        out = gs.GetOutput()
        app = vtk.vtkAppendPolyData()
        app.AddInputData(out)
        app.AddInputData(upper)
        app.Update()
        out = app.GetOutput()
    out.GetCellData().SetScalars(None)
    nm = vtk.vtkPolyDataNormals()
    nm.SetInputData(out)
    nm.SetFeatureAngle(40)
    nm.SplittingOn()
    nm.Update()
    res = vtk.vtkPolyData()
    res.DeepCopy(nm.GetOutput())
    return res
