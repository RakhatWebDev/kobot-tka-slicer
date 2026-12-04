# -*- coding: utf-8 -*-
"""
Закрытие отверстий в сегментах костей — для 3D Slicer 5.8.
Запуск в Python Console:
    exec(open(r"<путь к репозиторию>\\tools\\fill_holes.py", encoding="utf-8").read())

Что делает с каждым видимым сегментом:
  расширить на HOLE_MM → инвертировать → оставить самый большой остров (наружный фон) →
  сузить на HOLE_MM → инвертировать. Итог: отверстия до ~HOLE_MM закрыты, форма кости сохранена.
  Если сегментов несколько (бедро + голень), в конце Grow from seeds разделяет их там,
  где после расширения они могли слипнуться.

Костномозговой канал, открытый у края серии, этим способом не заливается —
для сплошной кости используйте расширение SurfaceWrapSolidify (эффект Wrap Solidify).
"""
import vtk
import slicer

# Какие сегментации обработать (названия, которые создаёт модуль «Кобот TKA — Планирование»).
# Отсутствующие пропускаются. Можно вписать своё имя сегментации.
SEGMENTATIONS = ["Сегментация · таз", "Сегментация · колено", "Сегментация · голеностоп"]
HOLE_MM = 2.0          # максимальный размер закрываемого отверстия, мм
TMP_NAME = "_tmp_all"  # служебный сегмент, удаляется в конце


def cleanup_leftovers(seg):
    """Убрать то, что могло остаться после прошлого неудачного запуска."""
    sg = seg.GetSegmentation()
    for i in reversed(range(sg.GetNumberOfSegments())):
        sid = sg.GetNthSegmentID(i)
        name = sg.GetSegment(sid).GetName()
        if name == TMP_NAME or (name.startswith("Segment_") and _is_empty(seg, sid)):
            print(f"  удаляю служебный сегмент «{name}»")
            sg.RemoveSegment(sid)


def _is_empty(seg, sid):
    try:
        arr = slicer.util.arrayFromSegmentBinaryLabelmap(seg, sid)
        return arr is None or not arr.any()
    except Exception:
        return False


def remove_temp_editor_nodes():
    for n in list(slicer.util.getNodesByClass("vtkMRMLSegmentEditorNode")):
        if not n.GetSingletonTag():   # узел редактора модуля Segment Editor не трогаем
            slicer.mrmlScene.RemoveNode(n)


def fill_holes(seg, hole_mm=HOLE_MM):
    vol = seg.GetNodeReference(seg.GetReferenceImageGeometryReferenceRole())
    if vol is None:
        print(f"  пропуск: у «{seg.GetName()}» нет исходной серии")
        return
    ids_arr = vtk.vtkStringArray()
    seg.GetDisplayNode().GetVisibleSegmentIDs(ids_arr)
    ids = [ids_arr.GetValue(i) for i in range(ids_arr.GetNumberOfValues())]
    ids = [s for s in ids if not _is_empty(seg, s)]
    if not ids:
        print(f"  пропуск: в «{seg.GetName()}» нет непустых видимых сегментов")
        return

    w = slicer.qMRMLSegmentEditorWidget()
    w.setMRMLScene(slicer.mrmlScene)
    en = slicer.vtkMRMLSegmentEditorNode()
    slicer.mrmlScene.AddNode(en)
    w.setMRMLSegmentEditorNode(en)
    w.setSegmentationNode(seg)
    w.setSourceVolumeNode(vol)
    all_id = seg.GetSegmentation().AddEmptySegment("", TMP_NAME)
    en.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteNone)
    en.SetMaskMode(slicer.vtkMRMLSegmentationNode.EditAllowedEverywhere)
    try:
        for sid in ids:
            name = seg.GetSegmentation().GetSegment(sid).GetName()
            print(f"  «{name}»: закрываю отверстия до {hole_mm} мм")
            w.setCurrentSegmentID(sid)

            w.setActiveEffectByName("Margin")
            e = w.activeEffect()
            e.setParameter("MarginSizeMm", str(hole_mm))
            e.self().onApply()

            w.setActiveEffectByName("Logical operators")
            e = w.activeEffect()
            e.setParameter("Operation", "INVERT")
            e.self().onApply()

            w.setActiveEffectByName("Islands")
            e = w.activeEffect()
            e.setParameter("Operation", "KEEP_LARGEST_ISLAND")
            e.self().onApply()

            w.setActiveEffectByName("Margin")   # то же MarginSizeMm: фон растёт = кость сужается обратно
            e = w.activeEffect()
            e.setParameter("MarginSizeMm", str(hole_mm))
            e.self().onApply()

            w.setActiveEffectByName("Logical operators")
            e = w.activeEffect()
            e.setParameter("Operation", "INVERT")
            e.self().onApply()

            w.setCurrentSegmentID(all_id)
            w.setActiveEffectByName("Logical operators")
            e = w.activeEffect()
            e.setParameter("Operation", "UNION")
            e.setParameter("ModifierSegmentID", sid)
            e.self().onApply()

        if len(ids) > 1:
            print("  разделяю соприкасающиеся сегменты (Grow from seeds)")
            seg.GetDisplayNode().SetSegmentVisibility(all_id, False)
            en.SetMaskSegmentID(all_id)
            en.SetMaskMode(slicer.vtkMRMLSegmentationNode.EditAllowedInsideSingleSegment)
            w.setActiveEffectByName("Grow from seeds")
            e = w.activeEffect()
            e.self().onPreview()
            e.self().onApply()
    finally:
        w.setActiveEffectByName("")
        seg.GetSegmentation().RemoveSegment(all_id)
        slicer.mrmlScene.RemoveNode(en)
        w.deleteLater()


def run():
    remove_temp_editor_nodes()
    done = 0
    for name in SEGMENTATIONS:
        seg = slicer.mrmlScene.GetFirstNodeByName(name)
        if seg is None or not seg.IsA("vtkMRMLSegmentationNode"):
            print(f"«{name}» нет в сцене — пропуск")
            continue
        print(f"«{name}»")
        cleanup_leftovers(seg)
        with slicer.util.tryWithErrorDisplay(f"Ошибка при обработке «{name}»", waitCursor=True):
            fill_holes(seg)
            done += 1
    remove_temp_editor_nodes()
    print(f"Готово: обработано сегментаций {done}. Теперь в модуле «Кобот TKA» нажмите «Построить 3D-модели».")


run()
