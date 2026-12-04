# -*- coding: utf-8 -*-
"""ИИ-сегментация костей: своя модель nnU-Net v2 или расширение TotalSegmentator.
И экспорт ручных сегментаций в набор для обучения nnU-Net."""
import os
import sys
import re
import json
import time
import queue
import shutil
import hashlib
import threading
import subprocess
import importlib.util
import numpy as np
import qt
import slicer

from . import core, scene

SETTINGS = "TKAPlanner/ai/"
DEFAULTS = dict(backend="nnunet", results="", dataset="", config="3d_fullres", folds="0", trainer="nnUNetTrainer",
                plans="nnUNetPlans", labels="1=бедро, 2=голень", python="", device="cuda", fast="true", cpu="false")
BONE_WORDS = {"femur": ("бедр", "femur", "fem"), "tibia": ("голен", "больш", "tibia", "tib")}


# ------------------------------------------------------------------ настройки
def get(key):
    v = qt.QSettings().value(SETTINGS + key)
    if v is None or (str(v).strip() == "" and key in ("config", "trainer", "plans", "labels", "folds", "device")):
        return DEFAULTS.get(key, "")
    return str(v)


def put(key, value):
    qt.QSettings().setValue(SETTINGS + key, str(value))


def parse_labels(text):
    """«1=бедро, 2=голень» → {1: 'femur', 2: 'tibia'}."""
    out = {}
    for part in re.split(r"[,;\n]+", text or ""):
        if "=" not in part:
            continue
        v, name = part.split("=", 1)
        try:
            v = int(v.strip())
        except ValueError:
            continue
        low = name.strip().lower()
        for bone, words in BONE_WORDS.items():
            if any(w in low for w in words):
                out[v] = bone
    return out


def slicer_python():
    exe = "PythonSlicer.exe" if os.name == "nt" else "PythonSlicer"
    p = shutil.which("PythonSlicer") or os.path.join(slicer.app.slicerHome, "bin", exe)
    return p if os.path.exists(p) else sys.executable


def nnunet_in_slicer():
    return importlib.util.find_spec("nnunetv2") is not None


def install_nnunet():
    """PyTorch (через расширение PyTorch, если есть — с поддержкой видеокарты) и nnunetv2 в Python Slicer."""
    try:
        import PyTorchUtils
        PyTorchUtils.PyTorchUtilsLogic().installTorch(askConfirmation=True)
    except ImportError:
        pass
    if importlib.util.find_spec("torch") is None:
        if not slicer.util.confirmOkCancelDisplay(
                "PyTorch не установлен (рекомендуется расширение «PyTorch» из Extensions Manager — оно ставит версию "
                "для видеокарты). Продолжить и поставить вариант только для процессора?"):
            return False
    slicer.util.pip_install("nnunetv2")
    return True


# ------------------------------------------------------------------ запуск процесса с окном прогресса
def run_process(args, env, title):
    dlg = qt.QProgressDialog(title, "Отмена", 0, 0, slicer.util.mainWindow())
    dlg.setWindowTitle("Кобот TKA — ИИ-сегментация")
    dlg.setWindowModality(qt.Qt.WindowModal)
    dlg.setMinimumWidth(520)
    dlg.show()
    slicer.app.processEvents()
    flags = 0x08000000 if os.name == "nt" else 0       # без чёрного окна консоли в Windows
    env = dict(env)
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")   # живой вывод в окно, кириллица без ошибок
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace", bufsize=1, creationflags=flags,
                            start_new_session=(os.name != "nt"))
    q, log = queue.Queue(), []

    def reader():
        for line in proc.stdout:
            q.put(line.rstrip())
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    try:
        # ждём конца чтения, а не только процесса: иначе последние строки (текст ошибки) теряются
        while th.is_alive() or not q.empty():
            while not q.empty():
                line = q.get()
                log.append(line)
                print("[nnU-Net]", line)
                if line.strip():
                    dlg.setLabelText(title + "\n" + line.strip()[:110])
            slicer.app.processEvents()
            if dlg.wasCanceled:
                if os.name == "nt":      # nnU-Net запускает дочерние процессы — гасим всё дерево
                    subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=flags,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    try:
                        os.killpg(proc.pid, 9)
                    except Exception:
                        proc.kill()
                raise RuntimeError("Остановлено пользователем")
            time.sleep(0.05)
        proc.wait()
    finally:
        dlg.close()
    if proc.returncode != 0:
        raise RuntimeError("nnU-Net завершился с ошибкой:\n" + "\n".join(log[-15:]))
    return log


def export_volume(node, path):
    """Записать узел в файл, не меняя его путь хранения в сцене."""
    try:
        slicer.util.exportNode(node, path)
    except AttributeError:
        slicer.util.saveNode(node, path)


# ------------------------------------------------------------------ nnU-Net
def predict_nnunet(vol):
    """Метки nnU-Net в сетке серии (массив kji)."""
    results = get("results")
    if not results or not os.path.isdir(results):
        raise ValueError("Укажите папку моделей nnU-Net (nnUNet_results)")
    ds = get("dataset").strip()
    if not ds:
        raise ValueError("Укажите Dataset (номер или имя, например 501 или Dataset501_Knee)")
    tmp = slicer.util.tempDirectory("TKA_nnunet")
    inp, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    export_volume(vol, os.path.join(inp, "case_0000.nii.gz"))
    py = get("python").strip()
    external = bool(py)
    if not external:
        if not nnunet_in_slicer():
            raise ValueError("nnU-Net не установлен в Slicer. Нажмите «Установить nnU-Net в Slicer» "
                             "или укажите Python, где он уже установлен.")
        py = slicer_python()
    code = ("import sys; from nnunetv2.inference.predict_from_raw_data import predict_entry_point; "
            "sys.argv[0] = 'nnUNetv2_predict'; predict_entry_point()")
    args = [py, "-c", code, "-i", inp, "-o", out, "-d", ds, "-c", get("config") or "3d_fullres",
            "-tr", get("trainer") or "nnUNetTrainer", "-p", get("plans") or "nnUNetPlans",
            "-f"] + (get("folds") or "0").split() + ["-device", get("device") or "cuda"]
    if get("fast") == "true":
        args.append("--disable_tta")
    # внешний Python — с окружением, в котором запускали Slicer (без путей Python самого Slicer)
    env = dict(slicer.util.startupEnvironment()) if external else dict(os.environ)
    env.update(nnUNet_results=results, nnUNet_raw=tmp, nnUNet_preprocessed=tmp)
    run_process(args, env, f"nnU-Net: {vol.GetName()}")
    res = os.path.join(out, "case.nii.gz")
    if not os.path.exists(res):
        raise RuntimeError("nnU-Net не создал файл результата")
    lbl = slicer.util.loadLabelVolume(res, {"show": False})
    try:
        arr = slicer.util.arrayFromVolume(lbl).copy()
    finally:
        slicer.mrmlScene.RemoveNode(lbl)
    ref = slicer.util.arrayFromVolume(vol)
    if arr.shape != ref.shape:
        raise RuntimeError(f"Размер результата {arr.shape} не совпадает с серией {ref.shape}")
    shutil.rmtree(tmp, ignore_errors=True)
    return arr


def nnunet_masks(vol):
    arr = predict_nnunet(vol)
    mp = parse_labels(get("labels"))
    if not mp:
        raise ValueError("Не понял соответствие меток. Пример: 1=бедро, 2=голень")
    out = {}
    for v, bone in mp.items():
        out[bone] = (out[bone] | (arr == v)) if bone in out else (arr == v)
    return out


# ------------------------------------------------------------------ TotalSegmentator
def totalseg_available():
    return hasattr(slicer.modules, "totalsegmentator")


def _norm(name):
    return re.sub(r"[_\-]+", " ", (name or "").lower())


def totalseg_masks(vol, side, bones):
    """bones: {'femur', 'tibia'}. Бедро — задача total (с указанием стороны), голень — appendicular_bones
    (нужна бесплатная академическая лицензия TotalSegmentator)."""
    if not totalseg_available():
        raise ValueError("Расширение TotalSegmentator не установлено (Extensions Manager → TotalSegmentator)")
    import TotalSegmentator
    logic = TotalSegmentator.TotalSegmentatorLogic()
    try:
        logic.setupPythonRequirements()
    except Exception as e:
        raise RuntimeError(f"TotalSegmentator: не удалось подготовить Python: {e}")
    cpu = get("cpu") == "true"
    sword = "left" if side == "L" else "right"
    out, errors = {}, []
    jobs = []
    if "femur" in bones:
        jobs.append(("femur", "total", [f"femur_{sword}"]))
    if "tibia" in bones:
        jobs.append(("tibia", "appendicular_bones", None))
    for bone, task, subset in jobs:
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"TKA_tmp_{bone}")
        try:
            try:
                logic.process(vol, seg, cpu=cpu, task=task, subset=subset)
            except Exception as e:
                msg = str(e)
                if task == "appendicular_bones":
                    msg += ("\nГолень в TotalSegmentator есть только в задаче appendicular_bones — для неё нужна "
                            "бесплатная академическая лицензия (TotalSegmentator → License). Или используйте свою модель nnU-Net.")
                errors.append(f"{bone}: {msg}")
                continue
            sg = seg.GetSegmentation()
            pick = None
            for i in range(sg.GetNumberOfSegments()):
                sid = sg.GetNthSegmentID(i)
                n = _norm(sg.GetSegment(sid).GetName())
                if bone not in n:
                    continue
                other = "right" if sword == "left" else "left"
                if other in n:
                    continue
                pick = sid
                if sword in n:
                    break
            if pick is None:
                errors.append(f"{bone}: сегмент не найден в результате TotalSegmentator")
                continue
            out[bone] = slicer.util.arrayFromSegmentBinaryLabelmap(seg, pick, vol) > 0
        finally:
            slicer.mrmlScene.RemoveNode(seg)
    if not out and errors:
        raise RuntimeError("\n".join(errors))
    return out, errors


# ------------------------------------------------------------------ общее
def side_filter(mask, vol, side):
    """Оставить только оперируемую ногу, если в маске обе."""
    idx = np.nonzero(mask)
    if len(idx[0]) == 0:
        return mask
    M = scene.ijk_to_ras(vol)
    k, j, i = idx
    xs = M[0, 0] * i + M[0, 1] * j + M[0, 2] * k + M[0, 3]
    keep = core.split_side_mask(xs, side)
    if keep.all():
        return mask
    out = np.zeros_like(mask, dtype=bool)
    out[k[keep], j[keep], i[keep]] = True
    return out


def write_segments(vol, name, masks):
    """masks: {название участка: (маска kji, цвет)} → узел сегментации name (пересоздаётся)."""
    old = scene.node_by_name(name, "vtkMRMLSegmentationNode")
    if old is not None:
        slicer.mrmlScene.RemoveNode(old)
    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    seg.CreateDefaultDisplayNodes()
    seg.SetReferenceImageGeometryParameterFromVolumeNode(vol)
    ids = {}
    for title, (mask, color) in masks.items():
        sid = seg.GetSegmentation().AddEmptySegment("", title, color)
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask.astype(np.uint8), seg, sid, vol)
        ids[title] = sid
    seg.GetDisplayNode().SetVisibility3D(False)
    return seg, ids


# ------------------------------------------------------------------ набор для обучения
def case_id(patient_id, role):
    h = hashlib.sha1((patient_id or "anon").encode("utf-8")).hexdigest()[:10]
    return f"tka_{h}_{role}"


def export_training(root, dataset_id, dataset_name, cases):
    """cases: [(case_id, volume_node, {значение метки: маска kji})]. Формат nnU-Net v2 (raw)."""
    ds = os.path.join(root, f"Dataset{int(dataset_id):03d}_{dataset_name}")
    it, lt = os.path.join(ds, "imagesTr"), os.path.join(ds, "labelsTr")
    os.makedirs(it, exist_ok=True)
    os.makedirs(lt, exist_ok=True)
    for cid, vol, labels in cases:
        ref = slicer.util.arrayFromVolume(vol)
        arr = np.zeros(ref.shape, np.uint8)
        for v, m in labels.items():
            arr[m > 0] = v
        export_volume(vol, os.path.join(it, f"{cid}_0000.nii.gz"))
        lbl = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", "TKA_tmp_label")
        try:
            lbl.CopyOrientation(vol)
            slicer.util.updateVolumeFromArray(lbl, arr)
            export_volume(lbl, os.path.join(lt, f"{cid}.nii.gz"))
        finally:
            slicer.mrmlScene.RemoveNode(lbl)
    n = len([f for f in os.listdir(lt) if f.endswith(".nii.gz")])
    meta = dict(channel_names={"0": "CT"}, labels={"background": 0, "femur": 1, "tibia": 2},
                numTraining=n, file_ending=".nii.gz",
                description="Кобот TKA: бедро и голень по КТ протокола Mako (таз, колено, голеностоп)")
    with open(os.path.join(ds, "dataset.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return ds, n
