# -*- coding: utf-8 -*-
"""
Ядро расчётов планирования TKA. Чистый numpy, без Slicer — можно тестировать отдельно.

Координаты: RAS (как в Slicer), миллиметры.
  +X — вправо пациента, +Y — вперёд (anterior), +Z — вверх (superior).

Соглашения по углам плана (как у AIMOOE):
  fem.vv  > 0 — варус бедренного компонента,  < 0 — вальгус
  fem.flex > 0 — сгибание компонента
  fem.rot  > 0 — наружная ротация (к TEA или PCA)
  tib.vv  > 0 — варус,  tib.slope > 0 — задний наклон,  tib.rot > 0 — наружная ротация (к оси Акаги)
"""
import math
import json
import hashlib
import numpy as np

DEG = 180.0 / math.pi
RAD = math.pi / 180.0
ANT = np.array([0.0, 1.0, 0.0])  # «вперёд» в RAS

# ---------------------------------------------------------------- ориентиры
# Порядок = порядок постановки в интерфейсе (как в AIMOOE).
FEM_LM = [
    ("hip",     "Центр головки бедра",
     "Серия таза. Кликните в центр головки: точка сама уточнится по сфере. Проверьте, что окружность сферы "
     "лежит по контуру головки на всех трёх срезах."),
    ("knee",    "Центр бедра в колене",
     "Вершина межмыщелковой вырезки: на корональном срезе — середина между мыщелками у верха вырезки, "
     "на сагиттальном — чуть впереди прикрепления ЗКС (точка входа в канал)."),
    ("medEpi",  "Медиальный надмыщелок",
     "Медиальная борозда (sulcus) — углубление в центре медиального надмыщелка, напротив центра круга "
     "мыщелка на сагиттальном срезе. Не самая медиальная точка: сзади бывают остеофиты и задний край мыщелка."),
    ("latEpi",  "Латеральный надмыщелок",
     "Вершина латерального надмыщелка — напротив центра круга латерального мыщелка на сагиттальном срезе. "
     "Проверка: TEA и линия задних мыщелков обычно расходятся на 1–5°, задние мыщелки повёрнуты внутрь."),
    ("medPost", "Медиальный мыщелок, задняя точка",
     "Самая задняя точка медиального мыщелка на аксиальном срезе. Можно найти автоматически."),
    ("latPost", "Латеральный мыщелок, задняя точка",
     "Самая задняя точка латерального мыщелка на аксиальном срезе. Можно найти автоматически."),
    ("medDist", "Медиальный мыщелок, дистальная точка",
     "Самая нижняя точка медиального мыщелка на корональном срезе. Можно найти автоматически."),
    ("latDist", "Латеральный мыщелок, дистальная точка",
     "Самая нижняя точка латерального мыщелка на корональном срезе. Можно найти автоматически."),
]
FEM_AUTO = ("medPost", "latPost", "medDist", "latDist")

TIB_LM = [
    ("plateau", "Центр голени в колене",
     "Центр плато между межмыщелковыми возвышениями (точка входа в канал): на аксиальном срезе — середина плато."),
    ("ankle",   "Центр голеностопа",
     "Серия голеностопа. На корональном срезе — середина суставной поверхности большеберцовой кости над куполом "
     "таранной, на сагиттальном — середина по переднезаднему размеру."),
    ("tub",     "Бугристость (мед. треть)",
     "Самая передняя точка бугристости большеберцовой кости, на границе медиальной и средней трети её ширины."),
    ("pcl",     "Место прикрепления ЗКС",
     "Середина заднего края плато в задней межмыщелковой ямке; на сагиттальном срезе — сзади, чуть ниже плато."),
    ("medPlat", "Центр медиального плато",
     "Центр (самая глубокая часть) медиальной суставной площадки. Можно найти автоматически."),
    ("latPlat", "Центр латерального плато",
     "Центр латеральной суставной площадки. Можно найти автоматически."),
]
TIB_AUTO = ("medPlat", "latPlat")

REG_POINTS = {
    "femur": [("r1", "Медиальный дистальный мыщелок"), ("r2", "Латеральный дистальный мыщелок"),
              ("r3", "Передний кортекс над блоком"), ("r4", "Медиальный надмыщелок"), ("r5", "Латеральный надмыщелок")],
    "tibia": [("r1", "Медиальное плато"), ("r2", "Латеральное плато"), ("r3", "Бугристость"),
              ("r4", "Передне-медиальный кортекс"), ("r5", "Передне-латеральный кортекс")],
}

# ---------------------------------------------------------------- импланты (условная линейка)
FEM_SIZES = [dict(AP=54, ML=58), dict(AP=57, ML=61), dict(AP=60, ML=64), dict(AP=63, ML=67),
             dict(AP=66, ML=70), dict(AP=69, ML=73), dict(AP=72, ML=76), dict(AP=75, ML=79)]
TIB_SIZES = [dict(ML=62, AP=41), dict(ML=65, AP=43), dict(ML=68, AP=45), dict(ML=71, AP=47),
             dict(ML=74, AP=49), dict(ML=77, AP=51), dict(ML=80, AP=53), dict(ML=83, AP=55)]
INSERTS = [9, 10, 11, 12, 14, 16, 18]
IMPL = dict(tD=9.0, tP=9.0, tA=6.0, tray=4.0, chamfer=8.0)
IMPLANT_SYSTEM = "Условная линейка 1–8 (не реальная система)"
LIB = None   # библиотека STL имплантов (load_implant_library)


def size_name(kind, i):
    sizes = FEM_SIZES if kind == "fem" else TIB_SIZES
    if i is None:
        return "—"
    return sizes[i].get("name", str(i + 1))


def _read_stl(path):
    """Бинарный или ASCII STL → массив треугольников (N, 3, 3)."""
    import struct
    with open(path, "rb") as fh:
        b = fh.read()
    n = struct.unpack("<I", b[80:84])[0] if len(b) >= 84 else 0
    if len(b) == 84 + n * 50:
        a = np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        return a["v"].astype(float)
    pts = [list(map(float, ln.split()[1:4])) for ln in b.decode("ascii", "ignore").splitlines()
           if ln.strip().startswith("vertex")]
    return np.array(pts, float).reshape(-1, 3, 3)


def _face_normals(T):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def load_implant_library(folder):
    """Библиотека из папки Resources/Implants: Femoral_Component_<размер>.stl, Baseplate_<размер>.stl, Insert_<размер>.stl.
    Локальные оси моделей (проверено по геометрии):
      бедренный компонент — X вперёд, Y медиально (модель правого колена), Z вверх; внутренний дистальный срез z = 0;
      платформа/вкладыш — X по ширине, Y назад, Z вверх; нижняя поверхность платформы z = 0, верх 3 мм,
      вкладыш 3…12 мм (толщину меняем растяжением по Z)."""
    import os
    global LIB, FEM_SIZES, TIB_SIZES, IMPLANT_SYSTEM
    names = [f"{a}{b}" for a in "SML" for b in "1234"]
    fem, tib = [], []
    for nm in names:
        pf = os.path.join(folder, f"Femoral_Component_{nm}.stl")
        pb = os.path.join(folder, f"Baseplate_{nm}.stl")
        pi = os.path.join(folder, f"Insert_{nm}.stl")
        if not (os.path.exists(pf) and os.path.exists(pb) and os.path.exists(pi)):
            continue
        T = _read_stl(pf)
        V = T.reshape(-1, 3)
        n, c = _face_normals(T), T.mean(1)
        post = c[(n[:, 0] > 0.95) & (c[:, 0] < 0)]
        ant = c[(n[:, 0] < -0.95) & (c[:, 0] > 0)]
        uP_l = float(np.median(post[:, 0])) if len(post) else float(V[:, 0].min() + 5)
        uA_l = float(np.median(ant[:, 0])) if len(ant) else float(V[:, 0].max() - 7)
        fem.append(dict(name=nm, T=T, AP=round(float(np.ptp(V[:, 0])), 1), ML=round(float(np.ptp(V[:, 1])), 1),
                        uP_l=uP_l, uA_l=uA_l, tP=uP_l - float(V[:, 0].min()), tA=float(V[:, 0].max()) - uA_l,
                        tD=-float(V[:, 2].min())))
        B = _read_stl(pb)
        I = _read_stl(pi)
        BV = B.reshape(-1, 3)
        tib.append(dict(name=nm, T=B, Tins=I, ML=round(float(np.ptp(BV[:, 0])), 1), AP=round(float(np.ptp(BV[:, 1])), 1),
                        ycen=float((BV[:, 1].max() + BV[:, 1].min()) / 2), tray=3.0,
                        ins0=float(I.reshape(-1, 3)[:, 2].max() - 3.0)))
    if not fem:
        return None
    LIB = dict(folder=folder, fem=fem, tib=tib)
    FEM_SIZES = [{k: v for k, v in f.items() if k != "T"} for f in fem]
    TIB_SIZES = [{k: v for k, v in t.items() if k not in ("T", "Tins")} for t in tib]
    IMPL["tD"] = float(np.median([f["tD"] for f in fem]))
    IMPL["tP"] = float(np.median([f["tP"] for f in fem]))
    IMPL["tA"] = float(np.median([f["tA"] for f in fem]))
    IMPL["tray"] = 3.0
    IMPLANT_SYSTEM = f"Библиотека STL «Scaled STLs By Parts», NonIso, размеры {fem[0]['name']}–{fem[-1]['name']}"
    return LIB


# ---------------------------------------------------------------- векторная математика
def v3(p):
    return np.asarray(p, dtype=float).reshape(3)


def nrm(a):
    a = v3(a)
    n = np.linalg.norm(a)
    return a / n if n > 1e-12 else a


def orth(a, *ns):
    r = v3(a).copy()
    for n in ns:
        r = r - np.dot(r, n) * n
    return nrm(r)


def ang_in(u, v, n):
    """Угол 0..180° между u и v, спроецированными на плоскость с нормалью n."""
    a, b = orth(u, n), orth(v, n)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def rot_ax(v, k, th):
    v, k = v3(v), v3(k)
    c, s = math.cos(th), math.sin(th)
    return v * c + np.cross(k, v) * s + k * np.dot(k, v) * (1 - c)


def tilt_axis(z, m, a, toward_m_deg, toward_a_deg):
    return nrm(z + m * math.tan(toward_m_deg * RAD) + a * math.tan(toward_a_deg * RAD))


def fit_sphere(P):
    P = np.asarray(P, float)
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3]
    r = math.sqrt(max(x[3] + c.dot(c), 0))
    return c, r


def refine_sphere(P, click, iters=6, band=3.0):
    """Сфера по точкам поверхности с отбрасыванием выбросов. Возвращает (центр, радиус, rms, n) или None."""
    P = np.asarray(P, float)
    if len(P) < 60:
        return None
    c, r = fit_sphere(P)
    for _ in range(iters):
        d = np.abs(np.linalg.norm(P - c, axis=1) - r)
        keep = P[d < band]
        if len(keep) < 60:
            break
        c, r = fit_sphere(keep)
    d = np.linalg.norm(P - c, axis=1) - r
    inl = np.abs(d) < band
    rms = float(np.sqrt((d[inl] ** 2).mean())) if inl.any() else 99.0
    # клик может быть и в центре головки (на срезе), и на её поверхности (в 3D)
    if not (15.0 < r < 35.0) or np.linalg.norm(c - v3(click)) > r + 10.0:
        return None
    return c, r, rms, int(inl.sum())


def bone_edge_points(arr_kji, ijk_to_ras, click_ras, radius=35.0, thr=250.0):
    """Точки края кости (HU > thr) вокруг клика. arr_kji — массив как в slicer.util.arrayFromVolume."""
    M = np.asarray(ijk_to_ras, float)
    Minv = np.linalg.inv(M)
    c = Minv @ np.r_[v3(click_ras), 1.0]
    sp = np.linalg.norm(M[:3, :3], axis=0)  # шаг по i, j, k
    rad = np.ceil(radius / sp).astype(int) + 1
    ci = np.round(c[:3]).astype(int)
    lo = np.maximum(ci - rad, 0)
    hi = np.minimum(ci + rad + 1, np.array(arr_kji.shape[::-1]))
    if np.any(hi - lo < 3):
        return np.zeros((0, 3))
    sub = arr_kji[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]] > thr
    inner = sub.copy()
    for ax in range(3):
        for sh in (1, -1):
            inner &= np.roll(sub, sh, axis=ax)
    edge = sub & ~inner
    k, j, i = np.nonzero(edge)
    ijk = np.c_[i + lo[0], j + lo[1], k + lo[2], np.ones(len(i))]
    ras = (M @ ijk.T).T[:, :3]
    return ras[np.linalg.norm(ras - v3(click_ras), axis=1) < radius]


def hip_center_from_volume(arr_kji, ijk_to_ras, click_ras, thr=250.0):
    """Центр головки бедра: сфера по краю кости, с пересбором точек вокруг найденного центра,
    пока центр не перестанет смещаться. Возвращает (центр, радиус, rms, n) или None."""
    click = v3(click_ras)
    P = bone_edge_points(arr_kji, ijk_to_ras, click, radius=40.0, thr=thr)
    return hip_center_from_points(P, click)


def hip_center_from_points(P, click_ras):
    """То же по точкам поверхности (вершинам модели проксимального бедра или краю кости на КТ)."""
    click = v3(click_ras)
    P = np.asarray(P, float)
    c = click
    best = None
    for _ in range(8):
        Q = P[np.linalg.norm(P - c, axis=1) < 32.0]
        r = refine_sphere(Q, click)
        if r is None:
            break
        moved = np.linalg.norm(r[0] - c)
        c, best = r[0], r
        if moved < 0.3:
            break
    return best


# ---------------------------------------------------------------- системы координат костей
def lateral_sign(side):
    """Направление «латерально» по оси X в RAS: правое колено → +X, левое → −X."""
    return 1.0 if side == "R" else -1.0


def compute_frames(fem, tib, side, valgus=6.0):
    """fem/tib — словари {ключ: точка RAS}. Возвращает F, T (dict с ok, K, z, m, a …)."""
    F, T = {"ok": False}, {"ok": False}
    ls = lateral_sign(side)
    f = {k: v3(p) for k, p in fem.items() if p is not None}
    t = {k: v3(p) for k, p in tib.items() if p is not None}
    if all(k in f for k in ("knee", "medEpi", "latEpi")) and ("hip" in f or "shaftP" in f):
        K = f["knee"]
        m0 = f["latEpi"] - f["medEpi"]
        approx = False
        if "hip" in f:
            z = nrm(f["hip"] - K)
        else:  # нет головки: ось диафиза + угол вальгуса
            an = nrm(f["shaftP"] - K)
            m1 = orth(m0, an)
            z = nrm(an * math.cos(valgus * RAD) - m1 * math.sin(valgus * RAD))
            approx = True
        m = orth(m0, z)
        a = nrm(np.cross(z, m))
        if np.dot(a, ANT) < 0:
            a = -a
        F = dict(ok=True, K=K, z=z, m=m, a=a, approx=approx, hip=f.get("hip"),
                 sideOk=bool(np.sign(m[0]) == ls))
    if "plateau" in t and ("ankle" in t or "shaftD" in t):
        K = t["plateau"]
        z = nrm(K - t.get("ankle", t.get("shaftD")))
        approx = "ankle" not in t
        a = orth(t["tub"] - t["pcl"], z) if ("tub" in t and "pcl" in t) else orth(ANT, z)
        if np.dot(a, ANT) < 0:
            a = -a
        m = nrm(np.cross(a, z))
        ref = F["m"] if F["ok"] else (t["latPlat"] - t["medPlat"] if ("latPlat" in t and "medPlat" in t)
                                      else np.array([ls, 0.0, 0.0]))
        if np.dot(m, ref) < 0:
            m = -m
        T = dict(ok=True, K=K, z=z, m=m, a=a, approx=approx, akagi=("tub" in t and "pcl" in t),
                 ankle=t.get("ankle"))
    return F, T


def _extreme(P, K, m, n, side=0, filt=None, min_side=6.0):
    """Вершина с максимальной проекцией на n в компартменте side (−1 мед., +1 лат.)."""
    d = P - K
    ok = np.ones(len(P), bool)
    if side:
        ok &= (d @ m) * side >= min_side
    if filt is not None:
        ok &= filt(d)
    if not ok.any():
        return None
    s = P @ n
    s[~ok] = -np.inf
    return P[int(np.argmax(s))].copy()


def near(P, c, r):
    return P[np.linalg.norm(P - v3(c), axis=1) < r]


def auto_femur_points(fem, side, femur_pts):
    F, _ = compute_frames(fem, {}, side)
    if not F["ok"]:
        return {}
    P = near(femur_pts, F["K"], 70)
    nd, npost = -F["z"], -F["a"]
    near_dist = lambda d: (d @ F["z"]) < 35
    out = dict(medDist=_extreme(P, F["K"], F["m"], nd, -1), latDist=_extreme(P, F["K"], F["m"], nd, 1),
               medPost=_extreme(P, F["K"], F["m"], npost, -1, near_dist),
               latPost=_extreme(P, F["K"], F["m"], npost, 1, near_dist))
    return {k: v for k, v in out.items() if v is not None}


def auto_tibia_points(tib, fem, side, tibia_pts):
    F, T = compute_frames(fem, tib, side)
    if not T["ok"]:
        return {}
    P = near(tibia_pts, T["K"], 55)
    top = lambda d: ((d @ T["z"]) > -20) & (np.abs(d @ T["a"]) < 22)
    out = {}
    for key, s in (("medPlat", -1), ("latPlat", 1)):
        # центр плато: середина верхних точек компартмента, а не самая высокая точка
        d = P - T["K"]
        sel = ((d @ T["m"]) * s >= 8) & ((d @ T["m"]) * s <= 30) & top(d)
        if sel.sum() < 20:
            continue
        Q = P[sel]
        h = Q @ T["z"]
        hi = Q[h > np.percentile(h, 85)]
        out[key] = hi.mean(0)
    return out


def metrics(fem, tib, side):
    F, T = compute_frames(fem, tib, side)
    f = {k: v3(p) for k, p in fem.items() if p is not None}
    t = {k: v3(p) for k, p in tib.items() if p is not None}
    r = {}
    if F["ok"] and "medDist" in f and "latDist" in f:
        r["mLDFA"] = ang_in(F["z"], f["latDist"] - f["medDist"], F["a"])
    if F["ok"] and "medPost" in f and "latPost" in f:
        r["TEA_PCA"] = ang_in(f["latEpi"] - f["medEpi"], f["latPost"] - f["medPost"], F["z"])
    if T["ok"] and "medPlat" in t and "latPlat" in t:
        r["MPTA"] = ang_in(-T["z"], t["medPlat"] - t["latPlat"], T["a"])
    if F["ok"]:
        if F.get("hip") is not None:
            r["femLen"] = float(np.linalg.norm(F["hip"] - F["K"]))
    if T["ok"] and T.get("ankle") is not None:
        r["tibLen"] = float(np.linalg.norm(T["K"] - T["ankle"]))
    if F["ok"] and T["ok"]:
        up, m, a = F["z"], F["m"], F["a"]
        tz = orth(T["z"], a)
        varus = math.degrees(math.atan2(float(tz @ m), float(tz @ up)))
        r["varus"] = varus            # > 0 — варус
        r["HKA"] = 180.0 - varus
        r["approx"] = bool(F["approx"] or T["approx"])
        p1 = F["hip"] if F.get("hip") is not None else F["K"] + F["z"] * 430
        p2 = T["ankle"] if T.get("ankle") is not None else T["K"] - T["z"] * 380
        r["len"] = float(np.linalg.norm(p1 - p2))
        if T["akagi"]:
            r["tibRot"] = ang_in(F["a"], T["a"], T["z"])
    return r


def fmt_hka(h, varus):
    if h is None:
        return "—"
    tag = "варус" if varus > 0.05 else ("вальгус" if varus < -0.05 else "нейтрально")
    return f"{h:.1f}° ({tag} {abs(varus):.1f}°)"


# ---------------------------------------------------------------- план
def default_plan():
    return dict(fem=dict(vv=0.0, flex=3.0, rot=0.0, D=IMPL["tD"], P=IMPL["tP"], ml=0.0, size=None, rotRef="TEA"),
                tib=dict(vv=0.0, slope=3.0, rot=0.0, R=9.0, ml=0.0, ap=0.0, size=None, ins=1),
                implantSystem=IMPLANT_SYSTEM)


def rot_ext(mi, mref, zi):
    """«+» = наружная ротация (передняя поверхность развёрнута латерально)."""
    aref = orth(ANT, zi, mref)
    return math.degrees(math.atan2(-float(mi @ aref), float(mi @ mref)))


def compute_plan(plan, fem, tib, side, femur_pts, tibia_pts):
    F, T = compute_frames(fem, tib, side)
    if not (F["ok"] and T["ok"]) or femur_pts is None or tibia_pts is None:
        return None
    f = {k: v3(p) for k, p in fem.items() if p is not None}
    t = {k: v3(p) for k, p in tib.items() if p is not None}
    res = dict(F=F, T=T)

    # ---------- бедро
    p = plan["fem"]
    zi = tilt_axis(F["z"], F["m"], F["a"], p["vv"], p["flex"])
    aBase = orth(F["a"], zi)
    mBase = orth(F["m"], zi, aBase)
    if p.get("rotRef") == "PCA" and "medPost" in f and "latPost" in f:
        pca = orth(f["latPost"] - f["medPost"], zi)
        th = math.atan2(float(np.cross(mBase, pca) @ zi), float(mBase @ pca))
        mBase = rot_ax(mBase, zi, th)
        aBase = nrm(np.cross(zi, mBase))
        if aBase @ ANT < 0:
            aBase = -aBase
    ext = p["rot"] * RAD
    ai = nrm(aBase * math.cos(ext) + mBase * math.sin(ext))
    mi = orth(mBase, zi, ai)
    P = near(femur_pts, F["K"], 90)
    nd, npo = -zi, -ai
    nr = lambda d: (d @ zi) < 40
    dM = _extreme(P, F["K"], mi, nd, -1)
    dL = _extreme(P, F["K"], mi, nd, 1)
    pM = _extreme(P, F["K"], mi, npo, -1, nr)
    pL = _extreme(P, F["K"], mi, npo, 1, nr)
    if any(x is None for x in (dM, dL, pM, pL)):
        return None
    sdM, sdL, spM, spL = dM @ nd, dL @ nd, pM @ npo, pL @ npo
    cD = max(sdM, sdL) - p["D"]
    cP = max(spM, spL) - p["P"]
    h = -(P @ nd) + cD                     # высота над дистальным срезом
    lat = np.abs((P - F["K"]) @ mi)
    band = (h > 25) & (h < 45) & (lat < 20)
    sAnt = float((P[band] @ ai).max()) if band.any() else float("nan")
    boneAP = sAnt + max(spM, spL)
    if p["size"] is None:
        p["size"] = int(np.argmin([abs(s["AP"] - boneAP) for s in FEM_SIZES]))
    p["size"] = int(min(max(p["size"], 0), len(FEM_SIZES) - 1))
    sz = FEM_SIZES[p["size"]]
    uP = -cP
    if "uA_l" in sz:   # реальный компонент: глубина коробки между передним и задним срезами
        uA = uP + (sz["uA_l"] - sz["uP_l"])
    else:
        uA = uP + sz["AP"] - IMPL["tP"] - IMPL["tA"]
    band2 = (h > 40) & (h < 55) & (lat < 15)
    sBand = float((P[band2] @ ai).max()) if band2.any() else float("nan")
    mc = float(F["K"] @ mi) + float(p.get("ml", 0.0))      # сдвиг компонента по ширине (+ латерально)
    # свес по ширине: кость чуть выше дистального среза против краёв компонента
    nearcut = (h > 3) & (h < 15)
    if nearcut.any() and "ML" in sz:
        uu = P[nearcut] @ mi
        f_overL = float(mc + sz["ML"] / 2 - uu.max())
        f_overM = float(uu.min() - (mc - sz["ML"] / 2))
    else:
        f_overL = f_overM = float("nan")
    res["fem"] = dict(overL=f_overL, overM=f_overM, ml=float(p.get("ml", 0.0)), zi=zi, ai=ai, mi=mi, cD=cD, cP=cP, uP=uP, uA=uA, size=p["size"], sz=sz, mc=mc,
                      depth=dict(dM=sdM - cD, dL=sdL - cD, pM=spM - cP, pL=spL - cP),
                      antCut=sAnt - uA, notch=sBand - uA, boneAP=boneAP,
                      ref=dict(dM=dM, dL=dL, pM=pM, pL=pL),
                      rotTEA=rot_ext(mi, orth(F["m"], zi), zi),
                      rotPCA=rot_ext(mi, orth(f["latPost"] - f["medPost"], zi), zi) if ("medPost" in f and "latPost" in f) else None)

    # ---------- голень
    p = plan["tib"]
    zt = tilt_axis(T["z"], T["m"], T["a"], -p["vv"], -p["slope"])
    at = orth(T["a"], zt)
    ext = p["rot"] * RAD
    at = nrm(at * math.cos(ext) + orth(T["m"], zt, at) * math.sin(ext))
    mt = orth(T["m"], zt, at)
    Q = near(tibia_pts, T["K"], 60)

    def near_top(ref):
        d = Q - ref
        ok = (np.abs(d @ zt) <= 12) & (np.hypot(d @ mt, d @ at) <= 9)
        if not ok.any():
            return None
        s = Q @ zt
        s[~ok] = -np.inf
        return Q[int(np.argmax(s))].copy()

    rM = near_top(t["medPlat"]) if "medPlat" in t else _extreme(Q, T["K"], mt, zt, -1)
    rL = near_top(t["latPlat"]) if "latPlat" in t else _extreme(Q, T["K"], mt, zt, 1)
    if rM is None or rL is None:
        return None
    sM, sL = rM @ zt, rL @ zt
    cT = max(sM, sL) - p["R"]
    sl = np.abs(Q @ zt - cT) <= 1.2
    if sl.sum() > 10:
        u, w = Q[sl] @ mt, Q[sl] @ at
        boneML, boneAPt = float(u.max() - u.min()), float(w.max() - w.min())
        center = [(u.max() + u.min()) / 2, (w.max() + w.min()) / 2]
        ub, wb = (float(u.min()), float(u.max())), (float(w.min()), float(w.max()))
    else:
        boneML, boneAPt = float("nan"), float("nan")
        center = [float(T["K"] @ mt), float(T["K"] @ at)]
        ub = wb = (float("nan"), float("nan"))
    center = [center[0] + float(p.get("ml", 0.0)), center[1] + float(p.get("ap", 0.0))]   # сдвиг платформы
    if p["size"] is None:
        b = 0
        for i, s in enumerate(TIB_SIZES):
            if s["ML"] <= boneML + 1:
                b = i
        p["size"] = b
    p["size"] = int(min(max(p["size"], 0), len(TIB_SIZES) - 1))
    tsz = TIB_SIZES[p["size"]]
    ins = INSERTS[p["ins"]]
    cu, cw = center[0], center[1] + (tsz.get("ycen", 0.0) * 0)
    over = dict(L=cu + tsz["ML"] / 2 - ub[1], M=ub[0] - (cu - tsz["ML"] / 2),
                A=cw + tsz["AP"] / 2 - wb[1], P=wb[0] - (cw - tsz["AP"] / 2))
    res["tib"] = dict(over=over, ml=float(p.get("ml", 0.0)), ap=float(p.get("ap", 0.0)),
                      zt=zt, at=at, mt=mt, cT=cT, sz=tsz, size=p["size"], ins=ins,
                      depth=dict(M=sM - cT, L=sL - cT), boneML=boneML, boneAP=boneAPt,
                      overML=tsz["ML"] - boneML, overAP=tsz["AP"] - boneAPt, center=center,
                      ref=dict(rM=rM, rL=rL), rotAkagi=p["rot"])

    # ---------- суммарно (пространство под имплант, как серые числа AIMOOE)
    fd, td = res["fem"]["depth"], res["tib"]["depth"]
    res["sum"] = dict(extM=fd["dM"] + td["M"], extL=fd["dL"] + td["L"],
                      flexM=fd["pM"] + td["M"], flexL=fd["pL"] + td["L"],
                      implExt=res["fem"]["sz"].get("tD", IMPL["tD"]) + IMPL["tray"] + ins,
                      implFlex=res["fem"]["sz"].get("tP", IMPL["tP"]) + IMPL["tray"] + ins)
    pre = metrics(fem, tib, side)
    res["pre"] = pre
    res["postVarus"] = plan["fem"]["vv"] + plan["tib"]["vv"]
    res["postHKA"] = 180.0 - res["postVarus"]
    if "len" in pre:
        dl = ((res["sum"]["implExt"] - res["sum"]["extM"]) + (res["sum"]["implExt"] - res["sum"]["extL"])) / 2
        res["lenPost"] = pre["len"] + dl
    res["warnings"] = plan_warnings(res)
    return res


def plan_warnings(res):
    """Как у AIMOOE: главное — промежуток в разгибании равен промежутку в сгибании в каждом отделе.
    Разница медиального и латерального отделов до 3 мм допустима."""
    w = []
    fe, te, s = res["fem"], res["tib"], res["sum"]
    if fe["notch"] == fe["notch"] and fe["notch"] > 0.5:
        w.append(f"Пропил переднего кортекса бедра {fe['notch']:.1f} мм — увеличьте размер или уменьшите заднюю резекцию")
    for k, name in (("M", "медиально"), ("L", "латерально"), ("A", "спереди"), ("P", "сзади")):
        v = te.get("over", {}).get(k, float("nan"))
        if v == v and v > 2:
            w.append(f"Свес тибиальной платформы {name} {v:.1f} мм — сдвиньте платформу или уменьшите размер")
    for k, name in (("overM", "медиально"), ("overL", "латерально")):
        v = fe.get(k, float("nan"))
        if v == v and v > 3:
            w.append(f"Свес бедренного компонента {name} {v:.1f} мм — сдвиньте компонент или уменьшите размер")
    for c, name in (("M", "медиально"), ("L", "латерально")):
        d = s["flex" + c] - s["ext" + c]
        if abs(d) > 2.0:
            what = "сгибание шире разгибания" if d > 0 else "сгибание уже разгибания"
            w.append(f"Промежуток {name}: разгибание {s['ext' + c]:.1f}, сгибание {s['flex' + c]:.1f} мм — {what} на {abs(d):.1f} мм")
    if abs(s["extM"] - s["extL"]) > 3.0:
        w.append(f"Разгибание: медиально {s['extM']:.1f}, латерально {s['extL']:.1f} мм — разница {abs(s['extM'] - s['extL']):.1f} мм")
    # проверка ориентиров: обычно TEA и PCA расходятся на 3 ± 2°, компонент ставят 0…5° наружу к TEA
    rt0, rp0 = fe.get("rotTEA"), fe.get("rotPCA")
    if rt0 is not None and rp0 is not None and rt0 == rt0 and rp0 == rp0:
        tw = rp0 - rt0          # норма: линия задних мыщелков повёрнута внутрь от TEA на 0…6°
        if tw < -1.0 or tw > 7.0:
            w.append(f"Угол TEA–PCA {tw:+.1f}° — вне обычного (+1…+5°, задние мыщелки повёрнуты внутрь). "
                     f"Проверьте надмыщелки и задние мыщелки на шаге 3: от них зависит ротация компонента")
    rt = fe.get("rotTEA")
    if rt is not None and rt == rt and not (-1.0 <= rt <= 5.5):
        w.append(f"Ротация бедренного компонента к TEA {rt:+.1f}° — вне обычного диапазона 0…5° наружу")
    return w

# ---------------------------------------------------------------- удаляемая кость
def femur_resected_mask(P, fe):
    P = np.asarray(P, float)
    w, u, mm = P @ fe["zi"], P @ fe["ai"], P @ fe["mi"] - fe["mc"]
    wD = -fe["cD"]
    ch = IMPL["chamfer"]
    zone = (w < wD + 60) & (np.abs(mm) < fe["sz"]["ML"] / 2 + 12)
    cut = (w < wD) | (u < fe["uP"]) | (u > fe["uA"]) | ((u - fe["uP"]) + (w - wD) < ch) | ((fe["uA"] - u) + (w - wD) < ch)
    return zone & cut


def tibia_resected_mask(P, te, T):
    P = np.asarray(P, float)
    return ((P @ te["zt"]) > te["cT"]) & (np.linalg.norm(P - T["K"], axis=1) < 60)


# ---------------------------------------------------------------- геометрия компонентов (профили)
def femoral_profile(fe):
    """Замкнутый профиль бедренного компонента в координатах (u вдоль ai, w вдоль zi)."""
    uP, uA, sz, ch = fe["uP"], fe["uA"], fe["sz"], IMPL["chamfer"]
    wD = -fe["cD"]
    Hp, Ha = 32.0, max(38.0, sz["AP"] * 0.72)
    inner = [(uP, wD + Hp), (uP, wD + ch), (uP + ch, wD), (uA - ch, wD), (uA, wD + ch), (uA, wD + Ha)]
    outer = [(uA + IMPL["tA"], wD + Ha), (uA + IMPL["tA"], wD + ch), (uA - ch + 2, wD - IMPL["tD"] + 1),
             (uP + ch - 2, wD - IMPL["tD"] + 1), (uP - IMPL["tP"], wD + ch), (uP - IMPL["tP"] + 3, wD + Hp - 4)]
    return inner + outer


def tibial_outline(te, n=48):
    a, b = te["sz"]["ML"] / 2, te["sz"]["AP"] / 2
    pts = []
    for i in range(n):
        th = i / n * 2 * math.pi
        c, s = math.cos(th), math.sin(th)
        pts.append((te["center"][0] + a * math.copysign(abs(c) ** 0.55, c),
                    te["center"][1] + b * math.copysign(abs(s) ** 0.55, s)))
    return pts


def extruded_mesh(profile2d, basis_u, basis_w, axis_e, e0, e1):
    """Призма: профиль в плоскости (basis_u, basis_w), выдавленный вдоль axis_e от e0 до e1.
    Возвращает (вершины Nx3, треугольники Mx3). Крышки триангулируются веером от центроида
    (для невыпуклого профиля бедра — ушной обрезкой)."""
    pr = np.asarray(profile2d, float)
    n = len(pr)
    U, W, E = v3(basis_u), v3(basis_w), v3(axis_e)
    pts = []
    for e in (e0, e1):
        for u, w in pr:
            pts.append(U * u + W * w + E * e)
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [(i, j, n + j), (i, n + j, n + i)]
    cap = _earclip(pr)
    for a, b, c in cap:
        tris.append((a, c, b))
        tris.append((n + a, n + b, n + c))
    V = np.array(pts)
    Tr = np.array(tris, int)
    # согласовать ориентацию наружу по знаку объёма
    vol = np.einsum("ij,ij->i", V[Tr[:, 0]], np.cross(V[Tr[:, 1]], V[Tr[:, 2]])).sum()
    if vol < 0:
        Tr = Tr[:, [0, 2, 1]]
    return V, Tr


def _earclip(pr):
    pr = np.asarray(pr, float)
    idx = list(range(len(pr)))
    area = 0.5 * sum(pr[i][0] * pr[(i + 1) % len(pr)][1] - pr[(i + 1) % len(pr)][0] * pr[i][1] for i in idx)
    if area < 0:
        idx = idx[::-1]
    out = []
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            A, B, C = pr[a], pr[b], pr[c]
            cr = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])
            if cr <= 1e-9:
                continue
            ok = True
            for o in idx:
                if o in (a, b, c):
                    continue
                if _in_tri(pr[o], A, B, C):
                    ok = False
                    break
            if ok:
                out.append((a, b, c))
                idx.pop(k)
                break
        else:
            break
    if len(idx) == 3:
        out.append(tuple(idx))
    return out


def _in_tri(p, a, b, c):
    def s(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = s(p, a, b), s(p, b, c), s(p, c, a)
    return not (((d1 < 0) or (d2 < 0) or (d3 < 0)) and ((d1 > 0) or (d2 > 0) or (d3 > 0)))


def _place(T, M, t):
    """Треугольники (N,3,3) → вершины/индексы после p' = M·p + t; при отражении (det<0) меняем обход."""
    V = T.reshape(-1, 3) @ M.T + t
    F = np.arange(len(V)).reshape(-1, 3)
    if np.linalg.det(M) < 0:
        F = F[:, [0, 2, 1]]
    return V, F


def library_meshes(res):
    fe, te = res["fem"], res["tib"]
    f = LIB["fem"][fe["size"]]
    # бедро: u = x + (uP − uP_l) вдоль ai; w = z + wD вдоль zi; по ширине mc − y (Y модели — медиально)
    M = np.c_[fe["ai"], -fe["mi"], fe["zi"]]
    t = fe["ai"] * (fe["uP"] - f["uP_l"]) + fe["zi"] * (-fe["cD"]) + fe["mi"] * fe["mc"]
    femV, femT = _place(f["T"], M, t)
    g = LIB["tib"][te["size"]]
    Mt = np.c_[te["mt"], -te["at"], te["zt"]]
    if np.linalg.det(Mt) < 0:          # платформа симметрична — выбираем ось X так, чтобы не было отражения
        Mt = np.c_[-te["mt"], -te["at"], te["zt"]]
    tt = te["mt"] * te["center"][0] + te["at"] * (te["center"][1] + g["ycen"]) + te["zt"] * te["cT"]
    trayV, trayT = _place(g["T"], Mt, tt)
    I = g["Tins"].copy()
    I[..., 2] = 3.0 + (I[..., 2] - 3.0) * (te["ins"] / g["ins0"])
    insV, insT = _place(I, Mt, tt)
    return dict(femoral=(femV, femT), tray=(trayV, trayT), insert=(insV, insT))


def component_meshes(res):
    if LIB is not None and "uA_l" in res["fem"]["sz"]:
        return library_meshes(res)
    fe, te = res["fem"], res["tib"]
    femV, femT = extruded_mesh(femoral_profile(fe), fe["ai"], fe["zi"], fe["mi"],
                               fe["mc"] - fe["sz"]["ML"] / 2, fe["mc"] + fe["sz"]["ML"] / 2)
    ol = tibial_outline(te)
    trayV, trayT = extruded_mesh(ol, te["mt"], te["at"], te["zt"], te["cT"], te["cT"] + IMPL["tray"])
    insV, insT = extruded_mesh(ol, te["mt"], te["at"], te["zt"], te["cT"] + IMPL["tray"], te["cT"] + IMPL["tray"] + te["ins"])
    return dict(femoral=(femV, femT), tray=(trayV, trayT), insert=(insV, insT))


# ---------------------------------------------------------------- сохранение плана
RAS2LPS = np.diag([-1.0, -1.0, 1.0])


def _lps(p):
    return None if p is None else [round(float(x), 3) for x in RAS2LPS @ v3(p)]


def frame_matrix_lps(origin, x, y, z):
    """4×4 (по строкам) в LPS: столбцы — оси, последний — начало."""
    R = RAS2LPS @ np.c_[v3(x), v3(y), v3(z)]
    o = RAS2LPS @ v3(origin)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = o
    return [round(float(v), 6) for v in M.ravel()]


def plan_json(plan, res, fem, tib, reg, side, patient, series):
    fe, te, F, T = res["fem"], res["tib"], res["F"], res["T"]
    # плоскости резов: точка + нормаль (нормаль направлена в удаляемую кость)
    cuts = {c["name"]: dict(point=_lps(c["point"]), normal=_lps(c["normal"])) for c in cut_planes(res)}
    out = {
        "format": "kobot-tka-plan", "version": 2, "coordinate_system": "LPS (DICOM), мм",
        "patient": patient, "side": side, "series": series,
        "implant_system": plan.get("implantSystem", IMPLANT_SYSTEM),
        "landmarks": {"femur": {k: _lps(v) for k, v in fem.items() if v is not None},
                      "tibia": {k: _lps(v) for k, v in tib.items() if v is not None}},
        "registration_points": {b: {k: _lps(v) for k, v in pts.items() if v is not None} for b, pts in reg.items()},
        "frames": {"femur": frame_matrix_lps(F["K"], F["m"], F["a"], F["z"]),
                   "tibia": frame_matrix_lps(T["K"], T["m"], T["a"], T["z"])},
        "plan": {"femur": {k: plan["fem"].get(k, 0.0) for k in ("vv", "flex", "rot", "D", "P", "ml", "size", "rotRef")},
                 "tibia": {k: plan["tib"].get(k, 0.0) for k in ("vv", "slope", "rot", "R", "ml", "ap", "size", "ins")}},
        "result": {
            "femur": dict(size=size_name("fem", fe["size"]), distal_M=r1(fe["depth"]["dM"]), distal_L=r1(fe["depth"]["dL"]),
                          posterior_M=r1(fe["depth"]["pM"]), posterior_L=r1(fe["depth"]["pL"]),
                          rot_to_TEA=r1(fe["rotTEA"]), rot_to_PCA=r1(fe["rotPCA"]), notch=r1(fe["notch"])),
            "tibia": dict(size=size_name("tib", te["size"]), insert_mm=te["ins"], resection_M=r1(te["depth"]["M"]),
                          resection_L=r1(te["depth"]["L"]), overhang_ML=r1(te["overML"])),
            "gaps": {k: r1(v) for k, v in res["sum"].items()},
            "HKA_pre": r1(res["pre"].get("HKA")), "HKA_post": r1(res["postHKA"]),
            "mLDFA": r1(res["pre"].get("mLDFA")), "MPTA": r1(res["pre"].get("MPTA")),
            "length_pre": r1(res["pre"].get("len")), "length_post": r1(res.get("lenPost")),
            "approximate_axes": bool(res["pre"].get("approx", False)),
            "warnings": res["warnings"],
        },
        "cuts": cuts,
    }
    return out


def r1(x):
    if x is None:
        return None
    x = float(x)
    return None if x != x else round(x, 1)


HASH_EXCLUDE = ("approved", "hash", "saved_at", "extra")


def plan_hash(obj):
    obj = {k: v for k, v in obj.items() if k not in HASH_EXCLUDE}
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------- достройка диафиза (только для визуализации)
def _end_profile(P, c_axis, ax, u, w, at, inward, n_ang=64, slab=(1.0, 6.0)):
    """Профиль наружного контура у обрезанного конца участка.
    at — проекция конца на ось; inward = +1, если кость уходит в сторону +ax от конца."""
    s = (P - c_axis) @ ax
    d = (s - at) * inward
    Q = P[(d >= slab[0]) & (d <= slab[1])]
    if len(Q) < 30:
        return None, None
    m = Q.mean(0)
    ctr = c_axis + ax * at + (m - c_axis - ax * ((m - c_axis) @ ax))   # центр среза на уровне конца
    r = Q - ctr
    r = r - np.outer(r @ ax, ax)
    ang = np.arctan2(r @ w, r @ u)
    rad = np.linalg.norm(r, axis=1)
    bins = ((ang + np.pi) / (2 * np.pi) * n_ang).astype(int) % n_ang
    prof = np.full(n_ang, np.nan)
    for b in range(n_ang):
        m = rad[bins == b]
        if len(m):
            prof[b] = np.percentile(m, 95)
    ok = ~np.isnan(prof)
    if ok.sum() < n_ang // 3:
        return None, None
    idx = np.arange(n_ang)
    prof = np.interp(idx, idx[ok], prof[ok], period=n_ang)
    prof = np.convolve(np.r_[prof[-2:], prof, prof[:2]], np.ones(5) / 5, mode="valid")  # сглаживание
    return ctr, prof


def bridge_shaft(P_upper, P_lower, min_gap=5.0, step=3.0, n_ang=64, overlap=1.5):
    """Трубка между нижним концом верхнего участка и верхним концом нижнего участка.
    Возвращает (V, T, длина промежутка) или None, если промежутка нет / формы не определить."""
    if P_upper is None or P_lower is None or len(P_upper) < 100 or len(P_lower) < 100:
        return None
    # грубая ось: от центра нижнего участка к центру верхнего
    ax = nrm(P_upper.mean(0) - P_lower.mean(0))
    o = P_lower.mean(0)
    lo_up = float(((P_upper - o) @ ax).min())     # нижний конец верхнего участка
    hi_lo = float(((P_lower - o) @ ax).max())     # верхний конец нижнего участка
    gap = lo_up - hi_lo
    if gap < min_gap:
        return None
    tmp = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
    u = orth(tmp, ax)
    w = np.cross(ax, u)
    cU, pU = _end_profile(P_upper, o, ax, u, w, lo_up, +1, n_ang)
    cL, pL = _end_profile(P_lower, o, ax, u, w, hi_lo, -1, n_ang)
    if cU is None or cL is None:
        return None
    # уточнённая ось — через центры срезов
    ax2 = nrm(cU - cL)
    u2 = orth(u, ax2)
    w2 = np.cross(ax2, u2)
    start = cL - ax2 * overlap
    end = cU + ax2 * overlap
    L = float(np.linalg.norm(end - start))
    k = max(3, int(np.ceil(L / step)) + 1)
    th = (np.arange(n_ang) + 0.5) / n_ang * 2 * np.pi - np.pi
    rings = []
    for i in range(k):
        t = i / (k - 1)
        sm = t * t * (3 - 2 * t)                     # плавный переход формы
        r = pL * (1 - sm) + pU * sm
        c = start + (end - start) * t
        rings.append(c + np.outer(r * np.cos(th), u2) + np.outer(r * np.sin(th), w2))
    V = np.vstack(rings)
    tris = []
    for i in range(k - 1):
        a0, b0 = i * n_ang, (i + 1) * n_ang
        for j in range(n_ang):
            j2 = (j + 1) % n_ang
            tris += [(a0 + j, a0 + j2, b0 + j2), (a0 + j, b0 + j2, b0 + j)]
    return V, np.array(tris, int), gap


# ---------------------------------------------------------------- автоматическая расстановка ориентиров (начальное приближение)
def condyle_axis(P, c, zax, m0, a0, hmin):
    """Центры сфер, вписанных в задне-дистальные суставные поверхности мыщелков (мед., лат.) или None."""
    d = P - c
    u, v, h = d @ m0, d @ a0, d @ zax
    vmid = float(np.median(v[h < hmin + 30])) if (h < hmin + 30).any() else 0.0
    out = []
    for lo, hi in ((-40.0, -8.0), (8.0, 42.0)):
        sel = (u > lo) & (u < hi) & (v < vmid - 2) & (h < hmin + 40)
        Q = P[sel]
        if len(Q) < 80:
            return None
        cc, r = fit_sphere(Q)[:2]
        for _ in range(8):
            dist = np.linalg.norm(Q - cc, axis=1)
            keep = np.abs(dist - r) < 3.0
            if keep.sum() < 50:
                return None
            cc, r = fit_sphere(Q[keep])[:2]
        if not (12.0 <= r <= 35.0):
            return None
        out.append(cc)
    return out[0], out[1]


def auto_femur_landmarks(side, P_prox, P_dist):
    """Все 8 точек бедра по моделям. Результат — начальное приближение, хирург проверяет каждую точку."""
    ls = lateral_sign(side)
    out = {}
    if P_prox is not None and len(P_prox) > 200:
        z = P_prox[:, 2]
        top = P_prox[z > z.max() - 55]
        mx = top[:, 0] * (-ls)                       # медиальнее = к середине тела
        seed = top[mx > np.percentile(mx, 70)].mean(0)
        r = hip_center_from_points(near(P_prox, seed, 45), seed)
        if r is not None:
            out["hip"] = r[0]
    if P_dist is None or len(P_dist) < 200:
        return out
    zmin = P_dist[:, 2].min()
    c = P_dist[(P_dist[:, 2] > zmin + 5) & (P_dist[:, 2] < zmin + 25)].mean(0)
    zax = nrm(out["hip"] - c) if "hip" in out else np.array([0.0, 0.0, 1.0])
    m0 = orth(np.array([ls, 0.0, 0.0]), zax)          # латерально
    a0 = nrm(np.cross(zax, m0))
    if a0 @ ANT < 0:
        a0 = -a0
    h = (P_dist - c) @ zax
    hmin = h.min()
    # надмыщелки: по оси мыщелков (центры сфер задних мыщелков, «цилиндрическая ось» ≈ хирургическая TEA) —
    # точки поверхности, где эта ось выходит из кости. Крайние точки по ширине ненадёжны: на них попадают
    # остеофиты и задние отделы мыщелков (на КТ SARSENKULOVA это давало TEA–PCA 8.6° вместо ~2°).
    gca = condyle_axis(P_dist, c, zax, m0, a0, hmin)
    if gca is not None:
        cm, cl = gca
        g = nrm(cl - cm)
        for key, sgn, cc in (("medEpi", -1, cm), ("latEpi", 1, cl)):
            d = P_dist - cc
            perp = np.linalg.norm(d - np.outer(d @ g, g), axis=1)
            for tube in (2.5, 4.0, 6.0):           # узкая трубка вокруг оси: точка выхода оси из кости
                sel = (perp < tube) & ((d @ g) * sgn > 0)
                if sel.sum() > 5:
                    out[key] = P_dist[sel][int(np.argmax((P_dist[sel] @ g) * sgn))]
                    break
    if "medEpi" not in out or "latEpi" not in out:
        # запасной вариант: самые выступающие точки по ширине в средней по AP части
        sl0 = P_dist[(h > hmin + 15) & (h < hmin + 40)]
        ap0 = float(np.median(sl0 @ a0)) if len(sl0) else 0.0
        band = P_dist[(h > hmin + 15) & (h < hmin + 40) & (np.abs(P_dist @ a0 - ap0) < 12)]
        if len(band) > 50:
            out["latEpi"] = band[int(np.argmax(band @ m0))]
            out["medEpi"] = band[int(np.argmin(band @ m0))]
    if "medEpi" in out and "latEpi" in out:
        mid = (out["latEpi"] + out["medEpi"]) / 2
        # вершина вырезки: по середине между мыщелками самая дистальная точка у центра по AP
        sl = P_dist[(h > hmin + 5) & (h < hmin + 25)]
        ap_c = float(sl.mean(0) @ a0)
        u = (P_dist - mid) @ m0
        w = P_dist @ a0 - ap_c
        sel = (np.abs(u) < 4) & (np.abs(w) < 10) & (h < hmin + 45)
        if sel.any():
            Q = P_dist[sel]
            out["knee"] = Q[int(np.argmin((Q - c) @ zax))]
    if all(k in out for k in ("knee", "medEpi", "latEpi")) and ("hip" in out):
        out.update(auto_femur_points(out, side, P_dist))
    return out


def auto_tibia_landmarks(side, P_prox, P_dist, fem=None):
    """Все 6 точек голени по моделям (начальное приближение)."""
    ls = lateral_sign(side)
    out = {}
    if P_dist is not None and len(P_dist) > 200:
        zl = P_dist[:, 2].min()
        sl = P_dist[(P_dist[:, 2] > zl + 12) & (P_dist[:, 2] < zl + 22)]
        if len(sl) > 30:
            cxy = sl.mean(0)
            out["ankle"] = np.array([cxy[0], cxy[1], zl + 12.0])
    if P_prox is None or len(P_prox) < 200:
        return out
    zt = P_prox[:, 2].max()
    slab = P_prox[(P_prox[:, 2] > zt - 15) & (P_prox[:, 2] < zt - 8)]
    c = slab.mean(0)
    zax = nrm(c - out["ankle"]) if "ankle" in out else np.array([0.0, 0.0, 1.0])
    F, _ = compute_frames(fem or {}, {}, side)
    m0 = orth(F["m"] if F["ok"] else np.array([ls, 0.0, 0.0]), zax)
    a0 = nrm(np.cross(zax, m0))
    if a0 @ ANT < 0:
        a0 = -a0
    h = (P_prox - c) @ zax
    hmax = h.max()
    rad = np.linalg.norm((P_prox - c) - np.outer(h, zax), axis=1)
    sel = rad < 5
    if sel.any():
        Q = P_prox[sel]
        out["plateau"] = Q[int(np.argmax((Q - c) @ zax))]
    u = (P_prox - c) @ m0
    w = (P_prox - c) @ a0
    pc = P_prox[(h > hmax - 18) & (h < hmax - 6) & (np.abs(u) < 5)]
    if len(pc):
        out["pcl"] = pc[int(np.argmin((pc - c) @ a0))]
    band = (h > hmax - 45) & (h < hmax - 20)
    if band.any():
        wmax = w[band].max()
        grp = band & (w > wmax - 4)
        uu = u[grp]
        # медиальная треть бугристости: медиально = −m0
        target = uu.min() + (uu.max() - uu.min()) / 3.0
        G = P_prox[grp]
        out["tub"] = G[int(np.argmin(np.abs(uu - target)))]
    if all(k in out for k in ("plateau", "tub", "pcl")) and ("ankle" in out):
        out.update(auto_tibia_points(out, fem or {}, side, P_prox))
    return out


# ---------------------------------------------------------------- автоматический подбор плана
def auto_plan(plan, fem, tib, side, femur_pts, tibia_pts, mode="FA"):
    """Подбор как у AIMOOE: резекции по толщине компонентов, затем промежуток в сгибании подгоняется
    к промежутку в разгибании в каждом отделе (ротация + задняя резекция), размер — без пропила кортекса.
    mode: "MA" — механическое выравнивание (варус 0°); "FA" — функциональное (наклон суммарно до ±3°).
    Возвращает (план, результат, список «что сделано»)."""
    import copy
    p = copy.deepcopy(plan)
    pf, pt = p["fem"], p["tib"]
    log = []

    def run():
        return compute_plan(p, fem, tib, side, femur_pts, tibia_pts)

    pf.update(flex=3.0, vv=0.0, rot=0.0, ml=0.0, size=None)
    pt.update(slope=3.0, vv=0.0, rot=0.0, ml=0.0, ap=0.0, size=None, ins=0)
    res = run()
    if res is None:
        return plan, None, ["Не удалось рассчитать план — проверьте точки"]
    sz = res["fem"]["sz"]
    tP = sz.get("tP", IMPL["tP"])
    pf["D"] = round(sz.get("tD", IMPL["tD"]) * 2) / 2
    pf["P"] = round(tP * 2) / 2
    pt["R"] = round((IMPL["tray"] + INSERTS[0]) * 2) / 2
    log.append(f"Резекции по толщине компонентов: бедро дистально {pf['D']:.1f}, сзади {pf['P']:.1f} мм; "
               f"голень {pt['R']:.1f} мм от высокого плато (платформа {IMPL['tray']:.0f} + вкладыш {INSERTS[0]} мм)")

    # выравнивание в разгибании
    if mode == "FA":
        best = None
        grid = np.arange(-3.0, 3.01, 0.5)
        for fv in grid:
            for tv in grid:
                if abs(fv + tv) > 3.0 + 1e-6:
                    continue
                pf["vv"], pt["vv"] = float(fv), float(tv)
                r = run()
                if r is None:
                    continue
                score = (abs(r["sum"]["extM"] - r["sum"]["extL"]) + 0.4 * abs(fv + tv) + 0.15 * (abs(fv) + abs(tv)))
                if best is None or score < best[0]:
                    best = (score, float(fv), float(tv))
        pf["vv"], pt["vv"] = (best[1], best[2]) if best else (0.0, 0.0)
        log.append(f"Функциональное выравнивание: варус бедра {pf['vv']:+.1f}°, голени {pt['vv']:+.1f}° "
                   f"(HKA после {180 - pf['vv'] - pt['vv']:.1f}°)")
    else:
        log.append("Механическое выравнивание: HKA 180°")

    for _ in range(3):
        # ротация: разница M−L в сгибании = разнице в разгибании (промежутки «прямоугольные» и одинаковые)
        res = run()
        ext_d = res["sum"]["extM"] - res["sum"]["extL"]
        best = None
        for rot in np.arange(-3.0, 6.01, 0.5):
            pf["rot"] = float(rot)
            r = run()
            if r is None or not (-1.01 <= r["fem"]["rotTEA"] <= 5.51):
                continue
            score = abs((r["sum"]["flexM"] - r["sum"]["flexL"]) - ext_d)
            if best is None or score < best[0]:
                best = (score, float(rot))
        if best:
            pf["rot"] = best[1]
        # задняя резекция: средний промежуток в сгибании = среднему в разгибании
        res = run()
        delta = (res["sum"]["extM"] + res["sum"]["extL"] - res["sum"]["flexM"] - res["sum"]["flexL"]) / 2
        pf["P"] = float(min(max(round((pf["P"] + delta) * 2) / 2, tP - 2.0), tP + 4.0))
        # размер без пропила кортекса
        res = run()
        while res["fem"]["notch"] == res["fem"]["notch"] and res["fem"]["notch"] > 0.5 and pf["size"] < len(FEM_SIZES) - 1:
            pf["size"] += 1
            res = run()
    pt["size"] = None
    res = run()
    s = res["sum"]
    log.append(f"Ротация бедра {pf['rot']:+.1f}° (к TEA {res['fem']['rotTEA']:+.1f}°), задняя резекция {pf['P']:.1f} мм")
    log.append(f"Размеры: бедро {size_name('fem', pf['size'])}, голень {size_name('tib', pt['size'])}, вкладыш {INSERTS[pt['ins']]} мм")
    log.append(f"Промежутки, мм: разгибание {s['extM']:.1f} / {s['extL']:.1f}, сгибание {s['flexM']:.1f} / {s['flexL']:.1f} (M / L)")
    return p, res, log



# ---------------------------------------------------------------- стрелки на видах (как у AIMOOE)
# Каждый угол плана — наклон одной оси к другой (как в compute_plan); ось поворота считаем векторно,
# потому что у левого и правого колена тройка (m, a, z) разной ориентации.
ROT_PAIR = {("fem", "vv"): ("z", "m", 1), ("fem", "flex"): ("z", "a", 1), ("fem", "rot"): ("a", "m", 1),
            ("tib", "vv"): ("z", "m", -1), ("tib", "slope"): ("z", "a", -1), ("tib", "rot"): ("a", "m", 1)}


def view_nudge(bone, angle_key, frame, cam_forward, cam_up, action, step=0.5):
    """Перевод нажатия стрелки на виде в изменения параметров плана.
    bone: "fem" | "tib"; angle_key — угол, который крутят на этом виде; frame — dict(m, a, z) оси компонента;
    cam_forward — направление взгляда (от камеры к цели); cam_up — «вверх» экрана;
    action: "cw" | "ccw" | "up" | "down" | "left" | "right". Возвращает {параметр: приращение}."""
    F = nrm(cam_forward)
    U = orth(cam_up, F)
    Rt = nrm(np.cross(F, U))            # «вправо» на экране
    if action in ("cw", "ccw"):
        src, dst, sgn = ROT_PAIR[(bone, angle_key)]
        axis = np.cross(frame[src], frame[dst] * sgn)   # поворот, переводящий src к dst
        d = step * np.sign(float(F @ axis)) * (1 if action == "cw" else -1)
        return {angle_key: float(d)} if d else {}
    v = {"up": U, "down": -U, "right": Rt, "left": -Rt}[action] * step
    m, a, z = frame["m"], frame["a"], frame["z"]
    out = {}
    if bone == "fem":
        out = {"D": float(v @ z), "P": float(v @ a), "ml": float(v @ m)}
    else:
        out = {"R": float(-(v @ z)), "ap": float(v @ a), "ml": float(v @ m)}
    return {k: round(x, 2) for k, x in out.items() if abs(x) > 0.05}


# ---------------------------------------------------------------- плоскости резов (для JSON и линий на сводном виде)
def cut_planes(res):
    """Список резов: name, bone, point, normal (в удаляемую кость), keep — полупространства,
    ограничивающие рабочую часть плоскости [(origin, normal): оставить n·(x−origin) ≥ 0], center."""
    fe, te, F, T = res["fem"], res["tib"], res["F"], res["T"]
    zi, ai, mi = fe["zi"], fe["ai"], fe["mi"]
    wD, uP, uA, ch, mc = -fe["cD"], fe["uP"], fe["uA"], IMPL["chamfer"], fe["mc"]
    s2 = math.sqrt(0.5)
    M = mi * mc
    L = fe["sz"].get("ML", 70.0) / 2 + 10.0
    lim_m = [(M - mi * L, mi), (M + mi * L, -mi)]
    pc = ai * (uP + ch / 2) + zi * (wD + ch / 2) + M      # точка на заднем скосе
    ac = ai * (uA - ch / 2) + zi * (wD + ch / 2) + M      # точка на переднем скосе
    n_pc, n_ac = (ai + zi) * s2, (zi - ai) * s2           # «не удаляется скосом»
    mid_u = (uP + uA) / 2
    out = [
        dict(name="femur_distal", bone="femur", point=zi * wD + ai * mid_u + M, normal=-zi,
             keep=[(pc, n_pc), (ac, n_ac)] + lim_m),
        dict(name="femur_posterior", bone="femur", point=ai * uP + zi * (wD + 20) + M, normal=-ai,
             keep=[(zi * (wD + ch) + M, zi)] + lim_m),
        dict(name="femur_anterior", bone="femur", point=ai * uA + zi * (wD + 20) + M, normal=ai,
             keep=[(zi * (wD + ch) + M, zi)] + lim_m),
        dict(name="femur_posterior_chamfer", bone="femur", point=pc, normal=-n_pc,
             keep=[(ai * uP + M, ai), (zi * wD + M, zi)] + lim_m),
        dict(name="femur_anterior_chamfer", bone="femur", point=ac, normal=-n_ac,
             keep=[(ai * uA + M, -ai), (zi * wD + M, zi)] + lim_m),
    ]
    tp = te["zt"] * te["cT"] + te["mt"] * te["center"][0] + te["at"] * te["center"][1]
    out.append(dict(name="tibia_proximal", bone="tibia", point=tp, normal=te["zt"], keep=[]))
    for c in out:
        c["center"] = F["K"] if c["bone"] == "femur" else T["K"]
    return out


def segment_plane_lines(V, Tri, point, normal, keep=(), center=None, radius=75.0):
    """Отрезки пересечения сетки с плоскостью (numpy, для проверки без VTK). Возвращает массив (n, 2, 3)."""
    d = (V - point) @ normal
    segs = []
    for tri in Tri:
        dd = d[tri]
        if dd.min() > 0 or dd.max() < 0:
            continue
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = dd[i], dd[j]
            if (a > 0) != (b > 0):
                t = a / (a - b)
                pts.append(V[tri[i]] + t * (V[tri[j]] - V[tri[i]]))
        if len(pts) == 2:
            segs.append(pts)
    S = np.array(segs).reshape(-1, 2, 3)
    if len(S) == 0:
        return S
    mid = S.mean(1)
    ok = np.ones(len(S), bool)
    for o, n in keep:
        ok &= (mid - o) @ n >= 0
    if center is not None:
        ok &= np.linalg.norm(mid - center, axis=1) <= radius
    return S[ok]


# ---------------------------------------------------------------- круг плато голени (как у AIMOOE)
def plateau_circle(tibia_pts, T, below=8.0, n_ang=72):
    """Окружность по контуру плато чуть ниже его вершины, в плоскости, перпендикулярной оси голени.
    Возвращает dict(center — центр на уровне среза, top — центр на поверхности плато, radius, ML, AP,
    normal, m, a, rms) или None."""
    if tibia_pts is None or not T.get("ok"):
        return None
    K, z, m, a = T["K"], T["z"], T["m"], T["a"]
    P = near(tibia_pts, K, 65)
    d = P - K
    u, v, h = d @ m, d @ a, d @ z
    r = np.hypot(u, v)
    core_ = r < 40
    if core_.sum() < 50:
        return None
    top = float(np.percentile(h[core_], 99.5))
    lev = top - below
    sl = np.abs(h - lev) <= 2.0
    if sl.sum() < 60:
        return None
    U, W = u[sl], v[sl]
    cu, cw = (U.max() + U.min()) / 2, (W.max() + W.min()) / 2
    ang = np.arctan2(W - cw, U - cu)
    rad = np.hypot(U - cu, W - cw)
    bins = ((ang + np.pi) / (2 * np.pi) * n_ang).astype(int) % n_ang
    bx, by = [], []
    for b in range(n_ang):
        k = np.where(bins == b)[0]
        if len(k):
            j = k[np.argmax(rad[k])]
            bx.append(U[j])
            by.append(W[j])
    bx, by = np.array(bx), np.array(by)
    if len(bx) < n_ang * 0.6:
        return None
    A = np.c_[2 * bx, 2 * by, np.ones(len(bx))]
    sol, *_ = np.linalg.lstsq(A, bx ** 2 + by ** 2, rcond=None)
    xc, yc = sol[0], sol[1]
    R = float(math.sqrt(max(sol[2] + xc ** 2 + yc ** 2, 1e-6)))
    for _ in range(15):                       # геометрическая подгонка (Гаусс — Ньютон)
        dx, dy = xc - bx, yc - by
        di = np.maximum(np.hypot(dx, dy), 1e-6)
        J = np.c_[dx / di, dy / di, -np.ones(len(di))]
        step, *_ = np.linalg.lstsq(J, -(di - R), rcond=None)
        xc, yc, R = xc + step[0], yc + step[1], float(R + step[2])
        if np.abs(step).max() < 1e-3:
            break
    rms = float(np.sqrt(np.mean((np.hypot(bx - xc, by - yc) - R) ** 2)))
    c = K + m * xc + a * yc + z * lev
    near_c = np.hypot(u - xc, v - yc) < 6
    htop = float(h[near_c].max()) if near_c.any() else top
    return dict(center=c, top=K + m * xc + a * yc + z * htop, radius=R, ML=float(bx.max() - bx.min()),
                AP=float(by.max() - by.min()), normal=z, m=m, a=a, rms=rms)


def circle_points(center, m, a, radius, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(center)[None, :] + radius * (np.outer(np.cos(t), m) + np.outer(np.sin(t), a))


# ---------------------------------------------------------------- загрузка сохранённого плана
def _ras(p):
    return np.array([-float(p[0]), -float(p[1]), float(p[2])])


def plan_from_json(d):
    """Обратное к plan_json (+ поля export): точки в RAS, план, сторона, проверка контрольной суммы."""
    if d.get("format") != "kobot-tka-plan":
        raise ValueError("Это не файл плана Кобот TKA")
    plan = default_plan()
    pf, pt = d.get("plan", {}).get("femur", {}), d.get("plan", {}).get("tibia", {})
    for k in plan["fem"]:
        if k in pf and pf[k] is not None:
            plan["fem"][k] = pf[k]
    for k in plan["tib"]:
        if k in pt and pt[k] is not None:
            plan["tib"][k] = pt[k]
    plan["implantSystem"] = d.get("implant_system", IMPLANT_SYSTEM)
    lm = d.get("landmarks", {})
    fem = {k: _ras(v) for k, v in lm.get("femur", {}).items()}
    tib = {k: _ras(v) for k, v in lm.get("tibia", {}).items()}
    reg = {b: {k: _ras(v) for k, v in pts.items()} for b, pts in d.get("registration_points", {}).items()}
    h = d.get("hash")
    return dict(side=d.get("side"), plan=plan, fem=fem, tib=tib, reg=reg, patient=d.get("patient", {}),
                approved=d.get("approved"), extra=d.get("extra", {}) or {},
                hash_ok=(None if not h else plan_hash(d) == h))


def plan_file_summary(path):
    """Строка списка пациентов по файлу плана или None."""
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception:
        return None
    if not isinstance(d, dict) or d.get("format") != "kobot-tka-plan":
        return None
    p = d.get("patient", {}) or {}
    r = d.get("result", {}) or {}
    ap = d.get("approved") or {}
    return dict(path=path, name=p.get("name") or "—", id=p.get("id") or "—", side=d.get("side"),
                study_date=p.get("study_date") or "", saved=d.get("saved_at") or "",
                approved=bool(ap), approved_at=ap.get("at", ""), surgeon=ap.get("surgeon") or (d.get("extra") or {}).get("surgeon", ""),
                fem=(r.get("femur") or {}).get("size", ""), tib=(r.get("tibia") or {}).get("size", ""))


# ---------------------------------------------------------------- ИИ-сегментация: оперируемая сторона
def split_side_mask(xs, side, bin_mm=2.0, min_gap=8.0):
    """xs — координаты X (RAS) вокселей маски. Если в маске две ноги (разрыв по X), оставить оперируемую.
    RAS: +X — правая сторона пациента. Возвращает булев массив."""
    xs = np.asarray(xs, float)
    keep = np.ones(len(xs), bool)
    if len(xs) < 100 or side not in ("L", "R"):
        return keep
    lo, hi = np.percentile(xs, 0.5), np.percentile(xs, 99.5)
    if hi - lo < 60:
        return keep
    edges = np.arange(lo, hi + bin_mm, bin_mm)
    cnt, _ = np.histogram(xs, edges)
    empty = cnt <= max(2, 0.0005 * len(xs))
    best, run, start, bstart = 0, 0, 0, 0
    for i, e in enumerate(empty):
        if e:
            if run == 0:
                start = i
            run += 1
            if run > best:
                best, bstart = run, start
        else:
            run = 0
    if best * bin_mm < min_gap:
        return keep
    split = edges[bstart] + best * bin_mm / 2
    return xs > split if side == "R" else xs < split


# ---------------------------------------------------------------- кость после резекции (плоскости, нормаль — в оставшуюся кость)
def resection_keep_planes(res, zone=55.0):
    """{'femur': dict(planes=[(origin, n)], top=(origin, n) | None), 'tibia': ...}.
    Резы бедра действуют только в зоне до zone мм над дистальным резом (выше кость не трогаем)."""
    fe, te = res["fem"], res["tib"]
    zi, ai, mi = fe["zi"], fe["ai"], fe["mi"]
    wD, uP, uA, ch = -fe["cD"], fe["uP"], fe["uA"], IMPL["chamfer"]
    s2 = math.sqrt(0.5)
    M = mi * fe["mc"]
    pc = ai * (uP + ch / 2) + zi * (wD + ch / 2) + M
    ac = ai * (uA - ch / 2) + zi * (wD + ch / 2) + M
    fem = [(zi * wD + M, zi), (ai * uP + M, ai), (ai * uA + M, -ai), (pc, (ai + zi) * s2), (ac, (zi - ai) * s2)]
    tib = [(te["zt"] * te["cT"], -te["zt"])]
    return {"femur": dict(planes=fem, top=(zi * (wD + zone) + M, -zi)),
            "tibia": dict(planes=tib, top=None)}
