# -*- coding: utf-8 -*-
"""
Навигация TKA без КТ (по образцу ROSA): точки зонда → «виртуальная КТ» → план из TKAPlannerLib.core.

Системы координат
  • камера — сырые данные моста;
  • опорный маркер бедра (Fref) и голени (Tref) — все точки кости хранятся в системе своего маркера,
    поэтому ногу можно двигать сколько угодно;
  • виртуальная RAS — система бедренного маркера, повёрнутая так, чтобы S смотрел к головке, A — вперёд,
    R — вправо (как в КТ). Голень переносится в неё через позу, снятую в полном разгибании.
    В этой системе работают те же функции плана, что и в модуле планирования по КТ.
"""
import copy
import math

import numpy as np

from .tracking import apply, inv_pose, pivot_calibration

DEG = 180.0 / math.pi

# --------------------------------------------------------------------------- что собираем зондом
# (ключ, название, подсказка, вид: "pt" — одна точка, "paint" — закраска поверхности)
FEM_STEPS = [
    ("knee", "Центр бедра в колене", "Вершина межмыщелковой вырезки, чуть впереди прикрепления ЗКС — "
     "точка входа в костномозговой канал.", "pt"),
    ("medEpi", "Медиальный надмыщелок", "Углубление (sulcus) в центре медиального надмыщелка.", "pt"),
    ("latEpi", "Латеральный надмыщелок", "Вершина латерального надмыщелка.", "pt"),
    ("wsA", "Линия Уайтсайда: передняя точка", "Самая глубокая точка борозды блока спереди.", "pt"),
    ("wsP", "Линия Уайтсайда: задняя точка", "Вершина межмыщелковой вырезки сзади (по дну борозды).", "pt"),
    ("distM", "Медиальный мыщелок — дистальная поверхность", "Ведите кончик по нижней поверхности "
     "медиального мыщелка, захватывая самую выступающую часть.", "paint"),
    ("distL", "Латеральный мыщелок — дистальная поверхность", "То же на латеральном мыщелке.", "paint"),
    ("postM", "Медиальный мыщелок — задняя поверхность", "Колено в сгибании 90°. Ведите кончик по задней "
     "поверхности медиального мыщелка.", "paint"),
    ("postL", "Латеральный мыщелок — задняя поверхность", "То же на латеральном мыщелке.", "paint"),
    ("ant", "Передний кортекс", "Передняя поверхность бедра над блоком, 2–6 см выше суставной щели: "
     "по ней определяется размер и риск пропила кортекса.", "paint"),
    ("sides", "Боковые стенки мыщелков (по желанию)", "Медиальная и латеральная поверхности мыщелков "
     "у суставной щели — для проверки свеса компонента по ширине.", "paint"),
]
TIB_STEPS = [
    ("medMal", "Медиальная лодыжка", "Самая выступающая точка медиальной лодыжки (через кожу).", "pt"),
    ("latMal", "Латеральная лодыжка", "Самая выступающая точка латеральной лодыжки (через кожу).", "pt"),
    ("plateau", "Центр голени в колене", "Центр плато между межмыщелковыми возвышениями — точка входа "
     "в канал.", "pt"),
    ("pcl", "Прикрепление ЗКС", "Середина заднего края плато в задней межмыщелковой ямке.", "pt"),
    ("tub", "Бугристость (медиальная треть)", "Граница медиальной и средней трети бугристости.", "pt"),
    ("platM", "Медиальное плато", "Ведите кончик по медиальной суставной площадке, включая самую "
     "глубокую часть.", "paint"),
    ("platL", "Латеральное плато", "То же на латеральной площадке, включая самую высокую часть.", "paint"),
    ("rim", "Край плато по кругу", "Обведите край плато по окружности — для подбора размера платформы.",
     "paint"),
]
REQUIRED_FEM = ("hip", "knee", "medEpi", "latEpi", "distM", "distL", "postM", "postL", "ant")
REQUIRED_TIB = ("medMal", "latMal", "plateau", "platM", "platL")
ANKLE_MEDIAL_FRACTION = 0.45   # центр голеностопа: доля от медиальной лодыжки к латеральной


def new_state(side="L"):
    return dict(side=side, femur={}, tibia={}, hip=None, ext=None, kin=[], checks=[], plan=None,
                tools={}, notes="")


def _P(v):
    return None if v is None else np.asarray(v, float)


def missing(state):
    f, t = state["femur"], state["tibia"]
    out = []
    if state.get("hip") is None:
        out.append("центр головки")
    out += [k for k in REQUIRED_FEM if k != "hip" and not _has(f, k)]
    out += [k for k in REQUIRED_TIB if not _has(t, k)]
    if state.get("ext") is None:
        out.append("поза в разгибании")
    return out


def _has(d, k):
    v = d.get(k)
    if v is None:
        return False
    a = np.asarray(v, float)
    return a.size >= 3


# --------------------------------------------------------------------------- центр головки
def hip_center(femur_ref_poses):
    """Позы бедренного маркера в системе камеры при круговом вращении ноги (таз и камера неподвижны).
    Возвращает центр головки в системе бедренного маркера и качество."""
    loc, world, rms, spread = pivot_calibration(femur_ref_poses)
    return dict(hip=loc.tolist(), rms=rms, spread=spread, n=len(femur_ref_poses),
                ok=bool(rms < 3.0 and spread > 15.0))


# --------------------------------------------------------------------------- виртуальная RAS
def virtual_ras(state):
    """Матрица 4×4: система бедренного маркера → виртуальная RAS (колено в начале координат)."""
    f = state["femur"]
    hip, K = _P(state["hip"]), _P(f["knee"])
    S = hip - K
    S /= np.linalg.norm(S)
    post = np.vstack([np.atleast_2d(f["postM"]), np.atleast_2d(f["postL"])]).mean(0)
    if _has(f, "ant"):
        front = np.atleast_2d(f["ant"]).mean(0)
    elif _has(f, "wsA"):
        front = _P(f["wsA"])
    else:
        front = K + np.cross(S, _P(f["latEpi"]) - _P(f["medEpi"]))
    A = front - post
    A = A - (A @ S) * S
    A /= np.linalg.norm(A)
    R = np.cross(A, S)
    W = np.eye(4)
    W[:3, :3] = np.vstack([R, A, S])
    W[:3, 3] = -W[:3, :3] @ K
    return W


def side_from_epicondyles(state):
    """Сторона по геометрии: латеральный надмыщелок вправо (+R) — правое колено."""
    W = virtual_ras(state)
    f = state["femur"]
    d = apply(W, f["latEpi"]) - apply(W, f["medEpi"])
    return "R" if d[0] > 0 else "L"


def to_planner(state):
    """Ориентиры и облака точек в виртуальной RAS в формате TKAPlannerLib.core.
    Возвращает dict(fem, tib, femur_pts, tibia_pts, W, Wt, tags)."""
    f, t = state["femur"], state["tibia"]
    W = virtual_ras(state)                         # Fref → RAS
    E = np.asarray(state["ext"], float)            # Tref → Fref в разгибании
    Wt = W @ E                                     # Tref → RAS
    cloud = lambda d, k, M: apply(M, np.atleast_2d(d[k])) if _has(d, k) else np.zeros((0, 3))
    fem = dict(hip=apply(W, state["hip"]), knee=apply(W, f["knee"]),
               medEpi=apply(W, f["medEpi"]), latEpi=apply(W, f["latEpi"]))
    side = state["side"]
    ls = 1.0 if side == "R" else -1.0
    # самые выступающие точки закрашенных поверхностей — как авто-точки в планировщике
    dM, dL = cloud(f, "distM", W), cloud(f, "distL", W)
    pM, pL = cloud(f, "postM", W), cloud(f, "postL", W)
    fem["medDist"] = dM[np.argmin(dM[:, 2])]
    fem["latDist"] = dL[np.argmin(dL[:, 2])]
    fem["medPost"] = pM[np.argmin(pM[:, 1])]
    fem["latPost"] = pL[np.argmin(pL[:, 1])]
    femur_pts = np.vstack([dM, dL, pM, pL, cloud(f, "ant", W), cloud(f, "sides", W),
                           np.array([fem["knee"], fem["medEpi"], fem["latEpi"]])])
    tib = {}
    mM, mL = apply(Wt, t["medMal"]), apply(Wt, t["latMal"])
    tib["ankle"] = mM + ANKLE_MEDIAL_FRACTION * (mL - mM)
    for k in ("plateau", "pcl", "tub"):
        if _has(t, k):
            tib[k] = apply(Wt, t[k])
    plM, plL = cloud(t, "platM", Wt), cloud(t, "platL", Wt)
    tib["medPlat"], tib["latPlat"] = plM.mean(0), plL.mean(0)
    rim = cloud(t, "rim", Wt)
    tibia_pts = np.vstack([plM, plL, rim, np.array([tib["plateau"]])])
    tags = dict(distM=dM, distL=dL, postM=pM, postL=pL, platM=plM, platL=plL, rim=rim, ls=ls)
    return dict(fem=fem, tib=tib, femur_pts=femur_pts, tibia_pts=tibia_pts, W=W, Wt=Wt, tags=tags)


def compute(core, state, plan):
    """План по точкам навигации. Платформа голени подбирается по контуру плато, перенесённому на уровень
    резекции (второй проход), потому что без КТ кости на уровне среза нет."""
    d = to_planner(state)
    side = state["side"]
    res = core.compute_plan(plan, d["fem"], d["tib"], side, d["femur_pts"], d["tibia_pts"])
    if res is None:
        return None, d
    rim = d["tags"]["rim"]
    if len(rim) >= 8:
        te = res["tib"]
        zt, cT = te["zt"], te["cT"]
        proj = rim - np.outer(rim @ zt - cT, zt)
        d["tibia_pts"] = np.vstack([d["tibia_pts"], proj])
        res = core.compute_plan(plan, d["fem"], d["tib"], side, d["femur_pts"], d["tibia_pts"])
    if res is not None:
        nan = float("nan")
        sides = _has(state["femur"], "sides")
        if not sides:      # без боковых стенок ширину кости у среза не знаем — свес не оцениваем
            res["fem"]["overM"] = res["fem"]["overL"] = nan
        if len(rim) < 8:
            res["tib"]["over"] = {k: nan for k in ("M", "L", "A", "P")}
            res["tib"]["overML"] = res["tib"]["overAP"] = nan
        res["warnings"] = core.plan_warnings(res)
        res["nav"] = dict(rimSizing=len(rim) >= 8, sidesPainted=sides)
    return res, d


def auto(core, state, plan, mode="FA"):
    d = to_planner(state)
    p, res, log = core.auto_plan(plan, d["fem"], d["tib"], state["side"], d["femur_pts"], d["tibia_pts"], mode)
    res, d = compute(core, state, p)
    return p, res, log


# --------------------------------------------------------------------------- кинематика
def bone_axes(state):
    """Оси бедра и голени, каждая — в системе своего опорного маркера."""
    f, t = state["femur"], state["tibia"]
    hip, K = _P(state["hip"]), _P(f["knee"])
    z = hip - K
    z /= np.linalg.norm(z)
    m = _P(f["latEpi"]) - _P(f["medEpi"])
    m -= (m @ z) * z
    m /= np.linalg.norm(m)
    a = np.cross(z, m)
    W = virtual_ras(state)
    if apply(W, K + a)[1] - apply(W, K)[1] < 0:
        a = -a
    Fx = dict(K=K, z=z, m=m, a=a)
    mM, mL = _P(t["medMal"]), _P(t["latMal"])
    ank = mM + ANKLE_MEDIAL_FRACTION * (mL - mM)
    Kt = _P(t["plateau"])
    zt = Kt - ank
    zt /= np.linalg.norm(zt)
    if _has(t, "tub") and _has(t, "pcl"):
        at = _P(t["tub"]) - _P(t["pcl"])
    else:
        at = np.cross(zt, mL - mM)
    at -= (at @ zt) * zt
    at /= np.linalg.norm(at)
    mt = np.cross(at, zt)
    if mt @ (mL - mM) < 0:      # m — латерально
        mt = -mt
    Tx = dict(K=Kt, z=zt, m=mt, a=at)
    return Fx, Tx


def kinematics(state, Mf, Mt, axes=None):
    """Углы по текущим позам маркеров (система камеры)."""
    return kinematics_rel(state, inv_pose(Mf) @ Mt, axes)


def kinematics_rel(state, Mft, axes=None):
    """Углы по позе голени относительно бедра (Mft: Tref → Fref).
    flex > 0 — сгибание; varus > 0 — варус; rot > 0 — наружная ротация голени."""
    Fx, Tx = axes or bone_axes(state)
    Rft = np.asarray(Mft, float)[:3, :3]
    zt = Rft @ Tx["z"]
    at = Rft @ Tx["a"]
    z, m, a = Fx["z"], Fx["m"], Fx["a"]
    # Grood–Suntay: e1 = m бедра (сгибание), e3 = ось голени, e2 = e3 × e1
    flex = math.atan2(float(zt @ a), float(zt @ z)) * DEG
    varus = math.asin(max(-1.0, min(1.0, float(zt @ m)))) * DEG
    e2 = np.cross(zt, m)
    e2 /= np.linalg.norm(e2) + 1e-12
    rot = math.atan2(float(np.cross(e2, at) @ zt), float(-(e2 @ at))) * DEG
    if rot > 90:
        rot -= 180
    elif rot < -90:
        rot += 180
    if state["side"] == "L":
        rot = -rot
    return dict(flex=flex, varus=varus, rot=rot)


# --------------------------------------------------------------------------- промежутки
def gap_model(res, d):
    """Точки будущей суставной поверхности бедренного компонента (в системе бедренного маркера):
    закрашенные мыщелки, сдвинутые на (толщина компонента − резекция)."""
    fe = res["fem"]
    zi, ai = fe["zi"], fe["ai"]
    sz = fe["sz"]
    tD, tP = sz.get("tD", 9.0), sz.get("tP", 9.0)
    tg = d["tags"]
    Winv = inv_pose(d["W"])
    out = {}
    for c, dk, pk in (("M", "distM", "postM"), ("L", "distL", "postL")):
        dist = tg[dk] + (-zi) * (tD - fe["depth"]["d" + c])
        post = tg[pk] + (-ai) * (tP - fe["depth"]["p" + c])
        out[c] = apply(Winv, np.vstack([dist, post]))
    return out


def gaps_at(res, d, model, state, Mf, Mt):
    return gaps_rel(res, d, model, inv_pose(Mf) @ Mt)


def gaps_rel(res, d, model, Mft):
    """Промежутки по отделам при текущей позе: расстояние от будущей поверхности бедренного компонента
    до плоскости среза голени минус (платформа + вкладыш). > 0 — разболтанность, < 0 — тугость."""
    from_ft = inv_pose(np.asarray(Mft, float))      # Fref → Tref (текущая поза)
    to_ras = d["Wt"]                                # Tref → RAS (разгибание)
    te = res["tib"]
    zt, mt, cT = te["zt"], te["mt"], te["cT"]
    tray_ins = res["sum"]["implExt"] - res["fem"]["sz"].get("tD", 9.0)   # платформа + вкладыш
    K = res["T"]["K"]
    out = {}
    for c, s in (("M", -1.0), ("L", 1.0)):
        P = apply(to_ras @ from_ft, model[c])
        h = P @ zt - cT
        lat = (P - K) @ mt
        sel = (lat * s) > 5.0
        if not sel.any():
            out[c] = None
            continue
        out[c] = float(h[sel].min() - tray_ins)
    return out


FLEX_BINS = [(0, "0°", -10, 10), (30, "30°", 20, 40), (60, "60°", 50, 70), (90, "90°", 80, 100),
             (120, "120°", 110, 135)]


def gap_table(samples):
    """samples: [{flex, varus, gapM, gapL, stress}] → по сгибанию: max(медиальный), max(латеральный),
    диапазон варуса/вальгуса."""
    rows = []
    for ang, title, lo, hi in FLEX_BINS:
        S = [s for s in samples if lo <= s["flex"] <= hi]
        if not S:
            rows.append(dict(angle=ang, title=title, n=0))
            continue
        gm = [s["gapM"] for s in S if s.get("gapM") is not None]
        gl = [s["gapL"] for s in S if s.get("gapL") is not None]
        vv = [s["varus"] for s in S]
        rows.append(dict(angle=ang, title=title, n=len(S),
                         gapM=max(gm) if gm else None, gapL=max(gl) if gl else None,
                         varMax=max(vv), valMax=-min(vv)))
    return rows


# --------------------------------------------------------------------------- проверка резов
def fit_plane(P):
    P = np.asarray(P, float)
    c = P.mean(0)
    _, s, Vt = np.linalg.svd(P - c)
    n = Vt[2]
    rms = float(np.sqrt(np.mean(((P - c) @ n) ** 2)))
    return c, n, rms


def check_cut(res, d, cut_name, pts_ref):
    """Точки зонда на поверхности реза (в системе маркера своей кости) против плана.
    Возвращает отклонения: глубина (мм, + = срезано больше плана), углы (°)."""
    from TKAPlannerLib import core  # noqa: импорт при работе внутри Slicer
    plane = [c for c in core.cut_planes(res) if c["name"] == cut_name][0]
    M = d["W"] if plane["bone"] == "femur" else d["Wt"]
    P = apply(M, np.atleast_2d(pts_ref))
    if len(P) < 3:
        raise ValueError("Нужно минимум 3 точки на поверхности реза")
    c, n, rms = fit_plane(P)
    n0 = np.asarray(plane["normal"], float)
    if n @ n0 < 0:
        n = -n
    p0 = np.asarray(plane["point"], float)
    # + = срезано больше плана (фактическая плоскость глубже в оставляемой кости)
    depth = float((p0 - c) @ n0)
    lat = res["fem"]["mi"] if plane["bone"] == "femur" else res["tib"]["mt"]
    a1 = lat - (lat @ n0) * n0
    a1 /= np.linalg.norm(a1)
    a2 = np.cross(n0, a1)
    dev1 = float(math.degrees(math.asin(max(-1.0, min(1.0, float(n @ a1))))))
    dev2 = float(math.degrees(math.asin(max(-1.0, min(1.0, float(n @ a2))))))
    names = (("варус/вальгус", "сгибание/наклон") if cut_name in ("femur_distal", "tibia_proximal")
             else ("ротация", "наклон"))
    return dict(name=cut_name, bone=plane["bone"], n=len(P), flat=rms, depth=depth,
                angle=float(math.degrees(math.acos(max(-1.0, min(1.0, float(n @ n0)))))),
                dev1=dev1, dev2=dev2, dev_names=names)


def tip_to_plane(res, d, cut_name, tip_ref):
    """Расстояние кончика зонда до плановой плоскости (мм): + — кончик в удаляемой кости."""
    from TKAPlannerLib import core
    plane = [c for c in core.cut_planes(res) if c["name"] == cut_name][0]
    M = d["W"] if plane["bone"] == "femur" else d["Wt"]
    p = apply(M, tip_ref)
    return float((p - np.asarray(plane["point"])) @ np.asarray(plane["normal"]))


def mean_pose(Ms):
    """Среднее нескольких поз (повороты усредняются через SVD)."""
    Ms = np.array([np.asarray(M, float) for M in Ms])
    R = Ms[:, :3, :3].mean(0)
    U, _, Vt = np.linalg.svd(R)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = Ms[:, :3, 3].mean(0)
    return out


def plan_copy(plan):
    return copy.deepcopy(plan)
