# -*- coding: utf-8 -*-
"""
Распознавание инструментов по сырым шарам камеры (numpy, без Slicer).

Инструмент = жёсткий набор шаров (координаты в системе инструмента) + кончик (для зонда)
+ лунки (для калибровочного блока). Формат файла совместим с .aimtool AIMOOE:
    имя / тип (T — инструмент, C — калибровочный блок) / число шаров / строки «x y z флаг» / 2 /
    кончик x y z / вторая точка x y z
Поддерживается несколько одинаковых инструментов в кадре (два одинаковых опорных маркера):
они различаются по роли (бедро/голень) и прослеживаются по положению от кадра к кадру.
"""
import itertools

import os
import time

import numpy as np


# ------------------------------------------------------------------ геометрия
def kabsch(A, B):
    """R, t: B ≈ R·A + t (A, B — N×3, N ≥ 3). Возвращает также RMS остатков."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    rms = float(np.sqrt(np.mean(np.sum((A @ R.T + t - B) ** 2, 1))))
    return R, t, rms


def pose_matrix(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def inv_pose(M):
    R, t = M[:3, :3], M[:3, 3]
    Mi = np.eye(4)
    Mi[:3, :3] = R.T
    Mi[:3, 3] = -R.T @ t
    return Mi


def apply(M, p):
    p = np.asarray(p, float)
    return p @ M[:3, :3].T + M[:3, 3]


def pivot_calibration(poses):
    """Пивот: точка p_loc, жёстко связанная с инструментом, остаётся неподвижной p_world.
    R_i·p_loc + t_i = p_world. Используется для кончика зонда (вращение в лунке)
    и для центра головки бедра (вращение ноги, опорный маркер на бедре, таз неподвижен).
    Возвращает (p_loc, p_world, rms мм, разброс углов °)."""
    poses = [np.asarray(P, float) for P in poses]
    if len(poses) < 10:
        raise ValueError("Мало кадров для пивота")
    A = np.zeros((3 * len(poses), 6))
    b = np.zeros(3 * len(poses))
    for i, P in enumerate(poses):
        A[3 * i:3 * i + 3, :3] = P[:3, :3]
        A[3 * i:3 * i + 3, 3:] = -np.eye(3)
        b[3 * i:3 * i + 3] = -P[:3, 3]
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    p_loc, p_world = x[:3], x[3:]
    res = np.array([P[:3, :3] @ p_loc + P[:3, 3] - p_world for P in poses])
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, 1))))
    # насколько широко вращали: максимальный угол между ориентациями
    z = np.array([P[:3, 2] for P in poses])
    zc = z.mean(0)
    zc /= np.linalg.norm(zc) + 1e-12
    spread = float(np.degrees(np.max(np.arccos(np.clip(z @ zc, -1, 1)))))
    return p_loc, p_world, rms, spread


# ------------------------------------------------------------------ описание инструмента
class ToolDef:
    def __init__(self, name, pts, kind="T", tip=None, mid=None, extra=None):
        self.name = name
        self.pts = np.asarray(pts, float).reshape(-1, 3)
        self.kind = kind            # "T" — инструмент, "C" — калибровочный блок
        self.tip = None if tip is None else np.asarray(tip, float)
        self.mid = None if mid is None else np.asarray(mid, float)
        self.extra = dict(extra or {})
        self.D = np.linalg.norm(self.pts[:, None] - self.pts[None], axis=2)

    @property
    def n(self):
        return len(self.pts)

    def has_tip(self):
        return self.tip is not None and float(np.linalg.norm(self.tip)) > 1e-6

    def signature(self):
        d = self.D[np.triu_indices(self.n, 1)]
        return np.sort(d)

    def to_dict(self):
        return dict(name=self.name, kind=self.kind, pts=self.pts.round(4).tolist(),
                    tip=None if self.tip is None else self.tip.round(4).tolist(),
                    mid=None if self.mid is None else self.mid.round(4).tolist(), extra=self.extra)

    @staticmethod
    def from_dict(d):
        return ToolDef(d["name"], d["pts"], d.get("kind", "T"), d.get("tip"), d.get("mid"), d.get("extra"))


def load_aimtool(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f.read().replace("\r", "").split("\n")]
    lines = [ln for ln in lines if ln]
    name, kind, n = lines[0], lines[1][:1].upper(), int(lines[2])
    pts = [[float(v) for v in lines[3 + i].split()[:3]] for i in range(n)]
    tip = mid = None
    rest = lines[3 + n:]
    if len(rest) >= 2:
        tip = [float(v) for v in rest[1].split()[:3]]
    if len(rest) >= 3:
        mid = [float(v) for v in rest[2].split()[:3]]
    return ToolDef(name, pts, kind, tip, mid)


def save_aimtool(tool, path):
    tip = tool.tip if tool.tip is not None else np.zeros(3)
    mid = tool.mid if tool.mid is not None else np.zeros(3)
    rows = [tool.name, tool.kind, str(tool.n)]
    rows += ["%.6f %.6f %.6f 15" % tuple(p) for p in tool.pts]
    rows += ["2", "%.6f %.6f %.6f" % tuple(tip), "%.6f %.6f %.6f" % tuple(mid)]
    with open(path, "w", encoding="utf-8", newline="\r\n") as f:
        f.write("\n".join(rows) + "\n")


def canonical_frame(P):
    """Система инструмента по шарам: начало — центр, x — к самому дальнему шару, z — нормаль плоскости."""
    P = np.asarray(P, float)
    c = P.mean(0)
    Q = P - c
    _, _, Vt = np.linalg.svd(Q)
    z = Vt[2]
    far = Q[int(np.argmax(np.linalg.norm(Q, axis=1)))]
    x = far - (far @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])          # строки — оси
    return (Q @ R.T), R, c


def learn_tool(frames, n_balls, name, kind="T", max_spread=0.5):
    """Геометрия инструмента по кадрам, в которых виден только он и он неподвижен.
    frames — список массивов N×3. Возвращает (ToolDef, отчёт)."""
    good = [np.asarray(F, float).reshape(-1, 3) for F in frames]
    good = [F for F in good if len(F) == n_balls]
    if len(good) < 20:
        raise ValueError(f"Нужно ≥ 20 кадров ровно с {n_balls} шарами в поле зрения, есть {len(good)}. "
                         "Уберите из поля зрения другие инструменты и блики.")
    ref = good[0]
    acc = []
    for F in good:
        # соответствие шаров первому кадру (инструмент неподвижен — ближайший сосед)
        d = np.linalg.norm(F[:, None] - ref[None], axis=2)
        idx = np.argmin(d, axis=0)
        if len(set(idx.tolist())) != n_balls:
            continue
        acc.append(F[idx])
    acc = np.array(acc)
    if len(acc) < 20:
        raise ValueError("Инструмент двигался — держите его неподвижно 2–3 секунды")
    spread = float(np.max(np.linalg.norm(acc - acc.mean(0), axis=2)))
    if spread > max_spread * 4:
        raise ValueError(f"Инструмент двигался во время записи (разброс {spread:.1f} мм)")
    mean = acc.mean(0)
    pts, _, _ = canonical_frame(mean)
    t = ToolDef(name, pts, kind)
    dmin = float(np.min(t.D[np.triu_indices(n_balls, 1)]))
    return t, dict(frames=len(acc), spread=spread, min_dist=dmin)


# ------------------------------------------------------------------ поиск инструментов в кадре
def find_instances(M, tool, tol=1.5, min_pts=None, max_rms=0.8):
    """Все положения инструмента среди шаров M (N×3).
    Возвращает список dict(R, t, rms, idx) — idx[i] — номер шара для точки инструмента i (или −1)."""
    M = np.asarray(M, float).reshape(-1, 3)
    n = tool.n
    min_pts = n if min_pts is None else max(3, min(min_pts, n))
    if len(M) < min_pts:
        return []
    Dm = np.linalg.norm(M[:, None] - M[None], axis=2)
    Dt = tool.D
    found = []

    def rec(i, assign, misses):
        if i == n:
            sel = [(k, a) for k, a in enumerate(assign) if a >= 0]
            if len(sel) < min_pts:
                return
            A = tool.pts[[k for k, _ in sel]]
            B = M[[a for _, a in sel]]
            R, t, rms = kabsch(A, B)
            if rms <= max_rms * (1.0 if len(sel) == n else 0.7):
                found.append(dict(R=R, t=t, rms=rms, idx=list(assign), k=len(sel)))
            return
        used = set(a for a in assign if a >= 0)
        for j in range(len(M)):
            if j in used:
                continue
            ok = True
            for k, a in enumerate(assign):
                if a >= 0 and abs(Dm[j, a] - Dt[i, k]) > tol:
                    ok = False
                    break
            if ok:
                rec(i + 1, assign + [j], misses)
        if misses + 1 <= n - min_pts:
            rec(i + 1, assign + [-1], misses + 1)

    rec(0, [], 0)
    # одно и то же множество шаров (симметрия) — оставляем лучшее; больше шаров — лучше
    found.sort(key=lambda f: (-f["k"], f["rms"]))
    out, taken = [], []
    for f in found:
        s = set(a for a in f["idx"] if a >= 0)
        if any(s & u for u in taken):
            continue
        taken.append(s)
        out.append(f)
    return out


class Tracker:
    """Роли (probe, femurRef, tibiaRef, block…) → описание инструмента.
    Несколько ролей могут ссылаться на один и тот же инструмент (одинаковые маркеры)."""

    GATE = 150.0      # мм — максимальный скачок маркера между кадрами для одной роли

    def __init__(self):
        self.tools = {}       # имя → ToolDef
        self.roles = {}       # роль → имя инструмента
        self.state = {}       # роль → dict(M=4×4, rms, t, seen)
        self.last_frame = None
        self.now = time.time()
        self.realtime = True
        self.unassigned = []  # видимые, но не присвоенные экземпляры (для присвоения роли)

    def set_tool(self, role, tool):
        self.tools[tool.name] = tool
        self.roles[role] = tool.name
        self.state.pop(role, None)

    def visible(self, role, max_age=0.25):
        s = self.state.get(role)
        return bool(s and s.get("seen") and ((time.time() if self.realtime else self.now) - s["t"]) <= max_age)

    def pose(self, role, max_age=0.25):
        return self.state[role]["M"] if self.visible(role, max_age) else None

    def update(self, M, now=None):
        self.realtime = now is None
        now = time.time() if now is None else now
        M = np.asarray(M, float).reshape(-1, 3)
        self.last_frame = M
        self.now = now
        groups = {}
        for role, name in self.roles.items():
            groups.setdefault(name, []).append(role)
        # все кандидаты всех инструментов; сначала полные совпадения, затем по ошибке —
        # так частичное совпадение одного инструмента не «съест» шары другого
        cand = []
        for name in groups:
            tool = self.tools[name]
            for f in find_instances(M, tool, min_pts=max(3, tool.n - 1)):
                f["name"] = name
                f["miss"] = tool.n - f["k"]
                cand.append(f)
        cand.sort(key=lambda f: (f["miss"], f["rms"]))
        taken, accepted = set(), {}
        for f in cand:
            s = set(a for a in f["idx"] if a >= 0)
            if s & taken:
                continue
            taken |= s
            accepted.setdefault(f["name"], []).append(f)
        self.unassigned = []
        for name, roles in groups.items():
            inst = accepted.get(name, [])
            assign = self._assign(roles, inst, now)
            for role in roles:
                self.state.setdefault(role, {})["seen"] = False
            for role, k in assign.items():
                f = inst[k]
                self.state[role] = dict(M=pose_matrix(f["R"], f["t"]), rms=f["rms"], k=f["k"], t=now, seen=True)
            self.unassigned += [(name, inst[k]) for k in range(len(inst)) if k not in assign.values()]
        return self.state

    def _assign(self, roles, inst, now):
        """Экземпляры → роли. Единственный инструмент своего вида присваивается сразу;
        одинаковые маркеры (несколько ролей) — по близости к последнему известному положению."""
        if not inst:
            return {}
        if len(roles) == 1:
            role = roles[0]
            last = self.state.get(role, {}).get("M")
            if last is None:
                k = min(range(len(inst)), key=lambda i: inst[i]["rms"])
            else:
                k = min(range(len(inst)), key=lambda i: float(np.linalg.norm(inst[i]["t"] - last[:3, 3])))
            return {role: k}
        known = [r for r in roles if self.state.get(r, {}).get("M") is not None]
        best, best_cost = {}, float("inf")
        for m in range(min(len(known), len(inst)), 0, -1):
            for sub in itertools.permutations(known, m):
                for perm in itertools.permutations(range(len(inst)), m):
                    cost, ok = 0.0, True
                    for role, k in zip(sub, perm):
                        d = float(np.linalg.norm(inst[k]["t"] - self.state[role]["M"][:3, 3]))
                        age = now - self.state[role]["t"]
                        if d > self.GATE + 400.0 * min(age, 2.0):
                            ok = False
                            break
                        cost += d
                    if ok and cost < best_cost:
                        best_cost, best = cost, dict(zip(sub, perm))
            if best:
                break
        return best

    def claim(self, role):
        """Присвоить роль единственному видимому неприсвоенному экземпляру её инструмента."""
        name = self.roles.get(role)
        cand = [f for nm, f in self.unassigned if nm == name]
        if self.visible(role, 0.3):
            return True, "уже прослеживается"
        if len(cand) != 1:
            return False, (f"видно {len(cand)} неприсвоенных маркеров «{name}» — "
                           "нужно ровно один (закройте другой рукой)")
        f = cand[0]
        self.state[role] = dict(M=pose_matrix(f["R"], f["t"]), rms=f["rms"], k=f["k"], t=self.now,
                                seen=True)
        return True, "присвоено"

    def forget(self, role):
        self.state.pop(role, None)

    def tip(self, role="probe", max_age=0.25):
        """Кончик инструмента в системе камеры."""
        name = self.roles.get(role)
        M = self.pose(role, max_age)
        if M is None or name is None or not self.tools[name].has_tip():
            return None
        return apply(M, self.tools[name].tip)

    def in_frame(self, p_cam, ref_role, max_age=0.25):
        """Точка из системы камеры в систему опорного маркера."""
        M = self.pose(ref_role, max_age)
        if M is None or p_cam is None:
            return None
        return apply(inv_pose(M), p_cam)


# ------------------------------------------------------------------ сбор точек и неподвижность
class Sampler:
    """Копит значения (точки или позы) и говорит, неподвижны ли последние N."""

    def __init__(self, n=15, still_mm=0.35):
        self.n, self.still_mm = n, still_mm
        self.buf = []

    def add(self, v):
        self.buf.append(np.asarray(v, float))
        if len(self.buf) > self.n:
            self.buf.pop(0)

    def clear(self):
        self.buf = []

    def ready(self):
        return len(self.buf) >= self.n

    def still(self):
        """Неподвижность: средние первой и второй половины окна совпадают (шум камеры усредняется),
        и нет отдельных выбросов больше 4× порога."""
        if not self.ready():
            return False
        P = np.array([b if b.ndim == 1 else b[:3, 3] for b in self.buf])
        h = len(P) // 2
        drift = float(np.linalg.norm(P[:h].mean(0) - P[h:].mean(0)))
        spread = float(np.max(np.linalg.norm(P - P.mean(0), axis=1)))
        return drift <= self.still_mm and spread <= 4 * self.still_mm

    def mean(self):
        return np.mean(np.array(self.buf), axis=0)


def tools_dir_default():
    return os.path.join(os.path.expanduser("~"), "Documents", "KoboTKA", "Инструменты")
