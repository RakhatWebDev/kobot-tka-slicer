# -*- coding: utf-8 -*-
"""Сводная таблица плана и PDF-отчёт."""
import os
import datetime
import html
import qt
import slicer

from . import core


def f1(x, unit=""):
    if x is None:
        return "—"
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if x != x:
        return "—"
    return f"{x:.1f}{unit}"


def rot_text(x):
    if x is None or x != x:
        return "—"
    return f"{'наруж.' if x > 0.05 else ('внутр.' if x < -0.05 else '')} {abs(x):.1f}°".strip()


def vv_text(x):
    if x is None or x != x:
        return "—"
    return f"{'варус' if x > 0.05 else ('вальгус' if x < -0.05 else '')} {abs(x):.1f}°".strip()


def shift_text(x, plus, minus):
    x = float(x or 0.0)
    return "0 мм" if abs(x) < 0.05 else f"{plus if x > 0 else minus} {abs(x):.1f} мм"


def summary_rows(res, plan, side):
    """Строки сводки как в AIMOOE «整体计划»: (раздел, параметр, до операции, план)."""
    pre, fe, te = res["pre"], res["fem"], res["tib"]
    pf, pt = plan["fem"], plan["tib"]
    ax = " ≈" if pre.get("approx") else ""
    return [
        ("Бедро", "Дистально медиально", "", f1(fe["depth"]["dM"], " мм")),
        ("Бедро", "Дистально латерально", "", f1(fe["depth"]["dL"], " мм")),
        ("Бедро", "Сзади медиально", "", f1(fe["depth"]["pM"], " мм")),
        ("Бедро", "Сзади латерально", "", f1(fe["depth"]["pL"], " мм")),
        ("Бедро", "Сгибание", "", f1(pf["flex"], "°")),
        ("Бедро", "Ротация к TEA", "", rot_text(fe["rotTEA"])),
        ("Бедро", "Ротация к PCA", "", rot_text(fe["rotPCA"])),
        ("Бедро", "Варус / вальгус", "", vv_text(pf["vv"])),
        ("Бедро", "Сдвиг в сторону", "", shift_text(pf.get("ml", 0.0), "лат.", "мед.")),
        ("Голень", "Плато медиально", "", f1(te["depth"]["M"], " мм")),
        ("Голень", "Плато латерально", "", f1(te["depth"]["L"], " мм")),
        ("Голень", "Задний наклон", "", f1(pt["slope"], "°")),
        ("Голень", "Ротация (ось Акаги)", "", rot_text(pt["rot"])),
        ("Голень", "Варус / вальгус", "", vv_text(pt["vv"])),
        ("Голень", "Сдвиг платформы", "", shift_text(pt.get("ml", 0.0), "лат.", "мед.") + " · "
         + shift_text(pt.get("ap", 0.0), "вперёд", "назад")),
        ("Нижняя конечность", "HKA", f1(pre.get("HKA"), "°") + ax, f1(res["postHKA"], "°")),
        ("Нижняя конечность", "Длина", f1(pre.get("len"), " мм"), f1(res.get("lenPost"), " мм")),
        ("Нижняя конечность", "mLDFA / MPTA", f"{f1(pre.get('mLDFA'), '°')} / {f1(pre.get('MPTA'), '°')}", ""),
    ]


def overlay_text(res, plan):
    """Короткие таблицы для угла 3D-вида (как слева от ноги у AIMOOE)."""
    rows = summary_rows(res, plan, None)
    out, last = [], None
    for sec, name, pre, post in rows:
        if sec != last:
            out.append(("" if last is None else "\n") + sec.upper())
            last = sec
        val = post if not pre else (f"{pre} → {post}" if post else pre)
        out.append(f"  {name}:  {val}")
    return "\n".join(out)


def capture_views(tags, folder):
    """Снимки 3D-видов в PNG. Возвращает {tag: путь}."""
    import ScreenCapture
    cap = ScreenCapture.ScreenCaptureLogic()
    out = {}
    lm = slicer.app.layoutManager()
    for i in range(lm.threeDViewCount):
        vn = lm.threeDWidget(i).mrmlViewNode()
        tag = vn.GetSingletonTag()
        if tag in tags:
            p = os.path.join(folder, f"view_{tag}.png")
            try:
                cap.captureImageFromView(lm.threeDWidget(i).threeDView(), p)
                out[tag] = p
            except Exception:
                pass
    return out


def write_pdf(path, res, plan, side, patient, surgeon, plan_hash, approved_at, images, clinic=""):
    esc = html.escape
    side_t = "левое" if side == "L" else "правое"
    rows = summary_rows(res, plan, side)
    tr = []
    last = None
    for sec, name, pre, post in rows:
        if sec != last:
            tr.append(f'<tr><td colspan="3" style="background:#e6ebf0;font-weight:bold;padding:4px">{esc(sec)}</td></tr>')
            last = sec
        tr.append(f"<tr><td style='padding:3px 6px'>{esc(name)}</td><td style='padding:3px 6px'>{esc(pre)}</td>"
                  f"<td style='padding:3px 6px'><b>{esc(post)}</b></td></tr>")
    warn = "".join(f"<li>{esc(w)}</li>" for w in res["warnings"]) or "<li>нет</li>"
    img_html = ""
    doc = qt.QTextDocument()
    for i, (tag, p) in enumerate(images.items()):
        name = f"img{i}.png"
        doc.addResource(qt.QTextDocument.ImageResource, qt.QUrl(name), qt.QImage(p))
        img_html += f'<img src="{name}" width="230"> '
    now = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
    body = f"""
    <h2 style="margin:0">План эндопротезирования коленного сустава</h2>
    <p style="color:#555;margin-top:2px">Кобот TKA · Планирование · сформировано {now}</p>
    <table cellspacing="0" style="margin-bottom:8px">
     <tr><td>Пациент:&nbsp;</td><td><b>{esc(patient.get('name', '') or '—')}</b> &nbsp; ID {esc(patient.get('id', '') or '—')}</td></tr>
     <tr><td>Дата КТ:&nbsp;</td><td>{esc(patient.get('study_date', '') or '—')}</td></tr>
     <tr><td>Колено:&nbsp;</td><td>{side_t}</td></tr>
     <tr><td>Хирург:&nbsp;</td><td>{esc(surgeon or '—')}</td></tr>
     <tr><td>Клиника:&nbsp;</td><td>{esc(clinic or patient.get('institution', '') or '—')}</td></tr>
     <tr><td>Имплант:&nbsp;</td><td>{esc(plan.get('implantSystem', core.IMPLANT_SYSTEM))}</td></tr>
     <tr><td>Статус:&nbsp;</td><td>{'<b>утверждён</b> ' + esc(approved_at or '') + ' · контрольная сумма ' + esc(plan_hash) if plan_hash else 'не утверждён'}</td></tr>
    </table>
    <table border="1" cellspacing="0" cellpadding="0" width="100%" style="border-collapse:collapse;border-color:#b8c2cc">
     <tr style="background:#2b3a4a;color:white"><th align="left" style="padding:4px">Параметр</th><th align="left">До операции</th><th align="left">План</th></tr>
     {''.join(tr)}
    </table>
    <h3>Предупреждения</h3><ul>{warn}</ul>
    <h3>Виды плана</h3><p>{img_html}</p>
    <p style="color:#777;font-size:8pt">Исследовательский прототип. Не является медицинским изделием; план не предназначен для клинического применения.</p>
    """
    doc.setHtml(f"<html><body style='font-family:Arial;font-size:9pt'>{body}</body></html>")
    printer = qt.QPrinter(qt.QPrinter.HighResolution)
    printer.setOutputFormat(qt.QPrinter.PdfFormat)
    printer.setOutputFileName(path)
    try:
        printer.setPageSize(qt.QPageSize(qt.QPageSize.A4))
    except Exception:
        pass
    doc.print_(printer)
    return path
