# Кобот TKA — модули 3D Slicer

Два scripted-модуля 3D Slicer (5.8+) для коллаборативного робота-ассистента при тотальном эндопротезировании
коленного сустава. В Slicer оба появляются в категории **«Кобот TKA»**.

| Папка | Модуль в Slicer | Что делает |
|---|---|---|
| [`TKAPlanner/`](TKAPlanner/README.md) | Кобот TKA — Планирование | Предоперационный план по КТ протокола Mako: 3D-реконструкция, оси бедра и голени, точки регистрации, подбор импланта, сводный план, экспорт JSON/PDF/STL/MRB |
| [`TKANavigator/`](TKANavigator/README.md) | Кобот TKA — Навигация (без КТ) | Интраоперационная навигация без КТ по точкам зонда и камере AimPosition (AIMOOE): центр головки, ось, план, промежутки |
| `tools/` | — | Вспомогательные скрипты для Python Console Slicer (`fill_holes.py` — закрытие отверстий в сегментах костей) |

Исследовательский прототип, не для клинического применения. Лаборатория ЦТМ, Satbayev University.

## Установка

1. Склонировать репозиторий (или скачать ZIP) — папки `TKAPlanner` и `TKANavigator` должны лежать **рядом**:
   навигатор берёт расчёт плана (`TKAPlannerLib.core`) и импланты из планировщика.
2. Slicer → `Edit → Application Settings → Modules → Additional module paths` → **Add** обе папки:
   `TKAPlanner` и `TKANavigator`.
3. Перезапустить Slicer. Модули: `Modules → Кобот TKA`.

Для навигатора нужен драйвер камеры AimooeUSB и SDK AimPosition 3.1.2 (`AimPosition3.1.2.dll`) — в репозиторий
они не входят, путь к SDK указывается в модуле. Подробности — в README каждого модуля.

## Структура

```
TKAPlanner/
  TKAPlanner.py            модуль планирования (UI, шаги)
  TKAPlannerLib/           core (расчёт плана), scene, report (PDF), ai (ИИ-сегментация), vtkgeom
  Resources/Guides/        картинки-подсказки для точек (левое / _R — правое колено)
  Resources/Implants/      STL компонентов: бедренный, плита, вкладыш; размеры S1–L4
  Resources/Icons/
TKANavigator/
  TKANavigator.py          модуль навигации (UI, шаги)
  TKANavLib/               aimsdk (ctypes к DLL), bridge (процесс-мост камеры, UDP), tracking, navcore, viz, link
tools/
  fill_holes.py            закрытие отверстий в сегментах (запуск из Python Console)
```

Координаты экспорта — LPS (DICOM), мм.
