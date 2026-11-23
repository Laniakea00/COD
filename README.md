# ЦОД Экибастуз — 4D и «Что изменилось»

Правила и конвейер описаны в [CLAUDE.md](CLAUDE.md).

## Что не лежит в репозитории (передаётся отдельно)
- `prototype/source/` — GLB съёмок с платформы (`mesh-<дата>-site.glb`).
- `prototype/COD_04_11_2026/`, `COD_07_11_2026/`, `COD_11_11_2026/` — OBJ-экспорты Agisoft.
- `prototype/Долина ЦОД - чертежи предварительно.zip` — чертежи.
- `prototype/work/` — промежуточные данные и результаты конвейера (сетки по датам, `site/`, фото, `.npz`,
  `scan4d/`, `facts/`, `progress/`, `georef.json`).
- `QTwin_4D_съёмки/` и собранные страницы `BIM ЦОД Экибастуз 4D.html`, `COD changes.html`.

## Установка
- Python 3.12: numpy, scipy, pillow, warp-lang.
- Node: `cd prototype/tools && npm install` (для `dump.mjs`).
