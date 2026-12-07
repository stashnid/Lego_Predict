# Фінальний звіт (здача 7.12)

* `LEGO_Investment_Paradox.pdf` — звіт англійською у форматі експорту Jupyter-ноутбука: тема й мета; дані та EDA; гіпотези словами і статистично; тести та їхні умови; висновки. Основна частина (до Conclusions включно) — 7 сторінок, разом із References, без додатків. Код малюнків у PDF прихований, увесь код, що рахує числа, показаний.
* `LEGO_Investment_Paradox.ipynb` — той самий ноутбук зі збереженими виводами. Запускається згори донизу з будь-якої папки всередині репозиторію; дані — `data/snapshots/2026-11-28`.
* `tools/` — як зібрано: `report_source.py` (комірки у форматі `# %%`), `build_nb.py` виконує їх і пише `.ipynb`, `render.py` робить HTML у стилі Jupyter, PDF — друк із headless Chrome.

```bash
cd research/report
python tools/build_nb.py tools/report_source.py LEGO_Investment_Paradox.ipynb
python tools/render.py LEGO_Investment_Paradox.ipynb report.html
google-chrome --headless --no-pdf-header-footer --print-to-pdf=LEGO_Investment_Paradox.pdf report.html
```

Інфляцію рахуємо від місяця релізу (покупець платить ціну в магазині під час продажу). Числа H2 збігаються з `research/h2/h2_top25_protocol.ipynb` і `research/h2/h2_code_review.ipynb`; числа H1 — з `research/h1`. Кластерні bootstrap-інтервали можуть відрізнятися в останньому знаку через інший порядок випадкових чисел.
