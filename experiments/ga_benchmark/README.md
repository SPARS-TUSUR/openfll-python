# Кросс-библиотечный бенчмарк ГА-оптимизации гиперпараметров нечётких систем (серии E1–E5)

Вычислительный эксперимент в `openfll-python` сравнивает скорость и качество подбора параметров нечётких моделей (параметры функций принадлежности и консеквентов) с помощью встроенного C++ генетического алгоритма `openfll-python==0.4.0` против распространённых Python-библиотек нечёткой логики: `pyfuzzylite`, `fuzzylab`, `scikit-fuzzy`, `simpful`, а также абляционного режима `openfll_pyga_batch` и чистого векторизованного ориентира на `NumPy`.

---

## 1. Цель и постановка задачи

Для честного кросс-библиотечного сопоставления выбраны два независимых трека на гладкой 2D-функции с шумом $\varepsilon \sim \mathcal{N}(0, 0.05^2)$ на $[-1, 1]^2$:

$$y(x_1, x_2) = 1.5 \tanh(3(x_1 - 0.35)) + 1.0 \tanh(3(x_2 + 0.30)) + \varepsilon$$

- **Трек A (Sugeno 0-го порядка, основной масштабируемый трек)**:
  - Входы $x_1, x_2$: гауссовы функции принадлежности ($k \in \{3, 5, 7\}$ термов на вход, начальные центры равномерно в $[-0.7, 0.7]$, $\sigma = 0.6$).
  - База правил: полная сетка $R = k^2 \in \{9, 25, 49\}$ правил; консеквенты — константы; число оптимизируемых параметров $D = 4k + k^2 \in \{21, 45, 77\}$; агрегация `WeightedAverage`, T-норма `prod_and` или `min`.
  - Участники: `openfll_cpp_ga`, `openfll_pyga_batch` (Python-ГА + `engine.predict_batch`), `numpy_vec`, `pyfuzzylite`, `simpful`, `fuzzylab`.
- **Трек C (Mamdani, 2D-аппроксимация для честного включения `scikit-fuzzy`)**:
  - `scikit-fuzzy` поддерживает вывод Мамдани и не реализует Sugeno `WeightedAverage`, поэтому выделен отдельный трек Мамдани.
  - $3 \times 3 = 9$ правил, $D = 21$ параметр: по 3 гауссовых терма на $x_1, x_2$ и 3 треугольных выходных терма (`low`, `mid`, `high`) на $[-3.0, 3.0]$; T-норма `min`, импликация `min`, агрегация `max`, дефаззификация `centroid` на равномерной сетке с шагом $\Delta y = 0.06$ (100 интервалов / 101 точка).
  - Участники: `openfll_mamdani_cpp_ga`, `pyfuzzylite_mamdani`, `scikit_fuzzy`, `fuzzylab_mamdani`.

### Сравнение трудоёмкости кода (обвязки)

Ни одна из сторонних библиотек (`pyfuzzylite`, `fuzzylab`, `scikit-fuzzy`, `simpful`) не содержит ни встроенного ГА для настройки параметров ФП/консеквентов, ни готового scikit-learn-совместимого estimator для `GridSearchCV` / `RandomizedSearchCV`. Для выравнивания условий пришлось написать ~1236 строк кода обвязки (`adapters.py` — 633 строки, `python_ga.py` — 603 строки: плоские векторы параметров, границы, in-place мутация ФП, зеркальный Python-ГА и sklearn-обёртки). В `openfll` оптимизация выполняется нативным вызовом `engine.fit_ga(...)`.

Зеркальный Python-ГА в `python_ga.py` воспроизводит операторы C++ `GAOptimizer` (турнирная селекция $k=3$, кроссовер BLX-$\alpha = 0.25$, гауссова мутация с клиппингом по границам, элитизм $2$, ленивый пересчёт флага `evaluated`), что даёт практически идентичное число оценок фитнеса за запуск: ~898 в E1/E2 и ~467 в E5.

---

## 2. Среда и технические особенности библиотек

Замеры выполнены по 3 фиксированным сидам (`7`, `19`, `42`); в таблицах приведены **медианы** (все прогоны велись при принудительно однопоточном BLAS/OpenMP: `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, чтобы исключить скрытую многопоточность NumPy/SciPy в 1-поточных сериях).

| Параметр стенда | Значение |
|---|---|
| ОС и CPU | `Windows-11-10.0.26200-SP0`, `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` (16 логических CPU) |
| Python и базовые пакеты | `Python 3.14.7`, `numpy==2.5.5`, `scipy==1.18.1`, `scikit-learn==1.10.0` |
| OpenFLL | `openfll-python==0.4.0` (`SPARS-TUSUR/fuzzy-logic-library@2151216`, `cp314-win_amd64`, GCC UCRT `16.2.0`) |
| Сторонние библиотеки | `pyfuzzylite==8.0.6`, `fuzzylab==0.13`, `scikit-fuzzy==0.5.0`, `simpful==2.12.0` |

### Важные нюансы интеграции и честности сравнения

1. **`pyfuzzylite==8.0.6`**: метаданные пакета объявляют зависимость `numpy<2.0`, поэтому пакет устанавливался в изолированное окружение через `pip install --no-deps pyfuzzylite==8.0.6` и корректно отработал на `numpy==2.5.5`. В адаптере задействован **векторизованный путь** (`iv.value = X[:, k]` сразу для всего батча `N`), поддерживаемый `pyfuzzylite 8.0.6` как для Sugeno, так и для Mamdani (иначе по-точечный цикл Python делал бы его на порядок медленнее).
2. **`fuzzylab==0.13`**: в `fuzzylab/evalfis.py:61` (`fuzzify_input`) при работе с NumPy 2.x возникает ошибка при записи 1-элементного `np.ndarray` в скалярную ячейку `rule_input[i, j]`. Для запуска применён минимальный runtime-патч `ensure_fuzzylab_numpy2_compat()` (извлечение `float(mu.item())`). Кроме того, `fuzzylab` ожидает параметры `gaussmf` в порядке `[sigma, center]` (обратном относительно OpenFLL) и транспонирует входную матрицу при `len(X) == 2`.
3. **`scikit-fuzzy==0.5.0`**: требует дополнительной установки `networkx` (не подтягивается автоматически при сборке). В адаптере задействован батчевый расчёт `sim.inputs(...)` / `sim.compute()` и прямое обновление массивов `var[term].mf = ...` без дорогостоящей пересборки графа `ControlSystem` на каждой оценке.
4. **`simpful==2.12.0`**: `LinguisticVariable` копирует переданные функции принадлежности, поэтому обновление параметров выполняется напрямую через внутренние ссылки `fs._lvs[var]._FSlist`.
5. **Бюджет времени и `[projected]`**: если одиночный запуск (или проекция на серию/CV) превышал бюджет (`45s` на одиночный запуск, `2 * 45s = 90s` для CV), фиксировалось реальное время прерванного прогона `wall_time_s`, выполненное число оценок и линейная оценка `projected_wall_time_s`. Такие значения везде явно помечены `[projected]`.

---

## 3. Верификация эквивалентности вывода (`results/parity.csv`)

Перед замерами производительности проверено, что все бэкенды реализуют математически эквивалентную нечёткую модель относительно `openfll` (для Sugeno — на 100 точках и случайно возмущённом векторе генов `seed=7`; для Mamdani — на 50 точках).

| Трек | T-норма | Бэкенд | Точек | `max_abs_diff` | `rmse_diff` |
|---|---|---|---:|---:|---:|
| Sugeno | `prod_and` | `openfll_pyga_batch` | 100 | `0.0` | `0.0` |
| Sugeno | `prod_and` | `pyfuzzylite` | 100 | `0.0` | `0.0` |
| Sugeno | `prod_and` | `numpy_vec` | 100 | `2.22e-16` | `6.98e-17` |
| Sugeno | `prod_and` | `simpful` | 100 | `2.22e-16` | `6.66e-17` |
| Sugeno | `prod_and` | `fuzzylab` | 100 | `2.22e-16` | `7.65e-17` |
| Sugeno | `min` | `openfll_pyga_batch` | 100 | `0.0` | `0.0` |
| Sugeno | `min` | `pyfuzzylite` | 100 | `0.0` | `0.0` |
| Sugeno | `min` | `numpy_vec` | 100 | `1.67e-16` | `7.26e-17` |
| Sugeno | `min` | `simpful` | 100 | `1.67e-16` | `6.30e-17` |
| Sugeno | `min` | `fuzzylab` | 100 | `2.78e-16` | `8.42e-17` |
| Mamdani | `min` | `pyfuzzylite_mamdani` | 50 | `2.44e-15` | `5.17e-16` |
| Mamdani | `min` | `scikit_fuzzy` | 50 | `5.68e-04` | `2.26e-04` |
| Mamdani | `min` | `fuzzylab_mamdani` | 50 | `1.15e-03` | `3.76e-04` |

Малые расхождения ($\sim 10^{-4}\text{–}10^{-3}$) у `scikit_fuzzy` и `fuzzylab_mamdani` объясняются методом квадратуры при центроидной дефаззификации (трапеции/сумма по концам отрезка 101 точки против 100 средних точек у `openfll` и `pyfuzzylite` с `Centroid(100)`).

---

## 4. Результаты экспериментов E1–E5

### Серия E1: Масштабирование по объёму выборки $N$ (Трек A, Sugeno, $R=9, D=21$, `pop=24, gen=40`)

| $N$ | Бэкенд | Статус | Время (медиана), с | Отношение к `openfll_cpp_ga` | мс / оценка | Test RMSE (медиана) |
|---:|---|---|---:|---:|---:|---:|
| 50 | `openfll_cpp_ga` | `completed` | **0.0270** | **1.00×** | 0.030 | 0.1456 |
| 50 | `numpy_vec` | `completed` | 0.0467 | 1.73× | 0.052 | 0.2177 |
| 50 | `openfll_pyga_batch` | `completed` | 0.1316 | 4.87× | 0.146 | 0.2177 |
| 50 | `pyfuzzylite` * | `completed` | 0.5890 | 21.78× | 0.654 | 0.2177 |
| 50 | `fuzzylab` | `completed` | 5.2508 | 194.19× | 5.855 | 0.2177 |
| 50 | `simpful` | `completed` | 9.5611 | 353.60× | 10.719 | 0.2177 |
| 200 | `openfll_cpp_ga` | `completed` | 0.1096 | 1.00× | 0.122 | 0.1468 |
| 200 | `numpy_vec` | `completed` | **0.0652** | **0.59×** | 0.073 | 0.1114 |
| 200 | `openfll_pyga_batch` | `completed` | 0.2454 | 2.24× | 0.273 | 0.1114 |
| 200 | `pyfuzzylite` | `completed` | 0.3461 | 3.16× | 0.385 | 0.1114 |
| 200 | `fuzzylab` | `completed` | 20.6996 | 188.81× | 23.000 | 0.1114 |
| 200 | `simpful` | `completed` | 38.9120 | 354.93× | 43.380 | 0.1114 |
| 1000 | `openfll_cpp_ga` | `completed` | 0.5417 | 1.00× | 0.603 | 0.2553 |
| 1000 | `numpy_vec` | `completed` | **0.1704** | **0.31×** | 0.189 | 0.1696 |
| 1000 | `pyfuzzylite` | `completed` | 0.4570 | 0.84× | 0.509 | 0.1696 |
| 1000 | `openfll_pyga_batch` | `completed` | 0.6933 | 1.28× | 0.770 | 0.1696 |
| 1000 | `fuzzylab` | `[projected]` | 102.7150 | 189.61× | 114.382 | — |
| 1000 | `simpful` | `[projected]` | 187.0683 | 345.33× | 208.317 | — |
| 5000 | `openfll_cpp_ga` | `completed` | 2.9458 | 1.00× | 3.280 | 0.2419 |
| 5000 | `numpy_vec` | `completed` | **0.6665** | **0.23×** | 0.742 | 0.2354 |
| 5000 | `pyfuzzylite` | `completed` | 1.0116 | 0.34× | 1.124 | 0.2354 |
| 5000 | `openfll_pyga_batch` | `completed` | 3.3105 | 1.12× | 3.693 | 0.2354 |
| 5000 | `fuzzylab` | `[projected]` | 512.6354 | 174.02× | 570.863 | — |
| 5000 | `simpful` | `[projected]` | 920.3818 | 312.44× | 1024.924 | — |

*\*Примечание: у `pyfuzzylite` на `N=50` зафиксирован разброс между сидами `0.464–0.837 с` (видимо, из-за фона ОС/GC на старте серии; при `N=200` время стабилизировалось до `0.345–0.352 с`).*

**Абляционный разбор `openfll_pyga_batch`**:
- На малом $N = 50$ из `0.1316 с` на долю Python-обвязки приходится ~78% времени (`param_update_s ≈ 0.070 с`, `ga_ops_s ≈ 0.033 с`, и только `inference_s ≈ 0.029 с`), поэтому перенос цикла ГА в C++ (`openfll_cpp_ga = 0.0270 с`) даёт ускорение **4.87×** и обходит даже `numpy_vec` (**1.73×**).
- На крупном $N = 5000$ доминирует сам инференс: в `openfll_pyga_batch` (`3.3105 с`) на `inference_s` уходит `~2.98 с` (~90%), что практически совпадает с полным временем `openfll_cpp_ga` (`2.9458 с`). Векторизованные `numpy_vec` (`0.6665 с`) и `pyfuzzylite` (`1.0116 с`) здесь быстрее в **2.9–4.4×** (см. инженерный анализ в разделе 5).

---

### Серия E2: Масштабирование по числу правил $R$ и размерности $D$ (Трек A, $N=500$, `pop=24, gen=40`)

| $R$ ($D$) | Бэкенд | Статус | Время (медиана), с | Отношение к `openfll_cpp_ga` | Test RMSE (медиана) |
|---|---|---|---:|---:|---:|
| 9 (21) | `openfll_cpp_ga` | `completed` | 0.2646 | 1.00× | 0.1996 |
| 9 (21) | `numpy_vec` | `completed` | **0.0990** | **0.37×** | 0.1642 |
| 9 (21) | `pyfuzzylite` | `completed` | 0.3722 | 1.41× | 0.1642 |
| 9 (21) | `openfll_pyga_batch` | `completed` | 0.3806 | 1.44× | 0.1642 |
| 9 (21) | `fuzzylab` | `[projected]` | 53.9664 | 203.94× | — |
| 9 (21) | `simpful` | `[projected]` | 99.6601 | 376.62× | — |
| 25 (45) | `openfll_cpp_ga` | `completed` | 0.7541 | 1.00× | 0.1997 |
| 25 (45) | `numpy_vec` | `completed` | **0.1428** | **0.19×** | 0.1875 |
| 25 (45) | `pyfuzzylite` | `completed` | 0.9651 | 1.28× | 0.1875 |
| 25 (45) | `openfll_pyga_batch` | `completed` | 1.0216 | 1.35× | 0.1875 |
| 25 (45) | `fuzzylab` | `[projected]` | 135.4450 | 179.60× | — |
| 25 (45) | `simpful` | `[projected]` | 353.7287 | 469.05× | — |
| 49 (77) | `openfll_cpp_ga` | `completed` | 1.4517 | 1.00× | 0.1411 |
| 49 (77) | `numpy_vec` | `completed` | **0.1629** | **0.11×** | 0.2175 |
| 49 (77) | `pyfuzzylite` | `completed` | 1.8058 | 1.24× | 0.2175 |
| 49 (77) | `openfll_pyga_batch` | `completed` | 1.9071 | 1.31× | 0.2175 |
| 49 (77) | `fuzzylab` | `[projected]` | 260.4287 | 179.39× | — |
| 49 (77) | `simpful` | `[projected]` | 869.9001 | 599.22× | — |

На $N=500$ `openfll_cpp_ga` стабильно опережает `pyfuzzylite` (в **1.24–1.41×**), `openfll_pyga_batch` (в **1.31–1.44×**), `fuzzylab` (в **179–204×**) и `simpful` (в **377–599×**). Матричная векторизация в `numpy_vec` почти не чувствительна к росту $R$ (в 5.4× больше правил замедляют его лишь в 1.65× против 5.49× у `openfll_cpp_ga`).

---

### Серия E3: Полный `GridSearchCV` (25 fit) и `RandomizedSearchCV` (13 fit), Трек A ($N_{\text{train}}=300$, 3-fold CV, `pop=24, gen=30`)

| Метод | Бэкенд | Статус | Время (медиана), с | Отношение к `openfll_cpp_ga` | Test RMSE (медиана) |
|---|---|---|---:|---:|---:|
| `GridSearchCV` (25 fits) | `openfll_cpp_ga` | `completed` | 2.1037 | 1.00× | 0.2709 |
| `GridSearchCV` (25 fits) | `numpy_vec` | `completed` | **1.2086** | **0.57×** | 0.2687 |
| `GridSearchCV` (25 fits) | `openfll_pyga_batch` | `completed` | 4.1329 | 1.96× | 0.2687 |
| `GridSearchCV` (25 fits) | `pyfuzzylite` | `completed` | 6.2618 | 2.98× | 0.2687 |
| `GridSearchCV` (25 fits) | `fuzzylab` | `[projected]` | 379.1248 | 180.22× | — |
| `GridSearchCV` (25 fits) | `simpful` | `[projected]` | 693.9074 | 329.85× | — |
| `RandomizedSearchCV` (13 fits) | `openfll_cpp_ga` | `completed` | 1.1142 | 1.00× | 0.2987 |
| `RandomizedSearchCV` (13 fits) | `numpy_vec` | `completed` | **0.6377** | **0.57×** | 0.2724 |
| `RandomizedSearchCV` (13 fits) | `openfll_pyga_batch` | `completed` | 2.1786 | 1.96× | 0.2724 |
| `RandomizedSearchCV` (13 fits) | `pyfuzzylite` | `completed` | 3.2328 | 2.90× | 0.2724 |
| `RandomizedSearchCV` (13 fits) | `fuzzylab` | `[projected]` | 197.1449 | 176.94× | — |
| `RandomizedSearchCV` (13 fits) | `simpful` | `[projected]` | 360.8318 | 323.85× | — |

**Контрольный прогон со стандартным оптимизатором `scipy.optimize.differential_evolution`** (1 fit при сопоставимом бюджете оценок на $N_{\text{train}}=300$):
- `numpy_vec_scipy_de`: медиана `0.0597 с` (`0.089 мс/оценку`, test RMSE `0.4466`);
- `pyfuzzylite_scipy_de`: медиана `0.2621 с` (`0.390 мс/оценку`, test RMSE `0.4466`).
Время на одну оценку модели совпадает с нашим зеркальным Python-ГА (`0.083` и `0.363 мс/оценку` на фолде E3), что подтверждает отсутствие искажений от реализации `python_ga.py`. При этом зеркальный ГА при ~700–900 оценках сошёлся заметно точнее (`RMSE ~0.27` против `~0.45`).

---

### Серия E4: Многопоточный vs мультипроцессный `GridSearchCV` (эффект GIL, $N_{\text{train}}=450$, 25 fit, `pop=32, gen=40`)

| Бэкенд | `parallel_backend` | `n_jobs=1` (serial) | `n_jobs=2` | `n_jobs=4` | `n_jobs=8` | Ускорение при `n_jobs=8` |
|---|---|---:|---:|---:|---:|---:|
| `openfll_cpp_ga` | `threading` | 5.6175 с | 3.1396 с | 2.0453 с | **1.5940 с** | **3.52×** |
| `openfll_cpp_ga` | `loky` | 5.6175 с | 3.3084 с | 2.0595 с | 1.6241 с | 3.46× |
| `numpy_vec` | `threading` | 2.7083 с | 3.3823 с | 4.3907 с | 4.7855 с | **0.57× (деградация)** |
| `numpy_vec` | `loky` | 2.7083 с | 1.5704 с | 1.0263 с | **0.8136 с** | 3.33× |
| `pyfuzzylite` | `threading` | 12.2085 с | 13.0326 с | 13.6753 с | 14.6212 с | **0.83× (деградация)** |
| `pyfuzzylite` | `loky` | 12.2085 с | 7.3151 с | 4.3792 с | 3.6297 с | 3.36× |

`openfll_cpp_ga` освобождает GIL внутри C++ `fit_ga`: `threading` масштабируется до **3.52×** на 8 потоках и оказывается не хуже `loky` (**1.594 с** против **1.624 с**), без накладных расходов на сериализацию и запуск дочерних процессов Python. У `numpy_vec` и `pyfuzzylite` цикл ГА в Python удерживает GIL — использование `threading` приводит к замедлению до **1.77×** (`2.71 → 4.79 с`), поэтому им необходимы процессы `loky`.

---

### Серия E5: Трек C (Mamdani, 9 правил, $D=21$, `pop=20, gen=25`, включая `scikit-fuzzy`)

| Подсерия | $N$ | Бэкенд | Статус | Время (медиана), с | Отношение к `openfll` | мс / оценка | Test RMSE (медиана) |
|---|---:|---|---|---:|---:|---:|---:|
| `E5_single` | 50 | `openfll_mamdani_cpp_ga` | `completed` | **0.0677** | **1.00×** | 0.145 | 0.4720 |
| `E5_single` | 50 | `pyfuzzylite_mamdani` | `completed` | 0.2536 | 3.74× | 0.543 | 0.4266 |
| `E5_single` | 50 | `scikit_fuzzy` | `completed` | 5.5341 | **81.69×** | 11.890 | 0.4402 |
| `E5_single` | 50 | `fuzzylab_mamdani` | `completed` | 5.6651 | 83.62× | 12.180 | 0.4117 |
| `E5_single` | 200 | `openfll_mamdani_cpp_ga` | `completed` | **0.2469** | **1.00×** | 0.529 | 0.4247 |
| `E5_single` | 200 | `pyfuzzylite_mamdani` | `completed` | 0.3018 | 1.22× | 0.653 | 0.4241 |
| `E5_single` | 200 | `scikit_fuzzy` | `completed` | 13.8266 | **56.01×** | 29.712 | 0.4139 |
| `E5_single` | 200 | `fuzzylab_mamdani` | `completed` | 21.7513 | 88.11× | 46.852 | 0.3790 |
| `E5_single` | 500 | `openfll_mamdani_cpp_ga` | `completed` | 0.5949 | 1.00× | 1.274 | 0.4330 |
| `E5_single` | 500 | `pyfuzzylite_mamdani` | `completed` | **0.4606** | **0.77×** | 0.997 | 0.4054 |
| `E5_single` | 500 | `scikit_fuzzy` | `completed` | 30.8027 | **51.78×** | 65.959 | 0.3940 |
| `E5_single` | 500 | `fuzzylab_mamdani` | `[projected]` | 54.0322 | 90.83× | 115.701 | — |
| `E5_grid` (13 fits) | 100 | `openfll_mamdani_cpp_ga` | `completed` | **1.0986** | **1.00×** | 0.169 | 0.4300 |
| `E5_grid` (13 fits) | 100 | `pyfuzzylite_mamdani` | `completed` | 3.2681 | 2.97× | 0.556 | 0.3178 |
| `E5_grid` (13 fits) | 100 | `scikit_fuzzy` | `completed` | 81.1334 | **73.85×** | 12.955 | 0.3367 |
| `E5_grid` (13 fits) | 100 | `fuzzylab_mamdani` | `[projected]` | 95.8963 | 87.29× | 15.796 | — |

На задаче Мамдани `openfll_mamdani_cpp_ga` превосходит `scikit-fuzzy` в **51.8–81.7×** на одиночном запуске и в **73.9×** в мини-`GridSearchCV` (`1.10 с` против `81.13 с`), а `fuzzylab` — в **83.6–90.8×**. Против векторизованного `pyfuzzylite_mamdani` преимущество `openfll` максимально на малых выборках (`3.74×` при $N=50$ и `2.97×` в `E5_grid`), но к $N=500$ `pyfuzzylite` слегка выходит вперёд (`0.461 с` против `0.595 с`).

---

## 5. Графики

1. Масштабирование Sugeno по $N$ и по числу правил $R$ (E1–E2):
   ![E1 и E2: масштабирование Sugeno](results/e1_e2_sugeno_scaling.png)
2. Полный `GridSearchCV` и `RandomizedSearchCV` (E3):
   ![E3: GridSearchCV и RandomizedSearchCV](results/e3_hyperparam_search.png)
3. Параллельный `GridSearchCV` в режимах `threading` и `loky` (E4):
   ![E4: влияние GIL](results/e4_parallel_gil.png)
4. Сравнение на треке Мамдани (E5):
   ![E5: Mamdani](results/e5_mamdani_comparison.png)

---

## 6. Инженерные выводы

1. **Против интерпретируемых Python-библиотек (`fuzzylab`, `simpful`, `scikit-fuzzy`) C++ ГА в `openfll` даёт ускорение на 1.5–2.5 порядка**:
   - **174×–599×** быстрее `fuzzylab` и `simpful` в Sugeno (E1–E3);
   - **51.8×–81.7×** быстрее `scikit-fuzzy` и **83.6×–90.8×** быстрее `fuzzylab` в Mamdani (E5).
   Практически весь `GridSearchCV` в `openfll` занимает ~2 с там, где `fuzzylab`/`simpful` требуют ~6–11 минут.
2. **Устранение Python-накладных расходов и освобождение GIL**:
   - Перенос цикла ГА внутрь C++ (`openfll_cpp_ga` vs `openfll_pyga_batch`) ускоряет обучение в **4.87×** при $N=50$ и в **1.96×** в `GridSearchCV` ($N=300$).
   - В многопоточном `GridSearchCV` (`joblib threading`, `n_jobs=8`) `openfll` ускоряется в **3.52×**, тогда как `numpy_vec` и `pyfuzzylite` деградируют из-за GIL.
3. **Главная точка роста для C++ ядра `fuzzy-logic-library`**:
   - При росте объёма данных ($N \ge 1000$ для Sugeno, $N = 500$ для Mamdani) и росте числа правил $R$ векторизованные `numpy_vec` и `pyfuzzylite 8.0.6` обгоняют `openfll_cpp_ga` (в `3.1–4.4×` при $N=5000$, `8.9×` при $R=49$ для `numpy_vec`).
   - Причина выявлена абляцией `openfll_pyga_batch`: на `N=5000` ~90% времени уходит на `GAOptimizer::evaluate_fitness` / `engine.calculate()`, который в текущей версии C++ ядра (`2151216`) прогоняет выборку **поэлементно** в цикле с виртуальными вызовами ФП и правил на каждую строку, тогда как `numpy_vec` и `pyfuzzylite 8.0.6` выполняют SIMD-векторизованные операции сразу над вектором длины `N`.
   - **Рекомендация**: реализация батчевой/SIMD-оценки и девиртуализация инференса внутри `GAOptimizer::evaluate_fitness` в C++ способна дополнительно ускорить `openfll` на больших $N$ и $R$ ещё примерно в **3–5×** и вернуть лидерство во всём диапазоне размеров выборок.

---

## 7. Воспроизведение результатов

Рекомендуется чистое виртуальное окружение (без `--system-site-packages`, чтобы в PATH не подмешалась другая установленная версия `openfll`):

```powershell
python -m venv $env:TEMP\openfll-ga-bench-py314
$py = Join-Path $env:TEMP "openfll-ga-bench-py314\Scripts\python.exe"
& $py -m pip install -r experiments\ga_benchmark\requirements.txt
& $py -m pip install --no-deps pyfuzzylite==8.0.6

$env:PYTHONPATH = ""
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"

# 1. Проверка эквивалентности и unit-тесты
& $py -m pytest tests\test_ga_benchmark_parity.py -v

# 2. Полный прогон серий E1-E5 и построение графиков
& $py -m experiments.ga_benchmark.run_benchmark --series E1 E2 E3 E4 E5
```
