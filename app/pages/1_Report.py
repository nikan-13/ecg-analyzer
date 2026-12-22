"""Interactive PTB-XL benchmark. Reads portable statistics, never patient records."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
st.set_page_config(
    page_title="Сравнение моделей · ECG Analyzer", page_icon="📊", layout="wide"
)
st.markdown(
    "<style>" + (ROOT / "app/style.css").read_text("utf8") + "</style>",
    unsafe_allow_html=True,
)
TEAL = "#2DD4BF"
BLUE = "#79ABFF"
COLORS = [
    TEAL,
    BLUE,
    "#F9BB68",
    "#E58CA7",
    "#AC91FF",
    "#89D576",
    "#FF8870",
    "#CEB994",
    "#64CFF7",
    "#B7BECE",
    "#F186F2",
    "#4FB095",
    "#CECD65",
    "#FFAA99",
]
LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]
DESC = {
    "NORM": "Норма",
    "MI": "Инфаркт миокарда",
    "STTC": "Изменения ST–T",
    "CD": "Нарушения проводимости",
    "HYP": "Гипертрофия",
}
NAMES = {
    "Logistic": "Логистическая регрессия",
    "Bayes": "Наивный Байес",
    "KNN": "k ближайших соседей",
    "Perceptron": "Перцептрон",
    "Tree": "Решающее дерево",
    "Forest": "Случайный лес",
    "Bagging": "Бэггинг",
    "Stacking": "Стекинг",
    "Gradient": "Градиентный бустинг",
    "MLP": "MLP",
    "CNN": "CNN · ResNet-1D",
}
EXPLAIN = {
    "Logistic": "Взвешенная сумма признаков преобразуется сигмоидой в оценку вероятности. Коэффициенты легко сравнить после стандартизации, но граница остаётся линейной.",
    "Bayes": "Для каждого класса оцениваются гауссовские распределения отдельных признаков. Корреляции между отведениями нарушают предположение об условной независимости.",
    "KNN": "Голосуют ближайшие записи в стандартизованном пространстве признаков. Сохранение обучающих примеров упрощает обучение, но замедляет прогноз.",
    "Perceptron": "Линейный пороговый классификатор корректирует веса при ошибках. Для графиков применена сигмоида к отступу. Результат не является калиброванной вероятностью.",
    "Tree": "Каждый узел сравнивает признак с порогом. Ограничения глубины и размера листа сдерживают переобучение.",
    "Forest": "Деревья строятся на случайных выборках с подмножеством признаков в узлах. Их ответы усредняются.",
    "Bagging": "Деревья обучаются на повторных выборках с возвращением. Усреднение уменьшает влияние нестабильных отдельных деревьев.",
    "Stacking": "Логистическая регрессия объединяет ответы дерева, наивного Байеса и логистической модели. Для метамодели получены прогнозы на трёх отложенных блоках.",
    "Gradient": "Каждое следующее дерево приближает отрицательный градиент функции потерь ансамбля. Слишком сложные деревья могут подстроиться под шум.",
    "XGBoost": "Регуляризованный бустинг использует производные первого и второго порядка при построении деревьев.",
    "LightGBM": "При росте дерева приоритет получает лист с лучшим уменьшением потерь. Число листьев контролирует сложность.",
    "CatBoost": "В этой конфигурации используются симметричные деревья. На одном уровне проверяется общее условие. Все входные признаки числовые.",
    "MLP": "63 входа → скрытый слой с ReLU и Dropout → 24 нейрона с ReLU → 5 выходов. Обучение через обратное распространение ошибки, Adam и BCEWithLogitsLoss.",
    "CNN": "Существующая остаточная свёрточная сеть обрабатывает 12 отведений по 1000 отсчётов. Использованы сохранённые веса проекта, повторно измерены прогнозы. Время исходного обучения неизвестно.",
}


@st.cache_data
def read(name, mtime):
    return json.loads((ROOT / "results/comparison" / f"{name}.json").read_text("utf8"))


def load(name):
    return read(name, (ROOT / "results/comparison" / f"{name}.json").stat().st_mtime_ns)


def name(m):
    return NAMES.get(m, m)


def chart(fig, title, height=355):
    fig.update_layout(
        title=dict(text=title, font_size=16),
        height=height,
        margin=dict(l=12, r=15, t=55, b=20),
        paper_bgcolor="#111B29",
        plot_bgcolor="#111B29",
        font_color="#DCE7F4",
        colorway=COLORS,
        legend=dict(orientation="h", y=-0.22),
        hovermode="closest",
    )
    fig.update_xaxes(gridcolor="#243445")
    fig.update_yaxes(gridcolor="#243445")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def heat(matrix, cols, rows, title, **kwargs):
    fig = px.imshow(
        np.array(matrix),
        x=cols,
        y=rows,
        text_auto=".3f" if kwargs.get("zmax") else True,
        aspect="auto",
        color_continuous_scale=["#172339", "#176779", "#2DD4BF"],
        **kwargs,
    )
    fig.update_layout(coloraxis_showscale=False)
    chart(fig, title, max(285, len(rows) * 34 + 105))


def metrics(item, index):
    tn, fp, fn, tp = item["grid"][index]
    div = lambda a, b: a / b if b else 0
    return {
        "ROC AUC": item["auc"],
        "PR AUC": item["pr_auc"],
        "F1": div(2 * tp, 2 * tp + fp + fn),
        "Recall": div(tp, tp + fn),
        "Precision": div(tp, tp + fp),
        "Specificity": div(tn, tn + fp),
        "Accuracy": div(tn + tp, tn + tp + fp + fn),
        "Error Rate": div(fp + fn, tn + tp + fp + fn),
        "FPR": div(fp, tn + fp),
        "FNR": div(fn, tp + fn),
        "NPV": div(tn, tn + fn),
    }


def table(label="Макро", idx=49):
    rows = {}
    for m, d in models.items():
        labels = LABELS if label == "Макро" else [label]
        rows[name(m)] = pd.DataFrame(
            [metrics(d["labels"][k], idx) for k in labels]
        ).mean()
    return pd.DataFrame(rows).T.sort_values("ROC AUC", ascending=False)


def show(df):
    st.dataframe(df.round(4), width="stretch", height=min(560, 40 + 36 * len(df)))


def lines(frame, title, y):
    chart(
        px.line(
            frame,
            x=frame.columns[0],
            y=list(frame.columns[1:]),
            labels={"value": y, "variable": ""},
            markers=True,
        ),
        title,
    )


models = load("models")
data = load("data")
names = [a["name"] for a in data["features"]]
base = table()
order = sorted(models, key=lambda m: models[m]["val"], reverse=True)
with st.sidebar:
    st.page_link("streamlit_app.py", label="Анализ ЭКГ", icon="🫀")
    st.caption("ИССЛЕДОВАНИЕ  /  PTB-XL")
    section = st.radio(
        "Раздел отчёта",
        [
            "Сравнение",
            "Разбор модели",
            "Обучение и проверка",
            "Данные и признаки",
            "Регрессия",
            "Кластеризация",
            "Выводы",
        ],
    )
    st.divider()
    st.markdown("[PTB-XL · PhysioNet](https://physionet.org/content/ptb-xl/1.0.1/)")
    st.caption(
        "Wagner et al., 2020 · CC BY 4.0. Учебное исследование. Не предназначено для постановки диагноза."
    )
st.caption("ECG ANALYZER    /    PTB-XL    /    ЭКСПЕРИМЕНТЫ")
st.title("Сравнительный отчёт")
st.write(
    "Распознавание пяти меток по 12 отведениям ЭКГ. У одной записи может быть несколько меток."
)
for col, (key, value) in zip(
    st.columns(4),
    [
        ("ЭКГ в наборе", "21 837"),
        ("На тесте", "2 203"),
        ("Моделей", len(models)),
        ("Лучший macro AUC", f"{base.iloc[0, 0]:.4f}"),
    ],
):
    col.metric(key, value)
st.caption(" · ".join(f"{k} — {v}" for k, v in DESC.items()))

if section == "Сравнение":
    st.subheader("Как различаются модели")
    st.write(
        "CNN использует полный сигнал. Остальные модели получают 63 характеристики. Сравнение отражает вклад и алгоритма, и представления данных."
    )
    a, b, c = st.columns([1, 1, 1.4])
    label = a.selectbox("Метка", ["Макро"] + LABELS)
    metric = b.selectbox("Показатель", base.columns)
    threshold = c.slider("Порог для таблицы", 1, 99, 50, format="%d%%")
    df = table(label, threshold - 1)
    ranking = df.sort_values(
        metric, ascending=metric not in ["FNR", "FPR", "Error Rate"]
    )
    fig = go.Figure(
        go.Bar(
            x=ranking[metric],
            y=ranking.index,
            orientation="h",
            text=ranking[metric].round(4),
            textposition="outside",
            marker_color=[
                TEAL if i == len(df) - 1 else "#4389BB" for i in range(len(df))
            ],
        )
    )
    fig.update_xaxes(range=[0, 1.13])
    chart(fig, f"{metric} · {label}", 485)
    st.caption(
        "Макро — среднее пяти отдельных оценок. ROC AUC и PR AUC не зависят от выбранного порога. При нулевом знаменателе пороговая метрика равна 0."
    )
    show(df)
    st.download_button(
        "Скачать таблицу CSV",
        df.to_csv(index_label="Модель").encode("utf-8-sig"),
        f"PTB-XL_{label}_{threshold}.csv",
        "text/csv",
    )
    heat(
        df.iloc[:, :6].values,
        df.columns[:6],
        df.index,
        "Профиль качества",
        zmin=0,
        zmax=1,
    )
    st.subheader("Кривые на тестовой выборке")
    tag = (
        st.selectbox("Метка для кривых", LABELS, index=1) if label == "Макро" else label
    )
    chosen = st.multiselect("Модели", order, default=order[:3], format_func=name)
    for col, (kind, title, xl, yl) in zip(
        st.columns(2),
        [
            ("roc", "ROC", "FPR", "Recall"),
            ("pr", "Precision–Recall", "Recall", "Precision"),
        ],
    ):
        with col:
            fig = go.Figure()
            for m in chosen:
                d = models[m]["labels"][tag]
                xx, yy = np.array(d[kind]).T
                score = d["auc" if kind == "roc" else "pr_auc"]
                fig.add_scatter(
                    x=xx, y=yy, mode="lines", name=f"{name(m)} · {score:.3f}"
                )
            if kind == "roc":
                fig.add_shape(
                    type="line",
                    x0=0,
                    x1=1,
                    y0=0,
                    y1=1,
                    line=dict(dash="dot", color="gray"),
                )
            else:
                fig.add_hline(
                    y=data["counts"][2][LABELS.index(tag)] / 2203, line_dash="dot"
                )
            fig.update_xaxes(title=xl, range=[0, 1])
            fig.update_yaxes(title=yl, range=[0, 1.02])
            chart(fig, title + " · " + tag, 430)
    st.caption(
        "Пунктир — случайное ранжирование. Площади вычислены по полным кривым методом трапеций, линии прорежены для отображения."
    )

elif section == "Разбор модели":
    a, b, c = st.columns(3)
    key = a.selectbox("Алгоритм", order, format_func=name)
    tag = b.selectbox("Метка", LABELS, index=1)
    threshold = c.slider("Порог", 1, 99, 50, format="%d%%")
    info = models[key]
    item = info["labels"][tag]
    st.subheader(name(key))
    st.write(EXPLAIN[key])
    st.caption("Выбранные настройки · " + str(info["params"]))
    show(
        pd.DataFrame(
            {t: metrics(v, threshold - 1) for t, v in info["labels"].items()}
        ).T
    )
    tn, fp, fn, tp = item["grid"][threshold - 1]
    a, b = st.columns(2)
    with a:
        heat(
            [[tn, fp], [fn, tp]],
            ["Прогноз −", "Прогноз +"],
            ["Факт −", "Факт +"],
            "Матрица ошибок · " + tag,
        )
        st.write(
            f"Пропущено {fn} из {tp + fn} положительных случаев. Ложных срабатываний — {fp}."
        )
    with b:
        curves = pd.DataFrame([metrics(item, i) for i in range(99)])[
            ["Recall", "Precision", "F1", "Specificity"]
        ]
        curves.insert(0, "Порог", np.arange(1, 100) / 100)
        lines(curves, "Влияние порога", "Значение")
    xx, yy = np.array(item["cal"]).T
    fig = go.Figure(go.Scatter(x=xx, y=yy, mode="lines+markers"))
    fig.add_shape(
        type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dot", color="gray")
    )
    fig.update_xaxes(title="Средняя оценка модели")
    fig.update_yaxes(title="Доля положительных случаев")
    chart(fig, "Калибровка · " + tag)
    st.caption(
        "Диагональ — идеальное соответствие. Порог на тесте нужен для демонстрации. Для применения его следует зафиксировать на валидации."
    )
    if "importance" in info:
        values = (
            pd.Series(info["importance"][LABELS.index(tag)], index=names)
            .nlargest(12)
            .sort_values()
        )
        chart(
            px.bar(
                x=values.values,
                y=values.index,
                orientation="h",
                labels={"x": "Доля", "y": ""},
            ),
            "Важность признаков · " + tag,
            420,
        )
        st.caption(
            "Нормированные абсолютные коэффициенты для логистической модели, встроенная важность для деревьев. Эти величины не доказывают причинность."
        )

elif section == "Обучение и проверка":
    st.subheader("Разбиение по пациентам")
    show(
        pd.DataFrame(
            {"Записи": data["sizes"], "Пациенты": data["patients"]},
            index=["Обучение · 1–8", "Валидация · 9", "Тест · 10"],
        )
    )
    st.write(
        "Каждый пациент входит только в одну часть. На обучении рассчитаны медианы и масштаб признаков. На блоке 9 выбрана конфигурация по среднему ROC AUC пяти меток. На блоке 10 рассчитаны итоговые метрики."
    )
    info = pd.DataFrame(
        [
            {
                "Модель": name(m),
                "Обучение AUC": d["train"],
                "Валидация AUC": d["val"],
                "Тест AUC": base.loc[name(m), "ROC AUC"],
                "Обучение, с": d["seconds"],
                "Прогноз 2203 ЭКГ, с": d["infer"],
            }
            for m, d in models.items()
        ]
    ).set_index("Модель")
    show(info)
    st.caption(
        "Время одного запуска на CPU без извлечения признаков. Для MLP показано время до выбранной эпохи. CNN загружена из контрольной точки. Прочерк означает отсутствие измерения."
    )
    for field in ["Обучение, с", "Прогноз 2203 ЭКГ, с"]:
        series = info[field].dropna().sort_values()
        chart(
            px.bar(x=series.index, y=series.values, labels={"x": "", "y": "Секунды"}),
            field,
            390,
        )
    st.subheader("Две конфигурации для каждого нового алгоритма")
    trials = pd.DataFrame(
        {
            name(m): [v["auc"] for v in d["trials"]]
            for m, d in models.items()
            if d["trials"]
        },
        index=["Первая", "Вторая"],
    ).T
    chart(
        px.bar(
            trials,
            barmode="group",
            labels={"value": "Macro ROC AUC", "variable": "", "index": ""},
        ),
        "Сравнение на валидации",
        420,
    )
    with st.expander("Параметры всех запусков"):
        show(
            pd.DataFrame(
                [
                    {"Модель": name(m), "Настройки": str(t["params"]), "AUC": t["auc"]}
                    for m, d in models.items()
                    for t in d["trials"]
                ]
            )
        )
    hist = pd.DataFrame(load("history"), columns=["Обучение", "Валидация", "AUC"])
    hist.insert(0, "Эпоха", np.arange(1, len(hist) + 1))
    lines(hist.drop(columns="AUC"), "MLP · функция потерь", "BCE")
    lines(hist[["Эпоха", "AUC"]], "MLP · валидация", "ROC AUC")
    st.caption(
        f"MLP · 63 → {models['MLP']['params']['width']} → 24 → 5. Выбрана эпоха с максимальным ROC AUC на валидации."
    )
    st.image(
        str(ROOT / "results/training_curves.png"),
        caption="CNN · исходные кривые обучения из проекта",
    )
    st.subheader("Устойчивость классификаторов · MI")
    scores = load("stability")
    chart(
        px.box(
            pd.DataFrame({name(k): v for k, v in scores.items()}),
            points="all",
            labels={"variable": "", "value": "ROC AUC"},
        ),
        "Три стратифицированных блока",
        410,
    )
    s = pd.DataFrame({name(k): v for k, v in scores.items()}).T
    show(
        pd.DataFrame(
            {"Среднее": s.mean(axis=1), "Стандартное отклонение": s.std(axis=1)}
        ).sort_values("Среднее", ascending=False)
    )
    st.caption(
        "Дополнительный эксперимент на 4000 разных пациентах из обучения, по одной ЭКГ. Только метка MI. Разброс по трём блокам нельзя считать доверительным интервалом."
    )
    cv = load("cv")
    lines(
        pd.DataFrame(
            {
                "Размер обучения": cv["sizes"],
                "Обучение": cv["train"],
                "Проверка": cv["val"],
            }
        ),
        "Логистическая регрессия · MI",
        "ROC AUC",
    )
    st.write(
        "GridSearchCV и RandomizedSearchCV подбирают C на трёх стратифицированных блоках с группировкой по пациентам. Это отдельный эксперимент внутри обучающей части."
    )
    show(pd.DataFrame(cv["search"], index=["По сетке", "Случайный поиск"]))
    st.write(
        "Проверка наивного Байеса для MI на подвыборках разных размеров, по одному наблюдению на пациента."
    )
    show(
        pd.DataFrame(
            cv["examples"],
            index=["K-Fold · 5 блоков", "Leave-one-out"],
            columns=["Пациенты", "Accuracy"],
        )
    )

    st.subheader("Проверка по времени · MI")
    st.write(
        "Первая запись каждого пациента упорядочена по дате из обезличенной базы. Логистическая регрессия обучается на растущем окне, проверяется на следующем отрезке. Это демонстрация TimeSeriesSplit, не оценка будущего риска."
    )
    show(
        pd.DataFrame(
            load("structure")["timeline"], columns=["Обучение", "Проверка", "ROC AUC"]
        )
    )

elif section == "Данные и признаки":
    st.subheader("Состав PTB-XL")
    st.write(
        f"У {data['multi']} ЭКГ несколько меток, у {data['none']} нет ни одной из пяти. В соответствии с исходным кодом проекта последние оставлены с нулевым вектором. Отсутствие метки не подтверждает здоровье."
    )
    counts = pd.DataFrame(
        data["counts"], columns=LABELS, index=["Обучение", "Валидация", "Тест"]
    )
    chart(
        px.bar(
            counts.T,
            barmode="group",
            labels={"value": "Число записей", "index": "", "variable": ""},
        ),
        "Частота меток",
    )
    st.write(
        "Каждое отведение фильтруется и нормируется отдельно. Для него рассчитаны размах, стандартное отклонение первых разностей, асимметрия и две доли спектральной мощности. Ещё три признака — оценки ЧСС, среднего RR и разброса RR по пикам энергии изменения сигнала. Это приближённые оценки за 10 секунд."
    )
    j = st.selectbox(
        "Признак · обучение", range(len(names)), format_func=lambda i: names[i]
    )
    f = data["features"][j]
    bins = np.array(f["edges"])
    a, b = st.columns(2)
    with a:
        chart(
            px.bar(
                x=(bins[1:] + bins[:-1]) / 2,
                y=f["counts"],
                labels={"x": f["name"], "y": "ЭКГ"},
            ),
            "Распределение",
        )
    with b:
        lo, q1, med, q3, hi = f["quantiles"]
        chart(
            go.Figure(
                go.Box(
                    q1=[q1],
                    median=[med],
                    q3=[q3],
                    lowerfence=[lo],
                    upperfence=[hi],
                    name=f["name"],
                )
            ),
            "Размах от минимума до максимума",
        )
    st.caption(f"Медиана {med:.3f} · пропусков до заполнения {f['missing']}")
    missing = [v for v in data["features"] if v["missing"]]
    if missing:
        chart(
            px.bar(
                x=[v["name"] for v in missing],
                y=[v["missing"] for v in missing],
                labels={"x": "", "y": "Пропуски"},
            ),
            "Пропуски на обучении",
        )
    ix = st.multiselect(
        "Признаки для корреляции", names, default=names[:8], max_selections=14
    )
    if ix:
        heat(
            pd.DataFrame(data["corr"], index=names, columns=names).loc[ix, ix],
            ix,
            ix,
            "Корреляция Пирсона",
            zmin=-1,
            zmax=1,
        )
    joint = np.array(data["joint"])
    heat(joint, LABELS, LABELS, "Совместные метки · число ЭКГ")
    st.caption(
        "Ассоциативные правила. На диагонали — частоты меток. Сопутствие не означает причинную связь."
    )
    rules = []
    for i, k in enumerate(LABELS):
        for j, t in enumerate(LABELS):
            if i != j:
                confidence = joint[i, j] / joint[i, i]
                rules.append(
                    [
                        k + " → " + t,
                        joint[i, j] / data["sizes"][0],
                        confidence,
                        confidence * data["sizes"][0] / joint[j, j],
                    ]
                )
    show(
        pd.DataFrame(
            rules, columns=["Правило", "Поддержка", "Уверенность", "Лифт"]
        ).sort_values("Лифт", ascending=False)
    )

elif section == "Регрессия":
    st.subheader("Можно ли оценить возраст по ЭКГ?")
    st.write(
        "Прогнозируем возраст по ЧСС, SDRR, размаху, SD наклона и долям мощности 1–5 и 5–15 Гц в отведении I. Пропущенный возраст исключён. Линейная модель минимизирует сумму квадратов остатков, полином добавляет квадраты и попарные произведения."
    )
    rows = load("regression")
    show(
        pd.DataFrame(
            [{k: v for k, v in r.items() if k != "points"} for r in rows],
            index=["Линейная", "Полином второй степени"],
        )
    )
    st.caption(
        "MAE и RMSE указаны в годах. R² измерен на тесте. F и p относятся к обучению и приведены как иллюстрация классического F-теста. Повторные записи пациентов нарушают предпосылку независимости. Очень малые p могут округляться до нуля."
    )
    for col, d in zip(st.columns(2), rows):
        with col:
            a, b = np.array(d["points"]).T
            fig = px.scatter(
                x=a, y=b, opacity=0.55, labels={"x": "Возраст в данных", "y": "Прогноз"}
            )
            fig.add_shape(
                type="line",
                x0=0,
                x1=95,
                y0=0,
                y1=95,
                line=dict(dash="dot", color="gray"),
            )
            chart(fig, "Степень " + str(d["degree"]) + " · 400 примеров")
            chart(
                px.histogram(
                    x=a - b, nbins=25, labels={"x": "Возраст минус прогноз, лет"}
                ),
                "Остатки на тех же примерах",
            )
    st.write(
        f"Полином объясняет {rows[1]['r2']:.1%} дисперсии возраста против {rows[0]['r2']:.1%} у линейной модели. Оба прогноза слабы. Вывод относится только к выбранным шести признакам."
    )

elif section == "Кластеризация":
    st.subheader("Структура записей без участия меток")
    d = load("clusters")
    st.write(
        f"По одной ЭКГ для 1500 случайных пациентов из обучения. После стандартизации первые {d['components']} главных компонент сохраняют не менее 90% дисперсии. В этом пространстве сравниваются три алгоритма."
    )
    lines(
        pd.DataFrame(
            {"Компоненты": np.arange(1, len(d["cum"]) + 1), "Суммарная доля": d["cum"]}
        ),
        "PCA · объяснённая дисперсия",
        "Доля",
    )
    elbow = pd.DataFrame(d["elbow"], columns=["k", "Инерция", "Силуэт"])
    for col, v in zip(st.columns(2), ["Инерция", "Силуэт"]):
        with col:
            lines(elbow[["k", v]], "K-Means · " + v, v)
    st.write(
        f"Выбрано k = {d['k']} по максимальному силуэту K-Means среди k от 2 до 8. Для сопоставимости это число групп задано всем алгоритмам."
    )
    show(
        pd.DataFrame(
            {
                key: {"Силуэт": v["silhouette"], "Жаккар": v["jaccard"]}
                for key, v in d["stats"].items()
            }
        ).T
    )
    st.caption(
        "Индекс Жаккара сравнивает пары, объединённые алгоритмом и бинарной разметкой NORM. Он не измеряет точность диагноза."
    )
    method = st.radio("Метод", ["K-Means", "Ward", "GMM"], horizontal=True)
    st.write(
        {
            "K-Means": "Каждая запись относится к ближайшему центру.",
            "Ward": "Иерархическое объединение с минимальным ростом внутригрупповой суммы квадратов.",
            "GMM": "Гауссовская смесь даёт вероятности принадлежности. Цвет показывает наиболее вероятную группу.",
        }[method]
    )
    xx, yy = np.array(d["xy"]).T
    chart(
        px.scatter(
            x=xx,
            y=yy,
            color=[f"Группа {i + 1}" for i in d["labels"][method]],
            opacity=0.6,
            labels={"x": "PC1", "y": "PC2", "color": ""},
        ),
        "Первые две компоненты · " + method,
        440,
    )
    if method == "Ward":
        tree = go.Figure()
        for xcoord, ycoord in load("structure")["branches"]:
            tree.add_scatter(
                x=xcoord, y=ycoord, mode="lines", line_color=TEAL, showlegend=False
            )
        tree.update_xaxes(visible=False)
        tree.update_yaxes(title="Расстояние объединения")
        chart(tree, "Дендрограмма Ward · последние 14 ветвей")
    if method == "GMM":
        chart(
            px.histogram(
                x=d["confidence"], nbins=25, labels={"x": "Максимальная вероятность"}
            ),
            "Уверенность распределения по группам",
        )
    profiles = d["stats"][method]["profiles"]
    heat(
        [p["rates"] for p in profiles],
        LABELS,
        [f"Группа {j + 1} · {p['n']} ЭКГ" for j, p in enumerate(profiles)],
        "Доля меток внутри групп",
        zmin=0,
        zmax=1,
    )
    st.caption(
        "Группы получены без использования диагнозов. Номера кластеров произвольны и могут меняться между методами."
    )

else:
    st.subheader("Что показал тест")
    tabular = base.drop(index=name("CNN"))
    ens = tabular.loc[
        [
            name(m)
            for m in (
                "Forest",
                "Bagging",
                "Stacking",
                "Gradient",
                "XGBoost",
                "LightGBM",
                "CatBoost",
            )
        ]
    ].sort_values("ROC AUC", ascending=False)
    st.write(
        f"**Лидер по macro ROC AUC — {base.index[0]} ({base.iloc[0, 0]:.4f}).** "
        f"На 63 признаках лучший результат у модели {tabular.index[0]} ({tabular.iloc[0, 0]:.4f}). "
        f"Среди ансамблей лидирует {ens.index[0]} ({ens.iloc[0, 0]:.4f})."
    )
    heat(
        [[models[m]["labels"][k]["auc"] for k in LABELS] for m in order],
        LABELS,
        [name(m) for m in order],
        "ROC AUC по каждой метке",
        zmax=1,
        zmin=0.5,
    )
    fast = min(models, key=lambda m: models[m]["infer"])
    stable = min(load("stability"), key=lambda m: np.std(load("stability")[m]))
    st.write(
        f"**Скорость и устойчивость.** Самый быстрый прогноз в этом запуске — {name(fast)}. Наименьший разброс AUC для MI по трём блокам у модели «{name(stable)}». Малый разброс сам по себе не означает высокий AUC."
    )
    st.write(
        "**Интерпретация.** Для объяснения отдельных порогов удобно решающее дерево. Для анализа линейных вкладов можно посмотреть коэффициенты логистической регрессии. На графиках важности коррелирующие признаки могут делить вклад между собой."
    )
    st.write(
        "**Ограничения.** Числа описывают распознавание меток PTB-XL в одной базе. Это не прогноз будущего заболевания. Нужна внешняя проверка на другой популяции. Время вычислений зависит от оборудования, а записи одного пациента могут быть статистически зависимыми."
    )
    st.markdown(
        "[Исходный код и воспроизведение экспериментов](https://github.com/nikan-13/ecg-analyzer)"
    )
