
"""ECG Analyzer — приложение для анализа электрокардиограмм."""

from __future__ import annotations

import sys
import json
from pathlib import Path
from html import escape

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.predict import load_model, load_signal_from_csv, predict_signal
from src.preprocessing import load_config, PROJECT_ROOT


# ==================== НАСТРОЙКИ ====================

st.set_page_config(
    page_title="ECG Analyzer",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = Path(__file__).parent / "style.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )

config = load_config()

CLASS_NAMES = config["model"]["class_names"]
CLASS_LABELS_RU = config["model"]["class_labels_ru"]
LEAD_NAMES = config["signal"]["lead_names"]
THRESHOLD = config["predict"]["threshold"]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


# ==================== МОДЕЛЬ ====================

@st.cache_resource
def get_model():
    return load_model(config=config)


# ==================== ГРАФИКИ ====================

def plot_ecg(
    signal: np.ndarray,
    lead_names: list[str],
) -> plt.Figure:

    fig, axes = plt.subplots(4, 3, figsize=(14, 8))
    fig.patch.set_facecolor("#0D1117")
    axes = axes.flatten()

    for i, (lead, ax) in enumerate(zip(lead_names, axes)):
        ax.set_facecolor("#161F2B")

        ax.plot(
            signal[i],
            linewidth=1.0,
            color="#2DD4BF",
        )

        ax.set_title(
            lead,
            fontsize=12,
            color="#F1F5F9",
            fontweight="bold",
        )

        ax.grid(
            True,
            color="#334155",
            linewidth=0.5,
            alpha=0.5,
        )

        ax.tick_params(
            labelbottom=False,
            labelleft=False,
            length=0,
        )

        for spine in ax.spines.values():
            spine.set_color("#263747")

    fig.tight_layout(pad=1.8)
    return fig


# ==================== РЕЗУЛЬТАТЫ ====================

def show_results(probs: dict, threshold: float) -> None:

    sorted_probs = sorted(
        probs.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    positive_classes = [
        name for name, prob in sorted_probs
        if name != "NORM" and prob >= threshold
    ]

    norm_prob = float(probs.get("NORM", 0.0))

    st.markdown("## Результаты анализа")
    st.caption("Выходные оценки нейронной сети")

    if positive_classes:
        labels = ", ".join(
            CLASS_LABELS_RU[name]
            for name in positive_classes
        )

        st.warning(
            f"Порог классификации превышен: {labels}. "
            "Результат требует профессиональной интерпретации."
        )

    elif norm_prob >= threshold:
        st.info(
            "Модель выделила класс NORM. "
            "Это не исключает наличие заболевания."
        )

    else:
        st.info(
            "Ни один класс не достиг установленного порога."
        )

    col1, col2, col3 = st.columns(3)

    col1.metric("Оценка NORM", f"{norm_prob:.1%}")
    col2.metric("Порог модели", f"{threshold:.0%}")
    col3.metric(
        "Других классов выше порога",
        len(positive_classes),
    )

    st.markdown("### Оценки по классам")

    for name, prob in sorted_probs:

        prob = max(0.0, min(1.0, float(prob)))
        label = escape(str(CLASS_LABELS_RU[name]))
        safe_name = escape(str(name))

        color = (
            "#2DD4BF" if name == "NORM"
            else "#F59E0B" if prob >= threshold
            else "#64748B"
        )

        status = (
            "Выше порога" if prob >= threshold
            else "Ниже порога"
        )

        st.markdown(
            f'<div class="result-card">'
            f'<div class="result-header">'
            f'<div>'
            f'<span class="class-code">{safe_name}</span>'
            f'<span class="class-label">{label}</span>'
            f'</div>'
            f'<span class="result-value" style="color:{color}">'
            f'{prob:.1%}'
            f'</span>'
            f'</div>'
            f'<div class="probability-track">'
            f'<div class="probability-fill" '
            f'style="width:{prob * 100}%;background:{color};">'
            f'</div>'
            f'<div class="threshold-marker" '
            f'style="left:{threshold * 100}%;">'
            f'</div>'
            f'</div>'
            f'<div class="result-status">{status}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


    st.caption(
        "Вертикальная отметка на шкалах — порог классификации. "
        "Оценки классов независимы и не обязаны "
        "в сумме составлять 100%."
    )


# ==================== ШАПКА ====================

st.markdown("""
<div class="hero">
    <div class="hero-logo">
        <svg width="48" height="48" viewBox="0 0 64 64"
             fill="none">
            <path d="M5 32 H18 L25 12 L34 51 L42 23 L48 32 H59"
                  stroke="#2DD4BF"
                  stroke-width="3.5"
                  stroke-linecap="round"
                  stroke-linejoin="round"/>
        </svg>
    </div>
    <div>
        <div class="hero-eyebrow">
            NEURAL NETWORK / PTB-XL
        </div>
        <div class="hero-title">ECG Analyzer</div>
        <div class="hero-subtitle">
            Интеллектуальный анализ электрокардиограмм
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.page_link('pages/1_Report.py', label='Сравнительный отчёт · 14 моделей на PTB-XL', icon='📊')

col1, col2, col3 = st.columns(3)

col1.metric("Отведений ЭКГ", len(LEAD_NAMES))
col2.metric("Классов модели", len(CLASS_NAMES))
col3.metric("Ожидаемая частота", "100 Гц")

st.markdown("""
<div class="research-notice">
    <strong>Исследовательская версия</strong><br>
    Результаты не предназначены для медицинской
    диагностики и не заменяют консультацию врача.
</div>
""", unsafe_allow_html=True)


# ==================== БОКОВАЯ ПАНЕЛЬ ====================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <span style="color:#2DD4BF;">ECG</span> ANALYZER
        <div class="sidebar-subtitle">
            RESEARCH PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Настройки")

    threshold = st.slider(
        "Порог классификации",
        min_value=0.1,
        max_value=0.9,
        value=THRESHOLD,
        step=0.05,
        help="Порог для выделения классов модели. "
             "Не является клиническим порогом диагностики.",
    )

    st.divider()
    st.markdown("### О модели")

    model_card_path = PROJECT_ROOT / "models" / "model_card.json"

    if model_card_path.exists():

        with open(model_card_path, encoding="utf-8") as f:
            card = json.load(f)

        st.caption("Архитектура")
        st.markdown(
            f"**{card.get('architecture', '—')}**"
        )

        st.caption("Количество параметров")
        st.markdown(
            f"**{card.get('num_parameters', 0):,}**"
        )

        st.metric(
            "Validation AUC",
            card.get("val_auc", "—"),
        )

    st.divider()
    st.markdown("### Демо-записи")

    demo_files = (
        sorted(SAMPLES_DIR.glob("demo_*.csv"))
        if SAMPLES_DIR.exists()
        else []
    )

    demo_choice = st.selectbox(
        "Выберите пример ЭКГ",
        ["—"] + [f.name for f in demo_files],
    )

    st.caption(
        "Используйте демонстрационные записи "
        "для знакомства с приложением."
    )


# ==================== ЗАГРУЗКА ====================

st.markdown("## Загрузка данных")
st.caption(
    "Загрузите CSV-файл или выберите "
    "демонстрационную запись в боковой панели."
)

uploaded_file = st.file_uploader(
    "CSV · 12 отведений · 100 Гц",
    type=["csv"],
)

signal = None
source_name = None

if uploaded_file is not None:

    try:
        signal = load_signal_from_csv(uploaded_file)
        source_name = uploaded_file.name

    except Exception as e:
        st.error(f"Ошибка чтения файла: {e}")

elif demo_choice != "—":

    try:
        signal = load_signal_from_csv(
            SAMPLES_DIR / demo_choice
        )
        source_name = demo_choice

    except Exception as e:
        st.error(f"Ошибка чтения демо-файла: {e}")


# ==================== АНАЛИЗ ====================

if signal is not None:

    st.markdown("## Электрокардиограмма")

    st.caption(f"Источник: {source_name}")

    col1, col2 = st.columns(2)

    col1.metric("Отведений", signal.shape[0])
    col2.metric("Отсчётов на отведение", signal.shape[1])

    fig = plot_ecg(signal, LEAD_NAMES)

    st.pyplot(fig)
    plt.close(fig)

    if st.button(
        "Анализировать ЭКГ",
        type="primary",
        use_container_width=True,
    ):

        try:
            with st.spinner(
                "Нейронная сеть обрабатывает сигнал..."
            ):
                model = get_model()
                probs = predict_signal(signal, model, config)

            st.divider()
            show_results(probs, threshold)

        except Exception as e:
            st.error(f"Ошибка анализа: {e}")

else:

    st.markdown("""
    <div class="empty-state">
        <svg width="180" height="65" viewBox="0 0 180 65"
             fill="none">
            <path d="M0 33 H45 L56 24 L65 33 H76
                     L85 50 L96 5 L106 55 L117 33 H130
                     Q140 12 150 33 H180"
                  stroke="#2DD4BF"
                  stroke-width="2.5"
                  stroke-linecap="round"
                  stroke-linejoin="round"/>
        </svg>
        <h3>Ожидание данных</h3>
        <p>Загрузите файл ЭКГ, чтобы начать анализ</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Требования к формату файла"):

        st.markdown("""
        CSV-файл с **12 столбцами** и **1000 строками**
        (10 секунд при 100 Гц).

        | I | II | III | aVR | aVL | aVF | V1–V6 |
        |---|---|---|---|---|---|---|
        | -0.021 | 0.043 | 0.064 | -0.032 | ... | ... | ... |
        """)


# ==================== ПОДВАЛ ====================

st.divider()

st.markdown("""
<div class="app-footer">
    <strong>ECG Analyzer</strong> · Research Project<br>
    PTB-XL · Deep Learning · 12-lead ECG<br>
    Не является медицинским изделием.
</div>
""", unsafe_allow_html=True)
