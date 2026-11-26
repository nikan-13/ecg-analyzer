"""ECG Analyzer — приложение для анализа электрокардиограмм.

Запуск:
    .venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Добавляем корень проекта в путь поиска модулей (для Streamlit Cloud)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.predict import load_model, load_signal_from_csv, predict_signal
from src.preprocessing import load_config, preprocess, PROJECT_ROOT
