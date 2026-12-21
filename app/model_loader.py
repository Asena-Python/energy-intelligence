"""
Energy Intelligence
Forecasting Model Loading Module
"""

import streamlit as st

from src.forecasting import EnergyForecaster


# ============================================================
# FORECASTING MODEL LOADER
# ============================================================

@st.cache_resource(show_spinner="Loading forecasting model...")
def load_forecasting_model():

    return EnergyForecaster()


# ============================================================
# MODEL INFORMATION
# ============================================================

def get_forecasting_model_info():

    model = load_forecasting_model()

    return model.get_model_info()