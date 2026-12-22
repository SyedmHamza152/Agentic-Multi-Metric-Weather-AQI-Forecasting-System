"""SARIMAX and LSTM need statsmodels / torch. These tests run where those packages are installed and are
skipped (not faked) where they are not."""
import numpy as np
import pandas as pd
import pytest

from agentweather.config.settings import load_settings
from agentweather.models.data import complete_origins
from agentweather.models.io import create_model, load_model
from agentweather.models.splits import chronological_split
from dataclasses import replace
from phase3_helpers import synthetic_table


def _setup(metric="aqi", **kw):
    s = load_settings()
    cfg = replace(s.training, **kw)
    t = synthetic_table(500)
    sp = chronological_split(complete_origins(t, metric), 0.7, 0.15, 24)
    return cfg, t, sp


def test_sarimax_fit_predict_and_reload(tmp_path):
    pytest.importorskip("statsmodels")
    cfg, t, sp = _setup(sarimax_order=(1, 0, 0), sarimax_seasonal_order=(1, 0, 0, 24))
    m = create_model("sarimax", "aqi", cfg); info = m.fit(t, sp.train)
    pred = m.predict(t, sp.val[:3])
    assert pred.shape == (3, 24) and np.isfinite(pred).all()
    m.save(tmp_path / "s")
    assert np.allclose(load_model(tmp_path / "s").predict(t, sp.val[:3]), pred)


def test_sarimax_does_not_use_data_after_the_origin():
    pytest.importorskip("statsmodels")
    cfg, t, sp = _setup(sarimax_order=(1, 0, 0), sarimax_seasonal_order=(1, 0, 0, 24))
    m = create_model("sarimax", "aqi", cfg); m.fit(t, sp.train)
    origin = sp.val[5]
    a = m.predict(t, pd.DatetimeIndex([origin]))
    b_table = t.copy(); b_table.loc[b_table.index > origin, b_table.select_dtypes('number').columns] = np.nan
    assert np.allclose(a, m.predict(b_table, pd.DatetimeIndex([origin])))


def test_sarimax_is_not_applicable_to_binary_and_circular_targets():
    pytest.importorskip("statsmodels")
    from agentweather.models.base import ModelUnavailable
    cfg, _, _ = _setup()
    for metric in ("rain_probability", "wind_direction"):
        with pytest.raises(ModelUnavailable):
            create_model("sarimax", metric, cfg)


def test_lstm_trains_with_early_stopping_and_reloads(tmp_path):
    pytest.importorskip("torch")
    cfg, t, sp = _setup(lstm_epochs=30, lstm_patience=3, lstm_hidden=8, lstm_batch_size=64)
    m = create_model("lstm", "aqi", cfg); info = m.fit(t, sp.train)
    assert info["best_params"]["epochs_run"] <= 30 and info["n_es_rows"] >= 8
    pred = m.predict(t, sp.val[:4])
    assert pred.shape == (4, 24) and np.isfinite(pred).all()
    m.save(tmp_path / "l")
    assert np.allclose(load_model(tmp_path / "l").predict(t, sp.val[:4]), pred, atol=1e-5)


def test_lstm_scaler_uses_training_period_only():
    pytest.importorskip("torch")
    cfg, t, sp = _setup(lstm_epochs=3, lstm_hidden=4)
    a = create_model("lstm", "aqi", cfg); a.fit(t, sp.train)
    t2 = t.copy(); t2.loc[t2.index > sp.train.max(), t2.select_dtypes('number').columns] = 1e6        # wreck everything after the training period
    b = create_model("lstm", "aqi", cfg); b.fit(t2, sp.train)
    assert np.allclose(a.scaler["mean"], b.scaler["mean"]) and np.allclose(a.scaler["std"], b.scaler["std"])
