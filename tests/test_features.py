from __future__ import annotations

import numpy as np
import pytest

from hydraulic_diag.constants import CHANNELS, SIGNAL_INFO
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.features import B0FeatureExtractor, B0Preprocessor


def test_prefix_lengths_and_feature_order():
    extractor = B0FeatureExtractor(10)
    assert len(extractor.raw_feature_names) == 14 * 6
    assert extractor.raw_feature_names[:6] == [
        "PS1_mean",
        "PS1_std",
        "PS1_min",
        "PS1_max",
        "PS1_rms",
        "PS1_trend",
    ]
    for channel in CHANNELS:
        expected = int(SIGNAL_INFO[channel]["fs"] * 10)
        assert expected > 0


def test_feature_values_match_manual_formula():
    manifest = load_manifest()
    signals = load_signals()
    idx = manifest.loc[manifest["split"] == "val", "cycle_id"].to_numpy()[:2] - 1
    for channel in ("PS1", "FS1", "TS4", "VS1"):
        raw = np.asarray(signals[channel])[idx, : int(SIGNAL_INFO[channel]["fs"] * 10)].astype(np.float64)
        extractor = B0FeatureExtractor(10)
        features = extractor.extract(signals, sample_indices=idx)
        sl = extractor.channel_slices[channel]
        t = np.arange(raw.shape[1]) / SIGNAL_INFO[channel]["fs"]
        tc = t - t.mean()
        for row in range(raw.shape[0]):
            x = raw[row]
            expected = np.array(
                [
                    x.mean(),
                    x.std(),
                    x.min(),
                    x.max(),
                    np.sqrt(np.mean(x * x)),
                    float((x - x.mean()) @ tc / (tc @ tc)),
                ]
            )
            np.testing.assert_allclose(features[row, sl], expected, rtol=1e-12, atol=1e-12)


def test_missing_channel_becomes_nan_features():
    manifest = load_manifest()
    signals = load_signals()
    idx = manifest.loc[manifest["split"] == "val", "cycle_id"].to_numpy()[:5] - 1
    extractor = B0FeatureExtractor(10)
    mask = np.zeros((5, len(CHANNELS)), dtype=bool)
    mask[:, CHANNELS.index("FS1")] = True
    features = extractor.extract(signals, sample_indices=idx, missing_mask=mask)
    sl = extractor.channel_slices["FS1"]
    assert np.isnan(features[:, sl]).all()
    assert np.isfinite(np.delete(features, np.arange(sl.start, sl.stop), axis=1)).all()


def test_preprocessor_imputation_and_missing_flags():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(40, 84))
    X_train[0, 0] = np.nan
    preprocessor = B0Preprocessor(budgets=60).fit(X_train)
    X_test = rng.normal(size=(3, 84))
    X_test[0, 0] = np.nan
    X_test[1, 1] = np.inf
    transformed = preprocessor.transform(X_test)
    assert transformed.shape == (3, 168)
    # first 84 columns standardized; last 84 are missing flags
    flags = transformed[:, 84:]
    assert flags[0, 0] == 1.0
    assert flags[1, 1] == 1.0
    assert flags.sum() == 2.0
    assert np.isfinite(transformed).all()
    # The imputed raw value equals the training-set median.
    expected = (preprocessor.train_median[0] - preprocessor.train_mean[0]) / preprocessor.train_scale[0]
    assert np.isclose(transformed[0, 0], expected)


def test_future_samples_do_not_affect_prefix_features():
    manifest = load_manifest()
    signals = load_signals()
    idx = manifest.loc[manifest["split"] == "val", "cycle_id"].to_numpy()[:3] - 1
    base = {channel: np.asarray(signals[channel])[idx].copy() for channel in CHANNELS}
    tampered = {channel: array.copy() for channel, array in base.items()}
    for channel in CHANNELS:
        n = int(SIGNAL_INFO[channel]["fs"] * 10)
        tampered[channel][:, n:] = -999.0
    extractor = B0FeatureExtractor(10)
    np.testing.assert_array_equal(
        extractor.extract(base), extractor.extract(tampered)
    )


@pytest.mark.parametrize(("segments", "means"), [(2, [2, 7]), (4, [1, 4, 6.5, 8.5])])
def test_segmented_prefix_and_missing_flags(segments, means):
    signals = {
        channel: np.arange(60 * SIGNAL_INFO[channel]["fs"])[None, :]
        for channel in CHANNELS
    }
    extractor = B0FeatureExtractor(10, segments=segments)
    features = extractor.extract(signals)
    np.testing.assert_array_equal(features[:, :84], B0FeatureExtractor(10).extract(signals))
    for index, mean in enumerate(means, start=1):
        assert features[0, extractor.raw_feature_names.index(f"TS4_mean_seg{index}")] == mean

    for channel, samples in signals.items():
        samples[:, 10 * SIGNAL_INFO[channel]["fs"]:] = -999
    np.testing.assert_array_equal(extractor.extract(signals), features)

    mask = np.array([channel == "TS4" for channel in CHANNELS])
    masked = extractor.extract(signals, missing_mask=mask)
    expected_missing = np.array([name.startswith("TS4_") for name in extractor.raw_feature_names])
    np.testing.assert_array_equal(np.isnan(masked[0]), expected_missing)
    prep = B0Preprocessor(budgets=10, segments=segments).fit(features)
    restored = B0Preprocessor.from_dict(prep.to_dict())
    np.testing.assert_array_equal(restored.transform(masked)[0, features.shape[1]:], expected_missing)
