import numpy as np
import pytest

from hydraulic_diag.constants import COMPONENTS, LEVELS
from hydraulic_diag.fusion import FusionWeights, PrefixFusion


def output(prob):
    result = {}
    for component in COMPONENTS:
        labels = np.array(sorted(LEVELS[component]))
        matrix = np.zeros((2, len(labels)))
        matrix[:, :2] = [prob, 1 - prob]
        result[component] = {
            "classes": labels, "proba": matrix, "label": labels[matrix.argmax(axis=1)],
            "score": matrix.max(axis=1),
        }
    return result


def test_fusion_per_cycle_mask_and_history():
    fusion = PrefixFusion(FusionWeights(1, 2, 1))
    for budget, prob in [(10, 0.9), (30, 0.6), (60, 0.3)]:
        result = output(prob)
        fusion.update(budget, [7, 8], "replay", [False, True], result)
        np.testing.assert_allclose(result["cooler"]["proba"][:, 0], prob)
        np.testing.assert_allclose(result["valve"]["proba"][:, 0], (0.9 + prob) / 2)
        np.testing.assert_allclose(result["pump"]["proba"][:, 0], [prob, (1.8 + prob) / 3])
        expected = (0.9 + 0.6 + prob) / 3 if budget == 60 else prob
        np.testing.assert_allclose(result["accumulator"]["proba"][:, 0], [expected, (1.8 + prob) / 3])
        for part in result.values():
            np.testing.assert_allclose(part["proba"].sum(axis=1), 1)
            np.testing.assert_allclose(part["score"], part["proba"].max(axis=1))
            np.testing.assert_array_equal(part["label"], part["classes"][part["proba"].argmax(axis=1)])
    # A different cycle batch starts from its own probabilities.
    fusion.update(10, [3, 4], "original", False, output(0.2))
    new = output(0.4)
    fusion.update(30, [3, 4], "original", False, new)
    np.testing.assert_allclose(new["valve"]["proba"][:, 0], 0.3)


def test_fusion_rejects_misaligned_predictions():
    fusion = PrefixFusion(FusionWeights(1, 2, 1))
    fusion.update(10, [7, 8], "original", False, output(0.9))
    for budget, ids, condition, mask in [
        (60, [7, 8], "original", False),
        (30, [8, 7], "original", False),
        (30, [7, 8], "noise005", False),
        (30, [7, 8], "original", True),
    ]:
        with pytest.raises(ValueError):
            fusion.update(budget, ids, condition, mask, output(0.3))
