from __future__ import annotations

from hydraulic_diag.constants import (
    EXPECTED_CYCLES,
    EXPECTED_GROUPS,
    EXPECTED_HEALTHY_CYCLES,
    EXPECTED_SPLIT_CYCLES,
    EXPECTED_SPLIT_SIZES,
    HEALTHY_COMBO,
    LEVELS,
)
from hydraulic_diag.data import build_manifest, read_profile


def test_split_counts_and_protocol():
    profile = read_profile()
    manifest, groups, summary = build_manifest(profile)
    assert len(manifest) == EXPECTED_CYCLES
    assert len(groups) == EXPECTED_GROUPS
    assert summary["healthy_cycles"] == EXPECTED_HEALTHY_CYCLES
    for split in ("train", "val", "test"):
        assert (manifest["split"] == split).sum() == EXPECTED_SPLIT_CYCLES[split]
        assert manifest.loc[manifest["split"] == split, "group_id"].nunique() == EXPECTED_SPLIT_SIZES[split]
        for component in ("cooler", "valve", "pump", "accumulator"):
            assert set(manifest.loc[manifest["split"] == split, component]) == set(LEVELS[component])
    healthy = tuple(HEALTHY_COMBO)
    healthy_mask = (
        (manifest["cooler"] == healthy[0])
        & (manifest["valve"] == healthy[1])
        & (manifest["pump"] == healthy[2])
        & (manifest["accumulator"] == healthy[3])
    )
    assert int(healthy_mask.sum()) == EXPECTED_HEALTHY_CYCLES
    assert set(manifest.loc[healthy_mask, "split"]) == {"test"}
    assert manifest["cycle_id"].tolist() == list(range(1, EXPECTED_CYCLES + 1))
    assert manifest["profile_row"].tolist() == manifest["cycle_id"].tolist()


def test_group_membership_is_pure():
    profile = read_profile()
    manifest, _groups, _summary = build_manifest(profile)
    for split in ("train", "val", "test"):
        subset = manifest.loc[manifest["split"] == split]
        other = manifest.loc[manifest["split"] != split]
        assert set(subset["group_id"]).isdisjoint(set(other["group_id"]))


def test_profile_has_expected_values():
    profile = read_profile()
    assert profile.shape == (2205, 5)
    assert set(profile["cooler"]) == {3, 20, 100}
    assert set(profile["valve"]) == {73, 80, 90, 100}
    assert set(profile["pump"]) == {0, 1, 2}
    assert set(profile["accumulator"]) == {90, 100, 115, 130}
    assert set(profile["stable"]) == {0, 1}
