"""Tests for kicraft.parts_library.loader — the 4-tier search."""
from __future__ import annotations

from pathlib import Path

import pytest

from kicraft.parts_library import (
    Tier,
    find_part,
    load_all_with_overrides,
    project_parts_dir,
    resolve_tier_dirs,
)
from kicraft.parts_library import loader

from .conftest import write_valid_part


def test_resolve_tier_dirs_order(isolated_home, clean_extras_env, tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    tiers = resolve_tier_dirs(project)
    # Project first, then vendored (curated repo content beats the home
    # fetch cache), then home.
    names = [t.value for t, _ in tiers]
    assert names[0] == "project"
    assert names[1] == "vendored"
    assert names[2] == "home"


def test_resolve_tier_dirs_includes_extras(isolated_home, monkeypatch, tmp_path):
    extra1 = tmp_path / "extra1"
    extra2 = tmp_path / "extra2"
    extra1.mkdir()
    extra2.mkdir()
    monkeypatch.setenv("KICRAFT_EXTRA_PARTS_DIRS", f"{extra1}:{extra2}")
    project = tmp_path / "p"
    project.mkdir()
    tiers = resolve_tier_dirs(project)
    paths = [str(p) for _, p in tiers]
    # Last two entries are the extras, in declared order.
    assert paths[-2:] == [str(extra1), str(extra2)]
    assert tiers[-2][0] == Tier.EXTRA
    assert tiers[-1][0] == Tier.EXTRA


def test_resolve_tier_dirs_without_project_root(isolated_home, clean_extras_env):
    tiers = resolve_tier_dirs(None)
    names = [t.value for t, _ in tiers]
    assert names[0] == "vendored"  # no project tier
    assert "project" not in names


def test_find_part_project_wins(isolated_home, clean_extras_env, tmp_path):
    """Same-named part in both project and home: project wins."""
    project = tmp_path / "project"
    write_valid_part(project_parts_dir(project), name="widget")
    write_valid_part(isolated_home / ".kicraft" / "parts", name="widget")

    found = find_part("widget", project)
    assert found is not None
    assert found.tier == Tier.PROJECT


def test_find_part_falls_through_to_home(isolated_home, clean_extras_env, tmp_path):
    """No project copy: home wins."""
    project = tmp_path / "project"
    write_valid_part(isolated_home / ".kicraft" / "parts", name="widget")
    found = find_part("widget", project)
    assert found is not None
    assert found.tier == Tier.HOME


def test_vendored_shadows_home(isolated_home, clean_extras_env,
                               mask_vendored_tier):
    """A home-tier copy never shadows a same-named vendored bundle: the home
    tier is the BOM stage's auto-fetch cache, and after a re-vendor (possibly
    at a different LCSC variant) the cached copy is stale, not an override."""
    write_valid_part(mask_vendored_tier, name="widget")
    write_valid_part(isolated_home / ".kicraft" / "parts", name="widget")
    found = find_part("widget", None)
    assert found is not None
    assert found.tier == Tier.VENDORED
    active, shadowed, _broken = load_all_with_overrides(None)
    assert [p.tier for p in active if p.manifest.name == "widget"] \
        == [Tier.VENDORED]
    assert [p.tier for p in shadowed if p.manifest.name == "widget"] \
        == [Tier.HOME]


def test_project_shadows_vendored(isolated_home, clean_extras_env,
                                  mask_vendored_tier, tmp_path):
    """The project tier stays the deliberate-override location."""
    project = tmp_path / "project"
    write_valid_part(mask_vendored_tier, name="widget")
    write_valid_part(project / ".kicraft" / "parts", name="widget")
    found = find_part("widget", project)
    assert found is not None
    assert found.tier == Tier.PROJECT


def test_find_part_returns_none_when_absent(isolated_home, clean_extras_env, tmp_path):
    found = find_part("never-installed-anywhere", tmp_path / "project")
    assert found is None


def test_load_all_separates_active_and_shadowed(
    isolated_home, clean_extras_env, tmp_path
):
    project = tmp_path / "project"
    write_valid_part(project_parts_dir(project), name="alpha")
    write_valid_part(isolated_home / ".kicraft" / "parts", name="alpha")  # shadowed
    write_valid_part(isolated_home / ".kicraft" / "parts", name="beta")  # home-only

    active, shadowed, broken = load_all_with_overrides(project)
    active_names = sorted(p.manifest.name for p in active)
    assert active_names == ["alpha", "beta"]
    # alpha appears at both project and home; the home copy is shadowed.
    active_alpha = next(p for p in active if p.manifest.name == "alpha")
    assert active_alpha.tier == Tier.PROJECT
    assert len(shadowed) == 1
    assert shadowed[0].manifest.name == "alpha"
    assert shadowed[0].tier == Tier.HOME
    assert broken == []


def test_broken_part_reported_not_raised(isolated_home, clean_extras_env, tmp_path):
    """Bad manifest must surface as a BrokenPart, not a crash."""
    project = tmp_path / "project"
    bad = project_parts_dir(project) / "broken"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("{ not valid json")
    active, _shadowed, broken = load_all_with_overrides(project)
    assert active == []
    assert len(broken) == 1
    assert broken[0].dir == bad
    assert "manifest" in broken[0].reason


def test_name_mismatch_directory_is_broken(
    isolated_home, clean_extras_env, tmp_path
):
    """A directory whose name doesn't match manifest.name fails validation."""
    project = tmp_path / "project"
    part_dir = write_valid_part(project_parts_dir(project), name="widget")
    # Rename the directory but leave the manifest's name field unchanged.
    renamed = part_dir.parent / "different-name"
    part_dir.rename(renamed)
    active, _shadowed, broken = load_all_with_overrides(project)
    assert active == []
    assert any("directory name" in b.reason for b in broken)


def test_edited_files_break_content_hash(isolated_home, clean_extras_env, tmp_path):
    project = tmp_path / "project"
    part_dir = write_valid_part(project_parts_dir(project), name="widget")
    # Edit the symbol file after the manifest was finalized.
    (part_dir / "widget.kicad_sym").write_text("(kicad_symbol_lib (version 999))")
    active, _shadowed, broken = load_all_with_overrides(project)
    assert active == []
    assert any("content_hash" in b.reason for b in broken)


def test_manifest_lookup_is_lazy_verified_and_scoped(
    isolated_home, clean_extras_env, mask_vendored_tier, tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project_part = write_valid_part(project_parts_dir(project), name="widget")
    vendored_part = write_valid_part(mask_vendored_tier, name="widget")
    write_valid_part(mask_vendored_tier, name="unreferenced")
    write_valid_part(isolated_home / ".kicraft" / "parts", name="widget")
    symbol = project_part / "widget.kicad_sym"
    original = symbol.read_bytes()
    symbol.write_bytes(original + b"\n")

    hashed = []
    compute = loader.compute_content_hash

    def record_hash(path):
        hashed.append(path)
        return compute(path)

    monkeypatch.setattr(loader, "compute_content_hash", record_hash)
    lookup = loader.PartManifestLookup(project)
    found = lookup.get("widget")
    assert found is not None
    assert lookup.get("widget") is found
    assert hashed == [project_part, vendored_part]

    assert lookup.get("added-later") is None
    added = write_valid_part(project_parts_dir(project), name="added-later")
    symbol.write_bytes(original)
    assert lookup.get("added-later") is not None
    assert lookup.get("widget") is found
    assert hashed == [project_part, vendored_part, added]

    reopened = loader.PartManifestLookup(project)
    assert reopened.get("widget") is not None
    assert reopened.get("added-later") is not None
    assert hashed == [project_part, vendored_part, added, project_part, added]


def test_direct_lookup_rejects_path_like_and_noncanonical_names(
    isolated_home, clean_extras_env, tmp_path, monkeypatch
):
    project = tmp_path / "project"
    parts_dir = project_parts_dir(project)
    write_valid_part(parts_dir, name="widget")
    outside = write_valid_part(parts_dir.parent, name="widget")

    def unexpected_load(*_args):
        pytest.fail("invalid names must not reach the bundle loader")

    monkeypatch.setattr(loader, "_load_one", unexpected_load)
    lookup = loader.PartManifestLookup(project)
    for name in (str(outside), "../widget", "./widget", "widget\n", "Widget"):
        assert find_part(name, project) is None
        assert lookup.get(name) is None
