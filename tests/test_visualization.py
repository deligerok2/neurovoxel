"""Test the saved-map visualization component."""

from pathlib import Path
from unittest.mock import MagicMock, call

import pytest

import neurovoxel.components.visualization as mod


@pytest.mark.parametrize("template", [Path("/data/template.nii.gz"), None])
def test_render_visualization_from_saved_maps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    template: Path | None,
) -> None:
    """Render previews using maps on disk instead of OLS arrays in state."""
    statistical_maps = {
        variable: [
            f"{variable}/contrast-{variable}_stat-t_map.nii.gz",
            f"{variable}/contrast-{variable}_stat-beta_map.nii.gz",
            f"{variable}/contrast-{variable}_stat-logpmaxt_map.nii.gz",
        ]
        for variable in ("age", "sex")
    }
    output_dir = tmp_path / "Main_OLS_Results"
    for map_paths in statistical_maps.values():
        for map_path in map_paths:
            path = output_dir / map_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    fake_st = MagicMock()
    fake_st.columns.return_value = (MagicMock(), MagicMock())
    views = [MagicMock(), MagicMock()]
    views[0].get_standalone.return_value = "<html>age</html>"
    views[1].get_standalone.return_value = "<html>sex</html>"
    figures = [object(), object()]
    view_img = MagicMock(side_effect=views)
    nib_load = MagicMock(return_value=object())
    overlay = MagicMock(side_effect=figures)

    monkeypatch.setattr(mod, "st", fake_st)
    monkeypatch.setattr(mod, "view_img", view_img)
    monkeypatch.setattr(mod, "nib_load", nib_load)
    monkeypatch.setattr(mod, "dual_coded_viz", overlay)

    mod.render_visualization(statistical_maps, output_dir, template)

    expected_t_maps = [
        output_dir / paths[0] for paths in statistical_maps.values()
    ]
    assert view_img.call_args_list == [
        call(
            str(t_map),
            black_bg=True,
            bg_img=template,
            opacity=0.5,
            title=f"t-stat for {variable}",
        )
        for variable, t_map in zip(
            statistical_maps, expected_t_maps, strict=True
        )
    ]

    assert fake_st.iframe.call_args_list == [
        call(
            f"<html>{variable}</html>",
            width=650,
            height=250,
            alt=f"Interactive t-statistic map for {variable}",
        )
        for variable in statistical_maps
    ]

    if template is None:
        nib_load.assert_not_called()
        overlay.assert_not_called()
        assert fake_st.info.call_count == len(statistical_maps)
    else:
        assert nib_load.call_args_list == [
            call(str(template)),
            *[
                call(str(output_dir / map_path))
                for paths in statistical_maps.values()
                for map_path in paths[1:]
            ],
        ]
        assert overlay.call_count == len(statistical_maps)
        assert fake_st.pyplot.call_args_list == [
            call(figure, width=1300) for figure in figures
        ]


def test_render_visualization_without_maps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Skip visualization when no statistical maps are available."""
    fake_st = MagicMock()
    view_img = MagicMock()
    overlay = MagicMock()

    monkeypatch.setattr(mod, "st", fake_st)
    monkeypatch.setattr(mod, "view_img", view_img)
    monkeypatch.setattr(mod, "dual_coded_viz", overlay)

    mod.render_visualization({}, tmp_path, None)

    fake_st.columns.assert_not_called()
    view_img.assert_not_called()
    overlay.assert_not_called()
