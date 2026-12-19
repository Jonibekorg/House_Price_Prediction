"""Run the whole notebook on synthetic data (slow: select with ``pytest -m slow``)."""

from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

from synthetic import write_dataset  # noqa: E402

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "house_price_prediction.ipynb"


@pytest.mark.slow
def test_notebook_runs_end_to_end(tmp_path, monkeypatch):
    data_dir = write_dataset(tmp_path / "data", n_rows=300)
    monkeypatch.setenv("HOUSE_PRICE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("HOUSE_PRICE_QUICK", "1")
    monkeypatch.setenv("MPLBACKEND", "Agg")

    nb = nbformat.read(NOTEBOOK, as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}
    )
    client.execute()

    errors = [
        out
        for cell in nb.cells
        if cell.cell_type == "code"
        for out in cell.get("outputs", [])
        if out.get("output_type") == "error"
    ]
    assert not errors
    assert (tmp_path / "outputs" / "submission.csv").is_file()
    assert (tmp_path / "outputs" / "final_model.joblib").is_file()
