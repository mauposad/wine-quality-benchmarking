import numpy as np

from winebench.data import QUALITY_LEVELS, load_combined
from winebench.features import FEATURES, deduplicate, design_matrix, duplicate_mask, original_split


def test_combined_matches_original_file(df):
    assert df.shape == (6497, 13)
    assert df["category"][0] == "white" and df["category"][-1] == "red"
    assert (df["category"] == "white").sum() == 4898
    assert sorted(df["quality"].unique().to_list()) == QUALITY_LEVELS
    # first row of the notebook's head()
    assert df.row(0)[:4] == (7.0, 0.27, 0.36, 20.7)


def test_design_matrix_columns(df):
    X, y = design_matrix(df)
    assert X.shape == (6497, len(FEATURES))
    assert set(np.unique(X[:, -2:])) == {0.0, 1.0}
    assert (X[:, -2] + X[:, -1] == 1).all()  # exactly one colour flag
    assert y.dtype.kind == "i"


def test_original_split_is_identical_to_notebook(df):
    X, y = design_matrix(df)
    X_tr, X_te, y_tr, y_te = original_split(X, y)
    assert len(y_tr) == 3248 and len(y_te) == 3249
    assert X_tr[0, :4].tolist() == [6.5, 0.39, 0.23, 5.4]
    assert y_te[:5].tolist() == [5, 4, 7, 7, 5]


def test_deduplicate_and_leak_mask(df):
    assert deduplicate(df).height == 5320
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([[3.0, 4.0], [5.0, 6.0]])
    assert duplicate_mask(a, b).tolist() == [True, False]


def test_checksum_rejects_tampered_file(tmp_path):
    import shutil

    import pytest

    from winebench.data import raw_path

    for colour in ("white", "red"):
        shutil.copy(raw_path("data/raw", colour), raw_path(tmp_path, colour))
    with open(raw_path(tmp_path, "red"), "a") as fh:
        fh.write("tampered\n")
    with pytest.raises(ValueError, match="checksum"):
        load_combined(tmp_path)
