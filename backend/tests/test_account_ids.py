from pathlib import Path

import polars as pl
import pytest

from backend.core.ids import make_account_id

VALIDATION = Path("data/processed/hi_small/modeling/splits/validation.parquet")


@pytest.mark.data
def test_sender_id_matches_preprocessing():
    if not VALIDATION.exists():
        pytest.skip("validation.parquet is not available")
    rows = pl.read_parquet(VALIDATION, n_rows=1000).to_dicts()
    for row in rows:
        assert row["sender_id"] == make_account_id(row["from_bank"], row["from_account"])
