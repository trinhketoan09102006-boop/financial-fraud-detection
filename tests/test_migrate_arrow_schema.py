import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from src.data.generate_mock import generate_mock
from src.data.migrate_arrow_schema import migrate


def test_migration_safe_preserves_values_and_does_not_overwrite(tmp_path):
    data, manifest = generate_mock(tmp_path / 'mock', rows_per_split=10, seed=1)
    src = tmp_path / 'source'; src.mkdir()
    for name in ('train', 'validation', 'test'):
        # Deliberately generate older Arrow large-string representation.
        table = pa.Table.from_pandas(data, preserve_index=False)
        for i, field in enumerate(table.schema):
            if pa.types.is_string(field.type):
                table = table.set_column(i, field.name, table.column(i).cast(pa.large_string()))
        pq.write_table(table, src / f'{name}.parquet')
    pq.write_table(pa.table({'trans_num': pa.array(manifest.trans_num.tolist(), type=pa.large_string()), 'split': pa.array(manifest.split.tolist(), type=pa.large_string())}), src / 'split_manifest.parquet')
    audit = migrate(src)
    assert audit['split_manifest.parquet']['converted'] == ['trans_num', 'split']
    result = migrate(src, tmp_path / 'out')
    for name, info in result.items():
        assert info['exact_all_columns'] is True
        assert pq.read_schema(tmp_path / 'out' / name).field('trans_num').type == pa.string()
        assert len(pd.read_parquet(src / name)) == len(pd.read_parquet(tmp_path / 'out' / name))
    with pytest.raises(FileExistsError):
        migrate(src, tmp_path / 'out')
    with pytest.raises(ValueError):
        migrate(src, src / 'nested')
