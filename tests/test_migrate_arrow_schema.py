import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from src.data.generate_mock import generate_mock
from src.data.migrate_arrow_schema import migrate
from src.data.split import stable_split_hash


def test_migration_safe_preserves_values_and_does_not_overwrite(tmp_path):
    data, manifest = generate_mock(tmp_path / 'mock', rows_per_split=10, seed=1)
    src = tmp_path / 'source'; src.mkdir()
    for name in ('train', 'validation', 'test'):
        # Deliberately generate older Arrow large-string representation.
        ids = set(manifest.loc[manifest['split'] == name, 'trans_num'])
        table = pa.Table.from_pandas(data[data.trans_num.isin(ids)], preserve_index=False)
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
    migrated_manifest = pd.read_parquet(tmp_path / 'out' / 'split_manifest.parquet')
    assert stable_split_hash(manifest) == stable_split_hash(migrated_manifest)
    split_ids = []
    for split in ('train', 'validation', 'test'):
        frame = pd.read_parquet(tmp_path / 'out' / f'{split}.parquet')
        expected = set(manifest.loc[manifest['split'] == split, 'trans_num'])
        assert len(frame) == len(expected) == 10
        assert set(frame.trans_num) == expected
        split_ids.append(expected)
    assert not (split_ids[0] & split_ids[1] or split_ids[0] & split_ids[2] or split_ids[1] & split_ids[2])
    with pytest.raises(ValueError):
        migrate(src, src)
    with pytest.raises(FileExistsError):
        migrate(src, tmp_path / 'out')
    with pytest.raises(ValueError):
        migrate(src, src / 'nested')


def test_migration_rejects_invalid_schema(tmp_path):
    data, manifest = generate_mock(tmp_path / 'mock', rows_per_split=10, seed=1)
    src = tmp_path / 'source'
    src.mkdir()
    pq.write_table(pa.table({'trans_num': pa.array([1], type=pa.int64()), 'split': pa.array(['train'], type=pa.string())}), src / 'split_manifest.parquet')
    with pytest.raises(ValueError, match='Unexpected type'):
        migrate(src, tmp_path / 'out')
