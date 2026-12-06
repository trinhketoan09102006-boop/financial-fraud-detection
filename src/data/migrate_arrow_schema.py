"""Audit and safely stage lossless Arrow string conversions for split artifacts.

No production file is ever replaced. Review output and provenance before install.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from src.data.arrow_schema import load_contract_arrow_schema

FILES = ('split_manifest.parquet', 'train.parquet', 'validation.parquet', 'test.parquet')


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def migrate(source, output=None):
    source = Path(source).resolve()
    if output is not None:
        output = Path(output).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Output and source must be separate directories')
        if output.exists() and any(output.iterdir()):
            raise FileExistsError('Output must be empty')
        output.mkdir(parents=True, exist_ok=True)
    contract = {f.name: f.type for f in load_contract_arrow_schema()}
    report = {}
    for name in FILES:
        path = source / name
        table = pq.read_table(path)
        target = {'trans_num': pa.string(), 'split': pa.string()} if name == 'split_manifest.parquet' else contract
        if set(table.column_names) != set(target):
            raise ValueError(f'Unexpected columns in {name}')
        changed = []
        for i, field in enumerate(table.schema):
            expected = target[field.name]
            if field.type != expected:
                if field.type != pa.large_string() or expected != pa.string():
                    raise ValueError(f'Unexpected type in {name}: {field}')
                # Each Arrow chunk must fit 32-bit string offsets. Safe cast checks
                # offsets, value size, and null bitmap; reject overflow explicitly.
                column = table.column(i)
                for chunk in column.chunks:
                    if chunk.buffers()[2] is not None and chunk.buffers()[2].size > 2**31-1:
                        raise OverflowError(f'String chunk exceeds 32-bit offset capacity: {name}/{field.name}')
                converted = column.cast(pa.string(), safe=True)
                if not column.equals(converted.cast(pa.large_string(), safe=True)):
                    raise ValueError(f'Value mismatch in {name}/{field.name}')
                table = table.set_column(i, pa.field(field.name, pa.string(), nullable=field.nullable, metadata=field.metadata), converted)
                changed.append(field.name)
        record = {'source_sha256': sha(path), 'rows': table.num_rows, 'columns': table.column_names, 'converted': changed}
        if output is not None:
            target_path = output / name
            pq.write_table(table, target_path, compression='zstd')
            readback = pq.read_table(target_path)
            if not table.equals(readback, check_metadata=False):
                raise ValueError(f'Readback differs for {name}')
            original = pq.read_table(path)
            if original.column_names != readback.column_names or original.num_rows != readback.num_rows:
                raise ValueError(f'Order/row mismatch in {name}')
            for field in original.schema:
                old = original.column(field.name)
                new = readback.column(field.name)
                if old.type != new.type:
                    new = new.cast(old.type, safe=True)
                if not old.equals(new):
                    raise ValueError(f'Exact value/null mismatch: {name}/{field.name}')
            record['output_sha256'] = sha(target_path)
            record['exact_all_columns'] = True
        report[name] = record
    if output is not None:
        (output / 'migration_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/splits'))
    parser.add_argument('--output', type=Path, help='Empty staging directory; omitted means audit only')
    args = parser.parse_args()
    print(json.dumps(migrate(args.source, args.output), indent=2))


if __name__ == '__main__':
    main()
