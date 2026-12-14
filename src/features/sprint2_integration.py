"""Join approved behavioral features to model input without changing split rows."""
from src.features.behavioral import FEATURES
from src.models.preprocessing import load_feature_columns


def prepare_split(transactions, manifest, features, split):
    """Return X, y, IDs in original transaction order for one validated split."""
    if split not in {'train', 'validation', 'test'}:
        raise ValueError('Unknown split')
    for frame in (transactions, manifest, features):
        if frame['trans_num'].isna().any() or frame['trans_num'].duplicated().any():
            raise ValueError('Missing or duplicate transaction ID')
    if manifest['split'].isna().any() or not set(manifest['split']).issubset({'train','validation','test'}):
        raise ValueError('Invalid split labels')
    if set(manifest.trans_num) != set(transactions.trans_num):
        raise ValueError('Manifest and transactions must cover exactly the same IDs')
    selected = set(manifest.loc[manifest['split'] == split, 'trans_num'])
    if set(features.trans_num) != selected:
        raise ValueError('Feature IDs do not match requested split')
    numeric, categorical = load_feature_columns()
    if set(numeric + categorical) & set(FEATURES):
        raise ValueError('Baseline and behavioral columns overlap')
    if list(features.columns) != ['trans_num'] + FEATURES:
        raise ValueError('Incorrect behavioral schema/order')
    source = transactions.loc[transactions.trans_num.isin(selected)].copy()
    source['_s2_row'] = range(len(source))
    merged = source.merge(features, on='trans_num', validate='one_to_one', sort=False).sort_values('_s2_row', kind='stable')
    if len(merged) != len(selected) or merged.is_fraud.isna().any() or not merged.is_fraud.isin([0, 1]).all():
        raise ValueError('Join coverage or labels invalid')
    columns = numeric + FEATURES + categorical
    return merged[columns].reset_index(drop=True), merged['is_fraud'].reset_index(drop=True), merged['trans_num'].reset_index(drop=True)
