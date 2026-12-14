import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from src.features.behavioral import FEATURES, build_behavioral_features
from src.features.sprint2_integration import prepare_split
from src.models.preprocessing import load_feature_columns
from src.models.train import train
from src.models.predict import prediction_frame


def fixture_data():
    n=30
    df=pd.DataFrame({'trans_num':[f't{i}' for i in range(n)],'cc_num':['A']*n,'timestamp':pd.date_range('2020-01-01',periods=n,freq='h').astype('datetime64[ns]'),'amt':np.arange(n,dtype=float)+1,'merchant':['m'+str(i%3) for i in range(n)],'category':['c'+str(i%2) for i in range(n)],'is_fraud':[i%2 for i in range(n)],'hour':[i%24 for i in range(n)],'day_of_week':[1]*n,'month':[1]*n,'is_weekend':[0]*n,'age_at_transaction':[30.]*n,'merchant_distance_km':[5.]*n})
    m=pd.DataFrame({'trans_num':df.trans_num,'split':['train']*20+['validation']*5+['test']*5})
    return df,m


def test_integration_train_prediction_and_reject_bad_ids():
    df,m=fixture_data(); f=build_behavioral_features(df,m); ft=f[f.trans_num.isin(m.loc[m['split']=='train','trans_num'])]
    X,y,ids=prepare_split(df,m,ft.sample(frac=1,random_state=1),'train')
    numeric,categorical=load_feature_columns(); assert X.columns.tolist()==numeric+FEATURES+categorical
    assert ids.tolist()==df.trans_num.iloc[:20].tolist() and y.tolist()==df.is_fraud.iloc[:20].tolist()
    model,_=train({'model_id':'lr','seed':42,'numeric_features':numeric+FEATURES,'categorical_features':categorical},X,y)
    pred=prediction_frame(model,X,ids,'lr','train'); assert pred.trans_num.tolist()==ids.tolist() and pred.score.between(0,1).all()
    with pytest.raises(ValueError): prepare_split(df,m,ft.iloc[:-1],'train')
    with pytest.raises(ValueError): prepare_split(df,m,pd.concat([ft,ft.iloc[:1]]),'train')


def test_future_mutation_deletion_and_labels_all_features():
    df,m=fixture_data(); base=build_behavioral_features(df,m).set_index('trans_num'); target=df.loc[df.timestamp < df.timestamp.iloc[-1], 'trans_num'].tolist()
    for change in ('amount','merchant_category','labels','delete_future'):
        modified=df.copy(); mm=m.copy()
        if change=='amount': modified.loc[modified.trans_num=='t29','amt']=99999.
        if change=='merchant_category': modified.loc[modified.trans_num=='t29',['merchant','category']]=['new','new']
        if change=='labels': modified['is_fraud']=1-modified.is_fraud
        if change=='delete_future': modified=modified.iloc[:-1]; mm=mm.iloc[:-1]
        actual=build_behavioral_features(modified,mm).set_index('trans_num')
        assert_frame_equal(base.loc[df.trans_num.tolist() if change=='labels' else target,FEATURES],actual.loc[df.trans_num.tolist() if change=='labels' else target,FEATURES])


def test_join_preserves_missing_and_train_only_preprocessing():
    df, manifest = fixture_data()
    full = build_behavioral_features(df, manifest)
    train_features = full[full.trans_num.isin(manifest.loc[manifest['split'] == 'train', 'trans_num'])]
    validation_features = full[full.trans_num.isin(manifest.loc[manifest['split'] == 'validation', 'trans_num'])].copy()
    validation_features.loc[:, 'hist_amt_mean'] = 1000000.0
    x_train, y_train, ids_train = prepare_split(df, manifest, train_features, 'train')
    x_val, _, ids_val = prepare_split(df, manifest, validation_features, 'validation')
    assert np.isnan(x_train.loc[0, 'hist_amt_mean'])
    assert ids_train.tolist() == df.trans_num.iloc[:20].tolist()
    assert ids_val.tolist() == df.trans_num.iloc[20:25].tolist()
    numeric, categorical = load_feature_columns()
    model, _ = train({'model_id': 'lr', 'seed': 42, 'numeric_features': numeric + FEATURES, 'categorical_features': categorical}, x_train, y_train)
    imputer = model.named_steps['preprocessor'].named_transformers_['numeric'].named_steps['imputer']
    index = (numeric + FEATURES).index('hist_amt_mean')
    expected = float(x_train['hist_amt_mean'].median())
    assert imputer.statistics_[index] == pytest.approx(expected)
    prediction_frame(model, x_val, ids_val, 'lr', 'validation')
    assert imputer.statistics_[index] == pytest.approx(expected)


def test_final_demo_feature_contract_and_model_metadata():
    from app.offline_demo import _feature_contract
    df, manifest = fixture_data()
    all_features = build_behavioral_features(df, manifest)
    selected = all_features[all_features.trans_num.isin(manifest.loc[manifest['split'] == 'train', 'trans_num'])]
    X, y, _ = prepare_split(df, manifest, selected, 'train')
    numeric, categorical = load_feature_columns()
    config = {'numeric_features': numeric + FEATURES, 'categorical_features': categorical}
    _, _, demo_order = _feature_contract(config)
    model, _ = train({'model_id': 'lr', 'seed': 42, **config}, X, y)
    metadata = {'features': demo_order}
    assert X.columns.tolist() == list(model.feature_names_in_) == demo_order == metadata['features']


@pytest.mark.parametrize('corruption', ['label', 'missing_id', 'duplicate_id', 'feature_schema'])
def test_prepare_split_rejects_invalid_contract(corruption):
    df, manifest = fixture_data()
    full = build_behavioral_features(df, manifest)
    features = full[full.trans_num.isin(manifest.loc[manifest['split'] == 'train', 'trans_num'])].copy()
    if corruption == 'label':
        df.loc[0, 'is_fraud'] = 2
    elif corruption == 'missing_id':
        df.loc[0, 'trans_num'] = None
    elif corruption == 'duplicate_id':
        df.loc[0, 'trans_num'] = df.loc[1, 'trans_num']
    else:
        features = features.drop(columns=FEATURES[0])
    with pytest.raises(ValueError):
        prepare_split(df, manifest, features, 'train')
