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
    numeric,categorical=load_feature_columns(); assert X.columns.tolist()==numeric+categorical+FEATURES
    assert ids.tolist()==df.trans_num.iloc[:20].tolist() and y.tolist()==df.is_fraud.iloc[:20].tolist()
    model,_=train({'model_id':'lr','seed':42,'numeric_features':numeric+FEATURES,'categorical_features':categorical},X,y)
    pred=prediction_frame(model,X,ids,'lr','train'); assert pred.trans_num.tolist()==ids.tolist() and pred.score.between(0,1).all()
    with pytest.raises(ValueError): prepare_split(df,m,ft.iloc[:-1],'train')
    with pytest.raises(ValueError): prepare_split(df,m,pd.concat([ft,ft.iloc[:1]]),'train')


def test_future_mutation_deletion_and_labels_all_features():
    df,m=fixture_data(); base=build_behavioral_features(df,m).set_index('trans_num'); target=['t0','t1','t2']
    for change in ('amount','merchant_category','labels','delete_future'):
        modified=df.copy(); mm=m.copy()
        if change=='amount': modified.loc[modified.trans_num=='t29','amt']=99999.
        if change=='merchant_category': modified.loc[modified.trans_num=='t29',['merchant','category']]=['new','new']
        if change=='labels': modified['is_fraud']=1-modified.is_fraud
        if change=='delete_future': modified=modified.iloc[:-1]; mm=mm.iloc[:-1]
        actual=build_behavioral_features(modified,mm).set_index('trans_num')
        assert_frame_equal(base.loc[target,FEATURES],actual.loc[target,FEATURES])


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
