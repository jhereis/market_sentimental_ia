import numpy as np
import pandas as pd
from src.generate import generate
from src.model import forward_returns, train, score_text, correlations
import joblib

def test_return_alignment():
    p=pd.DataFrame({'ticker':['A']*6+['B']*6,'date':list(pd.date_range('2025-01-01',periods=6))*2,'close_brl':[100,110,120,130,140,150,200,220,240,260,280,300],'market_index':[100]*12})
    out=forward_returns(p); assert np.isclose(out.iloc[0].return_1d,.1); assert np.isclose(out.iloc[0].return_5d,.5); assert pd.isna(out.iloc[5].return_1d); assert np.isclose(out.iloc[6].return_1d,.1)

def test_dataset_and_training(tmp_path):
    generate(out=tmp_path/'data'); e=pd.read_csv(tmp_path/'data/events.csv'); assert not e.duplicated(['ticker','date']).any(); assert e[e.split=='train'].date.max()<e[e.split=='validation'].date.min()<e[e.split=='test'].date.min(); families=[set(e[e.split==s].template_family) for s in ['train','validation','test']]; assert not families[0]&families[2]
    m=train(tmp_path); assert m['evaluation']['test']['macro_f1']>0; scored=pd.read_csv(tmp_path/'artifacts/scored_events.csv'); assert len(scored)==len(e); assert scored.return_5d.notna().all()
    model=joblib.load(tmp_path/'artifacts/sentiment.joblib'); p=score_text(model,['O lucro cresceu.']); assert np.isclose(p[['p_negativo','p_neutro','p_positivo']].sum(axis=1).iloc[0],1); assert -1<=p.sentiment_score.iloc[0]<=1

def test_correlation_small_sample():
    p=pd.DataFrame({'sentiment_score':[.2], 'return_1d':[.1],'return_5d':[.2],'abnormal_1d':[.05],'abnormal_5d':[.1]}); assert correlations(p)['return_1d']['pearson'] is None
