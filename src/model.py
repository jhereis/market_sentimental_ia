from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from scipy.stats import spearmanr, pearsonr
ROOT=Path(__file__).resolve().parents[1]
CLASSES=['negativo','neutro','positivo']

def build_model():
    return Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('classifier',LogisticRegression(max_iter=1000,class_weight='balanced',C=2,random_state=42))])

def score_text(model,texts):
    probs=model.predict_proba(list(texts)); ix={c:i for i,c in enumerate(model.classes_)}
    return pd.DataFrame({'prediction':model.classes_[probs.argmax(axis=1)],'confidence':probs.max(axis=1),'sentiment_score':probs[:,ix['positivo']]-probs[:,ix['negativo']],**{f'p_{c}':probs[:,ix[c]] for c in CLASSES}})

def forward_returns(prices):
    p=prices.copy().sort_values(['ticker','date']); g=p.groupby('ticker',sort=False)
    for h in [1,5]:
        p[f'return_{h}d']=g['close_brl'].shift(-h)/p['close_brl']-1
        p[f'market_return_{h}d']=g['market_index'].shift(-h)/p['market_index']-1
        p[f'abnormal_{h}d']=p[f'return_{h}d']-p[f'market_return_{h}d']
    return p

def correlations(df):
    result={}
    for h in [1,5]:
        for col in [f'return_{h}d',f'abnormal_{h}d']:
            x=df[['sentiment_score',col]].dropna(); valid=len(x)>2 and x.nunique().min()>1
            result[col]={'n':len(x),'pearson':float(pearsonr(x.iloc[:,0],x.iloc[:,1]).statistic) if valid else None,'spearman':float(spearmanr(x.iloc[:,0],x.iloc[:,1]).statistic) if valid else None}
    return result

def train(root=ROOT):
    root=Path(root); e=pd.read_csv(root/'data/events.csv',parse_dates=['date']); p=pd.read_csv(root/'data/prices.csv',parse_dates=['date']); train=e[e.split=='train']; model=build_model(); model.fit(train.text,train.label)
    metrics={'dataset':{'events':len(e),'price_rows':len(p),'split':e.split.value_counts().to_dict()},'evaluation':{}}
    scored=[]
    for split in ['train','validation','test']:
        rows=e[e.split==split].reset_index(drop=True); pred=score_text(model,rows.text); out=pd.concat([rows,pred],axis=1); scored.append(out)
        metrics['evaluation'][split]={'accuracy':accuracy_score(rows.label,pred.prediction),'macro_f1':f1_score(rows.label,pred.prediction,average='macro'),'majority_baseline_accuracy':float((rows.label==train.label.mode().iloc[0]).mean()),'report':classification_report(rows.label,pred.prediction,labels=CLASSES,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(rows.label,pred.prediction,labels=CLASSES).tolist()}
    all_rows=pd.concat(scored,ignore_index=True).merge(forward_returns(p),on=['ticker','date'],validate='one_to_one')
    metrics['test_correlations']=correlations(all_rows[all_rows.split=='test']); metrics['classes']=CLASSES
    out=root/'artifacts'; out.mkdir(exist_ok=True); joblib.dump(model,out/'sentiment.joblib'); all_rows.to_csv(out/'scored_events.csv',index=False); (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)); return metrics

if __name__=='__main__':
    m=train(); print(json.dumps({'dataset':m['dataset'],'test':{k:m['evaluation']['test'][k] for k in ['accuracy','macro_f1','majority_baseline_accuracy']},'correlations':m['test_correlations']},indent=2))
