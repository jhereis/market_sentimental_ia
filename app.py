from pathlib import Path
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from src.model import score_text, correlations, CLASSES

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='Market Sentiment AI', page_icon='📈', layout='wide')
COLORS={'positivo':'#087f70','neutro':'#8796a5','negativo':'#c44f50'}
@st.cache_resource
def load_model():
    return joblib.load(ROOT/'artifacts/sentiment.joblib')
@st.cache_data
def load_data():
    return pd.read_csv(ROOT/'artifacts/scored_events.csv',parse_dates=['date']), json.loads((ROOT/'artifacts/metrics.json').read_text())

st.title('MARKET SENTIMENT AI')
st.caption('Financial NLP / Earnings Intelligence / Market Analytics')
st.warning('Demonstração educacional: empresas, notícias, cotações e retornos inteiramente sintéticos. Não utilizar para decisões de investimento.')
if not all((ROOT/'artifacts'/f).exists() for f in ['sentiment.joblib','scored_events.csv','metrics.json']):
    st.error('Execute python -m src.generate e python -m src.model antes de iniciar o dashboard.'); st.stop()
e, metrics=load_data(); model=load_model()
st.sidebar.header('Filtros da carteira')
split=st.sidebar.selectbox('Amostra',['test','validation','train','Todas'],format_func=lambda v:{'test':'Teste (fora da amostra)','validation':'Validação','train':'Treinamento','Todas':'Todas (inclui treino)'}[v])
subset=e if split=='Todas' else e[e.split==split]
sectors=st.sidebar.multiselect('Setor',sorted(subset.sector.unique()))
if sectors: subset=subset[subset.sector.isin(sectors)]
tickers=st.sidebar.multiselect('Empresa',sorted(subset.ticker.unique()))
if tickers: subset=subset[subset.ticker.isin(tickers)]
sources=st.sidebar.multiselect('Fonte',['Notícia','Earnings call'],default=['Notícia','Earnings call'])
subset=subset[subset.source.isin(sources)]
lo=e.date.min().date(); hi=e.date.max().date()
period=st.sidebar.date_input('Período',(lo,hi),min_value=lo,max_value=hi)
if isinstance(period,(tuple,list)) and len(period)==2: subset=subset[subset.date.between(pd.Timestamp(period[0]),pd.Timestamp(period[1]))]
else: st.sidebar.info('Selecione início e fim para aplicar o filtro de data.')
h=st.sidebar.radio('Horizonte de retorno',[1,5],format_func=lambda x:f'{x} sessão(ões)')
col=f'return_{h}d'; abnormal=f'abnormal_{h}d'
fmt=lambda x: '—' if pd.isna(x) else f'{x:.2f}%'
overview, news, returns, performance, analyzer=st.tabs(['Visão executiva','Notícias e earnings calls','Sentimento × retornos','Performance do modelo','Analisador de texto'])
with overview:
    if subset.empty: st.info('Nenhum evento corresponde aos filtros.')
    else:
        a,b,c,d=st.columns(4); a.metric('Documentos',len(subset)); b.metric('Sentimento médio',f'{subset.sentiment_score.mean():+.3f}'); c.metric('Positivos previstos',fmt(100*subset.prediction.eq('positivo').mean())); d.metric(f'Retorno médio T+{h}',fmt(100*subset[col].mean()))
        l,r=st.columns(2)
        counts=subset.prediction.value_counts().rename_axis('sentimento').reset_index(name='total')
        l.plotly_chart(px.pie(counts,names='sentimento',values='total',hole=.55,color='sentimento',color_discrete_map=COLORS,title='Distribuição de sentimento previsto'),use_container_width=True)
        bysector=subset.groupby('sector',as_index=False).sentiment_score.mean().sort_values('sentiment_score')
        r.plotly_chart(px.bar(bysector,x='sentiment_score',y='sector',orientation='h',title='Sentimento médio por setor',range_x=[-1,1]),use_container_width=True)
        timeline=subset.set_index('date').resample('W').sentiment_score.agg(['mean','count']).reset_index(); timeline=timeline[timeline['count']>0]
        st.plotly_chart(px.line(timeline,x='date',y='mean',markers=True,title='Evolução semanal do sentimento',range_y=[-1,1],labels={'mean':'Score médio','date':'Semana'}),use_container_width=True)
with news:
    st.subheader('Documentos financeiros'); search=st.text_input('Buscar palavra ou expressão'); filtered=subset if not search else subset[subset.text.str.contains(search,case=False,regex=False,na=False)]
    st.dataframe(filtered.sort_values('date',ascending=False)[['date','ticker','sector','source','text','prediction','confidence','label']],hide_index=True,use_container_width=True)
    st.download_button('Exportar seleção CSV',filtered.to_csv(index=False).encode('utf-8'),'sentiment_selection.csv','text/csv')
with returns:
    st.subheader('Estudo exploratório de retornos posteriores'); st.caption('Score = P(positivo) − P(negativo). Retorno ajustado = retorno do ativo menos retorno do índice sintético. Não é um backtest de negociação.')
    if subset.empty: st.info('Sem eventos para calcular retornos.')
    else:
        cor=correlations(subset); a,b,c=st.columns(3)
        a.metric('Pearson (retorno bruto)',f"{cor[col]['pearson']:.3f}" if cor[col]['pearson'] is not None else '—'); b.metric('Spearman (retorno bruto)',f"{cor[col]['spearman']:.3f}" if cor[col]['spearman'] is not None else '—'); c.metric('Pearson (ajustado)',f"{cor[abnormal]['pearson']:.3f}" if cor[abnormal]['pearson'] is not None else '—')
        s=subset.assign(return_pct=subset[col]*100,abnormal_pct=subset[abnormal]*100)
        st.plotly_chart(px.scatter(s,x='sentiment_score',y='return_pct',color='prediction',color_discrete_map=COLORS,hover_data=['ticker','date','source'],title=f'Sentimento × retorno bruto T+{h} (%)'),use_container_width=True)
        st.plotly_chart(px.box(s,x='prediction',y='abnormal_pct',color='prediction',color_discrete_map=COLORS,category_orders={'prediction':CLASSES},title=f'Retorno ajustado por classe T+{h} (%)'),use_container_width=True)
        group=s.groupby('prediction').agg(eventos=('event_id','count'),retorno_medio_pct=('return_pct','mean'),retorno_ajustado_medio_pct=('abnormal_pct','mean'))
        st.dataframe(group,use_container_width=True)
        st.info('O gerador introduz uma relação fraca artificial entre rótulos e retornos. Eventos e janelas podem se sobrepor; correlação não implica causalidade nem capacidade de negociação.')
with performance:
    st.subheader('Avaliação global por amostra (independente dos filtros laterais)'); which=st.selectbox('Amostra de avaliação',['test','validation','train']); m=metrics['evaluation'][which]
    a,b,c=st.columns(3); a.metric('Accuracy',fmt(100*m['accuracy'])); b.metric('Macro F1',fmt(100*m['macro_f1'])); c.metric('Classe majoritária',fmt(100*m['majority_baseline_accuracy']))
    matrix=pd.DataFrame(m['confusion_matrix'],index=CLASSES,columns=CLASSES); st.plotly_chart(px.imshow(matrix,text_auto=True,labels={'x':'Previsto','y':'Real','color':'Eventos'},title='Matriz de confusão'),use_container_width=True)
    report=pd.DataFrame(m['report']).T; st.dataframe(report,use_container_width=True)
    st.caption('Modelo TF-IDF (unigramas e bigramas) + regressão logística balanceada; sem FinBERT nesta versão.')
with analyzer:
    st.subheader('Classifique um novo texto em português'); text=st.text_area('Notícia ou trecho de earnings call','O lucro líquido avançou acima das expectativas e a companhia elevou as projeções.',height=140,max_chars=15000)
    if st.button('Analisar sentimento',type='primary'):
        if not text.strip(): st.error('Informe um texto.');
        else:
            pred=score_text(model,[text]).iloc[0]; st.metric('Sentimento previsto',pred.prediction.capitalize(),f"Score {pred.sentiment_score:+.3f}",delta_color='off')
            probs=pd.DataFrame({'sentimento':CLASSES,'probabilidade':[pred[f'p_{k}'] for k in CLASSES]}); st.plotly_chart(px.bar(probs,x='probabilidade',y='sentimento',orientation='h',color='sentimento',color_discrete_map=COLORS,range_x=[0,1],title='Probabilidades estimadas (não calibradas)'),use_container_width=True)
            st.caption('A classificação é experimental; textos fora do domínio sintético podem ter resultados pouco confiáveis.')
