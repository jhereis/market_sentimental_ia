"""Synthetic Portuguese financial events and simulated market prices; no external data."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ISSUERS = [(f'SIM{i:02}', f'Companhia Simulada {i:02}', sector) for i, sector in enumerate(['Bancos','Seguros','Energia','Varejo','Tecnologia','Indústria','Logística','Saúde','Saneamento','Telecom','Alimentos','Mineração'],1)]
# Period-specific phrase families: test phrasings are held out from training.
PHRASES = {
 'train': {
 'positivo': ['lucro cresceu acima das expectativas', 'receita avançou e margens melhoraram', 'geração de caixa aumentou de forma expressiva', 'resultados superaram as projeções de mercado', 'redução de despesas impulsionou a rentabilidade', 'demanda forte sustentou o crescimento das vendas', 'endividamento caiu e a liquidez melhorou', 'revisão para cima das estimativas de lucro'],
 'negativo': ['lucro caiu abaixo das expectativas', 'receita recuou e margens pioraram', 'geração de caixa diminuiu de forma expressiva', 'resultados ficaram abaixo das projeções de mercado', 'aumento de despesas pressionou a rentabilidade', 'demanda fraca reduziu o volume de vendas', 'endividamento subiu e a liquidez piorou', 'revisão para baixo das estimativas de lucro'],
 'neutro': ['lucro ficou em linha com as expectativas', 'receita e margens permaneceram estáveis', 'geração de caixa ficou próxima ao período anterior', 'resultados acompanharam as projeções de mercado', 'despesas e rentabilidade não tiveram mudança relevante', 'demanda manteve o nível de vendas esperado', 'endividamento e liquidez seguiram estáveis', 'estimativas de lucro foram mantidas']},
 'validation': {
 'positivo': ['crescimento do lucro superou o consenso', 'melhora na margem acompanhou avanço da receita', 'caixa operacional cresceu com redução de custos', 'companhia elevou projeções de crescimento', 'vendas acima do esperado favoreceram o resultado'],
 'negativo': ['queda do lucro contrariou o consenso', 'piora na margem acompanhou recuo da receita', 'caixa operacional caiu com aumento de custos', 'companhia reduziu projeções de crescimento', 'vendas abaixo do esperado prejudicaram o resultado'],
 'neutro': ['lucro acompanhou o consenso sem surpresa', 'margem e receita ficaram praticamente estáveis', 'caixa operacional permaneceu em linha', 'companhia manteve projeções de crescimento', 'vendas dentro do esperado não alteraram perspectivas']},
 'test': {
 'positivo': ['lucro líquido avançou e superou a estimativa', 'expansão da margem favoreceu a geração de caixa', 'receita cresceu mais que o previsto', 'projeções foram elevadas após melhora operacional', 'queda dos custos ampliou a rentabilidade', 'demanda acima do esperado sustentou vendas', 'liquidez melhorou após redução da dívida'],
 'negativo': ['lucro líquido recuou e ficou abaixo da estimativa', 'compressão da margem prejudicou a geração de caixa', 'receita caiu mais que o previsto', 'projeções foram reduzidas após piora operacional', 'alta dos custos limitou a rentabilidade', 'demanda abaixo do esperado pressionou vendas', 'liquidez piorou após aumento da dívida'],
 'neutro': ['lucro líquido ficou próximo da estimativa', 'margem e geração de caixa não registraram alteração material', 'receita evoluiu em linha com o previsto', 'projeções seguiram inalteradas no período', 'custos e rentabilidade permaneceram estáveis', 'demanda dentro do esperado manteve vendas', 'liquidez e dívida ficaram próximas dos níveis anteriores']}}
CONTEXT = ['O comunicado detalha o desempenho no período.', 'A administração apresentou os indicadores operacionais.', 'O relatório inclui dados consolidados e comentários da gestão.', 'A empresa informou que continuará acompanhando o cenário macroeconômico.', 'Os dados apresentados se referem ao período de referência.', 'A diretoria comentou a execução do planejamento anual.']

def generate(seed=42, out=ROOT/'data'):
    rng=np.random.default_rng(seed)
    dates=pd.bdate_range('2024-01-02','2025-12-31') # weekday calendar, not B3 calendar
    n=len(dates); market=rng.normal(.0002,.008,n); events=[]; prices=[]
    for ticker,company,sector in ISSUERS:
        returns=.8*market+rng.normal(.0001,.013,n)
        for i,date in enumerate(dates[:-5]):
            if rng.random()>.46: continue
            split='train' if i<int(n*.65) else 'validation' if i<int(n*.8) else 'test'
            label=rng.choice(['positivo','neutro','negativo'],p=[.36,.32,.32]); sign={'positivo':1,'neutro':0,'negativo':-1}[label]
            source=rng.choice(['Notícia','Earnings call'],p=[.72,.28]); phrase=rng.choice(PHRASES[split][label]); context=rng.choice(CONTEXT)
            # Some mixed language, independently of returns: harder examples, no outcome words from future.
            mixed=rng.random()<.19
            if mixed:
                opposite='negativo' if label=='positivo' else 'positivo' if label=='negativo' else rng.choice(['positivo','negativo'])
                counter=rng.choice(PHRASES[split][opposite]); body=f'Apesar de que {counter}, o destaque principal foi que {phrase}.'
            else: body=phrase.capitalize()+'.'
            text=(f'{company}: {body} {context}' if source=='Notícia' else f'Analista: Como foi o período? Diretoria da {company}: {body} {context}')
            # Inject a modest synthetic effect, not used in text generation or labels.
            returns[i+1]+=sign*.0035+rng.normal(0,.003)
            events.append(dict(event_id=f'E{len(events)+1:06}',date=date,ticker=ticker,company=company,sector=sector,source=source,text=text,label=label,split=split,template_family=f'{split}:{label}:{phrase}',mixed=bool(mixed)))
        close=float(rng.uniform(15,90))*np.cumprod(1+returns); benchmark=100*np.cumprod(1+market)
        prices.extend(dict(date=d,ticker=ticker,close_brl=c,market_index=b) for d,c,b in zip(dates,close,benchmark))
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(events).sort_values(['date','ticker']).to_csv(out/'events.csv',index=False)
    pd.DataFrame(prices).to_csv(out/'prices.csv',index=False)
    return len(events),len(prices)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); args=p.parse_args(); print(generate(args.seed))
