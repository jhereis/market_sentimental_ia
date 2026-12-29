# Market Sentiment AI
Financial NLP, Earnings Intelligence & Market Analytics — MVP de portfólio.

## Executar (Python 3.11 recomendado)
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.generate
python -m src.model
python -m pytest -q
python -m streamlit run app.py
```
Abra http://localhost:8501. Gere e treine localmente antes de abrir a aplicação: modelos joblib não são portáveis entre todas as versões de scikit-learn. Não carregue arquivos joblib não confiáveis. Os CSV e métricas de exemplo já estão incluídos. Nenhuma chave de API necessária.

## Dados e metodologia
- `data/events.csv`: notícias e trechos de teleconferências fictícios, identificador, data, empresa fictícia, setor, texto, rótulo e grupo temporal. `mixed` indica texto com contraponto; o rótulo representa o tema predominante.
- `data/prices.csv`: cotações simuladas em BRL, índice de mercado sintético; calendário de dias úteis genérico, sem feriados B3.
- 12 empresas fictícias SIM01–SIM12; nenhuma cotação, notícia ou declaração real.
- Divisão cronológica 65/15/20 aproximadamente, com famílias de frases diferentes por período; treinamento exclusivamente no primeiro período. Modelo TF-IDF unigramas/bigramas + regressão logística com class weights. Sem ajuste com retornos. Não é FinBERT nem transformer. Probabilidades não calibradas.
- Score = P(positivo) - P(negativo), entre -1 e +1.
- Retorno T+h = preço de fechamento da sessão t+h / fechamento de t - 1, por ativo; retornos ajustados por diferença simples com índice sintético, não por beta estimado. Eventos tratados como conhecidos até fechamento da data, sem horários intradiários; não simula execução de ordens. Últimas cinco sessões excluídas como datas de eventos para garantir horizonte completo. Correlações Pearson e Spearman com score previsto; teste é a referência padrão. Eventos na mesma data e retornos sobrepostos não são independentes. Não há inferência causal, ajuste de múltiplos testes nem estratégia de trading.
- Gerador injeta efeito modesto do rótulo no retorno da próxima sessão; qualquer associação decorre do cenário artificial, não evidência de mercado. Textos são derivados de famílias limitadas de frases e não representam a diversidade linguística de documentos reais. Nenhuma base de terceiros.

## Dashboard
Visão executiva, notícias e earnings calls, correlação e retornos por sentimento, métricas e matriz de confusão, analisador interativo de texto e exportação CSV. Filtros por amostra, setor, empresa, fonte, período e horizonte de uma ou cinco sessões.

## Estrutura
`src/generate.py` (gerador reproduzível, seed 42), `src/model.py` (treino e avaliação), `app.py` (Streamlit), `tests/` (testes), `artifacts/metrics.json` (resultados), `artifacts/scored_events.csv` (predições e retornos).

## Evolução proposta
Comparar com BERT em português ajustado a textos financeiros, ampliar corpus licenciado, validar com anotadores independentes, calibração, benchmark temporal com dados reais autorizados, testes de robustez e monitoramento. Não é um sistema de recomendação de investimentos.
