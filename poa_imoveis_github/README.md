# POA Imóveis IA

Aplicação Streamlit para busca e análise de imóveis em Porto Alegre. O site foi separado do processamento pesado: **abrir o app não consulta GeoPOA, Nominatim nem Overpass** (com exceção pontual do Nominatim ao vivo para resolver um lugar novo citado pelo usuário).

## Estrutura

```text
.
├── app.py                    # Aplicação web (somente leitura local)
├── Scrapping&Formatação.ipynb# Scrapping, limpeza e normalização do CSV
├── poa_busca.py              # Filtros, funil e ranking
├── poa_ia.py                 # Integração Gemini + modo local (regex)
├── poa_geo.py                # Funções geográficas e cache
├── atualizar_geografia.py    # Processo pesado, manual e separado
├── imoveis_poa_TRATADO.csv   # Base de anúncios tratada
├── bairros_poa.csv           # Cache: coordenadas, enchentes e bairros
├── entorno_bairros.csv       # Cache: contagem de comércio (OSM)
├── geocache.json             # Cache: coordenadas de pontos/bairros
└── requirements.txt


python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py

python atualizar_geografia.py

python atualizar_geografia.py --csv imoveis_poa_TRATADO.csv --raio 1200
