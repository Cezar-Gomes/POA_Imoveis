# POA Imóveis IA

Aplicação Streamlit para busca e análise de imóveis em Porto Alegre. O site foi separado do processamento pesado: **abrir o app não consulta GeoPOA, Nominatim nem Overpass**.

## Estrutura

```text
.
├── app.py                    # Aplicação web (somente leitura local)
├── poa_dados.py              # Leitura, limpeza e normalização do CSV
├── poa_busca.py              # Filtros, funil e ranking
├── poa_ia.py                 # Integração Gemini + modo local
├── poa_geo.py                # Funções geográficas/cache
├── atualizar_geografia.py    # Processo pesado, manual e separado
├── requirements.txt
├── dados/                    # CSV tratado do scraping
└── bairros_poa.csv            # Gerado pelo atualizador
    entorno_bairros.csv       # Gerado pelo atualizador
    geocache.json             # Gerado pelo atualizador
```

## Instalação local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Coloque o CSV produzido pelo seu scraper em `dados/imoveis_poa_TRATADO.csv`. O nome/caminho pode ser alterado pela variável `POA_CSV`.

## Rodar o site

```bash
streamlit run app.py
```

O app inicia sem dados geográficos. Busca, filtros e ranking por dados do anúncio continuam disponíveis; mapa, distâncias, enchentes e entorno dependem dos arquivos geográficos pré-gerados.

## Atualizar geografia (fora do site)

Execute depois do scraping, quando quiser atualizar os dados geográficos:

```bash
python atualizar_geografia.py
```

Ou informe outro CSV/raio:

```bash
python atualizar_geografia.py --csv dados/imoveis_poa_TRATADO.csv --raio 1200
```

O processo preserva os caches do `poa_geo.py`, consulta apenas bairros sem resultado geográfico completo e salva os arquivos progressivamente. Overpass pode continuar indisponível temporariamente; nesses casos, os bairros pendentes ficam para a próxima execução. Isso não impede o site de funcionar.

## Gemini (opcional)

Defina `GEMINI_API_KEY` no ambiente. Sem chave, o app usa interpretação local quando disponível. Não coloque chaves no GitHub.

No Streamlit Community Cloud, configure `GEMINI_API_KEY` em **App settings → Secrets** e defina `POA_CSV` se o CSV estiver em outro caminho.

## Deploy no Streamlit Community Cloud

1. Envie estes arquivos ao GitHub.
2. Garanta que o CSV tratado esteja disponível no deploy (ou configure armazenamento externo e adapte o caminho).
3. Crie o app apontando para `app.py`.
4. Configure `GEMINI_API_KEY` em Secrets, se desejar IA generativa.
5. Faça a atualização geográfica localmente e envie `bairros_poa.csv`, `entorno_bairros.csv` e `geocache.json` ao repositório **se** quiser que o deploy já tenha esses recursos.

**Atenção:** `.gitignore` ignora CSVs e caches por padrão. Se decidir versionar os dados gerados, remova as regras correspondentes do `.gitignore` ou use `git add -f`. Verifique licença, termos e dados pessoais antes de publicar os dados coletados.
