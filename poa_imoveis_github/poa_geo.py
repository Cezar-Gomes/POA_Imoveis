# -*- coding: utf-8 -*-
"""Geografia 100% gratuita, sem chave de API:

  * GeoPOA/SMAMUS (prefeitura)  -> polígonos de bairros e manchas de inundação CPRM
  * Nominatim (OpenStreetMap)   -> pontos de referência (shopping, universidade, rua...)
  * Overpass (OpenStreetMap)    -> comércio e serviços no entorno de cada bairro

Tudo é gravado em CSV/JSON local, então a consulta externa acontece uma vez, não a cada busca.
"""
import difflib
import json
import os
import re
import time

import numpy as np
import pandas as pd
import requests

# -*- coding: utf-8 -*-
"""Geografia 100% gratuita, sem chave de API:
  * GeoPOA/SMAMUS (prefeitura)  -> polígonos de bairros e manchas de inundação CPRM
  * Nominatim (OpenStreetMap)   -> pontos de referência (shopping, universidade, rua...)
  * Overpass (OpenStreetMap)    -> comércio e serviços no entorno de cada bairro
Tudo é gravado em CSV/JSON local, então a consulta externa acontece uma vez, não a cada busca.
"""
import difflib
import json
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
import requests

# ------------------------------------------------------------------ texto/normalização (antes em poa_dados.py)
_MINUSCULAS = {"de", "da", "do", "das", "dos", "e"}
FUNDIR_BAIRROS = {"centro": "centro historico"}


def norm(valor) -> str:
    """minúsculas, sem acento, espaços colapsados."""
    if valor is None or (not isinstance(valor, str) and pd.isna(valor)):
        return ""
    s = unicodedata.normalize("NFKD", str(valor).lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()


def titulo_bairro(chave: str) -> str:
    return " ".join(p if p in _MINUSCULAS else p.capitalize() for p in str(chave).split())

ARQ_BAIRROS = "bairros_poa.csv"
ARQ_ENTORNO = "entorno_bairros.csv"
ARQ_GEOCACHE = "geocache.json"
UA = {"User-Agent": "POA-Imoveis-IA/2.0 (projeto academico; ODS 11)"}
BBOX_POA = (-51.30, -30.28, -51.01, -29.93)  # oeste, sul, leste, norte
RAIO_FOLGA_KM = 0.7  # o anúncio tem localização de bairro, não de endereço

GEOPOA = "https://gis-smamus.portoalegre.rs.gov.br/server/rest/services/"
URL_BAIRROS = GEOPOA + "Hosted/BAIRROS/FeatureServer/0/query"
URL_CPRM = GEOPOA + "01_PUBLICACOES/inundacoes_cprm/FeatureServer/0/query"
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]

# ------------------------------------------------------------------ gazetteer
ALIASES = {  # como as pessoas falam -> chave normalizada do bairro
    "centro": "centro historico", "centrao": "centro historico", "downtown": "centro historico",
    "centro de porto alegre": "centro historico", "moinhos": "moinhos de vento", "bonfim": "bom fim",
    "tres figueiras": "tres figueiras", "cel aparicio borges": "coronel aparicio borges",
    "aparicio borges": "coronel aparicio borges", "passo d areia": "passo da areia",
    "jd botanico": "jardim botanico", "mont serrat": "mont serrat", "montserrat": "mont serrat",
    "pedra redonda": "pedra redonda", "praia de belas": "praia de belas", "orla": "praia de belas",
}
# aproximação popular das zonas da cidade (não é divisão oficial)
REGIOES = {
    "zona sul": ["tristeza", "cristal", "camaqua", "cavalhada", "ipanema", "pedra redonda", "vila conceicao", "nonoai",
                 "teresopolis", "vila nova", "espirito santo", "guaruja", "hipica", "belem novo", "belem velho",
                 "restinga", "lami", "serraria", "ponta grossa", "jardim isabel", "campo novo", "aberta dos morros",
                 "chapeu do sol", "lageado", "extrema", "cascata", "santa tereza"],
    "zona norte": ["sarandi", "rubem berta", "passo da areia", "sao joao", "humaita", "navegantes", "farrapos",
                   "anchieta", "jardim lindoia", "sao geraldo", "floresta", "cristo redentor", "vila ipiranga",
                   "jardim leopoldina", "jardim sabara", "santa rosa de lima", "mario quintana", "costa e silva",
                   "passo das pedras", "jardim itu", "jardim itu sabara", "jardim planalto", "vila jardim",
                   "sao sebastiao", "vila sao jose", "higienopolis", "boa vista"],
    "zona leste": ["partenon", "lomba do pinheiro", "agronomia", "jardim carvalho", "bom jesus", "vila joao pessoa",
                   "morro santana", "protasio alves", "santana", "jardim do salso", "mont serrat", "alto petropolis"],
}
REGIOES["sul"], REGIOES["norte"], REGIOES["leste"] = REGIOES["zona sul"], REGIOES["zona norte"], REGIOES["zona leste"]

_EXPANDE = [(r"\bjd\b", "jardim"), (r"\bsto\b", "santo"), (r"\bsta\b", "santa"), (r"\bs\b", "sao")]


def _limpa(txt: str) -> str:
    t = norm(txt)
    for a, b in _EXPANDE:
        t = re.sub(a, b, t)
    t = re.sub(r"\b(bairro|regiao|zona|area|proximo|perto)\s+(?:de|do|da|dos|das)\s+", "", t)
    t = re.sub(r"^(?:o|a|os|as|no|na|nos|nas|em|de|do|da|dos|das)\s+", "", t).strip()
    return t


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


class Gazetteer:
    """Resolve texto livre em bairro(s), região ou ponto. Nenhuma chamada externa no caminho comum."""

    def __init__(self, bairros: pd.DataFrame, geocache_path=ARQ_GEOCACHE):
        self.b = bairros.set_index("bairro_key", drop=False)
        self.chaves = [k for k in self.b.index if isinstance(k, str) and k]
        self.cache_path = geocache_path
        self.cache = json.load(open(geocache_path, encoding="utf-8")) if os.path.exists(geocache_path) else {}
        self._ultimo_nominatim = 0.0

    def nome(self, chave):
        return self.b.loc[chave, "bairro"] if chave in self.b.index else titulo_bairro(chave)

    def centro(self, chave):
        if chave not in self.b.index:
            return None
        r = self.b.loc[chave]
        return (float(r["lat"]), float(r["lon"])) if pd.notna(r["lat"]) else None

    # -- bairros citados dentro de uma frase inteira ("quero morar no centro perto do parcão")
    def bairros_no_texto(self, texto: str):
        t = " " + _limpa_frase(texto) + " "
        achados = []
        termos = {k: k for k in self.chaves}
        termos.update({a: v for a, v in ALIASES.items() if v in self.b.index})
        for termo in sorted(termos, key=len, reverse=True):  # mais longo primeiro
            if re.search(rf"(?<![a-z0-9]){re.escape(termo)}(?![a-z0-9])", t):
                chave = termos[termo]
                t = re.sub(rf"(?<![a-z0-9]){re.escape(termo)}(?![a-z0-9])", " ", t)  # não reaproveita o trecho
                if chave not in achados:
                    achados.append(chave)
        return achados

    def regioes_no_texto(self, texto: str):
        t = " " + norm(texto) + " "
        return [r for r in ("zona sul", "zona norte", "zona leste") if f" {r} " in t]

    def resolver(self, texto: str, permitir_rede=True):
        """-> dict(tipo, nome, lat, lon, bairros) ou None. Ordem: alias/bairro > região > fuzzy > OSM."""
        t = _limpa(texto)
        if not t:
            return None
        if t in ALIASES and ALIASES[t] in self.b.index:
            return self._como_bairro(ALIASES[t])
        if t in self.b.index:
            return self._como_bairro(t)
        if t in REGIOES:
            ks = [k for k in REGIOES[t] if k in self.b.index]
            lat = np.nanmean([self.centro(k)[0] for k in ks if self.centro(k)]) if ks else None
            lon = np.nanmean([self.centro(k)[1] for k in ks if self.centro(k)]) if ks else None
            return {"tipo": "regiao", "nome": t.title(), "lat": lat, "lon": lon, "bairros": ks}
        melhor = difflib.get_close_matches(t, self.chaves + list(ALIASES), n=1, cutoff=0.84)
        if melhor:
            k = ALIASES.get(melhor[0], melhor[0])
            if k in self.b.index:
                return self._como_bairro(k)
        return self.geocodificar(texto) if permitir_rede else None

    def _como_bairro(self, chave):
        c = self.centro(chave)
        return {"tipo": "bairro", "nome": self.nome(chave), "lat": c[0] if c else None,
                "lon": c[1] if c else None, "bairros": [chave]}

    def geocodificar(self, texto: str):
        """Ponto de referência qualquer (shopping, faculdade, rua) via Nominatim, com cache em disco."""
        chave = norm(texto)
        if chave in self.cache:
            r = self.cache[chave]
            return r and {**r, "tipo": "ponto", "bairros": []}
        espera = 1.1 - (time.time() - self._ultimo_nominatim)
        if espera > 0:
            time.sleep(espera)  # política do Nominatim: 1 requisição por segundo
        self._ultimo_nominatim = time.time()
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search", headers=UA, timeout=20, params={
                "q": f"{texto}, Porto Alegre, RS", "format": "jsonv2", "limit": 1, "countrycodes": "br",
                "viewbox": f"{BBOX_POA[0]},{BBOX_POA[3]},{BBOX_POA[2]},{BBOX_POA[1]}", "bounded": 1})
            r.raise_for_status()
            dados = r.json()
        except Exception:
            return None  # sem cache: tenta de novo na próxima
        achado = None
        if dados:
            achado = {"nome": dados[0].get("name") or dados[0]["display_name"].split(",")[0],
                      "lat": float(dados[0]["lat"]), "lon": float(dados[0]["lon"])}
        self.cache[chave] = achado
        json.dump(self.cache, open(self.cache_path, "w", encoding="utf-8"), ensure_ascii=False)
        return achado and {**achado, "tipo": "ponto", "bairros": []}


def _limpa_frase(txt: str) -> str:
    t = norm(txt)
    for a, b in _EXPANDE[:3]:
        t = re.sub(a, b, t)
    return t


# ------------------------------------------------------------------ tabela de bairros
def _geom(g):
    from shapely.geometry import shape
    if not g:
        return None
    s = shape(g)
    s = s if s.is_valid else s.buffer(0)
    return None if s.is_empty else s


def _baixar(url, nome):
    feicoes, offset = [], 0
    for _ in range(100):
        r = requests.get(url, headers=UA, timeout=60, params={
            "where": "1=1", "outFields": "*", "returnGeometry": "true", "outSR": 4326, "f": "geojson",
            "resultRecordCount": 2000, "resultOffset": offset})
        r.raise_for_status()
        js = r.json()
        if js.get("error"):
            raise RuntimeError(f"GeoPOA {nome}: {js['error'].get('message')}")
        lote = js.get("features", [])
        feicoes += lote
        if not lote or (len(lote) < 2000 and not js.get("exceededTransferLimit")):
            break
        offset += len(lote)
    if not feicoes:
        raise RuntimeError(f"GeoPOA {nome}: zero feições")
    return feicoes


ORDEM_RISCO = {"Sem sobreposição": 0, "Baixa": 1, "Médio": 2, "Alto": 3}


def _classe_cprm(v):
    c = norm(v)
    return {"alto": "Alto", "medio": "Médio", "baixa": "Baixa", "baixo": "Baixa"}.get(c, "Baixa")


def construir_bairros(chaves_csv, destino=ARQ_BAIRROS, log=print):
    """Gera bairros_poa.csv: ponto central + classe máxima de inundação CPRM por bairro (GeoPOA, grátis).
    Bairros do CSV que o GeoPOA não conhece são localizados pelo Nominatim."""
    linhas = {}
    try:
        feic_b, feic_r = _baixar(URL_BAIRROS, "bairros"), _baixar(URL_CPRM, "inundações CPRM")
        risco = [(g, _classe_cprm((f.get("properties") or {}).get("classe")))
                 for f in feic_r if (g := _geom(f.get("geometry"))) is not None]
        for f in feic_b:
            p = f.get("properties") or {}
            nome = p.get("nome") or p.get("NOME") or p.get("bairro") or p.get("BAIRRO")
            g = _geom(f.get("geometry"))
            if not nome or g is None:
                continue
            chave = ALIASES.get(norm(nome), norm(nome))
            classes = [c for gr, c in risco if g.intersects(gr)]
            ponto = g.representative_point()  # sempre dentro do polígono, ao contrário do centroide
            linhas[chave] = {"bairro": str(nome).strip(), "bairro_key": chave, "lat": ponto.y, "lon": ponto.x,
                             "risco_enchente": max(classes, key=ORDEM_RISCO.get) if classes else "Sem sobreposição",
                             "fonte": "GeoPOA"}
        log(f"GeoPOA: {len(linhas)} bairros com polígono e classe de inundação.")
    except Exception as e:
        log(f"GeoPOA indisponível ({e}). Usando só o OpenStreetMap para localizar os bairros.")

    faltam = [k for k in chaves_csv if k and k not in linhas]
    if faltam:
        gz = Gazetteer(pd.DataFrame({"bairro": [], "bairro_key": [], "lat": [], "lon": []}))
        falhas_seguidas = 0
        for k in faltam:
            r = gz.geocodificar(f"bairro {titulo_bairro(k)}") if falhas_seguidas < 5 else None  # sem rede: não insiste
            falhas_seguidas = 0 if r else falhas_seguidas + 1
            linhas[k] = {"bairro": titulo_bairro(k), "bairro_key": k, "lat": r["lat"] if r else np.nan,
                         "lon": r["lon"] if r else np.nan, "risco_enchente": "Não verificado",
                         "fonte": "OpenStreetMap" if r else "sem coordenada"}
        log(f"OpenStreetMap: {len(faltam)} bairros completados.")
    df = pd.DataFrame(linhas.values()).sort_values("bairro_key").reset_index(drop=True)
    if df["lat"].notna().mean() < 0.5:
        log("Poucas coordenadas obtidas (sem acesso ao GeoPOA/OpenStreetMap agora?). Nada foi gravado; rode de novo mais tarde.")
    else:
        df.to_csv(destino, index=False)
    return df



def atualizar_bairros(chaves_csv, destino=ARQ_BAIRROS, log=print, max_bairros_geocodificar=30):
    """Carrega o cache e tenta completar bairros sem coordenadas.

    Diferente de ler bairros_poa.csv diretamente, esta função reprocessa as
    coordenadas ausentes a cada execução. Falhas antigas do Nominatim não são
    tratadas como definitivas.
    """
    chaves = sorted({norm(k) for k in chaves_csv if isinstance(k, str) and norm(k)})

    if os.path.exists(destino):
        base = pd.read_csv(destino)
    else:
        base = construir_bairros(chaves, destino=destino, log=log)

    # Compatibilidade com caches antigos ou incompletos.
    for coluna, padrao in (
        ("bairro", ""), ("bairro_key", ""), ("lat", np.nan), ("lon", np.nan),
        ("risco_enchente", "Não verificado"), ("fonte", "sem coordenada")
    ):
        if coluna not in base:
            base[coluna] = padrao

    base["bairro_key"] = base["bairro_key"].map(lambda x: norm(x) if pd.notna(x) else "")
    base["lat"] = pd.to_numeric(base["lat"], errors="coerce")
    base["lon"] = pd.to_numeric(base["lon"], errors="coerce")
    base = base.drop_duplicates("bairro_key", keep="last").copy()

    # Inclui bairros novos que apareceram no CSV depois da criação do cache.
    existentes = set(base["bairro_key"])
    novos = [k for k in chaves if k not in existentes]
    if novos:
        base = pd.concat([
            base,
            pd.DataFrame([{
                "bairro": titulo_bairro(k), "bairro_key": k, "lat": np.nan, "lon": np.nan,
                "risco_enchente": "Não verificado", "fonte": "sem coordenada"
            } for k in novos])
        ], ignore_index=True)

    # O Nominatim respeita intervalo mínimo entre requisições. Usa-se uma
    # única instância para manter esse intervalo e o cache durante a execução.
    vazio = pd.DataFrame(columns=["bairro", "bairro_key", "lat", "lon"])
    gz = Gazetteer(vazio)
    alvo = base["bairro_key"].isin(chaves) & (base["lat"].isna() | base["lon"].isna())
    indices = list(base.index[alvo])[:max_bairros_geocodificar]
    recuperados = 0

    for idx in indices:
        k = base.at[idx, "bairro_key"]
        nome = titulo_bairro(k)
        resultado = None

        # Nomes alternativos ajudam quando a busca literal não retorna bairro.
        for consulta in (nome, f"bairro {nome}"):
            chave_cache = norm(consulta)
            # Um resultado negativo antigo pode ter sido causado por instabilidade.
            if chave_cache in gz.cache and gz.cache[chave_cache] is None:
                del gz.cache[chave_cache]
            resultado = gz.geocodificar(consulta)
            if resultado and resultado.get("lat") is not None and resultado.get("lon") is not None:
                break

        if resultado:
            base.at[idx, "lat"] = float(resultado["lat"])
            base.at[idx, "lon"] = float(resultado["lon"])
            base.at[idx, "fonte"] = "OpenStreetMap"
            recuperados += 1
        else:
            base.at[idx, "fonte"] = "sem coordenada"

    base.loc[base["risco_enchente"].isna(), "risco_enchente"] = "Não verificado"
    base = base.sort_values("bairro_key").reset_index(drop=True)
    base.to_csv(destino, index=False)

    sem_coord = int((base["lat"].isna() | base["lon"].isna()).sum())
    log(f"Coordenadas recuperadas nesta execução: {recuperados}; ainda sem coordenada: {sem_coord}.")
    if len(indices) < int(alvo.sum()):
        log(f"Limite desta execução: {max_bairros_geocodificar} bairros. Os restantes serão tentados na próxima execução.")
    return base


# ------------------------------------------------------------------ entorno (Overpass)
CATEGORIAS = {  # categoria -> [(tag OSM, regex do valor)]
    "mercado": [("shop", "supermarket|convenience")],
    "farmacia": [("amenity", "pharmacy")],
    "escola": [("amenity", "school|kindergarten|college|university")],
    "saude": [("amenity", "hospital|clinic|doctors")],
    "parque": [("leisure", "park|garden")],
    "transporte": [("highway", "bus_stop"), ("railway", "station|tram_stop|subway_entrance")],
    "restaurante": [("amenity", "restaurant|cafe|bar|fast_food")],
    "academia": [("leisure", "fitness_centre")],
}


def _consulta_overpass(lat, lon, raio):
    partes = [f'nwr["{k}"~"^({v})$"](around:{raio},{lat},{lon});' for regras in CATEGORIAS.values() for k, v in regras]
    return f"[out:json][timeout:60];({''.join(partes)});out tags;"


def _classificar_tags(tags):
    return [cat for cat, regras in CATEGORIAS.items()
            if any(re.fullmatch(v, tags.get(k, "")) for k, v in regras)]


def _consultar_overpass_com_retry(lat, lon, raio_m):
    """Consulta os servidores Overpass com até duas tentativas por servidor."""
    consulta = _consulta_overpass(lat, lon, raio_m)
    erros = []

    for url in OVERPASS:
        for tentativa in range(2):
            if tentativa:
                time.sleep(3)  # pequena pausa antes de repetir o mesmo servidor
            try:
                resp = requests.post(
                    url,
                    data={"data": consulta},
                    headers=UA,
                    timeout=(15, 65),
                )
                resp.raise_for_status()
                dados = resp.json()
                if not isinstance(dados, dict) or not isinstance(dados.get("elements"), list):
                    raise ValueError("resposta JSON sem lista 'elements'")
                if dados.get("remark"):
                    raise RuntimeError(str(dados["remark"])[:200])
                return dados["elements"]
            except Exception as erro:
                erros.append(f"{url} ({type(erro).__name__}: {str(erro)[:140]})")

    raise RuntimeError("; ".join(erros))


def construir_entorno(bairros: pd.DataFrame, raio_m=1200, destino=ARQ_ENTORNO, log=print):
    """Conta pontos OSM perto do centro dos bairros; preserva cache e retenta falhas."""
    colunas = ["bairro_key", *CATEGORIAS]
    if os.path.exists(destino):
        existente = pd.read_csv(destino)
        if "bairro_key" in existente:
            existente = existente.drop_duplicates("bairro_key", keep="last").set_index("bairro_key")
            for c in CATEGORIAS:
                if c not in existente:
                    existente[c] = np.nan
        else:
            existente = pd.DataFrame(columns=CATEGORIAS).rename_axis("bairro_key")
    else:
        existente = pd.DataFrame(columns=CATEGORIAS).rename_axis("bairro_key")

    linhas = []
    for r in bairros.dropna(subset=["lat", "lon"]).itertuples():
        # Só reutiliza resultados completos. Linhas com NaN são tentadas novamente.
        if r.bairro_key in existente.index:
            anterior = existente.loc[r.bairro_key]
            if isinstance(anterior, pd.DataFrame):
                anterior = anterior.iloc[-1]
            if anterior[list(CATEGORIAS)].notna().all():
                linhas.append({"bairro_key": r.bairro_key, **anterior[list(CATEGORIAS)].to_dict()})
                continue

        try:
            elementos = _consultar_overpass_com_retry(r.lat, r.lon, raio_m)
            contagem = dict.fromkeys(CATEGORIAS, 0)
            for el in elementos:
                for categoria in _classificar_tags(el.get("tags", {})):
                    contagem[categoria] += 1
        except Exception as erro:
            log(f"  Overpass indisponível para {r.bairro}; será tentado novamente na próxima execução. Detalhe: {erro}")
            contagem = dict.fromkeys(CATEGORIAS, np.nan)

        linhas.append({"bairro_key": r.bairro_key, **contagem})
        # Grava após cada bairro: interrupções não apagam o progresso.
        pd.DataFrame(linhas, columns=colunas).to_csv(destino, index=False)
        time.sleep(1.0)

    df = pd.DataFrame(linhas, columns=colunas)
    if len(df):
        df.to_csv(destino, index=False)
    return df
