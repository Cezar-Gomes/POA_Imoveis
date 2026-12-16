# -*- coding: utf-8 -*-
"""Motor determinístico: aplica requisitos, mostra o funil, sugere flexibilizações e ranqueia.

A IA (poa_ia.py) só traduz conversa em requisitos e explica o resultado. Quem filtra, conta e ordena é
este módulo, em cima do CSV, então nada do que aparece na tela é inventado pelo modelo.
"""
import copy

import numpy as np
import pandas as pd

from poa_dados import titulo_bairro
from poa_geo import CATEGORIAS, RAIO_FOLGA_KM, haversine_km

NOMES_BAIRRO = {}  # chave -> nome com acento (preenchido pelo app a partir do GeoPOA)


def nome_bairro(k):
    return NOMES_BAIRRO.get(k) or titulo_bairro(k)


REQ_VAZIO = {
    "finalidade": None,          # "aluguel" | "venda"
    "uso": "residencial",        # "residencial" | "comercial" | "terreno"
    "tipos": [], "bairros": [],  # tipos canônicos e chaves de bairro
    "preco_min": None, "preco_max": None,
    "quartos_min": None, "banheiros_min": None, "vagas_min": None,
    "area_min": None, "area_max": None,
    "mobiliado": False, "aceita_pet": False,
    "referencia": None,          # {"nome","lat","lon","raio_km"}
    "evitar_enchente": None,     # None | "alto" | "medio"
    "entorno": [],               # categorias de CATEGORIAS que o usuário valoriza
    "prioridade": "equilibrado", # equilibrado | preco | espaco | localizacao | entorno
    "incluir_sem_dado": True,
}
PRIORIDADES = {
    #               preço  espaço  local. entorno segur. dados
    "equilibrado": (0.25, 0.15, 0.20, 0.15, 0.15, 0.10),
    "preco":       (0.50, 0.10, 0.15, 0.10, 0.10, 0.05),
    "espaco":      (0.15, 0.45, 0.15, 0.10, 0.10, 0.05),
    "localizacao": (0.15, 0.10, 0.45, 0.15, 0.10, 0.05),
    "entorno":     (0.15, 0.10, 0.15, 0.45, 0.10, 0.05),
}
RISCO_NOTA = {"Sem sobreposição": 1.0, "Baixa": 0.8, "Médio": 0.4, "Alto": 0.0, "Não verificado": 0.5}
ROTULO_CAT = {"mercado": "mercados", "farmacia": "farmácias", "escola": "escolas", "saude": "unidades de saúde",
              "parque": "parques", "transporte": "pontos de transporte", "restaurante": "restaurantes/cafés",
              "academia": "academias"}


def novo_req(**kw):
    r = copy.deepcopy(REQ_VAZIO)
    r.update(kw)
    return r


# ------------------------------------------------------------------ preparação (uma vez por sessão)
def enriquecer(df: pd.DataFrame, bairros: pd.DataFrame | None, entorno: pd.DataFrame | None) -> pd.DataFrame:
    df = df.copy()
    if bairros is not None and len(bairros):
        df = df.merge(bairros[["bairro_key", "lat", "lon", "risco_enchente"]].rename(
            columns={"lat": "lat_bairro", "lon": "lon_bairro"}), on="bairro_key", how="left")
    else:
        df[["lat_bairro", "lon_bairro"]] = np.nan
        df["risco_enchente"] = "Não verificado"
    df["risco_enchente"] = df["risco_enchente"].fillna("Não verificado")

    cats = list(CATEGORIAS)
    if entorno is not None and len(entorno):
        pct = entorno.set_index("bairro_key")[cats].rank(pct=True)  # posição do bairro entre os bairros
        df = df.merge(entorno, on="bairro_key", how="left")
        df = df.merge(pct.add_prefix("pct_").reset_index(), on="bairro_key", how="left")
    for c in cats:
        for pref in ("", "pct_"):
            if pref + c not in df:
                df[pref + c] = np.nan

    seg = df.groupby(["finalidade", "uso", "tipo"])
    df["seg_med_m2"] = seg["preco_m2"].transform("median")
    df["seg_pct_m2"] = seg["preco_m2"].rank(pct=True)
    df["seg_pct_preco"] = seg["preco"].rank(pct=True)
    df["seg_pct_area"] = seg["area_m2"].rank(pct=True)
    base = df[["quartos", "banheiros", "vagas", "area_m2", "rua"]].notna().mean(axis=1)
    df["completude"] = base
    return df


# ------------------------------------------------------------------ filtros
def _mascaras(df, req):
    """Lista ordenada de (id, rótulo humano, máscara, campos_do_req_que_ela_usa)."""
    ok = req["incluir_sem_dado"]
    m = []

    def add(i, rotulo, mask, campos):
        m.append((i, rotulo, mask.fillna(False) if hasattr(mask, "fillna") else mask, campos))

    add("finalidade", f"finalidade: {req['finalidade']}", df["finalidade"] == req["finalidade"], ["finalidade"]) \
        if req["finalidade"] else None
    if req["uso"] != "qualquer":
        add("uso", f"uso: {req['uso']}", df["uso"] == req["uso"], ["uso"])
    add("valido", "anúncio com preço/área plausíveis", df["valido"], [])
    if req["tipos"]:
        add("tipos", "tipo: " + ", ".join(req["tipos"]), df["tipo"].isin(req["tipos"]), ["tipos"])
    if req["bairros"]:
        add("bairros", "bairro: " + (", ".join(nome_bairro(k) for k in req["bairros"]) if len(req["bairros"]) <= 3
                                      else f"{len(req['bairros'])} bairros"), df["bairro_key"].isin(req["bairros"]), ["bairros"])
    if req["preco_min"] is not None:
        add("preco_min", f"preço ≥ R$ {req['preco_min']:,.0f}".replace(",", "."), df["preco"] >= req["preco_min"], ["preco_min"])
    if req["preco_max"] is not None:
        add("preco_max", f"preço ≤ R$ {req['preco_max']:,.0f}".replace(",", "."), df["preco"] <= req["preco_max"], ["preco_max"])
    for campo, col, rot in (("quartos_min", "quartos", "quartos"), ("banheiros_min", "banheiros", "banheiros"),
                            ("vagas_min", "vagas", "vagas"), ("area_min", "area_m2", "m²")):
        if req[campo]:
            mask = df[col] >= req[campo]
            add(campo, f"{rot} ≥ {req[campo]:g}", mask | (df[col].isna() if ok else False), [campo])
    if req["area_max"]:
        add("area_max", f"área ≤ {req['area_max']:g} m²", (df["area_m2"] <= req["area_max"]) | (df["area_m2"].isna() & ok), ["area_max"])
    if req["mobiliado"]:
        add("mobiliado", "mobiliado/semimobiliado", df["mobiliado"].isin(["sim", "semi"]), ["mobiliado"])
    if req["aceita_pet"]:
        add("aceita_pet", "aceita pets", df["aceita_pet"] == True, ["aceita_pet"])  # noqa: E712
    if req["evitar_enchente"]:
        ruins = {"alto": ["Alto"], "medio": ["Alto", "Médio"]}[req["evitar_enchente"]]
        add("enchente", "bairro fora de mancha de inundação " + "/".join(ruins), ~df["risco_enchente"].isin(ruins), ["evitar_enchente"])
    ref = req["referencia"]
    if ref and ref.get("lat") is not None:
        d = haversine_km(df["lat_bairro"], df["lon_bairro"], ref["lat"], ref["lon"])
        df["dist_ref_km"] = d
        raio = ref["raio_km"] + RAIO_FOLGA_KM
        add("referencia", f"até {ref['raio_km']:g} km de {ref['nome']}", pd.Series(d <= raio, index=df.index), ["referencia"])
    return m


def _limpar_campos(req, campos):
    r = copy.deepcopy(req)
    for c in campos:
        r[c] = REQ_VAZIO[c]
    return r


def buscar(df: pd.DataFrame, req: dict, ordenar="score") -> dict:
    df = df.copy()
    crit = _mascaras(df, req)
    funil, atual = [("Base completa", len(df))], pd.Series(True, index=df.index)
    for _, rotulo, mask, _ in crit:
        atual &= mask
        funil.append((rotulo, int(atual.sum())))
    res = df[atual].copy()

    # o que mudaria se eu afrouxasse cada exigência? (cada uma tirada isoladamente)
    relax = []
    for i, rotulo, _, campos in crit:
        if not campos or i in ("finalidade", "uso"):
            continue
        outras = pd.Series(True, index=df.index)
        for j, _, mk, _ in crit:
            if j != i:
                outras &= mk
        ganho = int(outras.sum()) - len(res)
        if ganho > 0:
            relax.append({"rotulo": f"Tirar “{rotulo}”", "ganho": ganho, "patch": {c: REQ_VAZIO[c] for c in campos}})
    if req["preco_max"]:
        novo = round(req["preco_max"] * 1.15, -1)
        n = int(((df["preco"] <= novo) & _juntar(crit, ignorar="preco_max", df=df)).sum()) - len(res)
        if n > 0:
            relax.append({"rotulo": f"Subir o teto para R$ {novo:,.0f}".replace(",", "."), "ganho": n, "patch": {"preco_max": novo}})
    ref = req["referencia"]
    if ref and ref.get("lat") is not None:
        novo = ref["raio_km"] + 1.0
        n = int(((df["dist_ref_km"] <= novo + RAIO_FOLGA_KM) & _juntar(crit, ignorar="referencia", df=df)).sum()) - len(res)
        if n > 0:
            relax.append({"rotulo": f"Ampliar o raio para {novo:g} km", "ganho": n,
                          "patch": {"referencia": {**ref, "raio_km": novo}}})
    relax.sort(key=lambda x: -x["ganho"])

    if len(res):
        res = pontuar(res, req)
    res = ordenar_resultados(res, ordenar)
    return {"df": res, "funil": funil, "relaxamentos": relax[:5], "stats": estatisticas(res),
            "avisos": avisos(df, res, req)}


def _juntar(crit, ignorar, df):
    m = pd.Series(True, index=df.index)
    for i, _, mk, _ in crit:
        if i != ignorar:
            m &= mk
    return m


# ------------------------------------------------------------------ ranking
def pontuar(res: pd.DataFrame, req: dict) -> pd.DataFrame:
    w = np.array(PRIORIDADES.get(req["prioridade"], PRIORIDADES["equilibrado"]), dtype=float)
    if req["entorno"]:
        w[3] += 0.15
    if req["evitar_enchente"]:
        w[4] += 0.15
    if req["referencia"]:
        w[2] += 0.15
    w /= w.sum()

    preco = 1 - res["seg_pct_m2"].fillna(res["seg_pct_preco"]).fillna(0.5)
    # R$/m² absurdamente fora do segmento costuma ser erro de área/preço no anúncio: não premiar
    res["suspeito"] = _suspeito(res)
    preco = preco.where(~res["suspeito"], 0.4)
    espaco = res["seg_pct_area"].fillna(0.5)
    ref = req["referencia"]
    if ref and "dist_ref_km" in res:
        loc = (1 - res["dist_ref_km"] / (ref["raio_km"] + RAIO_FOLGA_KM)).clip(0, 1)
    else:
        loc = pd.Series(1.0 if req["bairros"] else 0.5, index=res.index)
    cols = [f"pct_{c}" for c in (req["entorno"] or list(CATEGORIAS))]
    entorno = res[cols].mean(axis=1).fillna(0.5)
    seguranca = res["risco_enchente"].map(RISCO_NOTA).fillna(0.5)
    dados = res["completude"].fillna(0)
    comps = np.vstack([preco, espaco, loc, entorno, seguranca, dados]).T
    res["score"] = (comps @ w * 100).round(0)
    return res


def _suspeito(res):
    r = res["preco_m2"] / res["seg_med_m2"]
    return ((r < 0.35) | (r > 3.0)).fillna(False)


def motivos(r, req) -> list:
    out = []
    if r.get("suspeito"):
        out.append("R$/m² muito fora do padrão do segmento: confira área e preço no anúncio")
    if pd.notna(r.get("preco_m2")) and pd.notna(r.get("seg_med_m2")) and r["seg_med_m2"] > 0:
        dif = r["preco_m2"] / r["seg_med_m2"] - 1
        if 0.08 <= abs(dif) and not r.get("suspeito"):
            out.append(f"R$/m² {abs(dif):.0%} {'abaixo' if dif < 0 else 'acima'} da mediana de "
                       f"{r['tipo'].lower()} ({r['finalidade']}): R$ {r['seg_med_m2']:,.0f}/m²".replace(",", "."))
    ref = req["referencia"]
    if ref and pd.notna(r.get("dist_ref_km")):
        out.append(f"≈ {r['dist_ref_km']:.1f} km de {ref['nome']} (do centro do bairro; o anúncio não tem endereço exato)")
    cats = req["entorno"] or [c for c in ("mercado", "farmacia", "transporte") if pd.notna(r.get(c))]
    partes = [f"{int(r[c])} {ROTULO_CAT[c]}" for c in cats if pd.notna(r.get(c))]
    if partes:
        out.append("Entorno do bairro (1,2 km, OpenStreetMap): " + ", ".join(partes))
    if r["risco_enchente"] in ("Sem sobreposição",):
        out.append("Bairro sem mancha de inundação CPRM")
    elif r["risco_enchente"] in ("Alto", "Médio", "Baixa"):
        out.append(f"Bairro intersecta mancha de inundação {r['risco_enchente'].lower()}: confira a rua")
    faltam = [n for n, c in (("banheiros", "banheiros"), ("vagas", "vagas"), ("área", "area_m2")) if pd.isna(r.get(c))]
    if faltam:
        out.append("Anúncio não informa: " + ", ".join(faltam))
    return out[:5]


def ordenar_resultados(res: pd.DataFrame, modo: str) -> pd.DataFrame:
    if res.empty:
        return res
    chave = {"score": ("score", False), "preco": ("preco", True), "preco_m2": ("preco_m2", True),
             "area": ("area_m2", False), "distancia": ("dist_ref_km", True)}.get(modo, ("score", False))
    if chave[0] not in res:
        chave = ("score", False)
    return res.sort_values(chave[0], ascending=chave[1], na_position="last")


# ------------------------------------------------------------------ estatísticas e avisos
def estatisticas(res: pd.DataFrame) -> dict:
    if res.empty:
        return {"n": 0}
    return {"n": len(res), "preco_mediano": float(res["preco"].median()),
            "preco_p25": float(res["preco"].quantile(.25)), "preco_p75": float(res["preco"].quantile(.75)),
            "preco_m2_mediano": float(res["preco_m2"].median()) if res["preco_m2"].notna().any() else None,
            "bairros_top": res["bairro"].value_counts().head(5).to_dict()}


def avisos(base, res, req) -> list:
    av = []
    if req["mobiliado"]:
        cob = base["mobiliado"].notna().mean()
        av.append(f"Só {cob:.0%} dos anúncios informam se são mobiliados; os demais ficaram de fora.")
    if req["aceita_pet"]:
        cob = base["aceita_pet"].notna().mean()
        av.append(f"Só {cob:.1%} dos anúncios informam se aceitam pets (apenas QuintoAndar); o filtro é muito restritivo.")
    for campo, col, nome in (("banheiros_min", "banheiros", "banheiros"), ("vagas_min", "vagas", "vagas")):
        if req[campo] and len(res):
            sem = res[col].isna().mean()
            if sem > 0.05:
                av.append(f"{sem:.0%} dos resultados não informam {nome}; foram mantidos porque o dado está ausente, não porque atendem.")
    ref = req["referencia"]
    if ref and ref.get("lat") is not None:
        av.append("Distâncias usam o ponto central do bairro: os anúncios do CSV não trazem endereço com número.")
    if req["referencia"] is None and req["entorno"] and base["mercado"].isna().all():
        av.append("Dados de entorno (OpenStreetMap) ainda não foram gerados; o critério não influenciou o ranking.")
    return av
