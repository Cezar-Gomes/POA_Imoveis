# -*- coding: utf-8 -*-
"""Atualização geográfica OFFLINE do app: executar manualmente após o scraping.
Este script é o único que consulta GeoPOA, Nominatim e Overpass.
"""
import argparse
import os
import pandas as pd
import poa_geo as geo


def carregar_base_scrapping(caminho: str):
    """Lê o CSV gerado pelo Scrapping & Formatação (ou já tratado) e garante bairro_key."""
    df = pd.read_csv(caminho)
    df.columns = [c.strip() for c in df.columns]

    if "bairro_key" in df.columns:
        chave = df["bairro_key"].map(lambda x: geo.norm(x) if pd.notna(x) else "")
    elif "bairro" in df.columns:
        chave = df["bairro"].map(lambda x: geo.norm(x) if pd.notna(x) else "")
    else:
        raise SystemExit("CSV não tem coluna 'bairro' nem 'bairro_key'.")

    # normaliza, funde apelidos básicos ("centro" -> "centro historico") e remove vazios
    chave = chave.replace("", pd.NA).replace(geo.FUNDIR_BAIRROS)
    df["bairro_key"] = chave

    if "preco" in df.columns:
        preco = pd.to_numeric(df["preco"], errors="coerce")
        validos = int((df["bairro_key"].notna() & preco.gt(0)).sum())
    else:
        validos = int(df["bairro_key"].notna().sum())

    rel = {"linhas_brutas": len(df), "linhas_validas": validos}
    return df, rel


def main():
    default_csv = os.getenv("POA_CSV", "imoveis_poa_TRATADO.csv")
    # se não existir o tratado, tenta o caminho padrão exportado pelo notebook
    if not os.path.exists(default_csv) and os.path.exists("coleta_poa_v6/imoveis_poa.csv"):
        default_csv = "coleta_poa_v6/imoveis_poa.csv"

    p = argparse.ArgumentParser(description="Atualiza bairros, enchentes e entorno de Porto Alegre")
    p.add_argument("--csv", default=default_csv, help="CSV gerado pelo Scrapping & Formatação")
    p.add_argument("--raio", type=int, default=1200, help="Raio do entorno em metros")
    args = p.parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(f"CSV não encontrado: {args.csv}. Rode o scraping/formatação primeiro.")

    df, rel = carregar_base_scrapping(args.csv)
    bairros_csv = sorted(df["bairro_key"].dropna().astype(str).unique())
    print(f"Base: {rel['linhas_validas']} anúncios com bairro/preço; {len(bairros_csv)} bairros.")

    print("[1/2] Atualizando polígonos, enchentes e coordenadas…")
    bairros = geo.atualizar_bairros(bairros_csv, log=print)

    print("[2/2] Atualizando comércio e serviços (Overpass)…")
    entorno = geo.construir_entorno(bairros, raio_m=args.raio, log=print)

    sem_coord = bairros[bairros[["lat", "lon"]].isna().any(axis=1)] if len(bairros) else bairros
    incompletos = entorno[entorno[list(geo.CATEGORIAS)].isna().any(axis=1)] if len(entorno) else entorno

    print("\nConcluído.")
    print(f"Bairros: {len(bairros)} | sem coordenadas: {len(sem_coord)}")
    if len(sem_coord):
        print("Sem coordenadas:", ", ".join(sem_coord["bairro"].astype(str)))
    print(f"Entorno incompleto/pendente: {len(incompletos)}")
    print("Arquivos: bairros_poa.csv, entorno_bairros.csv, geocache.json")


if __name__ == "__main__":
    main()
