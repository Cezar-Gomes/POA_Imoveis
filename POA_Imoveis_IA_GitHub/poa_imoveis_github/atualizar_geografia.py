# -*- coding: utf-8 -*-
"""Atualização geográfica OFFLINE do app: executar manualmente ou após o scraping.
Este script é o único que consulta GeoPOA, Nominatim e Overpass.
"""
import argparse
import os
import pandas as pd
from poa_dados import carregar_base
import poa_geo as geo

def main():
    p = argparse.ArgumentParser(description="Atualiza bairros, enchentes e entorno de Porto Alegre")
    p.add_argument("--csv", default=os.getenv("POA_CSV", "dados/imoveis_poa_TRATADO.csv"))
    p.add_argument("--raio", type=int, default=1200, help="Raio do entorno em metros")
    args = p.parse_args()
    if not os.path.exists(args.csv):
        raise SystemExit(f"CSV não encontrado: {args.csv}. Rode o scraping/limpeza primeiro.")
    df, rel = carregar_base(args.csv)
    bairros_csv = sorted(df["bairro_key"].dropna().astype(str).unique())
    print(f"Base: {rel['linhas_validas']} anúncios válidos; {len(bairros_csv)} bairros.")
    print("[1/2] Atualizando polígonos, enchentes e coordenadas…")
    bairros = geo.atualizar_bairros(bairros_csv, log=print)
    print("[2/2] Atualizando comércio e serviços (Overpass)…")
    entorno = geo.construir_entorno(bairros, raio_m=args.raio, log=print)
    sem_coord = bairros[bairros[["lat", "lon"]].isna().any(axis=1)] if len(bairros) else bairros
    incompletos = entorno[entorno[list(geo.CATEGORIAS)].isna().any(axis=1)] if len(entorno) else entorno
    print("\nConcluído.")
    print(f"Bairros: {len(bairros)} | sem coordenadas: {len(sem_coord)}")
    if len(sem_coord): print("Sem coordenadas:", ", ".join(sem_coord["bairro"].astype(str)))
    print(f"Entorno incompleto/pendente: {len(incompletos)}")
    print("Arquivos: bairros_poa.csv, entorno_bairros.csv, geocache.json")

if __name__ == "__main__":
    main()
