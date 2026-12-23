"""
Baixa do FRED as séries do BIS para o painel internacional.

Para cada país:
  Q{ISO2}PAM770A  crédito total ao setor privado não financeiro, % do PIB
  Q{ISO2}HAM770A  crédito às famílias, % do PIB
  Q{ISO2}R628BIS  preço real de imóveis residenciais (índice)

Uso:  python baixar_fred_bis_paises.py
Saída: pasta ./dados_bis_fred/ com bis_credito_paises.csv (formato longo) e relatorio.txt
Requisitos: pandas
"""
import io
import time
import urllib.request
from pathlib import Path

import pandas as pd

PAISES = ["AR", "AU", "AT", "BE", "BR", "CA", "CL", "CN", "CO", "CZ", "DK", "FI", "FR", "DE",
          "GR", "HK", "HU", "IN", "ID", "IE", "IL", "IT", "JP", "KR", "LU", "MY", "MX", "NL",
          "NZ", "NO", "PL", "PT", "RU", "SA", "SG", "ZA", "ES", "SE", "CH", "TH", "TR", "GB",
          "US", "XM"]
SERIES = {"credito_privado": "Q{}PAM770A", "credito_familias": "Q{}HAM770A", "imoveis_real": "Q{}R628BIS"}
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
OUT = Path("dados_bis_fred")


def baixar(codigo):
    for i in range(3):
        try:
            with urllib.request.urlopen(URL.format(codigo), timeout=60) as r:
                df = pd.read_csv(io.StringIO(r.read().decode("utf-8")))
            df.columns = ["date", "valor"]
            df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
            return df.dropna()
        except Exception as e:  # noqa: BLE001
            erro = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(str(erro))


def main():
    OUT.mkdir(exist_ok=True)
    partes, ok, falhas = [], [], []
    for p in PAISES:
        for nome, padrao in SERIES.items():
            cod = padrao.format(p)
            try:
                df = baixar(cod)
            except RuntimeError as e:
                falhas.append(f"{cod}: {e}")
                print("FALHOU", cod)
                continue
            df["pais"], df["serie"], df["codigo"] = p, nome, cod
            partes.append(df)
            ok.append(f"{cod} {df.date.min()} a {df.date.max()}")
            print("ok    ", cod)
    pd.concat(partes).to_csv(OUT / "bis_credito_paises.csv", index=False)
    (OUT / "relatorio.txt").write_text("Baixadas:\n" + "\n".join(ok) + "\n\nFalhas:\n" + "\n".join(falhas), encoding="utf-8")
    print(f"\n{len(ok)} séries baixadas, {len(falhas)} falhas.")


if __name__ == "__main__":
    main()
