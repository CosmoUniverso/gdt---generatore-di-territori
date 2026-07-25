# GDT — Generatore di Territori

GDT è un progetto Python per trasformare un censimento di indirizzi in territori pedonali verificabili, bilanciati e riproducibili.

La repository pubblica contiene **solo codice, test, schemi e configurazioni di esempio**. Non include censimenti reali, coordinate private, cache di geocodifica, grafi pedonali, report operativi o output comunali.

## Funzioni principali

- validazione dello schema Excel e della configurazione comunale;
- normalizzazione e controllo degli indirizzi;
- costruzione e rifinitura deterministica dei territori;
- verifiche di integrità, bilanciamento e connettività;
- esportazione Excel, HTML, GeoJSON e schede PNG fronte/retro;
- report di revisione e confronto tra run;
- modalità offline e seed riproducibile.

## Requisiti

- Python 3.11–3.14;
- Windows, Linux o macOS;
- dati di ingresso conformi allo schema documentato.

## Installazione

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

## Primo controllo

```bash
territori --help
territori doctor --config configs/generic_v16.example.json --json
pytest -q
```

## Flusso tipico

```bash
territori validate \
  --input data/censimento.xlsx \
  --config configs/comune.json \
  --offline \
  --json

territori generate \
  --input data/censimento.xlsx \
  --config configs/comune.json \
  --run-dir runs/esempio \
  --mode automatic \
  --offline \
  --verify-determinism

territori export \
  --run runs/esempio \
  --config configs/comune.json \
  --cards-static-png \
  --cards-backs
```

## Documentazione

- [Guida completa](docs/GUIDA.md)
- [Schede statiche fronte/retro](docs/TERRITORY_CARDS_STATIC_PNG.md)
- [Configurazione generica](configs/generic_v16.example.json)
- [Schema JSON](schemas/municipality-config-v2.schema.json)

## Privacy

Non pubblicare mai nella repository:

- censimenti reali o fogli Excel compilati;
- coordinate associate a famiglie o civici privati;
- cache SQLite, grafi GraphML e matrici NPZ;
- chiavi API, credenziali o file `.env`;
- report e mappe ottenuti da dati operativi.

La `.gitignore` inclusa blocca le estensioni e le directory più comuni, ma la responsabilità finale resta di chi effettua il commit.

## Stato del progetto

Questa è una release candidate pubblica orientata alla revisione tecnica. Il software non sostituisce il controllo geografico e operativo umano prima della pubblicazione di un piano territoriale.

## Licenza

MIT. Vedi [LICENSE](LICENSE).
