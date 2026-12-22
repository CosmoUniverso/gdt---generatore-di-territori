# Generatore di Territori

Motore Python per validare un censimento e generare territori pedonali con controlli di integrità, esportazione Excel e mappe.

Versione del motore `16.0.0rc15.post1`. Il pacchetto pubblico esclude censimenti, coordinate, cache, grafi e risultati operativi privati.

## Installazione

Richiede Python 3.11–3.14.

```bash
python -m venv .venv
python -m pip install -e ".[test]"
territori --help
pytest -q
```

Attivare l'ambiente virtuale prima dell'installazione. Copiare `configs/generic_v16.example.json` in un file locale e impostare percorsi e limiti geografici per il comune. Gli input e le cache vanno forniti localmente.

```bash
territori validate --input data/censimento.xlsx --config configs/comune.json --offline --json
territori generate --input data/censimento.xlsx --config configs/comune.json --run-dir runs/esempio --mode automatic --offline --verify-determinism
territori export --run runs/esempio --config configs/comune.json --cards-static-png --cards-jpg --cards-backs
```

La modalità offline richiede le risorse locali indicate nella configurazione. Il piano prodotto richiede una verifica geografica e operativa prima della stampa.

## Licenza

MIT. Vedere [LICENSE](LICENSE).

Per creare il PDF di stampa dalle schede JPEG

    python scripts/export_print_pdf.py --cards runs/esempio/territory_cards_static_png --output stampa.pdf
