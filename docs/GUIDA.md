# Guida a GDT — Generatore di Territori

## 1. Scopo

GDT prende un elenco di indirizzi con il numero di famiglie e produce gruppi territoriali pensati per essere percorribili, bilanciati e controllabili. Il programma separa il motore generico dalle regole locali: ogni eccezione comunale deve vivere nella configurazione JSON, non nel codice.

## 2. Struttura minima dei dati

Il foglio Excel deve contenere almeno:

| Campo | Esempio | Obbligatorio |
|---|---|---|
| `Via` | Via Esempio | sì |
| `Civico` | 12/A | sì |
| `N. famiglie` | 18 | sì |
| `Zona` | Zona Nord | consigliato |
| latitudine/longitudine | 45.000, 9.000 | dipende dal flusso |

Il nome del foglio e le colonne sono configurabili in `input` dentro il file JSON.

## 3. Preparare la configurazione

Copia il modello:

```bash
cp configs/generic_v16.example.json configs/comune.json
```

Modifica almeno:

- `municipality.id`, `name`, `country`, `timezone`;
- `input.sheet` e la mappatura delle colonne;
- `service_bbox`, cioè l'area geografica ammessa;
- `targets`, cioè famiglie ideali e limiti accettabili;
- i percorsi in `paths`.

Le regole locali disponibili includono merge di componenti, coordinate manuali, territori speciali, alias stradali e allegati forzati. Ogni regola deve essere motivata e testabile.

## 4. Validare prima di generare

```bash
territori doctor --config configs/comune.json --json
territori validate --input data/censimento.xlsx --config configs/comune.json --offline --json
```

Correggi tutti gli errori bloccanti prima della generazione. Non usare una run incompleta come output operativo.

## 5. Generare una run

```bash
territori generate \
  --input data/censimento.xlsx \
  --config configs/comune.json \
  --run-dir runs/2026-01-01 \
  --mode automatic \
  --offline \
  --verify-determinism
```

Modalità disponibili:

- `strict`: interrompe il flusso quando mancano dati o invarianti;
- `automatic`: applica solo correzioni considerate sicure;
- `exploratory`: amplia la ricerca e deve essere revisionata con più attenzione.

## 6. Controllare gli output

Una run può contenere:

- `Territori_v16.xlsx`;
- `topology_v16.html`;
- `report_v16.json` e report Markdown;
- `review_queue.json/csv`;
- `run_manifest.json`;
- directory GeoJSON;
- schede PNG fronte/retro.

Verifica almeno:

1. nessuna famiglia persa o duplicata;
2. nessuna unità valida non assegnata;
3. nessuna disconnessione non approvata;
4. eccezioni locali dichiarate nel report;
5. coda di revisione esaminata;
6. determinismo confermato quando richiesto.

## 7. Generare le schede PNG

```bash
territori export \
  --run runs/2026-01-01 \
  --config configs/comune.json \
  --cards-static-png \
  --cards-backs
```

Il fronte mostra una piantina pulita con gli indirizzi evidenziati; il retro riporta l'elenco degli indirizzi e delle famiglie. Le tile OpenStreetMap richiedono rete al primo utilizzo, salvo cache già disponibile.

## 8. Test

```bash
pytest -q
```

Per aggiungere una regola locale, crea anche una regressione sintetica che non contenga dati reali.

## 9. Sicurezza e pubblicazione

Prima di ogni push:

```bash
git status
git diff --cached
```

Controlla che non siano presenti file `.xlsx`, `.sqlite`, `.graphml`, `.npz`, mappe generate, coordinate operative, token o directory `runs/` e `data/`.

## 10. Limiti

La qualità dipende dalla qualità delle coordinate e della rete pedonale. Un gate superato non equivale automaticamente a una validazione operativa: la revisione visiva e locale resta necessaria.
