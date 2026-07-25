# Schede territorio statiche OSM — fronte e retro

La RC11 genera automaticamente una coppia di immagini per ogni territorio:

```text
territorio_001_front.png   # piantina
territorio_001_back.png    # elenco degli indirizzi
```

## Piantina frontale

Il renderer RC11:

- non usa più l'intestazione o i bordi rossi;
- usa una grafica neutra e pulita;
- evidenzia ogni indirizzo con un marker blu numerato;
- riporta i civici vicino ai marker quando lo spazio lo consente;
- mostra sempre l'elenco delle vie del territorio in un pannello neutro;
- sovrappone anche i nomi delle vie principali sulla piantina;
- usa un'inquadratura più stretta rispetto alla RC10;
- mantiene un contesto di quartiere per i territori composti da un solo indirizzo;
- compone i tile su una superficie separata, eliminando il bug che copriva l'intestazione;
- conserva l'attribuzione OpenStreetMap.

## Retro

Il retro contiene:

- numero del territorio;
- totale indirizzi e famiglie;
- elenco completo degli indirizzi;
- famiglie per indirizzo;
- numerazione corrispondente ai marker della piantina.

Il censimento reale corrente contiene al massimo 30 indirizzi per territorio, quindi il layout a due colonne entra in una singola immagine retro.

## Generazione dentro una run completa

```bash
territori generate \
  --input Censimento_corretto_v13.xlsx \
  --config configs/missaglia_v16.json \
  --run-dir runs/2026-... \
  --no-offline \
  --cards-static-png \
  --cards-backs
```

Per generare anche JPG:

```bash
territori generate ... --cards-static-png --cards-backs --cards-jpg
```

## Rigenerazione grafica da una run esistente

```bash
territori export \
  --run runs/2026-... \
  --config configs/missaglia_v16.json \
  --cards-static-png \
  --cards-backs
```

La modalità `export` rigenera GeoJSON e schede grafiche, ma non modifica l'assegnazione territoriale già presente nell'Excel e nell'HTML. Per applicare la nuova regola che elimina il vecchio Territorio 192 è necessaria una nuova esecuzione `generate`.

## Windows PowerShell

```powershell
.\.venv\Scripts\territori.exe export `
  --run ..\run_v16_final `
  --config ..\release_assets\configs\missaglia_v16.json `
  --cards-static-png `
  --cards-backs
```

## Script standalone

```bash
python scripts/render_static_osm_territory_cards.py --run runs/2026-...
```

## Output

```text
run_v16_final/
  territory_cards_static_png/
    territorio_001_front.png
    territorio_001_back.png
    territorio_002_front.png
    territorio_002_back.png
    ...
    manifest.json
```

## Requisiti

- accesso a `tile.openstreetmap.org`, oppure cache tile già popolata;
- Pillow;
- font di sistema standard. Il renderer cerca automaticamente Segoe UI/Arial su Windows, Arial su macOS e DejaVu/Liberation Sans su Linux.

Se il primo tile non è raggiungibile, il renderer interrompe i download successivi e registra l'errore nel manifest senza bloccare l'intera run.
