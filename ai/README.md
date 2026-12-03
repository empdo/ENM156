# AI för ENM156

Vi har gjort en första modell som känner igen ljud från skruvmonteringen. Vi testade ExtraTrees och Logistic Regression. Båda fick samma resultat på testklippen, så vi valde att fortsätta med ExtraTrees.

## Ljuden

| Klass | Vad den betyder | Status | Text i gränssnittet |
|---|---|---|---|
| `felm4` | M4 skruvas åt fel håll | `fault1` | Skruvar åt fel håll |
| `korrm4` | M4 är korrekt | `normal` | OK |
| `medm8` | M8 finns med | `normal` | OK |
| `utanm8` | M8 saknas | `fault2` | Saknar skruv |

Servern skickar `{"status": "fault2", "text": "Saknar skruv"}`: statusen bestämmer färgen,
texten visas. Texterna finns i `STATUS_NAMES` i `ai/status_mapping.py`.

Vi har förberett `bakgrund` som `idle`. Den är inte med i den tränade modellen eftersom vi inte hade sådana ljud när vi tränade.

## Så gjorde vi

Vi använde 324 ljudklipp från projektet. Koden läser in ljuden, gör mel spektrogram och räknar ut värden som modellen kan använda. Vi delade sedan upp klippen i träning, validering och test.

| Resultat | ExtraTrees | Logistic Regression |
|---|---:|---:|
| Träningsklipp | 227 | 227 |
| Valideringsklipp | 50 | 50 |
| Testklipp | 47 | 47 |
| Rätt på testet | 41 | 41 |
| Träffsäkerhet | 87,2 % | 87,2 % |
| Missade fel | 4 | 4 |
| Falska larm | 2 | 2 |

Resultat för varje klass finns i `ai/artifacts/comparison.json`.

## Köra koden

Lägg mappen `ai` bredvid gruppens mapp `audio_augmentation`. Installera biblioteken:

```bash
python3 -m pip install -r ai/requirements.txt
```

Kontrollera statusarna:

```bash
python3 ai/test_status.py
```

Kör modelljämförelsen:

```bash
python3 ai/compare_models.py --data audio_augmentation/audio_samples
```

Testa med en ljudfil:

```bash
python3 ai/predict.py SOKVAG_TILL_LJUDFIL.wav
```

Byt ut filnamnet mot en riktig WAV fil. Programmet visar vilken klass modellen tror att ljudet tillhör och vilken status den får.

## Det som återstår

Modellen är inte testad på Pi än. Vi behöver också träna om när bakgrundsljuden är färdiga. Modellen missade fyra fel i vår testuppdelning.

När modellen kopplas till Pi behöver ljudet behandlas på samma sätt som under träningen. Pi gruppen behöver också kontrollera hastighet och minnesanvändning innan vi kan avgöra om modellen behöver göras mindre.

## Förbättrad modell: en bedömning per skruvdragning (2026-11-28)

Den första modellen klassade 2 s klipp. Den nya versionen hittar varje skruvdragning och
bedömer den en gång. Resultat på inspelningar som modellen inte tränats på finns i
`ai/artifacts/performance.md` (skapas av `ai/evaluate.py`).

| Per skruv, sessioner modellen inte hört | Gamla modellen | Nya modellen |
|---|---:|---:|
| Rätt klass | 82,6 % | **96,4 %** |
| Falska larm | 17,9 % | 1,2 % |
| Missade fel | 9,3 % | 1,9 % |

Vad som ändrats:

- **Buggar:** `train_model.py` (odefinierat namn `klipp`); `UI/pi_server.py` tar nu emot `idle`
  och `uncertain` och kan skicka felets namn som text.
- **Händelser i stället för 2 s fönster:** `detector.py` hittar skruvdragningen på nivån i
  2–7,5 kHz (motorns ljud; rumble och tal ligger lägre). Samma kod klipper träningsdatan
  (`events.py`) och ska användas live på Pi:n, så modellen tränas på samma sorts ljud som den hör.
- **Egenskaper som inte beror på var i ljudet skruvdragningen sker** (`event_features.py`):
  per mel-band medel, spridning, första 0,5 s, sista 0,5 s och förändring mellan ramar.
- **Logistic Regression** (ExtraTrees ger sällan sannolikheter över tröskeln) och
  **"osäker"** under 0,7.
- **Utvärdering per session** (korsvalidering i `train_events.py`, hela kedjan i `evaluate.py`).
- **`bakgrund`/`other`:** spela in tal, bakgrund och andra verktyg i en sådan mapp; den blir
  en "inte skruvdragaren"-klass och blandas in som bakgrundsljud i träningen.

```bash
python3 ai/train_events.py                 # korsvalidering + artifacts/event_model.joblib
python3 ai/predict.py FIL.wav              # varje skruvdragning i filen (--legacy: gamla modellen)
python3 ai/evaluate.py --room MAPP_MED_RUMSLJUD   # jämförelse gammal/ny -> artifacts/performance.md
```

## YAMNet: är det verkligen skruvdragaren? (2026-12-03)

Detektorn startar en händelse bara på ljudnivå, så högt tal, ett tappat verktyg eller en
annan maskin blir också en händelse. Nu kontrolleras varje händelse med
[YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
(Googles förtränade modell, 521 ljudklasser från AudioSet) innan den klassas. Bara om YAMNet
hör någon av de klasser som våra egna inspelningar får går händelsen vidare till
skruvmodellen. Annars blir statusen `idle` med texten "Inte skruvdragaren".

`yamnet_survey.py` kör YAMNet på alla händelser i träningsdatan och väljer klasserna. Så här
klassas våra inspelningar (andel händelser med klassen bland YAMNets fem bästa):

| Mapp | Vanligaste YAMNet-klasser |
|---|---|
| `felm4` | Ratchet, pawl 100 %, Gears 100 %, Mechanisms 100 %, Camera 71 % |
| `korrm4` | Tools 86 %, Mechanisms 75 %, Ratchet, pawl 50 %, Inside, small room 50 % |
| `medm8` | Mechanisms 89 %, Tools 75 %, Ratchet, pawl 68 %, Power tool 52 % |
| `utanm8` | Tools 89 %, Power tool 76 %, Drill 70 %, Ratchet, pawl 68 % |

Tillåtna klasser blev Tools, Mechanisms, Ratchet, pawl, Gears, Power tool, Drill, Camera,
Wood, Sewing machine, Engine och Printer (rums-, tal- och musikklasser räknas aldrig).
Tröskeln 0,18 är vald så att 98 % av skruvhändelserna går igenom (135 av 138).
Allt sparas i `ai/artifacts/yamnet_classes.json`.

YAMNet körs som TFLite (`ai-edge-litert`, fungerar på Pi:n). Modellen (4 MB) laddas ner av
`./ai/run.sh setup` till `ai/artifacts/yamnet/`.

```bash
./ai/run.sh yamnet                          # välj klasser och tröskel igen (t.ex. efter nya inspelningar)
./ai/run.sh yamnet --classes "Tools" "Drill" "Power tool"   # välj klasserna själv
./ai/run.sh predict FIL.wav                 # med YAMNet-kontroll (svaret visar vad YAMNet hörde)
./ai/run.sh predict FIL.wav --no-yamnet     # utan kontroll
```

Inte testat än: vi har inga inspelningar av tal eller andra verktyg, så vi vet inte hur
många sådana händelser som stoppas. När en `bakgrund`-mapp finns visar
`./ai/run.sh yamnet` hur många av dess händelser som felaktigt släpps igenom. Live på Pi:n
ska `YamnetGate.check()` anropas på varje händelse från `MotorDetector` innan skruvmodellen.
