# Physik mit Papier – Python-Simulationslabor & Druckvorlagen

Begleit-Repository zum Experimentier- und Physikbuch **„Physik mit Papier“** (24 überraschende Freihand-Experimente in 6 Erlebnis-Welten – mit kindgerechtem Hauptteil und theoretischer *Vertiefung für Neugierige*).

Dieses Repository enthält:
1. **[`simulations/`](simulations/)** – alle **24 interaktiven Python-Simulationsprogramme** aus *Anhang A – Vertiefung für Neugierige* (inkl. numerischer Modellgleichungen, Live-Animationen und Parameterstudien über die Kommandozeile).
2. **[`vorlagen/`](vorlagen/)** *(falls enthalten)* – die maßstabsgetreuen **1:1-Ausschneidebögen** (Anhang B1 für `90 g/m²` Normalpapier und Anhang B2 für `250 g/m²` Karton) zum Nachdrucken für zu Hause, Schule und Unterricht.

---

## Schnellstart der Python-Simulationen (mit Pixi)

Alle Abhängigkeiten (`python`, `numpy`, `scipy`, `matplotlib`) sind reproduzierbar in [`pixi.toml`](pixi.toml) und [`pixi.lock`](pixi.lock) hinterlegt.

1. **[Pixi](https://pixi.sh) installieren** (falls noch nicht vorhanden) und im Projektordner die Umgebung einrichten:
   ```bash
   pixi install
   ```
2. **Beliebige Simulation interaktiv starten** (oder mit `--help` alle Modellparameter anzeigen):
   ```bash
   pixi run sim-becher-gleiter
   pixi run python simulations/becher_gleiter_sim.py --help
   ```

Ausführliche Beispiel-Aufrufe mit physikalischen Parametern zu allen 24 Experimenten findest du in **[`simulations/README.md`](simulations/README.md)**.

---

## Übersicht aller 24 Experimente & Simulations-Tasks

| Nr. | Kapitel | Experiment | Pixi-Befehl | Skript |
|---:|---|---|---|---|
| 1 | 1. Kraftprotze | Unzertrennliche Notizblöcke | `pixi run sim-notizbloecke` | [`notizbloecke_sim.py`](simulations/notizbloecke_sim.py) |
| 2 | 1. Kraftprotze | Unbesiegbare Luftdruck-Zeitung | `pixi run sim-luftdruck-zeitung` | [`luftdruck_zeitung_sim.py`](simulations/luftdruck_zeitung_sim.py) |
| 3 | 1. Kraftprotze | Bücher-Papierbrücke & Säulentest | `pixi run sim-papierbruecke` | [`papierbruecke_sim.py`](simulations/papierbruecke_sim.py) |
| 4 | 1. Kraftprotze | Schwebender Balance-Vogel | `pixi run sim-balance-vogel` | [`balance_vogel_sim.py`](simulations/balance_vogel_sim.py) |
| 5 | 2. Geheim-Energie | Verkettete Zauber-Herzen (Möbiusband) | `pixi run sim-zauber-herzen` | [`zauber_herzen_sim.py`](simulations/zauber_herzen_sim.py) |
| 6 | 2. Geheim-Energie | Hüpfende Papier-Spiralfeder | `pixi run sim-spiralfeder` | [`spiralfeder_sim.py`](simulations/spiralfeder_sim.py) |
| 7 | 2. Geheim-Energie | Die schnelle Weltraum-Faltung (Miura-Ori) | `pixi run sim-weltraum-faltung` | [`weltraum_faltung_sim.py`](simulations/weltraum_faltung_sim.py) |
| 8 | 3. Papier-Roboter | Das selbstlaufende Papierpferd | `pixi run sim-papierpferd` | [`papierpferd_sim.py`](simulations/papierpferd_sim.py) |
| 9 | 3. Papier-Roboter | Der Ein-Blatt-Papierkreisel | `pixi run sim-papierkreisel` | [`papierkreisel_sim.py`](simulations/papierkreisel_sim.py) |
| 10 | 3. Papier-Roboter | Der Salto-Schraubenquader (Dschanibekow) | `pixi run sim-schraubenquader` | [`schraubenquader_sim.py`](simulations/schraubenquader_sim.py) |
| 11 | 4. Flug & Luft | Das störrische Papierzelt (Bernoulli) | `pixi run sim-papierzelt` | [`papierzelt_sim.py`](simulations/papierzelt_sim.py) |
| 12 | 4. Flug & Luft | Der Ringflügel-Gleiter | `pixi run sim-ringfluegel` | [`ringfluegel_sim.py`](simulations/ringfluegel_sim.py) |
| 13 | 4. Flug & Luft | Rollender Becher-Gleiter (Magnus) | `pixi run sim-becher-gleiter` | [`becher_gleiter_sim.py`](simulations/becher_gleiter_sim.py) |
| 14 | 4. Flug & Luft | Wohnzimmer-Papierbumerang | `pixi run sim-bumerang` | [`bumerang_sim.py`](simulations/bumerang_sim.py) |
| 15 | 4. Flug & Luft | Endlos-Schweber auf Luftwelle (Tumblewing) | `pixi run sim-tumblewing` | [`tumblewing_sim.py`](simulations/tumblewing_sim.py) |
| 16 | 5. Wasser & Elektro | Aufblühende Papier-Seerose | `pixi run sim-seerose` | [`seerose_sim.py`](simulations/seerose_sim.py) |
| 17 | 5. Wasser & Elektro | Das Raketen-Seifenboot (Marangoni) | `pixi run sim-seifenboot` | [`seifenboot_sim.py`](simulations/seifenboot_sim.py) |
| 18 | 5. Wasser & Elektro | Elektro-Papiertänzer | `pixi run sim-papiertaenzer` | [`papiertaenzer_sim.py`](simulations/papiertaenzer_sim.py) |
| 19 | 5. Wasser & Elektro | Lebendiger Papier-Wurm (Hygro-Bimetall) | `pixi run sim-papier-wurm` | [`papier_wurm_sim.py`](simulations/papier_wurm_sim.py) |
| 20 | 6. Krach & Optik | Der laute Papier-Knaller | `pixi run sim-knalltuete` | [`knalltuete_sim.py`](simulations/knalltuete_sim.py) |
| 21 | 6. Krach & Optik | Tanzende Erdbeben-Ringe (Resonanz) | `pixi run sim-erdbeben-ringe` | [`erdbeben_ringe_sim.py`](simulations/erdbeben_ringe_sim.py) |
| 22 | 6. Krach & Optik | Das Zwirbel-Kino (Thaumatrop) | `pixi run sim-zwirbel-kino` | [`zwirbel_kino_sim.py`](simulations/zwirbel_kino_sim.py) |
| 23 | 6. Krach & Optik | Farben aus Schwarz-Weiß! (Benham-Scheibe) | `pixi run sim-farbscheibe` | [`farbscheibe_sim.py`](simulations/farbscheibe_sim.py) |
| 24 | 6. Krach & Optik | Der Drache, der dich anstarrt | `pixi run sim-papierdrache` | [`papierdrache_sim.py`](simulations/papierdrache_sim.py) |

---

## Druckhinweise für die 1:1-Ausschneidebögen (`vorlagen/`)

Damit alle Faltmodelle, Münz-Felder und Steckschlitze exakt passen, im Druckdialog unbedingt **„Tatsächliche Größe / 100 % Skalierung“** (nicht *„An Seite anpassen“*) wählen und am gedruckten **5,0-cm-Kontrollbalken** nachmessen:

- **`vorlagen/ausschneideboegen_B1_90g_papier_einseitig.pdf`** (Übersichtsblatt + 7 Bögen):
  *DIN A4, Farbe, **einseitig** auf **80–90 g/m² Normalpapier** drucken.*
- **`vorlagen/ausschneideboegen_B2_250g_karton_einseitig.pdf`** (Übersichtsblatt + 12 Bögen):
  *DIN A4, Farbe, **einseitig** auf **250 g/m² Tonkarton / Bastelkarton** drucken.*

---

## Lizenz

Die Python-Simulationsprogramme unter [`simulations/`](simulations/) stehen unter der [MIT-Lizenz](LICENSE). Die Druckvorlagen unter `vorlagen/` sind für den privaten Gebrauch sowie den nicht-kommerziellen Unterrichts- und Workshop-Einsatz freigegeben.
