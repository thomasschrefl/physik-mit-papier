# Python-Simulationslabor zu „Physik mit Papier“

Dieser Ordner enthält die 24 begleitenden Python-Simulationsprogramme für den **Anhang für Physikstudent\*innen**. Jedes Skript löst die physikalischen Modellgleichungen des jeweiligen Papier-Experiments numerisch, gibt die wichtigsten Kennzahlen im Terminal aus und stellt die Dynamik visuell dar.

## Umgebung einrichten (mit Pixi)

Alle Abhängigkeiten (`python`, `numpy`, `scipy`, `matplotlib`) sind in [`pixi.toml`](../pixi.toml) definiert:

```bash
pixi install
```

## Simulationen interaktiv starten (Experimente 1 bis 24)

```bash
# 1. Unzertrennliche Notizblöcke (Haftreibung & exponentielle Selbstklemmung)
pixi run sim-notizbloecke
pixi run python simulations/notizbloecke_sim.py --sheets 40 --packet 10

# 2. Unbesiegbare Luftdruck-Zeitung (Luftdruck, Spaltströmung & Balkenbiegung)
pixi run sim-luftdruck-zeitung
pixi run python simulations/luftdruck_zeitung_sim.py --speed 5.0 --gap 0.55

# 3. Bücher-Papierbrücke & Säulentest (Flächenträgheitsmoment & Wand-/Schalenbeulen)
pixi run sim-papierbruecke
pixi run python simulations/papierbruecke_sim.py --folds 28 --eccentricity 15

# 4. Schwebender Balance-Vogel (Schwerpunkt, Hängeflügel & Pendelschwingungen)
pixi run sim-balance-vogel
pixi run python simulations/balance_vogel_sim.py --fold-angle 30.0 --coin-mass 2.30 --coin-x 8.0

# 5. Verkettete Zauber-Herzen (Möbiusband, Verschlingungszahl & Biegeenergie)
pixi run sim-zauber-herzen
pixi run python simulations/zauber_herzen_sim.py --twist1 -1 --twist2 1 --length 280.0 --width 24.0

# 6. Hüpfende Papier-Spiralfeder (Papierknicke als Drehfedern & Mitzieh-Sprung)
pixi run sim-spiralfeder
pixi run python simulations/spiralfeder_sim.py --width 15.0 --grammage 130.0 --load 0.0

# 7. Die schnelle Weltraum-Faltung (Miura-Ori: 1-DOF-Kinematik, Querdehnung & Falzenergie)
pixi run sim-weltraum-faltung
pixi run python simulations/weltraum_faltung_sim.py --beta 14.04 --grammage 80.0 --psi0 90.0

# 8. Das selbstlaufende Papierpferd (Kipp-Pendel, Stoßverlust & stabiler Grenzzyklus)
pixi run sim-papierpferd
pixi run python simulations/papierpferd_sim.py --slope 11.5 --scale 0.5

# 9. Der Ein-Blatt-Papierkreisel (Trägheitsmomente, Schlafkreisel-Schwelle & Luftreibung)
pixi run sim-papierkreisel
pixi run python simulations/papierkreisel_sim.py --spin 65 --gsm 120 --paddles

# 10. Der Salto-Schraubenquader (Eulersche Kreiselgleichungen & Mittelachsen-Instabilität)
pixi run sim-schraubenquader
pixi run python simulations/schraubenquader_sim.py --coins left-right --axis 2

# 11. Das störrische Papierzelt (Bernoulli-Unterdruck, Strahlsog & Selbsthemmung)
pixi run sim-papierzelt
pixi run python simulations/papierzelt_sim.py --angle 34 --speed 16 --diameter 13 --mu 0.22

# 12. Der Ringflügel-Gleiter (Ringflügel-Auftrieb, Neutralpunkt & Längsstabilität)
pixi run sim-ringfluegel
pixi run python simulations/ringfluegel_sim.py --trim-mass 0.13 --ellipse 1.5

# 13. Rollender Becher-Gleiter (Katapult-Spin, Magnus-Auftrieb & Turbo-Endscheiben)
pixi run sim-becher-gleiter
pixi run python simulations/becher_gleiter_sim.py --speed 6.5 --endplates

# 14. Wohnzimmer-Papierbumerang (Asymmetrischer Blattauftrieb, Kreiselpräzession & Rückkehrkreis)
pixi run sim-bumerang
pixi run python simulations/bumerang_sim.py --hand left --dihedral 4.2

# 15. Endlos-Schweber auf Luftwelle (Maxwell-Autorotation, S-Profil & Aufwind-Surftasche)
pixi run sim-tumblewing
pixi run python simulations/tumblewing_sim.py --grammage 42 --walk-speed 0.72

# 16. Aufblühende Papier-Seerose (Kapillares Aufsaugen, Zweischicht-Quellbiegung & 6-Blatt-Kaskade)
pixi run sim-seerose
pixi run python simulations/seerose_sim.py --temp 45 --paper copy

# 17. Das Raketen-Seifenboot (Oberflächenspannung, Marangoni-Schub & Grenzschichtreibung)
pixi run sim-seifenboot
pixi run python simulations/seifenboot_sim.py --boat spinner

# 18. Elektro-Papiertänzer (Influenz, Spiegelladung & elektrostatischer Hüpfzyklus)
pixi run sim-papiertaenzer
pixi run python simulations/papiertaenzer_sim.py --mode jumper --surface metal --height 4.5

# 19. Lebendiger Papier-Wurm (Zweischicht-Quellbiegung, Faserrichtung & 45°-Schraubenlinie)
pixi run sim-papier-wurm
pixi run python simulations/papier_wurm_sim.py --angle 45 --temp 20

# 20. Die laute Papier-Knalltüte (Faltgeometrie, Fallschirm-Stopp & akustischer Druckpuls)
pixi run sim-knalltuete
pixi run python simulations/knalltuete_sim.py --size A3 --paper news

# 21. Tanzende Erdbeben-Ringe (Ring-Biegefeder, Kopflast-Aufweichung & Fußpunkt-Resonanz)
pixi run sim-erdbeben-ringe
pixi run python simulations/erdbeben_ringe_sim.py --freq 1.83 --clip 0.40

# 22. Das Zwirbel-Kino (Schnur-Torsionspendel, Umkehrpunkt-Schärfe & Verschmelzungsfrequenz)
pixi run sim-zwirbel-kino
pixi run python simulations/zwirbel_kino_sim.py --paper heavy --pull 2.8

# 23. Farben aus Schwarz-Weiß! (Schlafkreisel-Schwelle & zeitliche Gegenfarben-Dynamik)
pixi run sim-farbscheibe
pixi run python simulations/farbscheibe_sim.py --direction ccw --light bright

# 24. Der Drache, der dich anstarrt (Würfelecken-Parallaxe, Stereosehen & Tiefenumkehr)
pixi run sim-papierdrache
pixi run python simulations/papierdrache_sim.py --distance 0.6 --mode bino
```

## Buch-Grafiken (`assets/svg/student/*_sim.svg`) neu erzeugen

```bash
pixi run generate-plots
```
