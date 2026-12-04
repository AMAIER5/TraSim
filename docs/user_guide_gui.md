# TraSim GUI — User Guide

| Property | Value |
|----------|-------|
| Status   | Living Document |
| Purpose  | Usage of the Streamlit app and Windows distribution |

The Streamlit app (`gui/app.py`) wraps the complete
optimization workflow in a browser interface. End
users need no Python knowledge.

## Workflow

1. **Define inputs in Excel**
   - `mechanism.csv`: one row per lever with the
     columns `id, length_min, length_max,
     length_start, angle_min, angle_max,
     angle_start, pivot_x, pivot_y, pivot_z,
     axis_x, axis_y, axis_z, driver, coupled`
     (angles in degrees).
   - Optional columns: `ref_x, ref_y, ref_z`
     (explicit reference direction of the lever;
     when all three are empty it is selected
     automatically) and `pivot_on` (mixer lever:
     `lever_id` moves the lever's pivot
     onto the endpoint of the referenced lever;
     its pivot/axis columns are ignored, see
     `docs/Architecture.md`, section *pivot_on
     Relationship*, and the example
     `examples/mechanism_optimized.csv`).
   - Optional columns `brake_shift_x, brake_shift_y,
     brake_shift_z` (millimetres): the displacement of
     the lever's pivot in the fully braked state (pivot
     shift mode).  The optimization result writes the
     achieved displacement of the shifted lever pair into
     these columns, so a reloaded optimized `mechanism.csv`
     still knows its brake actuation — the braked state is
     shown in the preview and a new optimization starts
     from the stored displacement.
   - `targetcurve.csv`: columns `input_angle,
     output_angle` (degrees), optional third column
     `weight` for per-support-point fitness
     weighting.
   - **Start angle semantics:** the initial start
     angle (`angle_start`, before optimization)
     of every lever describes the position the
     lever occupies at the **middle support
     position** of the target curve.  The middle
     position is the n-th support position with
     n = (number of support positions) / 2,
     mathematically rounded (round half up); with
     seven support positions at -30, -20, -10, 0,
     10, 20, 30° the support position at 0° is the
     reference point for the start angle.
   - Both international (comma/dot) and German
     (semicolon/comma) CSV conventions are
     detected automatically from the header line.
2. **Review and edit the target curve**
   - After uploading, the target-curve support
     points are shown in an editable table
     (input angle, output angle, weight).
   - Values can be changed; rows can be added and
     deleted. Input angles must be unique and
     are sorted ascending automatically; weights
     must be non-negative (clamped to 100).
   - Two charts next to the table always show the
     current target curve and the per-point
     weights; they update immediately after each
     edit.
   - The edited curve is used for the preview,
     the optimization and the HTML report.
3. **Review and edit the mechanism**
   - After uploading, the mechanism definition is
     shown as an editable table with one row per
     lever (id, lengths, angles in degrees, pivot,
     axis, optional reference direction, driver,
     coupled, pivot_on).
   - This single table is the only place where
     start values, bounds and the optimization
     release of every lever property are
     maintained. Next to `length` and `angle`
     two columns each are shown: an
     **Optimierung** checkbox (release of the
     parameter for the optimization, enabled by
     default) and a read-only **Optimiert** value
     from the last optimization run.
   - The pivot position (`pivot_x` / `pivot_y`)
     is optimizable as well.  Its optimization
     is disabled by default (issue #92); the
     bounds and release columns
     (`pivot_x_min`, `pivot_x_max`,
     `pivot_x_optimize`, `pivot_x_optimized`,
     `pivot_x_adopt` and the same for `pivot_y`)
     are hidden by default to keep the table
     readable; the toggle **Drehpunkt-Optimierung
     anzeigen** expands them.  The **Alle
     optimierten Werte als Startwerte übernehmen**
     button and the per-row **Übernehmen**
     checkboxes also adopt optimized pivot
     positions.
   - A click on the **Übernehmen** checkbox next
     to an **Optimiert** value adopts that single
     optimized value as the new start value.
   - A cleared checkbox fixes the parameter at
     its start value (minimum = maximum), so it
     is excluded from the optimization.  The
     checkbox selection is only reset to the
     initial state when a new mechanism is loaded;
     optimization restarts, parameter edits and
     adopting optimized values keep it (issue #106).
   - The **Optimiert** cells are cleared as soon
     as the corresponding start value is edited
     or adopted, so every displayed value is
     always the value the diagrams are built
     from.
   - Values can be changed; levers can be added
     and deleted on the fly for fast iteration.
     Invalid input (missing values, duplicate ids,
     malformed pivot_on) is rejected with a clear
     message.
   - The **Vorschau** tab simulates the start
     mechanism and shows it together with the
     target curve in the usual HTML representation;
     press **Vorschau aktualisieren** to rebuild
     it after edits.
4. **Adopt optimized values**
   - After an optimization run, the **Alle
     optimierten Werte als Startwerte übernehmen**
     button writes the optimized length and angle
     values of the last run directly into the
     `length` / `angle` cells of the
     mechanism table, so the next iteration starts
     from the optimized mechanism.
   - Optimization of pivot positions and axis
     orientations may be added later; today they
     stay fixed.
6. **Start the optimization**
   - Population size, generations, children per
     generation, mutation strength and seed are
     configured in the sidebar.
   - Live progress shows the current generation
     and the best fitness; a line chart tracks the
     fitness history.
   - The **Optimierung stoppen** button aborts
     the run at any time. The best values found
     until then are kept and shown as a regular
     result (stop reason
     `stopped_by_user`), so the progress of a run
     can be used without waiting for the
     stagnation limit (issue #93).
7. **Download the result**
   - `simulation_result.html`: the usual result
     document (3D lever diagram + Soll/Ist curve).
     In the 3D mechanism diagram the button
     **Nullage der Winkeldefinitionen einblenden**
     optionally overlays the zero position of each
     lever's angle definition as a dashed, light-red
     line at every axis.
   - `mechanism_optimized.csv`: the optimized
     mechanism, written in the convention of the
     input files.

## Virtuelle Antriebswelle (Eingangswinkel-Semantik)

Der Eingangswinkel der Zielkurve beschreibt die Drehung einer
**virtuellen Antriebswelle** des Starthebels (erster Hebel) —
nicht direkt den Hebelwinkel. Der Optimierungsalgorithmus bildet
automatisch einen **initialen Winkelversatz** zwischen dieser
Welle und dem Starthebel:

```

Versatz = Einbauwinkel des Starthebels (angle_start) − Mittel aller Vorgabe-Eingangswinkel

```

Der Starthebel steht damit bei Wellenwinkel = Mittel der
Vorgabewerte (im Beispiel 0°) auf seinem Einbauwinkel; sein
**angezeigter Initialwinkel entspricht diesem Mittel**, während
die Mechanik ihren physikalischen Einbauwinkel behält. Die
Zielkurve wird also in Wellen-Koordinaten durchfahren (z. B.
−35…+35°), während der Hebel sein zulässiges Winkelsegment
nutzt (z. B. 98,65…168,65°).

- Die GUI zeigt den gebildeten Versatz unter dem
  Mechanismus-Hinweis an („Antriebswellen-Versatz des
  Starthebels: 133,65°“).
- Wird der Starthebel-Winkel als Optimierungsparameter
  freigegeben, folgt der Versatz dem Kandidaten: das gesamte
  Bewegungsfenster verschiebt sich mit dem Einbauwinkel.
- Die Semantik gilt für den Normalmodus und den
  Pivot-Shift-Modus (der Mischer-Modus klemmt den Versatz
  zusätzlich in das zulässige Winkelsegment des Starthebels).

## Pivot-Shift-Modus (Verschiebung des Hebelpaar-Drehpunkts)

Ersetzt der Mechanismus den modellierten Bremshebel durch ein
**Hebelpaar mit gemeinsamem Drehpunkt** (zwei Hebel mit
identischen `pivot_x`/`pivot_y`/`pivot_z`), erkennt die GUI
das automatisch und schaltet in den Pivot-Shift-Modus anstelle
des Mischer-Modus: der gebremste Zustand entsteht durch
**Verschieben des gemeinsamen Drehpunkts** innerhalb des in
der Mechanismus-Definition optional festgelegten Raums (
Spalten `pivot_x_min` bis `pivot_y_max`). Kandidaten werden nur
an den beiden Endpunkten bewertet (ungebremst = Shift 0,
gebremst = verschobener Drehpunkt, identische Koppelstangen).

- Die gebremste Zielkurve wird wie im Mischer-Modus als
  zweite Datei ausgewählt; das Auswahlfeld wird aktiviert,
  sobald ein Hebelpaar erkannt wird („Beispiel-Dateien
  laden“ lädt `pivot_shift_mechanism.csv` mit beiden
  Zielkurven).
- Bei mehreren Hebelpaaren wählt der Schalter
  **Shift-Hebel des verschobenen Drehpunkts** das Paar.
- Die Zielkurven werden in der gemeinsamen Tabelle
  bearbeitet (siehe oben); Verschiebung und Optimierung nutzen
  die üblichen Sidebar-Einstellungen (Population,
  Generationen, Worker, Seed …).
- Das Ergebnis zeigt neben Stopgrund, Fitness-Verlauf und
  Mindest-Übertragungswinkel die ermittelte
  Verschiebung des Drehpunkts (mm) sowie zwei
  Ist/Soll-Diagramme (ungebremst und voll gebremst); die
  optimierte Mechanik lässt sich als CSV, der Lauf als
  Debug-JSON herunterladen.
- Die optimierte CSV enthält die erzielte Bremsbetätigung
  in den Spalten `brake_shift_x/y/z` des Hebelpaars.
  Lädt man diese CSV in einem neuen Lauf, wird die
  gebremste Stellung in der Vorschau wieder dargestellt
  und die Optimierung startet ab der gespeicherten
  Verschiebung.

## Mischer-Modus (Bremsklappenbetätigung)

Enthält die geladene `mechanism.csv` einen Hebel mit
einem Eintrag in der Spalte `pivot_on`, erkennt die GUI das
automatisch und schaltet in den Mischer-Modus
(Bremsklappenbetätigung): der Erfolg der
Optimierung wird über die Bremsstellungen
zwischen ungebremster und voll gebremster
Zielkurve bewertet — standardmäßig über
**fünf Bremsstellungen** (0 % / 25 % / 50 % /
75 % / 100 % Bremsweg).

### Bedeutung des pivot_on-Hebels

- `pivot_on = <Verstellhebel-Index>` bezeichnet den
  Hebel, auf dessen Endpunkt der Drehpunkt des
  pivot_on-Hebels (Mischerhebel) sitzt. Der
  Verstellhebel selbst bleibt ein ganz normaler
  Hebel mit festem Drehpunkt — sein Winkelbereich
  (`angle_start` bis `angle_max`) definiert
  zugleich den Bremsweg: `angle_start` ist die
  ungebremste Referenzstellung, `angle_max` die
  voll gebremste Stellung. Die veraltete Syntax
  `lever_id@winkel` wird mit einer Fehlermeldung
  abgelehnt.
- Die Spalten `pivot_x`/`pivot_y`/`pivot_z` und
  `axis_x`/`axis_y`/`axis_z` des Mischerhebels
  werden ignoriert: Drehpunkt, Achse und
  Referenzrichtung werden bei jedem Build
  dynamisch vom Endpunkt des Verstellhebels
  übernommen. Die Winkel-Grenzen des
  Mischerhebels behalten ihre übliche Bedeutung
  (Hebelwinkel relativ zur Referenzrichtung).
- Mindestens ein Hebel muss `pivot_on` besitzen; der
  Verweis darf nicht auf einen anderen pivot_on-
  Hebel zeigen. Mehrere Hebel dürfen `pivot_on`
  besitzen, wenn sie alle auf denselben
  Verstellhebel verweisen (z. B. zwei über
  `coupled` starr verbundene Mischerhebel mit
  gemeinsamem Drehpunkt).

### CSV-Format im Überblick

```csv
id,...,pivot_on
1,...,lever3
2,...,
3,...,
```

### Aufbau der zwei Sollkurven-Bereiche in der GUI

- Beide Zielkurven werden im Dateien-Bereich der
  Sidebar ausgewählt (inhaltlich getrennt von
  den Optimierungs-Einstellungen, issue #89):
  die **Zielkurve ungebremst**
  (`targetcurve.csv`, Ausgangsverhalten bei 0 %
  Bremsweg) und die **Zielkurve voll gebremst**
  (`target_curve_braked.csv`, 100 % Bremsweg).
  Das Auswahlfeld der gebremsten Zielkurve ist
  ausgegraut, solange kein Mischer-Modus-
  Mechanismus (Hebel mit `pivot_on`) geladen
  wurde. Im Mischer-Modus lädt der Ausbereich
  „Mischer-Modus“ alternativ die Beispiel-Dateien
  per Knopfdruck; ohne zweite Kurve startet der
  Modus nicht.
- Die Anzahl der **interpolierten Bremsstellungen**
  zwischen der ungebremsten und der voll
  gebremsten Sollkurve ist in der Sidebar
  einstellbar (issue #90): 0 = nur die beiden
  Grenzkurven (schnellste Berechnung), Standard
  3 = Zwischenstellung alle 25 % Bremsweg.
  Die Zwischenkurven werden anteilig zwischen
  den beiden Sollkurven interpoliert; die
  Optimierung bewertet den Kandidaten über
  alle so gewählten Bremsstellungen.
- Ungebremste und gebremste Zielkurve stehen in
  EINER gemeinsamen editierbaren Tabelle
  („Zielkurven ungebremst / voll gebremst“):
  je Stützwinkel gibt es zwei zusätzliche
  Spaltenpaare aus Zielwert und Gewicht der
  gebremsten Kurve; das Diagramm „Zielkurve“
  zeigt beide Sollkurven gemeinsam, das
  Diagramm „Gewichte“ beide Gewichtsläufe.
  Die Gewichte der Zwischenstellungen werden
  wie die Ausgangswinkel anteilig gemischt,
  und die Fitness bewertet jeden Stützpunkt
  mit seinem (gemischten) Gewicht.  Die
  Gewichtung wirkt außerdem kurvenübergreifend
  (issue #105): Ist z. B. die ungebremste Kurve
  in allen Punkten mit Gewicht 2 und die
  gebremste mit Gewicht 1 bewertet, geht die
  ungebremste Zielkurve stärker in den
  Fitnesswert ein und hat somit mehr Einfluss
  auf die Zielgeometrie.
- Die Optimierung nutzt wie der Normalmodus
  die **Worker-Prozesse**-Einstellung der
  Sidebar (0 = automatisch alle verfügbaren
  CPU-Kerne); der Modus rechnet damit
  vollständig parallel.

### Bremsstellungs-Schalter

- Im Tab **Vorschau** wählt der Schalter
  **Bremsstellung** (0 % bis 100 %), welche
  Bremsstellung im Mechanismus-Snapshot der
  Vorschau dargestellt wird.
- Im Tab **Ergebnis** wählt derselbe Schalter
  die Bremsstellung des Ergebnisses (optimierte
  Geometrie); die Soll-/Ist-Kurve des Berichts
  ist jeweils mit „Soll Bremse XX %“ / „Bremse
  XX %“ beschriftet. Die Schalter folgen der in
  der Sidebar gewählten Anzahl interpolierter
  Bremsstellungen.

### Manuelle Optimierung

- Der Tab **Manuelle Optimierung** (nur im
  Mischer-Modus) erlaubt es, eine bereits für die
  ungebremste Sollkurve optimierte Grundmechanik
  manuell weiterzuverstellen, ohne die Optimierung
  erneut laufen zu lassen.
- **Koppelstangen-Tabelle:** Jede Koppelstange
  (Stufe) wird mit Antriebs-/Abtriebshebel und ihrer
  automatisch berechneten Länge angezeigt. Die Länge
  ist editierbar; über die Spalte **Sperren** wird die
  Koppelstange von der Neuberechnung ausgenommen. Wird
  ein Lagerpunkt oder eine Hebellänge in der
  Parametertabelle verändert, bleiben gesperrte
  Koppelstangen auf ihrem (gesperrten) Wert, nicht
  gesperrte werden aus der aktuellen Geometrie neu
  berechnet und in der Tabelle aktualisiert.
- **Drehwinkel Bremshebel:** Schieberegler für den
  manuellen Drehwinkel des Bremshebels (Verstellhebels)
  innerhalb seines zulässigen Winkelbereichs
  (`angle_min` … `angle_max`); daraus ergibt sich die
  Bremsstellung (0 % = Startwinkel = ungebremst,
  100 % = `angle_max` = voll gebremst).
- **Übertragungskurve berechnen:** Auf Knopfdruck wird
  die Mechanik mit den gesperrten Koppelstangen beim
  gewählten Drehwinkel aufgebaut und simuliert; das
  Diagramm zeigt die ungebremste und die voll gebremste
  Sollkurve, die gemittelte Sollkurve der gewählten
  Bremsstellung und die erzielte Ist-(
  Übertragungs-)kurve gemeinsam.

### Beispiel: kompletter Durchlauf am Mischbrems-Beispiel

1. **CSV vorbereiten:** `examples/mixed_brake_mechanism.csv`
   (Hebel 1 `pivot_on = lever3` = Mischerhebel mit ±12°
   Winkelbereich, Hebel 2 = Abtriebshebel, Hebel 3 =
   Bremshebel mit Winkelbereich 170°–190°,
   `angle_start = 180°`); die Sollkurven sind
   `examples/target_curve_unbraked.csv` und
   `examples/target_curve_braked.csv` (jeweils
   11 Stützpunkte von −10° bis +10°, beide mit
   0° Ausgangswinkel am rechten Rand). Das
   fertige Beispiel-Setup läuft alternativ per
   `python examples/optimize_mixed_brake.py`
   (vom Projektverzeichnis aus, um die Paket-
   Importe aufzulösen).
2. **GUI-Schritte:** Streamlit-App starten, dann
   `mixed_brake_mechanism.csv` als mechanism.csv
   und `target_curve_unbraked.csv` als
   targetcurve.csv hochladen; im aufgehenden
   Ausbereich „Mischer-Modus“ entweder
   `target_curve_braked.csv` hochladen oder
   **Beispiel-Dateien laden** drücken. Beide
   Sollkurven bei Bedarf in den Tabellen
   editieren, Grenzen/Freigaben der Hebel in
   der Parametertabelle prüfen (der Mischerhebel
   hat keine eigenen Drehpunkt-Parameter), in
   der Sidebar Population/Generationen/Seed
   setzen, im Tab **Vorschau** über den
   **Bremsstellung**-Schalter und **Vorschau
   aktualisieren** den Startmechanismus prüfen
   und schließlich **Optimierung starten**
   drücken.
3. **Ergebnis-Interpretation:** Der Kopf zeigt
   Stopgrund, beste Fitness, Generationen und
   den minimalen Übertragungswinkel des besten
   Kandidaten (Soft-Kriterium); der
   Fitness-Verlauf über die Generationen zeigt,
   ob die Konvergenz abflacht. Über den
   **Bremsstellung**-Schalter werden Soll- und
   Istkurve der fünf Bremsstellungen im
   Vergleich durchgeschaltet — am
   0-%-Ende entspricht die Istkurve der
   ungebremsten, am 100-%-Ende der gebremsten
   Sollkurve, und die Zwischenstellungen zeigen
   die interpolierten Verläufe. Große Abweichungen
   bei einzelnen Bremsstellungen deuten auf
   einen Kompromiss des Optimierers hin; dann
   Grenzen oder Sollkurven nachschärfen und
   mit **Alle optimierten Werte als Startwerte
   übernehmen** iterieren. **Ergebnis-HTML
   herunterladen** liefert den Bericht
   (`mixed_brake_result.html`), **Optimierte
   Mechanik herunterladen (CSV)** die optimierte
   Geometrie als `mechanism_optimized.csv` in der
   Konvention der Eingabedateien. **Debug-Datei
   herunterladen (JSON)** direkt darunter exportiert
   `debug_export.json` mit allen zum Debuggen
   unerwünschten Verhaltens nötigen Werten:
   Start-Mechanismus (als JSON und CSV), optimierte
   Mechanik (JSON und CSV), Zielkurve(n) mit Stützpunkten
   und Gewichten, alle Optimierungs-Einstellungen, die
   manuellen Einstellungen (optimierbare Parameter mit
   Grenzen) sowie Stopgrund, Fitness-Verlauf und die
   besten Parameterwerte des Laufs.

## Starting the app (developer machine)

```powershell
pip install -r requirements.txt
streamlit run gui/app.py
```

## Windows distribution (end users)

Distribute a single executable so end users need
neither Python nor a repository checkout.

1. On a Windows machine with Python installed,
   create the executable with PyInstaller:

   ```powershell
   pip install pyinstaller
   pyinstaller --onefile --name TraSim --collect-all streamlit --add-data "gui;gui" --add-data "examples;examples" --collect-submodules analysis --collect-submodules core --collect-submodules mechanics --collect-submodules mechanism_io --collect-submodules model --collect-submodules optimization --collect-submodules simulation --collect-submodules validation run_trasim.py
   ```

   Note: use this single-line form or the `TraSim.spec` file
   (`pyinstaller TraSim.spec`); multi-line shell continuations
   differ between cmd.exe (`^`) and PowerShell (`` ` ``).

2. `run_trasim.py` is a small launcher that starts
   Streamlit programmatically:

   ```python
   from streamlit.web import cli as stcli
   import sys

   sys.argv = [
       "streamlit",
       "run",
       "gui/app.py",
       "--global.developmentMode=false",
   ]
   sys.exit(stcli.main())
   ```

3. The resulting `dist/TraSim.exe` is copied to the
   end user's machine. Double-clicking it starts a
   local browser session; no installation step is
   required. The app only opens a local port on the
   user's own machine.

Note: the executable is roughly 150–250 MB because
it bundles Python, Streamlit and numpy.
