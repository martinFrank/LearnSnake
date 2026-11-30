# Lernnotiz 02: Versteckte Schicht und Backpropagation

Stand: 2026-11-26 · Schritt 7 (eigenes neuronales Netz), zweiter Teil

## Ausgangspunkt

Ein einzelnes Neuron zieht nur **eine gerade Linie** und scheitert deshalb an XOR (siehe Lernnotiz 01).
XOR lässt sich aber aus Dingen zusammensetzen, die ein Neuron kann: `XOR = OR und nicht AND`.

## Aufbau: Netz 2 → n → 1

```
x1 ─┬──► h1 = sigmoid(w·x + b) ──┐
    │                            ├──► out = sigmoid(v1·h1 + v2·h2 + c)
x2 ─┴──► h2 = sigmoid(w·x + b) ──┘
```

- **Versteckte Schicht** (h1, h2): normale Neuronen, jedes zieht seine eigene Linie. „Versteckt“, weil
  niemand ihnen vorgibt, was sie ausgeben sollen.
- **Ausgabe-Neuron:** bekommt die Antworten der versteckten Neuronen als Eingänge und kombiniert sie.

Von Hand gebaut funktioniert das sofort: h1 = OR (w = 20, 20, b = −10), h2 = AND (w = 20, 20, b = −30),
out = „h1 und nicht h2“ (v = +20, −20, c = −10).

## Backpropagation

Dieselbe Kettenregel wie beim einzelnen Neuron, nur durch zwei Schichten:

```
w ──► z_h ──► h ──► z_out ──► out ──► loss
```

**Schritt 1, Ausgabe-Neuron** (wie gehabt, Eingänge sind jetzt h statt x):

```
δ_out      = 2·(out − target) · out·(1 − out)
dLoss/dv_j = δ_out · h_j
dLoss/dc   = δ_out
```

**Schritt 2, versteckte Neuronen.** Sie haben kein Target. Ihr Fehlersignal kommt **rückwärts** vom Ausgang,
gewichtet mit v_j. Wer stark auf den Ausgang wirkt, bekommt viel von der Schuld:

```
δ_h_j       = δ_out · v_j · h_j·(1 − h_j)
dLoss/dw_ji = δ_h_j · x_i
dLoss/db_j  = δ_h_j
```

Bei mehr Schichten wiederholt sich Schritt 2 einfach für jede weitere Schicht. Wichtig: **erst alle Gradienten
berechnen, dann anwenden.** Sonst wird δ_h mit einem schon veränderten v berechnet.

### Backprop aus Sicht eines einzelnen Neurons

Das Netz besteht aus ganz normalen Neuronen. Ein Neuron muss nicht wissen, ob es versteckt ist oder
der Ausgang. Für seinen Teil der Backpropagation braucht es nur eine Zahl von „weiter hinten“:
Wie stark ändert sich der Loss, wenn sich meine Ausgabe ändert?

```
δ          = dLoss/dOutput · output·(1 − output)
dLoss/dw_i = δ · x_i     → damit lernt das Neuron selbst
dLoss/db   = δ
dLoss/dx_i = δ · w_i     → diese Schuld gibt es an seine Eingänge zurück
```

- Beim Ausgabe-Neuron kommt `dLoss/dOutput = 2·(out − target)` direkt aus dem Loss.
- Ein verstecktes Neuron j bekommt `dLoss/dh_j` aus dem Gradienten des Ausgabe-Neurons (`inputs()[j]`).

Das Netz ruft die Neuronen also nur **rückwärts** auf und reicht die Schuld weiter.

## Ergebnisse (`XorDemo`, Lernrate 1.0, 10'000 Epochen)

**Seed 42, 2 versteckte Neuronen:** Loss 0.2665 → 0.0001, Genauigkeit 100 %.

Der Loss bleibt etwa 100 Epochen lang bei ≈ 0.25 (Plateau) und fällt dann innerhalb weniger hundert Epochen
steil ab. Ein typisches Bild: Zuerst müssen sich die versteckten Neuronen „aufteilen“, dann geht es schnell.

Was die versteckten Neuronen gelernt haben:

| Neuron | 00 | 01 | 10 | 11 | ≈ Gatter |
|---|---|---|---|---|---|
| h1 | 1.00 | 0.93 | 0.93 | 0.06 | NAND |
| h2 | 0.95 | 0.02 | 0.02 | 0.00 | NOR |

Ausgang: v1 = +11.18, v2 = −11.29 → out = „NAND und nicht NOR“ = „nicht beide und mindestens einer“ = XOR.

Das Netz hat also **nicht** unsere Lösung (OR/AND) gefunden, sondern eine gleichwertige. Es gibt viele
richtige Gewichtskombinationen, und welche gefunden wird, hängt vom Zufall beim Start ab.

**Wie oft klappt es?** (100 Seeds)

| Versteckte Neuronen | XOR gelöst |
|---|---|
| 1 | 0 von 100 |
| 2 | 76 von 100 |
| 3 | 99 von 100 |
| 4 | 100 von 100 |

- 1 verstecktes Neuron = wieder nur eine Linie → unmöglich.
- 2 reichen theoretisch, aber in einem Viertel der Fälle bleibt das Training in einem **lokalen Minimum** hängen:
  Der Gradient zeigt nirgends mehr bergab, obwohl die Lösung noch nicht erreicht ist.
- Mehr Neuronen als nötig machen das Training deutlich robuster. Das ist ein Grund, warum echte Netze oft
  größer sind, als es die Aufgabe streng genommen verlangt.

**Symmetrischer Start:** Beide versteckten Neuronen starten mit identischen Gewichten. Dann bekommen sie
identische Gradienten und bleiben für immer identisch, das Netz hat effektiv nur ein verstecktes Neuron
(Genauigkeit 75 %). Deshalb werden Gewichte **zufällig** initialisiert („Symmetrie brechen“).

## Begriffe

| Begriff | Bedeutung |
|---|---|
| Versteckte Schicht | Neuronen zwischen Ein- und Ausgabe, ohne eigenes Target |
| Backpropagation | Kettenregel rückwärts durch alle Schichten, liefert den Gradienten jedes Gewichts |
| δ (Delta) | Fehlersignal eines Neurons: dLoss/dz |
| Lokales Minimum | Stelle, an der der Gradient ≈ 0 ist, der Loss aber nicht minimal |
| Plateau | Phase, in der der Loss lange kaum sinkt, bevor er plötzlich fällt |
| Symmetrie brechen | Zufällige Startgewichte, damit Neuronen Unterschiedliches lernen können |

## Code

Ursprünglich gab es dafür die Klassen `Neuron` (mit `backpropagate`) und `TwoLayerNetwork`, nachzulesen in
Commit `9516ef3` (letzter Stand vor dem Umbau). Sie sind im allgemeinen Netz aufgegangen (siehe „Umsetzung“ unten): Das Netz 2 → n → 1 ist
heute `NetworkModel.layered(random, 2, n, 1)`, die Ergebnisse oben sind damit Zahl für Zahl gleich.

- `src/main/java/.../neuralnetwork/XorDemo.java`: Demo mit den vier Experimenten oben, in IntelliJ starten
- `src/test/java/.../neuralnetwork/HiddenLayerTest.java`: `reproducesTheResultFromTheLearningNote`
  (hält die Zahlen oben fest), `learnsXor`, `singleHiddenNeuronCannotLearnXor`, `symmetricStartStaysSymmetric`

## Zum Selbst-Ausprobieren

- In `XorDemo` `SEED` ändern: Welche Gatter lernen h1 und h2 diesmal? (OR/AND, NAND/NOR, „x1 und nicht x2“ …)
- Einen Seed suchen, bei dem 2 Neuronen scheitern, und die Gewichte ansehen: Was hat das Netz stattdessen gelernt?
- `HIDDEN` auf 4 setzen: Was machen die zusätzlichen Neuronen? Sind manche überflüssig?
- `LEARNING_RATE` auf 0.1 setzen: Wie lange dauert jetzt das Plateau?

## Designüberlegungen für das allgemeine Netz

> Ergebnis einer Diskussion: Wie modelliert man ein Netz sauber, ohne dass die Berechnung langsam wird?
> Das lesbare Modell und das Speichern sind umgesetzt (siehe „Umsetzung“ unten), das compilierte
> Rechenmodell nicht.
>
> **Leitlinie: Lesbarkeit vor Performance.** Optimiert wird erst, wenn die Performance nachweislich nicht
> mehr reicht. Deshalb wird zuerst nur das lesbare Modell gebaut, und es rechnet selbst. Das compilierte
> Rechenmodell unten ist die *vorbereitete* Optimierung für später.

### Wo hängen die Gewichte?

Im damaligen Code (Commit `9516ef3`) stand `weights[i]` eines `Neuron` für die Verbindung „Eingang i → dieses Neuron“.
Jedes Neuron besitzt also seine **eingehenden** Verbindungen, nur ohne eigene Klasse. Für die Rechnung ist
das passend, denn Forward Pass (`z = Σ w_i·x_i + b`) und Backprop (`δ·x_i`, `δ·w_i`) laufen immer aus Sicht
des empfangenden Neurons.

Mathematisch ist das Gewicht `w_ij` aber eine Eigenschaft der **Kante** i → j und gehört keinem der beiden
Neuronen allein. Eine eigene `Connection`-Klasse ist deshalb für die *Beschreibung* eines Netzes sauberer.
Für die *Berechnung* ist ein Objekt pro Gewicht dagegen ungünstig: viele kleine Objekte, schlechte
Cache-Nutzung, und es führt weg von der üblichen Form `z = W·x + b` mit einer Gewichtsmatrix pro Schicht.

### Zwei Modelle: Beschreiben und Rechnen

Die Lösung: zwei getrennte Darstellungen mit einem Übersetzungsschritt dazwischen, ähnlich wie ein Compiler
(oder SQL → Ausführungsplan, NEAT-Genotyp → Phänotyp, TensorFlow-Graph → Matrix-Operationen).

```
NetworkModel (Snapshot)  ──compile()──►  CompiledNetwork (veränderlich, Arrays, wird trainiert)
        ▲                                          │
        └─────────────────snapshot()───────────────┘
```

**Modell (Beschreibung)**: lesbar, mit Namen. Die Struktur (welche Neuronen, welche Verbindungen) steht
nach `build()` fest. Gewichte und Biases ändern sich beim Training, solange das Modell selbst rechnet:

| Element | Trägt | Warum |
|---|---|---|
| `Neuron` | Id, Rolle (Input/Hidden/Output), Aktivierungsfunktion, **Bias** | Der Bias gehört zu genau einem Neuron. |
| `Connection` | von, nach, **Gewicht** | Das Gewicht ist eine Eigenschaft der Kante. |
| `NetworkModel` | alle Neuronen und Verbindungen | Nur das Netz kennt den Graphen und liefert `incoming(id)` / `outgoing(id)`. |

- Neuronen kennen ihre Verbindungen **nicht**. Sonst gibt es doppelte Verweise, die man synchron halten muss.
- Erstellt wird das Modell über einen Builder. `build()` prüft: eindeutige Ids, Verbindungen zeigen auf
  existierende Neuronen, keine Zyklen, nichts führt *in* einen Input oder *aus* einem Output.
- Alternative zum Bias am Neuron: eine Verbindung von einem konstanten „1-Neuron“. Das ist eleganter (alle
  Parameter sind Kanten), aber schwerer zu lesen.

**Rechenmodell (`CompiledNetwork`)**: Schichten mit Gewichtsmatrix `W[j][i]` (Zeile j = Neuron j,
Spalte i = Eingang i) und Bias-Vektor `b`. Eine Zeile der Matrix entspricht genau einem heutigen `Neuron`.
Nur hier werden beim Training Gewichte verändert.

**`compile()`** übersetzt das Modell:
1. prüfen (zyklenfrei, alle Ausgänge erreichbar),
2. Neuronen in Schichten einteilen (Tiefe = längster Weg vom Eingang),
3. Indizes vergeben, und zwar **deterministisch** (z.B. nach Schicht, dann nach Name),
4. Matrizen füllen. Fehlende Verbindungen werden 0 und brauchen eine Maske, damit sie beim Training nicht
   entstehen.

**`snapshot()`** erzeugt ein *neues* Modell mit den aktuellen Gewichten. Dafür merkt sich das compilierte
Netz die Zuordnung `(Schicht, j, i) ↔ (von, nach)`.

### Wem gehören die Gewichte?

**Solange nur das lesbare Modell existiert**, ist die Antwort einfach: Die Gewichte gehören der
`Connection`, der Bias dem `Neuron`, und das Training verändert sie direkt dort. Ein Snapshot ist dann nur
eine Kopie, z.B. zum Speichern oder für einen Vergleich vorher/nachher.

Schwierig wird es erst, **wenn später das compilierte Rechenmodell dazukommt** und es zwei Darstellungen gibt.
Beim Training ändern sich die Gewichte dann nur in den Arrays, das Objektmodell wäre danach veraltet.
Möglichkeiten:

| Variante | Bewertung |
|---|---|
| Modell ist nur Bauanleitung und Snapshot, das compilierte Netz ist der Arbeitszustand | **bevorzugt, falls es so weit kommt**: Ein Snapshot behauptet nie, aktuell zu sein, deshalb veraltet nichts heimlich |
| Gewichte explizit zurückschreiben (`model.update(net)`) | funktioniert, aber man muss daran denken |
| `Connection` zeigt direkt in das Array | immer aktuell, aber das Modell ist dann nur noch eine Sicht auf die Arrays |

### Was das bringt, und wann es sich lohnt

- Lesbare Tests („Gewicht x1 → h1 ist nach dem Training positiv“ statt `weights[0][0][0] > 0`)
- Visualisierung (Linienstärke = Gewicht), Vergleich vorher/nachher
- Beliebige Formen: Verbindungen, die Schichten überspringen, oder fehlende Verbindungen
- Rechen-Engine austauschbar (Arrays, Vector API, …), ohne das Modell anzufassen
- Später **NEAT**: Das Modell ist dann bereits der Genotyp, Mutationen erzeugen neue Modelle.

Reihenfolge nach der Leitlinie „Lesbarkeit vor Performance“: Zuerst wird nur das Modell gebaut, und
Forward Pass und Backprop laufen direkt über `Neuron`- und `Connection`-Objekte. Für Snake mit ein paar
hundert Gewichten reicht das sehr wahrscheinlich. `compile()` und die Gewichtsmatrizen kommen erst dazu, wenn
eine Messung zeigt, dass das Training zu langsam ist. Dann ändert sich nur die Rechenseite, das Modell und
die Tests bleiben gleich.

### Speichern und Laden

Ein trainiertes Netz soll das Programmende überleben, z.B. um ein per Imitation gelerntes Snake-Netz später
gegen andere Agenten antreten zu lassen.

Mit dem lesbaren Modell ist das direkt: Neuronen und Verbindungen mit Namen, Bias und Gewicht ausschreiben.
Die folgende Falle betrifft erst die spätere, compilierte Variante.

**Falle:** Nur die Parameter-Arrays zu speichern reicht nicht. Ohne Schichtgrößen, Aktivierungen und
die Reihenfolge, in der `compile()` die Neuronen einsortiert hat, sind es nur Zahlen. Ändert sich die
Sortierung in einer neuen Version, lädt man **ohne Fehlermeldung** ein falsches Netz. Gespeichert wird also
immer **Struktur und Parameter** zusammen.

| | Modell speichern (JSON) | Compiliertes Netz speichern (binär) |
|---|---|---|
| Inhalt | Neuronen mit Bias, Verbindungen mit Gewicht, per Name | Schichtgrößen, Aktivierungen, Matrizen |
| Lesbar und vergleichbar | ja | kaum |
| Unabhängig von der internen Sortierung | ja | nein |
| Größe und Ladezeit | größer, langsamer | kompakt, schnell |

**Entscheidung:** Das Modell ist das offizielle Speicherformat: `save(model)` und `load(file)`, später
mit compiliertem Netz `save(net.snapshot())` und `load(file).compile()`. Das Laden läuft durch dieselben
Prüfungen wie der Builder, ein kaputtes File fällt sofort auf. Format ist **JSON** (mit Jackson): lesbar,
eingerückt, von Hand editierbar und von jedem Werkzeug lesbar. Ein Binärformat erst, wenn das spürbar bremst.
Bei ein paar hundert Gewichten passiert das nicht.

Serialisiert wird nicht die Klasse `NetworkModel` Feld für Feld: Darin zeigt eine `Connection` auf
`Neuron`-Objekte, und es gibt abgeleitete Dinge wie die Rechenreihenfolge. Stattdessen bilden drei schlanke
Records (`Json`, `NeuronJson`, `ConnectionJson`) das Modell eins zu eins ab: eine Liste von Neuronen mit
Rolle und Bias und eine Liste von Verbindungen mit Gewicht, die sich über **Namen** auf die Neuronen beziehen.

Dabei beachten:
- **Formatversion** ins File schreiben (`"format" : 1`).
- **Unbekannte Felder ablehnen:** Ein Tippfehler wie `"weigth"` soll auffallen und nicht still ignoriert
  werden (sonst fehlt das Gewicht).
- **Exakte Zahlen:** `Double.toString` / `Double.parseDouble` sind verlustfrei. Test: speichern, laden,
  und auf allen Beispielen müssen bit-genau gleiche Ausgaben herauskommen.
- **Benutzen oder Weitertrainieren?** Zum Benutzen reichen Struktur und Gewichte. Zum exakten Weitertrainieren
  braucht es zusätzlich Lernrate, Epoche, Zufallszustand und später den Zustand eines Optimierers. Das gehört
  in ein eigenes `TrainingState`, nicht ins Modell.

### Begriffe

| Begriff | Bedeutung |
|---|---|
| Gewichtsmatrix | alle Gewichte einer Schicht, `W[j][i]` = Verbindung Eingang i → Neuron j |
| Compile | Übersetzung des lesbaren Modells in die effiziente Rechenform |
| Snapshot | unveränderliche Momentaufnahme von Struktur und Gewichten |
| Genotyp / Phänotyp | (NEAT) Beschreibung des Netzes / daraus gebautes, ausführbares Netz |
| Round-Trip-Test | speichern → laden → prüfen, dass alles gleich ist |
| Topologische Sortierung | Reihenfolge, in der jedes Neuron nach all seinen Vorgängern kommt |
| Skip Connection | Verbindung, die eine oder mehrere Schichten überspringt |

## Umsetzung: das Netz als Graph

Paket `neuralnetwork`. Das Graph-Netz ersetzt die früheren Klassen `Neuron` (mit Gewichts-Array) und
`TwoLayerNetwork` vollständig. Diese hätten nur dieselbe Rechnung doppelt enthalten. Die alten Stände sind in
Git nachzulesen (`c090eff` einzelnes Neuron, `9516ef3` letzter Stand vor dem Umbau). `NeuronDemo` und `XorDemo` laufen heute auf dem Graph-Netz und liefern
dieselben Zahlen wie in den Lernnotizen.

```java
NetworkModel xor = NetworkModel.builder()
        .input("x1").input("x2")
        .hidden("or", -10).hidden("and", -30)
        .output("xor", -10)
        .connect("x1", "or", 20).connect("x2", "or", 20)
        .connect("x1", "and", 20).connect("x2", "and", 20)
        .connect("or", "xor", 20).connect("and", "xor", -20)
        .build();

NetworkModel learned = NetworkModel.layered(new Random(42), 2, 2, 1);   // x1, x2 → h1, h2 → out
```

**Rechenreihenfolge.** `build()` sortiert die Neuronen einmal **topologisch**: Jedes Neuron kommt nach allen,
die in es hineinführen. Bilden die Verbindungen einen Kreis, gibt es keine solche Reihenfolge, und `build()`
lehnt das Netz ab.

**Forward Pass:** die Liste vorwärts durchgehen. Jedes Neuron rechnet
`sigmoid(bias + Σ gewicht · ausgabe(von))` über seine eingehenden Verbindungen.

**Backpropagation:** die Liste rückwärts durchgehen. Für jedes Neuron braucht man `dLoss/dOutput`:

```
Ausgabe-Neuron k:    dLoss/dOutput = 2·(output_k − target_k)
verstecktes Neuron:  dLoss/dOutput = Σ δ(nach) · gewicht    über alle ausgehenden Verbindungen
δ                  = dLoss/dOutput · output·(1 − output)
dLoss/dBias        = δ
dLoss/dGewicht(von → nach) = δ(nach) · output(von)
```

Das ist genau die Rechnung von oben, nur muss das Netz nicht mehr wissen, wie viele Schichten es gibt.
Die Reihenfolge reicht. Mehrere Ausgänge: Der Loss ist die Summe `Σ (output_k − target_k)²`, jedes
Ausgabe-Neuron bekommt seinen eigenen Teil.

### Ergebnisse (`NetworkModelDemo`)

- **Gleiche Rechnung wie vorher:** `NetworkModel.layered(new Random(42), 2, 2, 1)` zieht die Zufallszahlen in
  derselben Reihenfolge wie das frühere `TwoLayerNetwork` und lernt exakt dieselben Gewichte (h1 → out = +11.18,
  h2 → out = −11.29, Loss 0.0001). Vor dem Entfernen der alten Klassen wurden die Ausgaben beider Demos
  verglichen: Alle Zahlen sind gleich.
- **Rundung zählt:** Beim ersten Vergleich zeigte das einzelne Neuron bei XOR 25 % statt 50 % Genauigkeit.
  Grund: `dLoss/dOutput · output · (1 − output)` wurde anders geklammert als früher. Die Ausgaben liegen bei
  XOR fast genau auf 0.5, und schon die winzige Rundungsdifferenz entscheidet, ob 0.4999… oder 0.5000…
  herauskommt. Mathematisch gleich ist am Computer nicht immer bit-genau gleich.
- **Gewichte per Name:** Die Demo gibt jedes Gewicht als „x1 → h1: 0.46 → −5.29“ aus, vorher und nachher.
- **Was nur der Graph kann:** Mit Skip Connections von x1, x2 direkt zum Ausgang reicht für XOR ein
  **einziges** verstecktes Neuron. Mit Seed 3 lernt h dabei NOR (0.97 / 0.01 / 0.01 / 0.00). Der Ausgang
  rechnet „nicht beide“ direkt aus x1 und x2 und „nicht keiner“ über h. Ohne Skip Connections scheitert ein
  einzelnes verstecktes Neuron an XOR (0 von 100 Seeds).
- **Speichern und Laden:** Das trainierte Netz landet in `target/xor.json` und gibt nach dem Laden bit-genau
  dasselbe aus (gekürzt):

```json
{
  "format" : 1,
  "neurons" : [ {
    "name" : "x1",
    "role" : "INPUT"
  }, {
    "name" : "h1",
    "role" : "HIDDEN",
    "bias" : 7.901528599277352
  }, {
    "name" : "out",
    "role" : "OUTPUT",
    "bias" : -5.358021815405002
  } ],
  "connections" : [ {
    "from" : "x1",
    "to" : "h1",
    "weight" : -5.285572330116938
  }, {
    "from" : "h2",
    "to" : "out",
    "weight" : -11.293053546339179
  } ]
}
```

  Eingänge haben keinen Bias, deshalb fehlt das Feld bei ihnen.

### Code

- `neuralnetwork/Neuron.java`: Name, Rolle (INPUT/HIDDEN/OUTPUT), Bias, aber keine Gewichte
- `neuralnetwork/Connection.java`: von, nach, Gewicht
- `neuralnetwork/NetworkModel.java`: Graph, Builder mit Prüfungen, topologische Sortierung, `layered(...)`,
  Forward Pass, Backprop, Training, `copy()`
- `neuralnetwork/TrainingExample.java`: Eingabe plus ein Target pro Ausgang
- `neuralnetwork/LogicGates.java`: AND, OR, XOR als `TrainingExample`s
- `neuralnetwork/NetworkModelFile.java`: Speichern und Laden als JSON (Jackson 3), mit den Records `Json`,
  `NeuronJson`, `ConnectionJson`
- `neuralnetwork/NetworkModelDemo.java`: die vier Experimente oben, in IntelliJ starten
- Tests: `NetworkModelTest` (u.a. Gradient-Check mit zwei versteckten Schichten, zwei Ausgängen und einer
  Skip Connection, `skipConnectionsLetOneHiddenNeuronLearnXor`,
  `learnsSeveralOutputsAtOnce`), `NetworkModelFileTest` (Round-Trip bit-genau, kaputte Files wie Tippfehler im Feldnamen, fehlende Werte, unbekannte Version)

### Zum Selbst-Ausprobieren

- In der Demo `layered(..., 2, 3, 3, 1)`: Lernt ein tieferes Netz XOR schneller oder langsamer?
- Bei Teil 3 andere Seeds: Lernt h mal NOR, mal AND? Wie sieht dann der Ausgang aus?
- `target/xor.json` von Hand ändern (ein Gewicht umdrehen) und laden: Was passiert mit der Genauigkeit?

## Nächster Schritt

Das allgemeine Netz ist fertig (siehe „Umsetzung“). Die Optimierung mit `compile()` → `CompiledNetwork` und
Gewichtsmatrizen kommt nur, wenn eine Messung zeigt, dass das Training zu langsam ist.

Jetzt **Imitation Learning** (umgesetzt, siehe Lernnotiz 03): Das Netz bekommt die 11 Snake-Merkmale als Eingabe und lernt, dieselbe Aktion
zu wählen wie der Rule-Based Agent. Das trainierte Netz wird gespeichert und kann später gegen die anderen
Agenten antreten.
