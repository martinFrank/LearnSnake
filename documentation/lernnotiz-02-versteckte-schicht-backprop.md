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

Das Netz besteht aus ganz normalen `Neuron`-Objekten. Ein Neuron muss nicht wissen, ob es versteckt ist oder
der Ausgang. Für `Neuron.backpropagate(input, dLoss/dOutput)` braucht es nur eine Zahl von „weiter hinten“:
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

- `src/main/java/.../nn/Neuron.java`: neu `backpropagate(input, dLossDOutput)`, der Gradient enthält jetzt auch `inputs()`
- `src/main/java/.../nn/TwoLayerNetwork.java`: eine Liste versteckter `Neuron`s plus ein Ausgabe-`Neuron`; Forward Pass, Backpropagation, Gradientenabstieg
- `src/main/java/.../nn/XorDemo.java`: Demo mit den vier Experimenten oben, in IntelliJ starten
- `src/test/java/.../nn/TwoLayerNetworkTest.java`: u.a. `backpropagationMatchesNumericalDerivative`
  (Gradient-Check für **jedes** Gewicht beider Schichten), `learnsXor`, `singleHiddenNeuronCannotLearnXor`,
  `symmetricStartStaysSymmetric`

## Zum Selbst-Ausprobieren

- In `XorDemo` `SEED` ändern: Welche Gatter lernen h1 und h2 diesmal? (OR/AND, NAND/NOR, „x1 und nicht x2“ …)
- Einen Seed suchen, bei dem 2 Neuronen scheitern, und die Gewichte ansehen: Was hat das Netz stattdessen gelernt?
- `HIDDEN` auf 4 setzen: Was machen die zusätzlichen Neuronen? Sind manche überflüssig?
- `LEARNING_RATE` auf 0.1 setzen: Wie lange dauert jetzt das Plateau?

## Nächster Schritt

`TwoLayerNetwork` zu einem **allgemeinen Netz** mit beliebig vielen Schichten und mehreren Ausgängen
verallgemeinern (Schritt 2 der Backprop in einer Schleife). Dann **Imitation Learning**: Das Netz bekommt die
11 Snake-Merkmale als Eingabe und lernt, dieselbe Aktion zu wählen wie der Rule-Based Agent.
