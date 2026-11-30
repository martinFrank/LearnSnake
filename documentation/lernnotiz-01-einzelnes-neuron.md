# Lernnotiz 01: Das einzelne Neuron

Stand: 2026-11-24 · Schritt 7 (eigenes neuronales Netz), erster Teil

## Ausgangspunkt

Q-Learning mit Q-Tabelle ist verstanden und funktioniert (Score ≈ 18–21, gleichauf mit Rule-Based).
Grenze der Q-Tabelle: Jeder Zustand ist ein eigener Eintrag. Es gibt **keine Verallgemeinerung**, und bei
reichhaltigeren Observations explodiert die Zahl der Zustände. Neuronale Netze lösen das: Sie *berechnen*
Werte aus Gewichten, statt sie einzeln zu speichern.

## Was ein Neuron rechnet (Forward Pass)

```
x1 ──w1──┐
         ├──►  z = w1·x1 + w2·x2 + b  ──►  output = sigmoid(z)   (0..1)
x2 ──w2──┘
```

- **Gewichte w:** Wie wichtig ist jeder Eingang (positiv = dafür, negativ = dagegen)?
- **Bias b:** die Grundneigung, wirkt wie eine **Schwelle**.
- **Sigmoid:** `1 / (1 + e^-z)` drückt z in den Bereich 0..1 (lesbar als „Wahrscheinlichkeit für Ja“).

## Wie es lernt

1. **Loss** (wie falsch?): `(output − target)²`
2. **Gradient** (in welche Richtung muss sich jedes Gewicht ändern, und wie stark?), per **Kettenregel**:

   ```
   w ──► z ──► output ──► loss

   dLoss/dw = dLoss/dOutput · dOutput/dz · dz/dw
            = 2·(output − target) · output·(1 − output) · x
   ```
3. **Gradientenabstieg:** `w ← w − α · Gradient` (α = Lernrate)

Ein Eingang, der 0 war, hat zum Fehler nichts beigetragen. Sein Gradient ist 0, sein Gewicht bleibt gleich.

**Verbindung zu Q-Learning:** Dieselbe Idee („Schätzwert ein Stück in Richtung richtig schieben“), aber es
werden alle Gewichte gleichzeitig verschoben statt eines einzelnen Tabelleneintrags.

## Begriffe

| Begriff | Bedeutung |
|---|---|
| Forward Pass | Eingabe → Ausgabe ausrechnen |
| Loss | Zahl für „wie falsch“, 0 = perfekt |
| Gradient | Ableitung des Loss nach jedem Gewicht |
| Gradientenabstieg | Gewichte gegen den Gradienten verschieben |
| Lernrate | Schrittgröße beim Verschieben |
| Epoche | Jedes Trainingsbeispiel einmal angesehen |
| Gradient-Check | Hergeleiteten Gradienten mit „Gewicht minimal ändern und Loss vergleichen“ prüfen |

## Ergebnisse (`NeuronDemo`, Seed 42, Lernrate 1.0, 10'000 Epochen)

| Gatter | Loss am Ende | Genauigkeit | Gelernt |
|---|---|---|---|
| AND | 0.0001 | 100 % | w1 = w2 = 8.75, b = −13.21 |
| OR  | 0.0001 | 100 % | w1 = w2 = 9.39, b = −4.46 |
| XOR | 0.2577 (bleibt stehen) | 50 % | – |

Die Gewichte lesen:
- **AND:** Ein aktiver Eingang ergibt 8.75 − 13.21 < 0 → nein. Zwei aktive Eingänge ergeben > 0 → ja. Der Bias verlangt „beide“.
- **OR:** Der Bias ist nur −4.46, also reicht ein aktiver Eingang.

**Warum XOR scheitert:** Ein Neuron trennt nur mit **einer geraden Linie**. Die XOR-Punkte liegen wie ein Schachbrett,
keine Linie trennt sie (sie sind nicht *linear separierbar*). Das liegt an der Struktur, nicht an zu wenig Training.

## Code

Ursprünglich gab es dafür eine eigene Klasse `Neuron` mit einem Gewichts-Array, nachzulesen in Commit
`c090eff`. Heute ist ein einzelnes Neuron einfach das kleinste Netz aus dem allgemeinen Netz
(siehe Lernnotiz 02, „Umsetzung“): zwei Eingänge, direkt mit einem Ausgang verbunden,
`NetworkModel.layered(random, 2, 1)`. Die Ergebnisse oben sind damit Zahl für Zahl gleich.

- `src/main/java/.../neuralnetwork/NetworkModel.java`: Forward Pass, Loss, Gradient, Gradientenabstieg (ausführlich kommentiert)
- `src/main/java/.../neuralnetwork/LogicGates.java`: Trainingsdaten AND / OR / XOR
- `src/main/java/.../neuralnetwork/NeuronDemo.java`: Demo, in IntelliJ starten
- `src/test/java/.../neuralnetwork/SingleNeuronTest.java`: `learnsAnd`, `learnsOr`, `cannotLearnXor`
- Der Gradient-Check steht in `NetworkModelTest.backpropagationMatchesNumericalDerivative`

## Zum Selbst-Ausprobieren

- `LEARNING_RATE` in `NeuronDemo` auf 0.1 oder 10 setzen: Wie verändert sich der Verlauf des Loss?
- Anderen Seed nehmen: Kommt bei AND immer dasselbe heraus?

## Nächster Schritt

**Versteckte Schicht + Backpropagation** (Netz 2 → 2–4 → 1): Jedes versteckte Neuron zieht seine eigene Linie,
und das Ausgabe-Neuron kombiniert sie („OR, aber nicht AND“ = XOR). Backpropagation ist dieselbe Kettenregel,
nur rückwärts durch zwei Schichten. Danach: Imitation des Rule-Based Agents auf Snake.
