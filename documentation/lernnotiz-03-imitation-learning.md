# Lernnotiz 03: Imitation Learning – das Netz lernt Snake

Stand: 2026-11-30 · Schritt 7 (eigenes neuronales Netz), dritter Teil

## Ausgangspunkt

Das allgemeine Netz (Lernnotiz 02) kann beliebig viele Eingänge, Schichten und Ausgänge. Jetzt soll es Snake
spielen. Die einfachste Art, ihm das beizubringen: **vormachen lassen.** Der Rule-Based Agent spielt, das Netz
lernt, in derselben Situation dieselbe Aktion zu wählen.

Das ist **überwachtes Lernen**, genau wie bei XOR: Für jedes Beispiel ist die richtige Antwort bekannt.
Nur kommen die Beispiele jetzt aus echten Spielen statt aus einer Wahrheitstabelle.

## Ablauf

```
1. Vormachen:   Rule-Based Agent spielt 100 Episoden, RecordingAgent schreibt jeden Zug mit
                → 14'921 Beispiele "Situation → Aktion des Lehrers"
2. Lernen:      Netz 11 → 16 → 3 wird darauf trainiert (30 Epochen, gemischte Reihenfolge)
3. Prüfen:      auf 20 anderen Episoden: Wählt das Netz dieselbe Aktion?
4. Spielen:     NeuralNetworkAgent nimmt die Aktion mit der höchsten Ausgabe
```

### Ein Beispiel

```
Eingänge (11 Merkmale)                               Targets (eines pro Aktion)
danger_straight danger_left danger_right              straight left right
      1              0           0                        0       1    0      = "links"
moving_up moving_right moving_down moving_left
    0          1           0          0
food_up food_right food_down food_left
   1        0          0         0
```

Die gewählte Aktion bekommt das Target 1, die anderen 0 (**One-Hot**). Das Netz lernt für jede Aktion:
„Würde der Lehrer das jetzt tun?“ Gespielt wird die Aktion mit der höchsten Ausgabe (**argmax**).

Die Neuronen tragen sprechende Namen. Im gespeicherten Netz `models/snake-imitation-rule-based.json` steht also
z.B. `food_left → h3` statt `x11 → h3`.

### Gemischte Reihenfolge

Bei XOR war die Reihenfolge der vier Beispiele egal. Aus Spielen kommen aber lange Strecken ähnlicher
Situationen hintereinander, z.B. viele Schritte geradeaus aufs Essen zu. In fester Reihenfolge würde das Netz
immer in Richtung „das, was gerade dran war“ geschoben und das Frühere wieder vergessen. Deshalb werden die
Beispiele pro Epoche **gemischt** (`trainEpoch(examples, learningRate, random)`).

### Trainings- und Testdaten

Geprüft wird auf Spielen, die beim Training **nicht** dabei waren. Sonst wüsste man nicht, ob das Netz die
Regel gelernt hat oder nur die Beispiele auswendig kann.

## Ergebnisse (`Main`, 10×10, Seed 42)

**Der Datensatz ist kleiner, als er aussieht:** 14'921 Züge, aber nur **244 verschiedene Situationen**.
Die 11 Merkmale sind Ja/Nein-Werte, und der Lehrer entscheidet in derselben Situation immer gleich.
Das Netz muss also im Kern eine Tabelle mit 244 Zeilen lernen.

**Lernverlauf** (Lernrate 0.5):

| Epoche | Loss | Übereinstimmung Training | Test |
|---|---|---|---|
| 0 | 0.7139 | 76.46 % | 75.41 % |
| 1 | 0.0251 | 99.27 % | 98.97 % |
| 5 | 0.0022 | 99.97 % | 99.96 % |
| 10 | 0.0008 | 100.00 % | 100.00 % |
| 30 | 0.0001 | 100.00 % | 100.00 % |

Schon das untrainierte Netz liegt bei 76 %. Das ist kein Können: Der Lehrer fährt meistens geradeaus,
und das zufällige Startnetz bevorzugt zufällig auch „geradeaus“. Eine hohe Zahl allein sagt also wenig, man
muss sie mit dem einfachsten Raten vergleichen.

**Spielstärke** (10'000 neue Spiele, Seed 4242):

| Agent | Score Ø | Score max | Schritte Ø |
|---|---|---|---|
| Random | 0.17 | 4 | 20.1 |
| Rule-Based (Lehrer) | 18.08 | 46 | 144.6 |
| **Neuronales Netz (lernt von Rule-Based)** | **18.08** | **46** | **144.6** |
| Q-Learning | 20.78 | 47 | 172.1 |
| Neuronales Netz (lernt von Q-Learning) | 20.80 | 48 | 172.0 |

Das Netz spielt **exakt** wie sein Lehrer: In 14'262 Prüfzügen aus neuen Spielen wählt es kein einziges Mal
eine andere Aktion. Damit erbt es auch seine Schwäche: Es schaut nur einen Schritt voraus und schließt sich
irgendwann selbst ein.

**Der Schüler wird höchstens so gut wie der Lehrer.** Beim Imitation Learning gibt es kein Ziel „viel Essen“,
nur „mach es wie er“. Der Q-Learning-Agent lernt dagegen aus der Belohnung und ist deshalb besser als der
Rule-Based Agent.

### Seltene Situationen werden zuletzt gelernt

Mit Lernrate 0.1 (statt 0.5) blieben nach 30 Epochen 99.91 % Übereinstimmung, und 5 Situationen wurden noch
falsch entschieden. Alle waren **selten**, mit 1 bis 6 Vorkommen bei fast 15'000 Zügen, z.B.:

```
6x  fährt ↑ | Gefahr: geradeaus links rechts | Essen ...   Lehrer: geradeaus   Netz: links
```

Das ist plausibel: Jedes Beispiel schiebt die Gewichte ein Stück. Eine Situation, die 2'000-mal vorkommt,
schiebt 2'000-mal, eine seltene nur ein paarmal. Mit größerer Lernrate oder mehr Epochen werden auch die
seltenen gelernt.

Die Situation oben ist zudem harmlos: In alle drei Richtungen ist Gefahr, die Schlange stirbt sowieso.
Gefährlicher wäre ein Fehler in einer seltenen Situation, in der es noch einen Ausweg gibt. Dann gerät die
Schlange in Lagen, die der Lehrer nie vorgemacht hat, und dort ist das Netz erst recht unsicher. Dieses
Problem heißt **Distribution Shift**: Der Schüler sieht beim Spielen andere Situationen als beim Lernen.
Hier tritt es nicht auf, weil das Netz am Ende in keiner Situation abweicht.

## Zweiter Lehrer: der Q-Learning-Agent

Jeder Agent kann Lehrer sein, denn der `RecordingAgent` ruft nur `chooseAction` auf. Also spielt nach dem
Q-Learning-Training auch der Q-Learning-Agent vor, mit `setTraining(false)`: ohne Zufallszüge und ohne dabei
weiterzulernen. Gleiche Einstellungen, gleiches Netz 11 → 16 → 3.

| | Lehrer Rule-Based | Lehrer Q-Learning |
|---|---|---|
| Vorgemachte Züge (100 Episoden) | 14'921 | 16'847 |
| Verschiedene Situationen | 244 | 236 |
| Übereinstimmung nach 30 Epochen (Test) | 100.00 % | 99.59 % |
| Abweichende Situationen (neue Spiele) | 0 | 15 |
| Score Ø Lehrer | 18.08 | 20.78 |
| **Score Ø Schüler** | **18.08** | **20.80** (max 48 statt 47) |

**Der Q-Learning-Agent ist schwerer nachzumachen.** Das Netz bleibt bei 99.6 % hängen, obwohl es weniger
verschiedene Situationen sind. Der Grund liegt darin, *wie* die beiden Lehrer entscheiden:

- Der **Rule-Based Agent** folgt einer einfachen Regel („sicher, dann Richtung Essen, dann geradeaus“). So eine
  Regel kann das Netz mit wenigen Gewichten nachbilden, und dann stimmt sie überall.
- Der **Q-Learning-Agent** hat für jede Situation einen eigenen Tabelleneintrag gelernt. Wo eine Situation selten
  vorkam oder egal ist, steht dort eine eher zufällige Entscheidung. Solche Ausnahmen passen in keine Regel.

8 der 15 abweichenden Situationen sind „Gefahr: geradeaus links rechts“. Dort stirbt die Schlange in jedem Fall.
Die Q-Werte aller drei Aktionen sind fast gleich schlecht, und welche minimal vorne liegt, ist Zufall. Das Netz
kann diesen Zufall nicht nachlernen, muss es aber auch nicht.

**Der Schüler spielt trotzdem so gut wie der Lehrer.** 20.80 gegenüber 20.78 ist im Rahmen der Schwankung
gleich: Die Abweichungen liegen in Situationen, die selten sind oder sowieso tödlich enden. Das zeigt auch, dass
die Übereinstimmung allein nicht reicht, um einen Schüler zu bewerten. Entscheidend ist, *wo* er abweicht.

**Der Schüler ist besser als der Rule-Based Agent, aber nur, weil sein Lehrer es ist.** Wer gut werden will,
braucht einen guten Lehrer. Um ohne Lehrer besser zu werden, muss das Netz selbst aus der Belohnung lernen
(siehe „Nächster Schritt“).

## Begriffe

| Begriff | Bedeutung |
|---|---|
| Imitation Learning | Lernen durch Nachmachen: Beispiele „Situation → Aktion“ von einem Lehrer |
| Überwachtes Lernen | Für jedes Beispiel ist die richtige Antwort bekannt |
| Demonstration | Ein vorgemachter Zug bzw. eine vorgemachte Episode |
| One-Hot | Target mit einer 1 an der Stelle der richtigen Aktion, sonst 0 |
| argmax | Die Stelle des größten Werts, hier: die gewählte Aktion |
| Übereinstimmung | Anteil der Situationen, in denen das Netz wie der Lehrer entscheidet |
| Trainings- / Testdaten | Daten zum Lernen / getrennte Daten zum Prüfen |
| Distribution Shift | Der Schüler gerät in Situationen, die in den Trainingsdaten nicht vorkamen |

## Code

- `agent/RecordingAgent.java`: schaut dem Lehrer über die Schulter, ein `TrainingExample` pro Zug
- `agent/NeuralNetworkAgent.java`: spielt mit dem Netz, Aktion mit der höchsten Ausgabe
- `training/ImitationLearning.java`: vormachen, trainieren, prüfen; `agreement`, `disagreements`,
  `distinctSituations`
- `neuralnetwork/NetworkModel.java`: neu `trainEpoch(examples, learningRate, random)` (gemischt) und
  `layered(random, inputNames, outputNames, hiddenLayerSizes...)` mit eigenen Namen
- `game/snake/SnakeEnvironment.java`: neu `OBSERVATION_NAMES` und `ACTION_NAMES`
- `Main.java`: `imitate(teacherName, teacher)` für beliebige Lehrer; erst Rule-Based, nach dem Q-Learning-Training
  der Q-Learning-Agent; speichert `models/snake-imitation-rule-based.json` und `models/snake-imitation-q-learning.json`
- `ui/SnakeApp.java`: Auswahl „Neuronales Netz (lernt von Rule-Based)“ und „… (lernt von Q-Learning)“ zum Zuschauen
- Test: `ImitationLearningTest`, u.a. `networkLearnsToPlayLikeTheTeacher`

## Zum Selbst-Ausprobieren

In `ImitationLearning.Settings.DEFAULT`:
- `learningRate` auf 0.1: Welche Situationen bleiben falsch? Wie oft kommen sie vor?
- `hiddenNeurons` auf 2 oder 4: Reicht ein kleines Netz für 244 Situationen?
- `demonstrationEpisodes` auf 5: Lernt das Netz trotzdem alles? Was passiert in Situationen, die es nie
  gesehen hat?
- In `models/snake-imitation-rule-based.json` nachsehen: Welche Eingänge haben die größten Gewichte?

## Nächster Schritt

Um besser als der Lehrer zu werden, muss das Netz aus dem **Ergebnis** lernen statt aus Vorbildern.
Das ist Schritt 8: ein **Deep Q-Network (DQN)**. Das Netz ersetzt die Q-Table im Q-Learning-Agenten und
schätzt für jede Aktion, wie viel Belohnung sie noch bringt.
