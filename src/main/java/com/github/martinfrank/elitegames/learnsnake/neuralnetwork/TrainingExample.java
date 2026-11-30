package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

/**
 * Ein Trainingsbeispiel für überwachtes Lernen: "Bei dieser Eingabe sind das die richtigen Antworten."
 * <p>
 * Es gibt ein Target pro Ausgabe-Neuron. Bei den logischen Gattern ist es genau eines, z.B. {@code {1}}.
 * Bei Snake z.B. eines pro Aktion: {@code {0, 1, 0}} = "geradeaus ist richtig".
 *
 * @param input   die Eingabewerte, einer pro Eingangs-Neuron, z.B. {@code {1, 0}}
 * @param targets die gewünschten Ausgaben, eine pro Ausgabe-Neuron
 */
public record TrainingExample(double[] input, double[] targets) {

    /** Beispiel mit genau einem Ausgang, z.B. {@code of(0, 1, 1)}: Eingabe (0, 1), richtige Antwort 1. */
    public static TrainingExample of(double x1, double x2, double target) {
        return new TrainingExample(new double[]{x1, x2}, new double[]{target});
    }
}
