package com.github.martinfrank.elitegames.learnsnake.nn;

/**
 * Ein Trainingsbeispiel für überwachtes Lernen: "Bei dieser Eingabe ist das die richtige Antwort."
 *
 * @param input  die Eingabewerte, z.B. {@code {1, 0}}
 * @param target die gewünschte Ausgabe, z.B. {@code 0}
 */
public record Example(double[] input, double target) {
}
