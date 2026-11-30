package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

import java.util.List;

/**
 * Die kleinstmöglichen Lernaufgaben: logische Gatter mit zwei Eingängen und einem Ausgang.
 * Vier Beispiele, man kann jede Zahl im Kopf nachrechnen.
 */
public final class LogicGates {

    /** Nur wenn beide Eingänge 1 sind, ist das Ergebnis 1. */
    public static final List<TrainingExample> AND = List.of(
            TrainingExample.of(0, 0, 0),
            TrainingExample.of(0, 1, 0),
            TrainingExample.of(1, 0, 0),
            TrainingExample.of(1, 1, 1));

    /** Sobald ein Eingang 1 ist, ist das Ergebnis 1. */
    public static final List<TrainingExample> OR = List.of(
            TrainingExample.of(0, 0, 0),
            TrainingExample.of(0, 1, 1),
            TrainingExample.of(1, 0, 1),
            TrainingExample.of(1, 1, 1));

    /**
     * Genau ein Eingang muss 1 sein. Das berühmte Gegenbeispiel: Kein einzelnes Neuron kann das lernen,
     * weil man die Einsen und Nullen nicht mit einer geraden Linie trennen kann.
     */
    public static final List<TrainingExample> XOR = List.of(
            TrainingExample.of(0, 0, 0),
            TrainingExample.of(0, 1, 1),
            TrainingExample.of(1, 0, 1),
            TrainingExample.of(1, 1, 0));

    private LogicGates() {
    }
}
