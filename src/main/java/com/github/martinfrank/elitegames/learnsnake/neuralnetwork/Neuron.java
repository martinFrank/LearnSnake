package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

/**
 * Ein Neuron im {@link NetworkModel}: ein Knoten im Graphen.
 * <p>
 * Das Neuron trägt <b>keine Gewichte</b>. Ein Gewicht gehört zu einer {@link Connection}, also zur Kante
 * zwischen zwei Neuronen. Das Neuron trägt nur, was wirklich ihm allein gehört:
 * <ul>
 *     <li>einen <b>Namen</b>, damit man es im Netz wiederfindet (z.B. "x1", "h2", "out"),</li>
 *     <li>seine <b>Rolle</b>: Eingang, verstecktes Neuron oder Ausgang,</li>
 *     <li>seinen <b>Bias</b>, die Grundneigung unabhängig von den Eingängen.</li>
 * </ul>
 * Das Neuron kennt seine Verbindungen nicht. Nur das {@link NetworkModel} kennt den ganzen Graphen
 * und beantwortet Fragen wie "Welche Verbindungen gehen in dieses Neuron hinein?".
 * <p>
 * Alle versteckten und Ausgabe-Neuronen verwenden Sigmoid als Aktivierungsfunktion.
 */
public final class Neuron {

    /** Welche Aufgabe ein Neuron im Netz hat. */
    public enum Role {
        /** Gibt nur den Eingabewert weiter, rechnet nichts und hat keinen Bias. */
        INPUT,
        /** Sitzt zwischen Ein- und Ausgabe, hat kein eigenes Target. */
        HIDDEN,
        /** Seine Ausgabe ist eine Ausgabe des Netzes, hier wird der Loss gemessen. */
        OUTPUT
    }

    private final String name;
    private final Role role;
    private double bias;

    Neuron(String name, Role role, double bias) {
        this.name = name;
        this.role = role;
        this.bias = bias;
    }

    public String name() {
        return name;
    }

    public Role role() {
        return role;
    }

    public double bias() {
        return bias;
    }

    /** Nur das Netz selbst verändert den Bias, beim Training. */
    void setBias(double bias) {
        this.bias = bias;
    }

    @Override
    public String toString() {
        return name;
    }
}
