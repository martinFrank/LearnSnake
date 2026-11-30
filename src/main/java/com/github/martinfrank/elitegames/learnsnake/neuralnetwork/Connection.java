package com.github.martinfrank.elitegames.learnsnake.neuralnetwork;

/**
 * Eine gerichtete Verbindung von einem Neuron zu einem anderen, mit ihrem <b>Gewicht</b>.
 * <pre>
 *   from ──weight──► to
 * </pre>
 * Das Gewicht sagt, wie stark und in welche Richtung die Ausgabe von {@code from} in die Summe von {@code to}
 * eingeht: positiv = spricht dafür, negativ = dagegen.
 * <p>
 * Mathematisch ist das Gewicht w_ij eine Eigenschaft der Kante i → j und gehört keinem der beiden Neuronen
 * allein. Deshalb steckt es hier und nicht im {@link Neuron}.
 */
public final class Connection {

    private final Neuron from;
    private final Neuron to;
    private double weight;

    Connection(Neuron from, Neuron to, double weight) {
        this.from = from;
        this.to = to;
        this.weight = weight;
    }

    public Neuron from() {
        return from;
    }

    public Neuron to() {
        return to;
    }

    public double weight() {
        return weight;
    }

    /** Nur das Netz selbst verändert das Gewicht, beim Training. */
    void setWeight(double weight) {
        this.weight = weight;
    }

    @Override
    public String toString() {
        return from.name() + " → " + to.name() + " (" + weight + ")";
    }
}
