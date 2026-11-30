package com.github.martinfrank.elitegames.learnsnake.nn;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Ein kleines neuronales Netz aus {@link Neuron}en, mit einer <b>versteckten Schicht</b>:
 * Eingänge → n versteckte Neuronen → 1 Ausgabe-Neuron.
 *
 * <h2>Aufbau (Beispiel mit 2 Eingängen und 2 versteckten Neuronen)</h2>
 * <pre>
 *   x1 ─┬──► Neuron h1 ──┐
 *       │                ├──► Neuron out
 *   x2 ─┴──► Neuron h2 ──┘
 * </pre>
 * Jedes versteckte Neuron ist genau so ein {@link Neuron} wie vorher und zieht seine eigene gerade Linie.
 * Das Ausgabe-Neuron ist auch ein ganz normales {@link Neuron}. Es bekommt nur nicht die rohen Eingänge,
 * sondern die Antworten der versteckten Neuronen, und kombiniert sie.
 * So entstehen Grenzen, die keine einzelne Linie ziehen kann, z.B. XOR = "OR und nicht AND".
 */
public final class TwoLayerNetwork {

    private final List<Neuron> hiddenLayer;
    private final Neuron outputNeuron;

    /**
     * Netz mit zufälligen Startgewichten zwischen -1 und 1 und Biases 0.
     * <p>
     * Der Zufall ist hier wichtig, nicht nur Bequemlichkeit: Starten zwei versteckte Neuronen mit denselben
     * Gewichten, rechnen sie dasselbe, bekommen denselben Gradienten und bleiben für immer gleich.
     * Dann hat man effektiv nur ein Neuron, und XOR ist wieder unmöglich ("Symmetrie brechen").
     */
    public TwoLayerNetwork(int inputCount, int hiddenCount, Random random) {
        if (hiddenCount < 1) {
            throw new IllegalArgumentException("hiddenCount muss mindestens 1 sein");
        }
        List<Neuron> hidden = new ArrayList<>();
        for (int j = 0; j < hiddenCount; j++) {
            hidden.add(new Neuron(inputCount, random));
        }
        this.hiddenLayer = List.copyOf(hidden);
        this.outputNeuron = new Neuron(hiddenCount, random);
    }

    /**
     * Netz aus vorgegebenen Neuronen, z.B. für Tests oder um ein von Hand gebautes Netz auszuprobieren.
     * Die Neuronen werden kopiert, das Training verändert also nicht die übergebenen Objekte.
     */
    public TwoLayerNetwork(List<Neuron> hiddenLayer, Neuron outputNeuron) {
        if (hiddenLayer.isEmpty()) {
            throw new IllegalArgumentException("Mindestens ein verstecktes Neuron nötig");
        }
        int inputCount = hiddenLayer.getFirst().inputCount();
        for (Neuron neuron : hiddenLayer) {
            if (neuron.inputCount() != inputCount) {
                throw new IllegalArgumentException("Alle versteckten Neuronen brauchen gleich viele Eingänge");
            }
        }
        if (outputNeuron.inputCount() != hiddenLayer.size()) {
            throw new IllegalArgumentException("Das Ausgabe-Neuron braucht einen Eingang pro verstecktem Neuron");
        }
        this.hiddenLayer = hiddenLayer.stream().map(Neuron::copy).toList();
        this.outputNeuron = outputNeuron.copy();
    }

    public int inputCount() {
        return hiddenLayer.getFirst().inputCount();
    }

    public int hiddenCount() {
        return hiddenLayer.size();
    }

    /** Kopien der versteckten Neuronen, z.B. um ihre Gewichte anzusehen. */
    public List<Neuron> hiddenLayer() {
        return hiddenLayer.stream().map(Neuron::copy).toList();
    }

    /** Kopie des Ausgabe-Neurons. */
    public Neuron outputNeuron() {
        return outputNeuron.copy();
    }

    // ------------------------------------------------------------------------------------------------
    // Forward Pass
    // ------------------------------------------------------------------------------------------------

    /** Erste Schicht: die Ausgaben aller versteckten Neuronen, jede zwischen 0 und 1. */
    public double[] hidden(double[] input) {
        double[] h = new double[hiddenLayer.size()];
        for (int j = 0; j < h.length; j++) {
            h[j] = hiddenLayer.get(j).output(input);
        }
        return h;
    }

    /** Forward Pass durch beide Schichten: Die Ausgaben der ersten Schicht sind die Eingänge der zweiten. */
    public double output(double[] input) {
        return outputNeuron.output(hidden(input));
    }

    /** Der Fehler für ein Beispiel: (output - target)². 0 = perfekt. */
    public double loss(double[] input, double target) {
        double error = output(input) - target;
        return error * error;
    }

    /** Mittlerer Loss über alle Beispiele. */
    public double loss(List<Example> examples) {
        double sum = 0;
        for (Example example : examples) {
            sum += loss(example.input(), example.target());
        }
        return sum / examples.size();
    }

    // ------------------------------------------------------------------------------------------------
    // Backpropagation
    // ------------------------------------------------------------------------------------------------

    /**
     * <b>Backpropagation</b>: die Ableitung des Loss nach jedem Gewicht im Netz.
     * <p>
     * Die eigentliche Rechnung steckt in {@link Neuron#backpropagate}. Das Netz muss die Neuronen nur
     * in der richtigen Reihenfolge aufrufen, nämlich <b>rückwärts</b>, und die Schuld weiterreichen:
     * <pre>
     *   loss ──► Ausgabe-Neuron ──(Schuld pro Eingang)──► versteckte Neuronen
     * </pre>
     * <b>Schritt 1, Ausgabe-Neuron:</b> bekommt {@code dLoss/dOutput = 2·(out - target)} direkt aus dem Loss.
     * Es berechnet seine Gewichts-Gradienten und für jeden seiner Eingänge h_j, wie viel Schuld dieser trägt:
     * {@code dLoss/dh_j = δ_out · v_j}.
     * <p>
     * <b>Schritt 2, versteckte Neuronen:</b> Sie haben kein eigenes Target. Stattdessen bekommt Neuron j
     * genau diese Schuld {@code dLoss/dh_j} als sein {@code dLoss/dOutput}. Ab da rechnet es exakt
     * wie das Ausgabe-Neuron.
     * <p>
     * Bei einem tieferen Netz würde sich Schritt 2 für jede weitere Schicht wiederholen.
     * Der Fehler "propagiert" also rückwärts durch das Netz, daher der Name.
     */
    public Gradient gradient(double[] input, double target) {
        double[] h = hidden(input);
        double out = outputNeuron.output(h);

        // Schritt 1: Ausgabe-Neuron, die Schuld kommt direkt aus dem Loss
        Neuron.Gradient outputGradient = outputNeuron.backpropagate(h, 2.0 * (out - target));

        // Schritt 2: versteckte Neuronen, die Schuld kommt vom Ausgabe-Neuron
        List<Neuron.Gradient> hiddenGradients = new ArrayList<>();
        for (int j = 0; j < hiddenLayer.size(); j++) {
            double dLossDh = outputGradient.inputs()[j];
            hiddenGradients.add(hiddenLayer.get(j).backpropagate(input, dLossDh));
        }
        return new Gradient(List.copyOf(hiddenGradients), outputGradient);
    }

    /** Ein Schritt Gradientenabstieg: Jedes Neuron verschiebt seine Gewichte gegen seinen Gradienten. */
    public void apply(Gradient gradient, double learningRate) {
        for (int j = 0; j < hiddenLayer.size(); j++) {
            hiddenLayer.get(j).apply(gradient.hidden().get(j), learningRate);
        }
        outputNeuron.apply(gradient.output(), learningRate);
    }

    /** Lernt aus einem einzelnen Beispiel. */
    public void train(double[] input, double target, double learningRate) {
        // Wichtig: Gradient zuerst komplett berechnen, dann anwenden.
        // Würde das Ausgabe-Neuron seine Gewichte schon ändern, bevor die Schuld an die
        // versteckten Neuronen verteilt ist, wäre deren Gradient falsch.
        apply(gradient(input, target), learningRate);
    }

    /**
     * Eine Epoche: jedes Beispiel einmal ansehen und daraus lernen.
     *
     * @return der mittlere Loss nach der Epoche
     */
    public double trainEpoch(List<Example> examples, double learningRate) {
        for (Example example : examples) {
            train(example.input(), example.target(), learningRate);
        }
        return loss(examples);
    }

    /** Anteil der Beispiele, bei denen die gerundete Ausgabe (≥ 0.5 → 1) stimmt. */
    public double accuracy(List<Example> examples) {
        int correct = 0;
        for (Example example : examples) {
            double predicted = output(example.input()) >= 0.5 ? 1.0 : 0.0;
            if (predicted == example.target()) {
                correct++;
            }
        }
        return (double) correct / examples.size();
    }

    /** Die Gradienten aller Neuronen, gleich aufgebaut wie das Netz selbst. */
    public record Gradient(List<Neuron.Gradient> hidden, Neuron.Gradient output) {
    }
}
