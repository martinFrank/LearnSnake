package com.github.martinfrank.elitegames.learnsnake.nn;

import java.util.List;
import java.util.Random;

/**
 * Ein einzelnes künstliches Neuron, der kleinste Baustein eines neuronalen Netzes.
 *
 * <h2>Forward Pass: Was rechnet das Neuron?</h2>
 * <pre>
 *   x1 ──w1──┐
 *            ├──►  z = w1·x1 + w2·x2 + b  ──►  output = sigmoid(z)
 *   x2 ──w2──┘
 * </pre>
 * <ul>
 *     <li><b>Gewichte</b> {@code w}: Wie wichtig ist jeder Eingang? Positiv = spricht dafür, negativ = dagegen.</li>
 *     <li><b>Bias</b> {@code b}: die Grundneigung, unabhängig von den Eingängen (eine Art Schwelle).</li>
 *     <li><b>Sigmoid</b>: drückt z in den Bereich 0..1, damit man die Ausgabe als
 *         "Wahrscheinlichkeit für Ja" lesen kann.</li>
 * </ul>
 *
 * <h2>Lernen: Wie findet das Neuron gute Gewichte?</h2>
 * <ol>
 *     <li><b>Loss</b> messen: Wie falsch war die Ausgabe? Hier {@code loss = (output - target)²}.</li>
 *     <li><b>Gradient</b> berechnen: Wenn ich ein Gewicht ein kleines bisschen erhöhe, wird der Loss dann
 *         größer oder kleiner, und wie stark? Das ist die Ableitung des Loss nach dem Gewicht.</li>
 *     <li><b>Gradientenabstieg</b>: jedes Gewicht ein kleines Stück gegen seinen Gradienten verschieben,
 *         also in die Richtung, in der der Loss kleiner wird.</li>
 * </ol>
 * Das ist dieselbe Idee wie beim Q-Learning-Update: den Schätzwert ein Stück in Richtung "richtig" schieben.
 * Nur wird hier nicht ein Tabelleneintrag verschoben, sondern alle Gewichte gleichzeitig.
 */
public final class Neuron {

    private final double[] weights;
    private double bias;

    /** Neuron mit zufälligen kleinen Startgewichten zwischen -1 und 1 und Bias 0. */
    public Neuron(int inputCount, Random random) {
        if (inputCount < 1) {
            throw new IllegalArgumentException("inputCount muss mindestens 1 sein");
        }
        this.weights = new double[inputCount];
        for (int i = 0; i < inputCount; i++) {
            weights[i] = random.nextDouble(-1.0, 1.0);
        }
        this.bias = 0.0;
    }

    /** Neuron mit festen Gewichten, z.B. für Tests oder um ein Ergebnis von Hand nachzurechnen. */
    public Neuron(double[] weights, double bias) {
        if (weights.length < 1) {
            throw new IllegalArgumentException("Mindestens ein Gewicht nötig");
        }
        this.weights = weights.clone();
        this.bias = bias;
    }

    public static double sigmoid(double z) {
        return 1.0 / (1.0 + Math.exp(-z));
    }

    public int inputCount() {
        return weights.length;
    }

    public double[] weights() {
        return weights.clone();
    }

    public double bias() {
        return bias;
    }

    /** z = w1·x1 + w2·x2 + ... + b */
    public double weightedSum(double[] input) {
        checkInput(input);
        double z = bias;
        for (int i = 0; i < weights.length; i++) {
            z += weights[i] * input[i];
        }
        return z;
    }

    /** Forward Pass: die Ausgabe des Neurons zwischen 0 und 1. */
    public double output(double[] input) {
        return sigmoid(weightedSum(input));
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

    /**
     * Berechnet, wie sich der Loss ändert, wenn man ein Gewicht oder den Bias ein kleines bisschen ändert.
     * <p>
     * Der Loss hängt nicht direkt von {@code w} ab, sondern über eine Kette von Zwischenschritten:
     * <pre>
     *   w  ──►  z = w·x + b  ──►  output = sigmoid(z)  ──►  loss = (output - target)²
     * </pre>
     * Die <b>Kettenregel</b> sagt: Die Gesamtableitung ist das Produkt der Ableitungen der einzelnen Glieder.
     * <pre>
     *   dLoss/dw = dLoss/dOutput · dOutput/dz · dz/dw
     *            = 2·(output - target) · output·(1 - output) · x
     * </pre>
     * Genau das ist später <b>Backpropagation</b>: die Kettenregel, angewandt über mehrere Schichten.
     */
    public Gradient gradient(double[] input, double target) {
        double output = output(input);

        double dLossDOutput = 2.0 * (output - target);
        double dOutputDz = output * (1.0 - output);   // Ableitung der Sigmoid-Funktion
        double dLossDz = dLossDOutput * dOutputDz;

        double[] weightGradients = new double[weights.length];
        for (int i = 0; i < weights.length; i++) {
            weightGradients[i] = dLossDz * input[i];    // dz/dw_i = x_i
        }
        return new Gradient(weightGradients, dLossDz);  // dz/db = 1
    }

    /**
     * Ein Schritt Gradientenabstieg: Jedes Gewicht wird ein Stück gegen seinen Gradienten verschoben.
     * Ein Eingang, der 0 war, hat zum Fehler nichts beigetragen. Sein Gradient ist 0, sein Gewicht bleibt gleich.
     *
     * @param learningRate wie groß der Schritt ist (wie α beim Q-Learning)
     */
    public void apply(Gradient gradient, double learningRate) {
        for (int i = 0; i < weights.length; i++) {
            weights[i] -= learningRate * gradient.weights()[i];
        }
        bias -= learningRate * gradient.bias();
    }

    /** Lernt aus einem einzelnen Beispiel. */
    public void train(double[] input, double target, double learningRate) {
        apply(gradient(input, target), learningRate);
    }

    /**
     * Eine <b>Epoche</b>: jedes Beispiel einmal ansehen und daraus lernen.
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

    private void checkInput(double[] input) {
        if (input.length != weights.length) {
            throw new IllegalArgumentException(
                    "Erwartet " + weights.length + " Eingänge, bekommen " + input.length);
        }
    }

    /** Die Ableitungen des Loss nach jedem Gewicht und nach dem Bias. */
    public record Gradient(double[] weights, double bias) {
    }
}
