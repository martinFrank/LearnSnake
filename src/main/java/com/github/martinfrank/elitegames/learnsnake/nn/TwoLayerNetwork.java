package com.github.martinfrank.elitegames.learnsnake.nn;

import java.util.List;
import java.util.Random;

/**
 * Ein kleines neuronales Netz mit einer <b>versteckten Schicht</b>: Eingänge → n versteckte Neuronen → 1 Ausgang.
 *
 * <h2>Aufbau (Beispiel mit 2 Eingängen und 2 versteckten Neuronen)</h2>
 * <pre>
 *   x1 ─┬─ w ─►  h1 = sigmoid(w·x + b) ──┐
 *       │                                ├─ v ─►  out = sigmoid(v1·h1 + v2·h2 + c)
 *   x2 ─┴─ w ─►  h2 = sigmoid(w·x + b) ──┘
 * </pre>
 * Jedes versteckte Neuron ist genau so ein {@link Neuron} wie vorher und zieht seine eigene gerade Linie.
 * Das Ausgabe-Neuron bekommt nicht die rohen Eingänge, sondern die Antworten der versteckten Neuronen
 * und kombiniert sie. So entstehen Grenzen, die keine einzelne Linie ziehen kann, z.B. XOR = "OR und nicht AND".
 * <p>
 * Die Gewichte stehen bewusst in einfachen Arrays statt in {@link Neuron}-Objekten,
 * damit man jede Zeile der Backpropagation direkt im Code sieht.
 *
 * <h2>Bezeichnungen</h2>
 * <ul>
 *     <li>{@code hiddenWeights[j][i]} (w): Gewicht vom Eingang i zum versteckten Neuron j</li>
 *     <li>{@code hiddenBiases[j]} (b): Bias des versteckten Neurons j</li>
 *     <li>{@code outputWeights[j]} (v): Gewicht vom versteckten Neuron j zum Ausgang</li>
 *     <li>{@code outputBias} (c): Bias des Ausgangs</li>
 * </ul>
 */
public final class TwoLayerNetwork {

    private final double[][] hiddenWeights;
    private final double[] hiddenBiases;
    private final double[] outputWeights;
    private double outputBias;

    /**
     * Netz mit zufälligen Startgewichten zwischen -1 und 1 und Biases 0.
     * <p>
     * Der Zufall ist hier wichtig, nicht nur Bequemlichkeit: Starten zwei versteckte Neuronen mit denselben
     * Gewichten, rechnen sie dasselbe, bekommen denselben Gradienten und bleiben für immer gleich.
     * Dann hat man effektiv nur ein Neuron, und XOR ist wieder unmöglich ("Symmetrie brechen").
     */
    public TwoLayerNetwork(int inputCount, int hiddenCount, Random random) {
        if (inputCount < 1 || hiddenCount < 1) {
            throw new IllegalArgumentException("inputCount und hiddenCount müssen mindestens 1 sein");
        }
        this.hiddenWeights = new double[hiddenCount][inputCount];
        for (int j = 0; j < hiddenCount; j++) {
            for (int i = 0; i < inputCount; i++) {
                hiddenWeights[j][i] = random.nextDouble(-1.0, 1.0);
            }
        }
        this.hiddenBiases = new double[hiddenCount];
        this.outputWeights = new double[hiddenCount];
        for (int j = 0; j < hiddenCount; j++) {
            outputWeights[j] = random.nextDouble(-1.0, 1.0);
        }
        this.outputBias = 0.0;
    }

    /** Netz mit festen Gewichten, z.B. für Tests oder um ein von Hand gebautes Netz auszuprobieren. */
    public TwoLayerNetwork(double[][] hiddenWeights, double[] hiddenBiases, double[] outputWeights, double outputBias) {
        int hiddenCount = hiddenWeights.length;
        if (hiddenCount < 1 || hiddenBiases.length != hiddenCount || outputWeights.length != hiddenCount) {
            throw new IllegalArgumentException("Für jedes versteckte Neuron braucht es Gewichte, Bias und Ausgangsgewicht");
        }
        int inputCount = hiddenWeights[0].length;
        if (inputCount < 1) {
            throw new IllegalArgumentException("Mindestens ein Eingang nötig");
        }
        this.hiddenWeights = new double[hiddenCount][];
        for (int j = 0; j < hiddenCount; j++) {
            if (hiddenWeights[j].length != inputCount) {
                throw new IllegalArgumentException("Alle versteckten Neuronen brauchen gleich viele Gewichte");
            }
            this.hiddenWeights[j] = hiddenWeights[j].clone();
        }
        this.hiddenBiases = hiddenBiases.clone();
        this.outputWeights = outputWeights.clone();
        this.outputBias = outputBias;
    }

    public int inputCount() {
        return hiddenWeights[0].length;
    }

    public int hiddenCount() {
        return hiddenWeights.length;
    }

    public double[][] hiddenWeights() {
        double[][] copy = new double[hiddenWeights.length][];
        for (int j = 0; j < hiddenWeights.length; j++) {
            copy[j] = hiddenWeights[j].clone();
        }
        return copy;
    }

    public double[] hiddenBiases() {
        return hiddenBiases.clone();
    }

    public double[] outputWeights() {
        return outputWeights.clone();
    }

    public double outputBias() {
        return outputBias;
    }

    // ------------------------------------------------------------------------------------------------
    // Forward Pass
    // ------------------------------------------------------------------------------------------------

    /** Erste Schicht: die Ausgaben aller versteckten Neuronen, jede zwischen 0 und 1. */
    public double[] hidden(double[] input) {
        checkInput(input);
        double[] h = new double[hiddenWeights.length];
        for (int j = 0; j < hiddenWeights.length; j++) {
            double z = hiddenBiases[j];
            for (int i = 0; i < input.length; i++) {
                z += hiddenWeights[j][i] * input[i];
            }
            h[j] = Neuron.sigmoid(z);
        }
        return h;
    }

    /** Zweite Schicht: das Ausgabe-Neuron, das die versteckten Neuronen als Eingänge bekommt. */
    private double outputFromHidden(double[] h) {
        double z = outputBias;
        for (int j = 0; j < h.length; j++) {
            z += outputWeights[j] * h[j];
        }
        return Neuron.sigmoid(z);
    }

    /** Forward Pass durch beide Schichten: die Ausgabe des Netzes zwischen 0 und 1. */
    public double output(double[] input) {
        return outputFromHidden(hidden(input));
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
     * Es ist dieselbe Kettenregel wie bei {@link Neuron#gradient}, nur läuft die Kette jetzt durch zwei Schichten:
     * <pre>
     *   w ──► z_h ──► h ──► z_out ──► out ──► loss
     *                 ▲
     *                 v
     * </pre>
     *
     * <b>Schritt 1: Ausgabe-Neuron</b>, genau wie beim einzelnen Neuron. Seine "Eingänge" sind jetzt h statt x.
     * <pre>
     *   δ_out    = dLoss/dz_out = 2·(out - target) · out·(1 - out)
     *   dLoss/dv_j = δ_out · h_j
     *   dLoss/dc   = δ_out
     * </pre>
     *
     * <b>Schritt 2: versteckte Neuronen.</b> Sie haben kein eigenes Target. Ihr Fehlersignal kommt vom Ausgang,
     * rückwärts über das Gewicht v_j: Wer stark auf den Ausgang wirkt, bekommt viel von der Schuld.
     * <pre>
     *   δ_h_j       = dLoss/dz_h_j = δ_out · v_j · h_j·(1 - h_j)
     *   dLoss/dw_ji = δ_h_j · x_i
     *   dLoss/db_j  = δ_h_j
     * </pre>
     * Bei einem tieferen Netz würde sich Schritt 2 für jede weitere Schicht wiederholen.
     * Der Fehler "propagiert" also rückwärts durch das Netz, daher der Name.
     */
    public Gradient gradient(double[] input, double target) {
        // Forward Pass, Zwischenergebnisse merken: Backprop braucht h und out
        double[] h = hidden(input);
        double out = outputFromHidden(h);

        // Schritt 1: Ausgabe-Neuron
        double deltaOut = 2.0 * (out - target) * out * (1.0 - out);
        double[] outputWeightGradients = new double[h.length];
        for (int j = 0; j < h.length; j++) {
            outputWeightGradients[j] = deltaOut * h[j];
        }
        double outputBiasGradient = deltaOut;

        // Schritt 2: versteckte Neuronen, Fehler rückwärts über v_j verteilen
        double[][] hiddenWeightGradients = new double[h.length][input.length];
        double[] hiddenBiasGradients = new double[h.length];
        for (int j = 0; j < h.length; j++) {
            double deltaHidden = deltaOut * outputWeights[j] * h[j] * (1.0 - h[j]);
            for (int i = 0; i < input.length; i++) {
                hiddenWeightGradients[j][i] = deltaHidden * input[i];
            }
            hiddenBiasGradients[j] = deltaHidden;
        }

        return new Gradient(hiddenWeightGradients, hiddenBiasGradients, outputWeightGradients, outputBiasGradient);
    }

    /** Ein Schritt Gradientenabstieg für alle Gewichte beider Schichten gleichzeitig. */
    public void apply(Gradient gradient, double learningRate) {
        for (int j = 0; j < hiddenWeights.length; j++) {
            for (int i = 0; i < hiddenWeights[j].length; i++) {
                hiddenWeights[j][i] -= learningRate * gradient.hiddenWeights()[j][i];
            }
            hiddenBiases[j] -= learningRate * gradient.hiddenBiases()[j];
            outputWeights[j] -= learningRate * gradient.outputWeights()[j];
        }
        outputBias -= learningRate * gradient.outputBias();
    }

    /** Lernt aus einem einzelnen Beispiel. */
    public void train(double[] input, double target, double learningRate) {
        // Wichtig: Gradient zuerst komplett berechnen, dann anwenden.
        // Würde man v_j schon ändern, bevor δ_h_j berechnet ist, wäre der Gradient falsch.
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

    private void checkInput(double[] input) {
        if (input.length != inputCount()) {
            throw new IllegalArgumentException(
                    "Erwartet " + inputCount() + " Eingänge, bekommen " + input.length);
        }
    }

    /** Die Ableitungen des Loss nach jedem Gewicht und Bias, gleich aufgebaut wie das Netz selbst. */
    public record Gradient(double[][] hiddenWeights, double[] hiddenBiases, double[] outputWeights, double outputBias) {
    }
}
