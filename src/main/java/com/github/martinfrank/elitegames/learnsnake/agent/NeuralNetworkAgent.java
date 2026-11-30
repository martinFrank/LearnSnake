package com.github.martinfrank.elitegames.learnsnake.agent;

import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.NetworkModel;

/**
 * Spielt mit einem trainierten neuronalen Netz: ein Ausgang pro Aktion, die Aktion mit der höchsten Ausgabe gewinnt.
 * <pre>
 *   Observation ──► Netz ──► {0.02, 0.91, 0.07} ──► höchster Wert an Stelle 1 ──► Aktion 1 (links)
 * </pre>
 * Der Agent lernt beim Spielen nicht weiter ({@link #learn} macht nichts). Das Netz wurde vorher trainiert,
 * z.B. per Imitation Learning (siehe {@link com.github.martinfrank.elitegames.learnsnake.training.ImitationLearning}).
 */
public final class NeuralNetworkAgent implements Agent {

    private final NetworkModel network;

    public NeuralNetworkAgent(NetworkModel network) {
        this.network = network;
    }

    @Override
    public int chooseAction(double[] observation) {
        return indexOfLargest(network.output(observation));
    }

    public NetworkModel network() {
        return network;
    }

    /** Stelle des größten Werts. Bei Gleichstand gewinnt die erste, z.B. {@code {0.2, 0.7, 0.7}} → 1. */
    public static int indexOfLargest(double[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}
