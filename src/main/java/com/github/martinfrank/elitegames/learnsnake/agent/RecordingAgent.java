package com.github.martinfrank.elitegames.learnsnake.agent;

import com.github.martinfrank.elitegames.learnsnake.environment.StepResult;
import com.github.martinfrank.elitegames.learnsnake.neuralnetwork.TrainingExample;

import java.util.ArrayList;
import java.util.List;

/**
 * Schaut einem anderen Agenten (dem <b>Lehrer</b>) über die Schulter und schreibt jeden Zug mit.
 * <p>
 * Der Lehrer spielt ganz normal, dieser Agent gibt seine Entscheidungen nur weiter. Nebenbei entsteht pro Zug ein
 * {@link TrainingExample}: "In dieser Situation hat der Lehrer diese Aktion gewählt."
 * <pre>
 *   Observation (11 Merkmale)          →  Targets (eines pro Aktion)
 *   [1,0,0, 0,1,0,0, 1,0,0,0]          →  {0, 1, 0}   = "links"
 * </pre>
 * Die gewählte Aktion bekommt das Target 1, alle anderen 0 ("One-Hot"). So kann ein Netz mit einem
 * Ausgang pro Aktion lernen, für jede Aktion zu sagen: "Würde der Lehrer das jetzt tun?"
 */
public final class RecordingAgent implements Agent {

    private final Agent teacher;
    private final int actionCount;
    private final List<TrainingExample> recorded = new ArrayList<>();

    public RecordingAgent(Agent teacher, int actionCount) {
        this.teacher = teacher;
        this.actionCount = actionCount;
    }

    @Override
    public int chooseAction(double[] observation) {
        int action = teacher.chooseAction(observation);
        recorded.add(new TrainingExample(observation.clone(), oneHot(action, actionCount)));
        return action;
    }

    @Override
    public void learn(double[] observation, int action, StepResult result) {
        teacher.learn(observation, action, result);
    }

    /** Alle mitgeschriebenen Züge, in der Reihenfolge, in der sie gespielt wurden. */
    public List<TrainingExample> recorded() {
        return List.copyOf(recorded);
    }

    /** {@code oneHot(1, 3)} = {@code {0, 1, 0}}: eine 1 an der Stelle der Aktion, sonst 0. */
    public static double[] oneHot(int action, int actionCount) {
        if (action < 0 || action >= actionCount) {
            throw new IllegalArgumentException("Aktion " + action + " liegt nicht zwischen 0 und " + (actionCount - 1));
        }
        double[] targets = new double[actionCount];
        targets[action] = 1.0;
        return targets;
    }
}
