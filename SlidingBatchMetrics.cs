// ================== BATCH METRICS ==================
// Namespace:SlidingRank.ML
// Purpose:Batch evaluation helpers (Accuracy,MacroAccuracy)
// ===================================================

using System;
using System.Collections.Generic;

namespace SlidingRank.ML
{
    // Статистика по классу
    public sealed class SlidingClassStats
    {
        public int Total { get; set; }
        public int Correct { get; set; }

        public double Recall => Total == 0 ? 0.0 : (double)Correct / Total;
    }

    // Результат оценки
    public sealed class SlidingBatchMetrics
    {
        public int Total { get; set; }
        public int Correct { get; set; }
        public double Accuracy { get; set; }
        public double MacroAccuracy { get; set; }

        public Dictionary<int, SlidingClassStats> PerClass { get; set; } = new();

        public override string ToString()
        {
            return $"Accuracy={Accuracy:F4},MacroAccuracy={MacroAccuracy:F4},Correct={Correct},Total={Total}";
        }
    }

    public static class SlidingBatchEvaluator
    {
        // Оценка по готовым предсказаниям
        public static SlidingBatchMetrics EvaluatePredictions(int[] predicted, int[] trueLabels)
        {
            if (predicted == null) throw new ArgumentNullException(nameof(predicted));
            if (trueLabels == null) throw new ArgumentNullException(nameof(trueLabels));
            if (predicted.Length != trueLabels.Length)
                throw new ArgumentException("predicted and trueLabels must have same length");

            var metrics = new SlidingBatchMetrics();
            metrics.Total = predicted.Length;

            for (int i = 0; i < trueLabels.Length; i++)
            {
                int trueLabel = trueLabels[i];
                int predLabel = predicted[i];

                if (!metrics.PerClass.TryGetValue(trueLabel, out var stats))
                {
                    stats = new SlidingClassStats();
                    metrics.PerClass[trueLabel] = stats;
                }

                stats.Total++;

                if (predLabel == trueLabel)
                {
                    stats.Correct++;
                    metrics.Correct++;
                }
            }

            metrics.Accuracy = metrics.Total == 0 ? 0.0 : (double)metrics.Correct / metrics.Total;

            // MacroAccuracy = среднее Recall по классам
            double sumRecall = 0.0;
            int classCount = metrics.PerClass.Count;

            foreach (var kv in metrics.PerClass)
                sumRecall += kv.Value.Recall;

            metrics.MacroAccuracy = classCount == 0 ? 0.0 : sumRecall / classCount;

            return metrics;
        }
    }
}

