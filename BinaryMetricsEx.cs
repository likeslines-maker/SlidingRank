using System;
using System.Linq;

namespace SlidingRank.ML.Evaluation
{
    public readonly record struct BinaryEvalResult(
    double Auc,
    double AccuracyAt05,
    double BestAccuracy,
    double BestThreshold);

    public static class BinaryMetricsEx
    {
        public static BinaryEvalResult Evaluate(double[] probPos, int[] y01)
        {
            if (probPos == null) throw new ArgumentNullException(nameof(probPos));
            if (y01 == null) throw new ArgumentNullException(nameof(y01));
            if (probPos.Length != y01.Length) throw new ArgumentException("Length mismatch.");

            double auc = ComputeAuc(probPos, y01);
            (double bestAcc, double bestThr) = FindBestAccuracyThreshold(probPos, y01);

            double acc05 = AccuracyAtThreshold(probPos, y01, 0.5);

            return new BinaryEvalResult(auc, acc05, bestAcc, bestThr);
        }

        public static double AccuracyAtThreshold(double[] p, int[] y, double thr)
        {
            int correct = 0;
            for (int i = 0; i < p.Length; i++)
            {
                int pred = p[i] >= thr ? 1 : 0;
                if (pred == y[i]) correct++;
            }
            return (double)correct / p.Length;
        }

        // AUC via sorting by score desc; O(n log n) memory-friendly enough for 600k
        public static double ComputeAuc(double[] p, int[] y)
        {
            int n = p.Length;
            var idx = Enumerable.Range(0, n).ToArray();
            Array.Sort(idx, (a, b) => p[b].CompareTo(p[a]));

            long pos = 0, neg = 0;
            for (int i = 0; i < n; i++)
            {
                if (y[i] == 1) pos++;
                else neg++;
            }
            if (pos == 0 || neg == 0) return 0.5;

            long tp = 0, fp = 0;
            double prevScore = double.NaN;

            double auc = 0.0;
            double prevTpr = 0.0;
            double prevFpr = 0.0;

            long tpAtPrev = 0, fpAtPrev = 0;

            for (int t = 0; t < n; t++)
            {
                int i = idx[t];
                double s = p[i];

                if (t == 0)
                {
                    prevScore = s;
                }

                // when score changes,add trapezoid segment using counts at previous score boundary
                if (s != prevScore)
                {
                    double tpr = (double)tpAtPrev / pos;
                    double fpr = (double)fpAtPrev / neg;

                    auc += (fpr - prevFpr)*(tpr + prevTpr) * 0.5;

                    prevTpr = tpr;
                    prevFpr = fpr;

                    prevScore = s;
                }

                if (y[i] == 1) tp++;
                else fp++;

                tpAtPrev = tp;
                fpAtPrev = fp;
            }

            // last segment to (1,1)
            {
                double tpr = (double)tp / pos;
                double fpr = (double)fp / neg;
                auc += (fpr - prevFpr)*(tpr + prevTpr) * 0.5;
            }

            // auc in [0,1]
            if (auc < 0) auc = 0;
            if (auc > 1) auc = 1;
            return auc;
        }

        // Find best accuracy threshold by scanning sorted scores
        public static (double bestAcc, double bestThr) FindBestAccuracyThreshold(double[] p, int[] y)
        {
            int n = p.Length;
            var idx = Enumerable.Range(0, n).ToArray();
            Array.Sort(idx, (a, b) => p[b].CompareTo(p[a]));

            long totalPos = 0, totalNeg = 0;
            for (int i = 0; i < n; i++)
            {
                if (y[i] == 1) totalPos++;
                else totalNeg++;
            }

            long tp = 0, fp = 0;

            double bestAcc = -1;
            double bestThr = 0.5;

            for (int t = 0; t < n; t++)
            {
                int i = idx[t];
                // we include this point as predicted positive if threshold <= p[i]
                if (y[i] == 1) tp++; else fp++;

                long tn = totalNeg - fp;
                long correct = tp + tn;
                double acc = (double)correct / n;

                // threshold at current score
                double thr = p[i];

                if (acc > bestAcc)
                {
                    bestAcc = acc;
                    bestThr = thr;
                }
            }

            if (bestAcc < 0) bestAcc = 0;
            return (bestAcc, bestThr);
        }
    }
}
