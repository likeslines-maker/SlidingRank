using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;

namespace SlidingRank.Decision
{
    public readonly record struct DecisionResult(
    string Policy,
    int Checks,
    int Hits,
    int TotalPos,
    double Utility,
    long Ms)
    {
        public double Precision => Checks > 0 ? (double)Hits / Checks : 0;
        public double Recall => TotalPos > 0 ? (double)Hits / TotalPos : 0;
    }

    public sealed class DecisionScenario
    {
        public required int N { get; init; }
        public required int Groups { get; init; }

        public required byte[] GroupId { get; init; } // len N
        public required double[] PriorP { get; init; } // len N,[0..1]

        public required bool[] IsPos { get; init; } // len N (для offline-оценки/симуляции)
        public int TotalPos => _totalPos ??= IsPos.Count(x => x);
        private int? _totalPos;

        public required int[][] Neigh { get; init; } // len N
        public required float[][] W { get; init; } // len N

        public double Value { get; init; } = 50.0;
        public double Cost { get; init; } = 1.0;

        // Инварианты
        public int? FixedK { get; init; } = null; // NRB
        public int[]? FixedKg { get; init; } = null; // KCC (len Groups)

        public double BaseRate => PriorP.Length == 0 ? 0 : PriorP.Average();
    }

    public sealed class ElectricPolicyOptions
    {
        public string Name { get; init; } = "Elec(NRB/KCC+SCI)";
        public bool EnableSCI { get; init; } = true;
        public bool EnableSync { get; init; } = false;
        public bool EnableNRB { get; init; } = false; // requires FixedK
        public bool EnableKCC { get; init; } = false; // requires FixedKg

        // SCI/Sync params
        public double LearningRate { get; init; } = 0.22;
        public int SyncEvery { get; init; } = 60;
        public double SyncRate { get; init; } = 0.05;
        public double MaxAbsResidual { get; init; } = 7.0;

        // Seeding / rescue
        public int SeedTop { get; init; } = 12000;
        public int SeedRand { get; init; } = 8000;
        public int RescueScan { get; init; } = 2500;
    }

    public static class MathEx
    {
        public static double Clamp(double x, double lo, double hi) => x < lo ? lo : (x > hi ? hi : x);

        public static double Sigmoid(double z)
        {
            if (z >= 0) { double ez = Math.Exp(-z); return 1.0 / (1.0 + ez); }
            double e = Math.Exp(z);
            return e / (1.0 + e);
        }

        public static double Logit(double p)
        {
            p = Clamp(p, 1e-12, 1.0 - 1e-12);
            return Math.Log(p / (1.0 - p));
        }
    }

    public static class DecisionGraphBuilder
    {
        /// <summary>
        /// Bucketed approximate kNN внутри группы gid (как в PracticalBench),годится для online-policy.
        /// </summary>
        public static (int[][] neigh, float[][] w) BuildBucketKnnGraph(
        float[] f0, float[] f1, byte[] gid,
        int k, int seed,
        float bucket = 0.70f, float sigma = 1.30f, int maxCand = 260)
        {
            int n = f0.Length;
            var rng = new Random(seed);

            static long Key(int bx, int by, int g) =>
            (((long)g & 0xFF) << 48) ^ (((long)bx & 0xFFFFFF) << 24) ^ ((long)by & 0xFFFFFF);

            var buckets = new Dictionary<long, List<int>>(n / 3);
            int[] bxArr = new int[n];
            int[] byArr = new int[n];

            for (int i = 0; i < n; i++)
            {
                int bx = (int)MathF.Floor(f0[i] / bucket);
                int by = (int)MathF.Floor(f1[i] / bucket);
                bxArr[i] = bx;
                byArr[i] = by;

                long key = Key(bx, by, gid[i]);
                if (!buckets.TryGetValue(key, out var list))
                {
                    list = new List<int>(8);
                    buckets[key] = list;
                }
                list.Add(i);
            }

            int[][] neigh = new int[n][];
            float[][] w = new float[n][];

            float denom = 2f  sigma sigma;

            for (int i = 0; i < n; i++)
            {
                int bx = bxArr[i], by = byArr[i], g = gid[i];

                var best = new List<(int j, float d2)>(k);
                int seen = 0;

                for (int dx = -1; dx <= 1; dx++)
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        long key = Key(bx + dx, by + dy, g);
                        if (!buckets.TryGetValue(key, out var list)) continue;

                        int take = list.Count;
                        int maxTake = Math.Max(1, maxCand / 3);
                        if (take > maxTake) take = maxTake;

                        for (int t = 0; t < take; t++)
                        {
                            int j = list[rng.Next(list.Count)];
                            if (j == i) continue;

                            seen++;
                            if (seen > maxCand) break;

                            float dx0 = f0[i] - f0[j];
                            float dy0 = f1[i] - f1[j];
                            float d2 = dx0  dx0 + dy0  dy0;

                            if (best.Count < k) best.Add((j, d2));
                            else
                            {
                                int worst = 0;
                                float worstD = best[0].d2;
                                for (int b = 1; b < best.Count; b++)
                                    if (best[b].d2 > worstD) { worstD = best[b].d2; worst = b; }

                                if (d2 < worstD) best[worst] = (j, d2);
                            }
                        }
                        if (seen > maxCand) break;
                    }

                if (best.Count == 0)
                {
                    neigh[i] = Array.Empty<int>();
                    w[i] = Array.Empty<float>();
                    continue;
                }

                best.Sort((a, b) => a.d2.CompareTo(b.d2));

                neigh[i] = new int[best.Count];
                w[i] = new float[best.Count];

                for (int t = 0; t < best.Count; t++)
                {
                    neigh[i][t] = best[t].j;
                    float wt = (float)Math.Exp(-best[t].d2 / denom);
                    if (wt < 0.05f) wt = 0.05f;
                    w[i][t] = wt;
                }
            }

            return (neigh, w);
        }
    }

    public sealed class ElectricInvariantDecisionEngine
    {
        private readonly ElectricPolicyOptions _opt;

        public ElectricInvariantDecisionEngine(ElectricPolicyOptions options)
        {
            _opt = options ?? throw new ArgumentNullException(nameof(options));
        }

        public DecisionResult Run(DecisionScenario s, int seed, int maxChecks)
        {
            if (s == null) throw new ArgumentNullException(nameof(s));
            if (s.N <= 0) return new DecisionResult(_opt.Name, 0, 0, 0, 0, 0);

            if (_opt.EnableNRB && s.FixedK is null)
                throw new InvalidOperationException("EnableNRB=true requires scenario.FixedK != null");

            if (_opt.EnableKCC && (s.FixedKg is null || s.FixedKg.Length != s.Groups))
                throw new InvalidOperationException("EnableKCC=true requires scenario.FixedKg with length == scenario.Groups");

            var sw = Stopwatch.StartNew();
            var rng = new Random(seed);

            int n = s.N;

            // checked flags
            var checkedFlag = new bool[n];

            // base prior
            double basePrior = MathEx.Clamp(s.PriorP.Average(), 1e-6, 1.0 - 1e-6);
            double baseLogitPrior = MathEx.Logit(basePrior);

            // residuals
            var R = new double[n];
            for (int i = 0; i < n; i++)
                R[i] = MathEx.Logit(MathEx.Clamp(s.PriorP[i], 1e-6, 1.0 - 1e-6)) - baseLogitPrior;

            // remaining invariants
            int remainingItems = n;
            int remainingTargets = s.FixedK ?? s.TotalPos;

            var remainingItemsG = new int[s.Groups];
            for (int i = 0; i < n; i++)
                remainingItemsG[s.GroupId[i]]++;

            var remainingKg = s.FixedKg != null ? (int[])s.FixedKg.Clone() : new int[s.Groups];

            // seed order by prior
            int[] order = Enumerable.Range(0, n).ToArray();
            Array.Sort(order, (i, j) => s.PriorP[j].CompareTo(s.PriorP[i]));

            // pq:priority = -score
            var pq = new PriorityQueue<int, double>();

            int top = Math.Min(_opt.SeedTop, n);
            for (int t = 0; t < top; t++)
            {
                int idx = order[t];
                pq.Enqueue(idx, -Score(idx));
            }

            for (int t = 0; t < _opt.SeedRand; t++)
            {
                int idx = rng.Next(n);
                pq.Enqueue(idx, -Score(idx));
            }

            int checks = 0, hits = 0;
            double util = 0;

            // touched buffer (avoids realloc)
            var touched = new List<int>(256);

            // sync mark array вместо HashSet
            int[] mark = new int[n];
            int epoch = 1;

            while (checks < maxChecks)
            {
                int chosen = -1;

                while (pq.TryDequeue(out int i, out _))
                {
                    if (checkedFlag[i]) continue;

                    double sc = Score(i);
                    if (sc > 0)
                    {
                        chosen = i;
                        break;
                    }

                    // sc <= 0 :rescue scan
                    if (TryRescue(out int rescued))
                    {
                        chosen = rescued;
                        break;
                    }
                    else
                    {
                        chosen = -1;
                        break;
                    }
                }

                if (chosen < 0) break;

                // Check
                checkedFlag[chosen] = true;
                checks++;
                remainingItems--;

                int g = s.GroupId[chosen];
                remainingItemsG[g] = Math.Max(0, remainingItemsG[g] - 1);

                util -= s.Cost;
                bool y = s.IsPos[chosen];
                if (y) { hits++; util += s.Value; }

                if (s.FixedK.HasValue && y) remainingTargets = Math.Max(0, remainingTargets - 1);
                if (s.FixedKg != null && y) remainingKg[g] = Math.Max(0, remainingKg[g] - 1);

                // SCI propagate
                touched.Clear();
                if (_opt.EnableSCI)
                {
                    double pEff = EffectiveP(chosen);
                    double surprise = (y ? 1.0 : 0.0) - pEff;
                    PropagateSCI(chosen, surprise, touched);

                    for (int t = 0; t < touched.Count; t++)
                    {
                        int v = touched[t];
                        if (!checkedFlag[v]) pq.Enqueue(v, -Score(v));
                    }
                }

                // Sync (local smoothing)
                if (_opt.EnableSync && checks % _opt.SyncEvery == 0 && touched.Count > 0)
                {
                    epoch++;
                    if (epoch == int.MaxValue) { Array.Clear(mark); epoch = 1; }

                    // mark unique nodes from touched
                    for (int t = 0; t < touched.Count; t++)
                        mark[touched[t]] = epoch;

                    // include neighbors of touched too (stabilizes)
                    for (int t = 0; t < touched.Count; t++)
                    {
                        int a = touched[t];
                        var nb = s.Neigh[a];
                        for (int k = 0; k < nb.Length; k++)
                            mark[nb[k]] = epoch;
                    }

                    LocalSync(mark, epoch);

                    // re-enqueue touched (cheap)
                    for (int t = 0; t < touched.Count; t++)
                    {
                        int v = touched[t];
                        if (!checkedFlag[v]) pq.Enqueue(v, -Score(v));
                    }
                }
            }

            sw.Stop();
            return new DecisionResult(_opt.Name, checks, hits, s.TotalPos, util, sw.ElapsedMilliseconds);

            // -------------- locals --------------
            double EffectiveP(int i)
            {
                // KCC:group quotas
                if (_opt.EnableKCC && s.FixedKg != null)
                {
                    int gg = s.GroupId[i];
                    double baseRateG = (double)remainingKg[gg] / Math.Max(1, remainingItemsG[gg]);
                    baseRateG = MathEx.Clamp(baseRateG, 1e-6, 1.0 - 1e-6);
                    return MathEx.Sigmoid(R[i] + MathEx.Logit(baseRateG));
                }

                // NRB:fixed K
                if (_opt.EnableNRB && s.FixedK.HasValue)
                {
                    double baseRate = (double)remainingTargets / Math.Max(1, remainingItems);
                    baseRate = MathEx.Clamp(baseRate, 1e-6, 1.0 - 1e-6);
                    return MathEx.Sigmoid(R[i] + MathEx.Logit(baseRate));
                }

                // default
                return MathEx.Sigmoid(R[i] + baseLogitPrior);
            }

            double Score(int i)
            {
                if (checkedFlag[i]) return double.NegativeInfinity;

                double p = EffectiveP(i);
                double expectedGain = p * s.Value - s.Cost;
                if (expectedGain <= 0) return expectedGain;

                double net = _opt.EnableSCI ? (s.Neigh[i].Length  p(1 - p)) :0;
            return expectedGain + 0.03 * net;
        }

        void PropagateSCI(int src, double surprise, List<int> touchedOut)
        {
            double gain = surprise >= 0 ? 1.35 : 0.85;
            double baseDelta = _opt.LearningRate  surprise gain;

            touchedOut.Add(src);

            var neigh = s.Neigh[src];
            var w = s.W[src];

            for (int k = 0; k < neigh.Length; k++)
            {
                int j = neigh[k];
                if (checkedFlag[j]) continue;

                double delta = baseDelta * w[k];
                if (delta < -0.55) delta = -0.55;
                if (delta > 0.55) delta = 0.55;

                double r = R[j] + delta;
                if (r < -_opt.MaxAbsResidual) r = -_opt.MaxAbsResidual;
                if (r > _opt.MaxAbsResidual) r = _opt.MaxAbsResidual;

                R[j] = r;
                touchedOut.Add(j);
            }

            // nudge source too
            double rs = R[src] + 0.10 * surprise;
            if (rs < -_opt.MaxAbsResidual) rs = -_opt.MaxAbsResidual;
            if (rs > _opt.MaxAbsResidual) rs = _opt.MaxAbsResidual;
            R[src] = rs;
        }

        void LocalSync(int[] markArr, int markEpoch)
        {
            for (int i = 0; i < n; i++)
            {
                if (markArr[i] != markEpoch) continue;
                if (checkedFlag[i]) continue;

                var neigh = s.Neigh[i];
                var w = s.W[i];

                double num = 0, den = 0;
                for (int k = 0; k < neigh.Length; k++)
                {
                    int j = neigh[k];
                    if (checkedFlag[j]) continue;
                    num += R[j] * w[k];
                    den += w[k];
                }
                if (den <= 0) continue;

                double avg = num / den;
                double corr = _opt.SyncRate * (avg - R[i]);

                double r = R[i] + corr;
                if (r < -_opt.MaxAbsResidual) r = -_opt.MaxAbsResidual;
                if (r > _opt.MaxAbsResidual) r = _opt.MaxAbsResidual;
                R[i] = r;
            }
        }

        bool TryRescue(out int rescued)
        {
            rescued = -1;
            double best = 0;

            for (int t = 0; t < _opt.RescueScan; t++)
            {
                int i = rng.Next(n);
                if (checkedFlag[i]) continue;

                double sc = Score(i);
                if (sc > best) { best = sc; rescued = i; }
            }

            return rescued >= 0 && best > 0;
        }
    }
}
}
