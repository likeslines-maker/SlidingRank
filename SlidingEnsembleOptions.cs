using System;

namespace SlidingRank.ML.Advanced
{
    public sealed class SlidingEnsembleOptions
    {
        public int? ExpectedFeatureCount { get; init; } = null;
        public bool AllowUnseenFeatureCount { get; init; } = true;

        // HQ inference
        public int K { get; init; } = 32;
        public double Sigma { get; init; } = 40.0;
        public double PriorStrength { get; init; } = 1.0;

        // Members
        public EnsembleMemberOptions[] Members { get; init; } =
        {
 new EnsembleMemberOptions { ProjectionDim = 96,HashesPerFeature = 2,ProjectionSeed = 1,QuantizationLevels = 128,
 Bands = 24,DimsPerBand = 8,MaxCandidates = 8000 },
 new EnsembleMemberOptions { ProjectionDim = 96,HashesPerFeature = 2,ProjectionSeed = 2,QuantizationLevels = 256,
 Bands = 24,DimsPerBand = 8,MaxCandidates = 8000 },
 };

        public void Validate()
        {
            if (K <= 0) throw new ArgumentOutOfRangeException(nameof(K));
            if (Sigma <= 0) throw new ArgumentOutOfRangeException(nameof(Sigma));
            if (PriorStrength < 0) throw new ArgumentOutOfRangeException(nameof(PriorStrength));
            if (Members == null || Members.Length == 0)
                throw new ArgumentException("Members must be non-empty.", nameof(Members));

            foreach (var m in Members) m.Validate();
        }
    }


    public sealed class EnsembleMemberOptions
    {
        // Projection
        public int ProjectionDim { get; init; } = 96;
        public int HashesPerFeature { get; init; } = 2;
        public int ProjectionSeed { get; init; } = 1;

        // Quantization (<= 256 to fit byte)
        public int QuantizationLevels { get; init; } = 128;

        // LSH
        public int Bands { get; init; } = 24;
        public int DimsPerBand { get; init; } = 8;
        public int MaxCandidates { get; init; } = 8000;

        public void Validate()
        {
            if (ProjectionDim <= 0) throw new ArgumentOutOfRangeException(nameof(ProjectionDim));
            if (HashesPerFeature <= 0 || HashesPerFeature > 8) throw new ArgumentOutOfRangeException(nameof(HashesPerFeature));
            if (QuantizationLevels <= 1 || QuantizationLevels > 256) throw new ArgumentOutOfRangeException(nameof(QuantizationLevels));
            if (Bands <= 0) throw new ArgumentOutOfRangeException(nameof(Bands));
            if (DimsPerBand <= 0) throw new ArgumentOutOfRangeException(nameof(DimsPerBand));
            if (MaxCandidates <= 0) throw new ArgumentOutOfRangeException(nameof(MaxCandidates));
        }
    }
}
