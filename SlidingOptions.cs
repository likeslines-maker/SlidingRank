// ================== OPTIONS ==================
// Namespace:SlidingRank.ML
// Purpose:Class weighting + prediction mode
// =============================================

using System.Reflection;

namespace SlidingRank.ML
{
    [Obfuscation(Exclude = true, Feature = "all")]
    public enum SlidingClassWeightingMode
    {
        None,
        InverseFrequency,
        Balanced
    }

    [Obfuscation(Exclude = true, Feature = "all")]
    public enum SlidingPredictionMode
    {
        Standard,
        MacroBalanced
    }
}
