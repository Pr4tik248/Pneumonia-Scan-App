import numpy as np

def reliability_check(features):
    """
    Clinical Reliability Layer (CRL) - core innovation.
    
    Computes:
    - Out-of-Distribution (OOD) detection: using feature statistics
    - Uncertainty: entropy and variance in feature activation
    
    Returns dict with reliability metrics.
    """
    # Normalize features to [0, 1] range for consistent measurement
    features_min = np.min(features) if len(features) > 0 else 0
    features_max = np.max(features) if len(features) > 0 else 1
    features_range = features_max - features_min if features_max > features_min else 1
    features_norm = (features - features_min) / features_range if features_range > 0 else features
    
    # Uncertainty: based on entropy and variance
    # High uncertainty = features are spread out (less confident)
    feature_variance = np.var(features_norm)
    feature_entropy = -np.sum(np.where(features_norm > 0, features_norm * np.log(features_norm + 1e-8), 0)) / len(features)
    
    # Combined uncertainty metric
    uncertainty = (feature_variance + feature_entropy) / 2.0
    
    # OOD Detection: based on feature activation pattern
    # Normal features should have reasonable variance and mean
    feature_mean = np.mean(features_norm)
    activation_ratio = np.sum(features_norm > 0.1) / len(features)  # % of activated features
    
    # OOD if: mean is extreme, variance is too high, or activation is suspicious
    is_ood = (feature_mean < 0.1 or feature_mean > 0.9 or  # Extreme mean
              feature_variance > 0.3 or  # Too scattered
              activation_ratio < 0.1)    # Too many zero/low activations
    
    return {
        "ood": is_ood,
        "uncertainty": float(uncertainty),
        "distance": float(feature_variance),
        "feature_mean": float(feature_mean),
        "activation_ratio": float(activation_ratio)
    }
