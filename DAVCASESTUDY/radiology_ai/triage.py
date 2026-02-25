def triage_decision(prob, reliability):
    """
    Decision Policy Engine - main value proposition.
    
    Instead of diagnosis, outputs TRIAGE DECISION based on:
    - AI prediction confidence (prob ranging 0.0-1.0)
    - Reliability metrics (OOD, uncertainty)
    
    Pneumonia-specific triage workflow with proper thresholds.
    """
    
    # REJECT if out-of-distribution
    if reliability["ood"]:
        return "🛑 REJECT AI - Unfamiliar scan pattern. Appears to be non-chest X-ray or artifact. Manual review required."
    
    # HIGH CONFIDENCE PNEUMONIA - Auto report
    # Pneumonia probability high AND uncertainty low
    if prob > 0.75 and reliability["uncertainty"] < 0.15:
        return "✅ AUTO REPORT - High confidence pneumonia detection (%.1f%%). Recommend immediate clinical assessment and treatment." % (prob * 100)
    
    # MODERATE-HIGH CONFIDENCE PNEUMONIA - Expert review
    if prob > 0.60 and reliability["uncertainty"] < 0.25:
        return "👨‍⚕️ RADIOLOGIST REVIEW - AI detected likely pneumonia (%.1f%%). Expert verification and clinical correlation required." % (prob * 100)
    
    # MODERATE CONFIDENCE - Senior expertise
    if prob > 0.45 and reliability["uncertainty"] < 0.35:
        return "🔴 EXPERIENCED RADIOLOGIST REVIEW - Moderate pneumonia indicator (%.1f%%). Senior review recommended for final decision." % (prob * 100)
    
    # LOW CONFIDENCE OR HIGH UNCERTAINTY
    if prob > 0.30:
        return "🟠 INCONCLUSIVE - Borderline case (%.1f%% pneumonia, uncertainty: %.2f). Multi-expert review recommended." % (prob * 100, reliability["uncertainty"])
    
    # Very unlikely pneumonia, but still check quality
    return "🟢 NORMAL - No pneumonia detected (confidence: %.1f%%)" % ((1 - prob) * 100)
