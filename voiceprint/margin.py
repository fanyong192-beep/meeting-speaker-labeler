"""Recording-local diarization evidence and the SPEC 5.3 confirmation rule.

Segment vectors are the normalized overlap-duration-weighted mean of all
intersecting diarization window vectors, including overlap speech. Cosines use
normalized postprocess centres in its corrected Speaker-label order. Candidates
carry recording-local labels, sorted by descending cosine then ascending label.
No intersecting window (or a zero mean vector) yields unavailable evidence.
Single-Speaker evidence has an own cosine and no comparison or Margin.
"""
MODEL_ID = '3d-speaker-cam++:e4b6ede7ce16997aff4ae69fbca1f0175e2afede'


def needs_confirmation(margin, clean_speech_seconds, delta):
    """Apply SPEC 5.3/5.5 using an explicit δ.

    Pass None to use only the clean speech rule. Both comparisons are strict.
    """
    return clean_speech_seconds < 3 or (delta is not None and margin is not None and margin < delta)


def segment_evidence(start, end, speaker, windows, vectors, centers, labels):
    """Pure overlap mapping. Missing/degenerate vectors never invent a Margin."""
    import numpy as np

    result = dict(vector=None, own_similarity=None, best_other_similarity=None, margin=None,
                  candidates=[], comparison_status='no_window', has_comparison_speaker=len(labels) > 1)
    if not len(windows):
        return result
    weights = np.maximum(0, np.minimum(windows[:, 1], end) - np.maximum(windows[:, 0], start))
    if not weights.any():
        return result
    covered = weights > 0
    vector = weights[covered] @ vectors[covered] / weights.sum()
    norm = np.linalg.norm(vector)
    if not norm:
        result['comparison_status'] = 'unavailable_vector'
        return result
    vector /= norm
    result['vector'] = vector.astype('<f4').tobytes()
    center_norms = np.linalg.norm(centers, axis=1)
    if not np.all(center_norms > 0):
        raise ValueError('Invalid diarization centre')
    scores = np.clip(centers @ vector / center_norms, -1, 1)
    candidates = sorted((dict(speaker=int(label), similarity=float(score))
                         for label, score in zip(labels, scores)),
                        key=lambda item: (-item['similarity'], item['speaker']))
    result['candidates'] = candidates
    own = next(item['similarity'] for item in candidates if item['speaker'] == speaker)
    best_other = next((item['similarity'] for item in candidates if item['speaker'] != speaker), None)
    result.update(own_similarity=own, comparison_status='no_comparison_speaker')
    if best_other is not None:
        result.update(best_other_similarity=best_other, margin=own - best_other, comparison_status='available')
    return result
