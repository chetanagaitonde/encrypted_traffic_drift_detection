"""
drift/drift_detection.py

Wraps River's ADWIN detector. We feed it a binary error stream
(0 = correct prediction, 1 = wrong prediction) in time order; ADWIN
flags the index where the error rate distribution has shifted.

DDM is included as a commented-out alternative -- per project scope,
only one detector is used at a time to keep this phase simple.
"""

from river.drift import ADWIN
# from river.drift.binary import DDM  # alternative: uncomment to swap detector


def run_adwin_on_errors(error_stream):
    """
    error_stream: list/array of 0s and 1s (1 = misclassified), in time order.

    Returns:
        drift_points: list of indices where ADWIN detected a change
        detector: the fitted ADWIN object (for inspection)
    """
    detector = ADWIN()
    drift_points = []

    for i, err in enumerate(error_stream):
        detector.update(err)
        if detector.drift_detected:
            drift_points.append(i)

    return drift_points, detector


if __name__ == "__main__":
    # Tiny smoke test: errors jump from low to high partway through
    import numpy as np
    np.random.seed(0)
    stream = list(np.random.binomial(1, 0.05, 200)) + list(np.random.binomial(1, 0.45, 200))

    points, _ = run_adwin_on_errors(stream)
    print("Drift detected at indices:", points)
