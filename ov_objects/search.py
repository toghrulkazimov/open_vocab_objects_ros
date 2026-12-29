"""Free-text search over mapped objects."""
import numpy as np


def rank(text_vector, objects, top_k=5):
    """Objects ordered by similarity to a text descriptor. Scores are not probabilities."""
    objects = [o for o in objects if o.descriptor is not None]
    if not objects:
        return []
    scores = np.array([o.descriptor for o in objects]) @ text_vector
    return [(objects[i], float(scores[i])) for i in np.argsort(-scores)[:top_k]]
