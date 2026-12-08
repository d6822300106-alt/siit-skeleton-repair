"""Component-template retrieval metrics for unseen SIIT-CN-B identities."""
import numpy as np


def component_templates(embeddings, subject_ids, component_ids):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    subject_ids = np.asarray(subject_ids)
    component_ids = np.asarray(component_ids)
    templates, subjects, components = [], [], []
    for component in np.unique(component_ids):
        mask = component_ids == component
        unique_subject = np.unique(subject_ids[mask])
        if len(unique_subject) != 1:
            raise ValueError('A component contains multiple identities')
        template = embeddings[mask].mean(axis=0)
        norm = np.linalg.norm(template)
        if norm <= 0 or not np.isfinite(norm):
            finite = bool(np.isfinite(template).all())
            nonfinite = int((~np.isfinite(template)).sum())
            raise ValueError(
                f'Invalid component embedding: component={component!r}, '
                f'subject={unique_subject[0]!r}, samples={int(mask.sum())}, '
                f'norm={norm!r}, finite={finite}, nonfinite_values={nonfinite}')
        templates.append(template / norm)
        subjects.append(unique_subject[0])
        components.append(component)
    return np.stack(templates), np.asarray(subjects), np.asarray(components)


def evaluate_component_retrieval(embeddings, subject_ids, component_ids):
    """Leave-one-component-out cosine retrieval, macro-averaged by identity."""
    x, y, component = component_templates(embeddings, subject_ids, component_ids)
    similarity = x @ x.T
    np.fill_diagonal(similarity, -np.inf)
    per_identity = {}
    for i in range(len(x)):
        positives = (y == y[i]) & (component != component[i])
        if not positives.any():
            continue
        order = np.argsort(-similarity[i])
        hits = positives[order]
        positive_ranks = np.flatnonzero(hits) + 1
        record = (float(hits[:1].any()), float(hits[:5].any()),
                  float(np.mean(np.arange(1, len(positive_ranks) + 1) /
                                positive_ranks)))
        per_identity.setdefault(int(y[i]), []).append(record)
    if not per_identity:
        raise ValueError('No identity has two eligible components')
    identity_metrics = np.asarray([
        np.asarray(records).mean(axis=0) for records in per_identity.values()
    ])
    return {
        'rank1': float(identity_metrics[:, 0].mean()),
        'rank5': float(identity_metrics[:, 1].mean()),
        'mAP': float(identity_metrics[:, 2].mean()),
        'num_templates': int(len(x)),
        'num_identities': int(len(per_identity)),
    }
