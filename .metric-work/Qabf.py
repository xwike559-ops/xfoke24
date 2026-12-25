from edge_quality import edge_scores


def get_Qabf(A, B, F):
    return edge_scores(A, B, F)[0]
