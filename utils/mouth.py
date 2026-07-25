from scipy.spatial import distance

def mouth_aspect_ratio(mouth):

    A = distance.euclidean(mouth[2], mouth[10])
    B = distance.euclidean(mouth[4], mouth[8])
    C = distance.euclidean(mouth[0], mouth[6])

    mar = (A + B) / (2.0 * C)

    return mar