import numpy as np

def get_projection_squared_distances(points_1, points_2, direction):
    difference = points_2 - points_1
    if direction is None:
        squared_distances = np.sum((difference)**2, axis=-1)
    else:
        if direction.ndim == 1:
            direction = direction.copy()/np.linalg.norm(direction.copy())
            distances_along_axis = np.dot(difference, direction)
        else:
            direction = direction.copy()/np.linalg.norm(direction.copy(), axis=1)[:, None]
            distances_along_axis = np.einsum('ij,ij->i', difference, direction)
        squared_distances = np.sum((difference)**2, axis=-1) - distances_along_axis**2
    return squared_distances