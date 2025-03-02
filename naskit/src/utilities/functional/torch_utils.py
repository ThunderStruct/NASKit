def transforms_equal(compose_a, compose_b):
    if len(compose_a.transforms) != len(compose_b.transforms):
        return False

    for idx, _ in compose_a.transforms:
        t_a = compose_a.transforms[idx]
        t_b = compose_b.transforms[idx]

        if type(t_a) != type(t_b):
            return False

        for param in t_a.__dict__:
            if param not in t_b.__dict__:
                # parameters not identical
                return False

            # check equality only on public parameters
            if param[0] != '_':
                if t_a.__dict__[param] != t_b.__dict__[param]:
                    return False

    return True


def is_valid_shape(shape):
    """
    Checks if a tuple is a valid pytorch shape.

    Validates that the shape is a tuple or list of non-negative integers.
    
    Args:
        shape: A tuple or list representing tensor dimensions
        
    Returns:
        bool: whether the shape is valid
    """
    # Check if shape is a tuple or list
    if not isinstance(shape, (tuple, list)):
        return False
    
    # Check if shape is at least 2-dimensional
    if len(shape) < 2:
        return False
    
    # Check if all elements are non-negative integers
    for dim in shape:
        if not isinstance(dim, int) or dim < 0:
            return False
    
    return True


