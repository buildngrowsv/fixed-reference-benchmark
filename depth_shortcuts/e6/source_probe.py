import mlx.core as mx

def intervene(name):
    def transform(layer,x):
        if name=='swap_input': return (x[0][::-1],x[1],x[2])
        if name.startswith('zero_'):
            k=('input','middle','prior').index(name[5:])
            return tuple(mx.zeros_like(a) if i==k else a for i,a in enumerate(x))
        raise ValueError(name)
    return transform
