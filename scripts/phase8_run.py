"""Rerunnable phase 8 entry point. Preserve the original hash-locked training source."""
import phase8_train as training

def setup(root):
    # json loads weight pairs as lists. Normalize before the original strict protocol check.
    training.WEIGHTS.update({k:list(pair) for k,pair in training.WEIGHTS.items()})
    training.setup(root)

if __name__=='__main__':
    import os
    os.chdir(training.BASE)
    setup(training.ROOT)
    training.train(training.ROOT)
