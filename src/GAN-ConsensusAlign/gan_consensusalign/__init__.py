"""GAN-ConsensusAlign: adversarial intra/inter-modal structural adaptation.

Imports of the training pipeline are lazy so model/loss utilities can be
tested independently of the upstream ConsensusAlign package.
"""

__all__ = ["GANConsensusAlign", "fit_manifest", "evaluate_manifest"]

def __getattr__(name):
    if name in __all__:
        from . import pipeline
        return getattr(pipeline, name)
    raise AttributeError(name)
