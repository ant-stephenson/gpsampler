from .samplers import construct_kernels, generate_ciq_data, generate_rff_data, sample_ciq_from_x, sample_rff_from_x, sample_chol_from_x, sample_lrff_from_x, sample_lanczos_from_x, NystromPreconditioner, suggest_k, sample_iw_rff_from_x, sample_stratified_rff_from_x
from .samplers import DirectProposal, sample_direct_from_x
from .bayes_validation import (
    imhof_sf, imhof_sf_dof, gaussian_bayes_error, joint_tv,
    conditional_tv_paired,
    realised_cov_rff, realised_cov_ciq,
    summarise_tv, certify, NonGaussianSamplerError, TVIntegrationError,
)
from .samplers.certificates import matern_bound, se_bound, sufficient_count

__all__ = [
    # samplers
    "construct_kernels", "generate_ciq_data", "generate_rff_data",
    "sample_ciq_from_x", "sample_rff_from_x", "sample_chol_from_x",
    "sample_lrff_from_x", "sample_lanczos_from_x",
    "sample_iw_rff_from_x", "sample_stratified_rff_from_x",
    "DirectProposal", "sample_direct_from_x",
    "NystromPreconditioner", "suggest_k",
    # bayes_validation
    "imhof_sf", "imhof_sf_dof", "gaussian_bayes_error", "joint_tv",
    "conditional_tv_paired",
    "realised_cov_rff", "realised_cov_ciq",
    "summarise_tv", "certify", "NonGaussianSamplerError", "TVIntegrationError",
    # certificates
    "matern_bound", "se_bound", "sufficient_count",
]

""" 
Install with `pip install -e .`
"""

__version__ = "0.1.0"
__author__ = "Anthony Stephenson"
