"""Transforms and filters of signals (`nxr::signal`): the Welch power and cross-spectral density, the time, graph
and joint wavelet transforms, and the gain library every filter and bank member is made of."""

from .forms import (coexactStream, currentDipoles, exactPotential, flat, hodgeAtoms, intrinsicComplex, modesOf, phaseCurrent, phaseGradient, projectOneForm, projectTwoForm, sharp, splitPhase,
                    synthesizeOneForm, synthesizeTwoForm, vertexEnergy, vertexGradient)
from .gains import gain, gainShapes
from .graph import GraphBank, graphBank, gwt, igwt
from .joint import JointCoefficients, ijwt, jwt
from .spectral import WelchResult, bandSignal, psd, xpsd
from .wavelets import TimeBank, iwt, kernelGains, timeBank, wt

__all__ = [
    "coexactStream", "currentDipoles", "exactPotential", "flat", "hodgeAtoms", "intrinsicComplex", "modesOf", "phaseCurrent", "phaseGradient", "projectOneForm", "projectTwoForm", "sharp", "splitPhase",
    "synthesizeOneForm", "synthesizeTwoForm", "vertexEnergy", "vertexGradient",
    "GraphBank", "JointCoefficients", "TimeBank", "WelchResult", "bandSignal", "gain", "gainShapes", "kernelGains", "graphBank", "gwt", "igwt",
    "ijwt", "iwt", "jwt", "psd", "timeBank", "wt", "xpsd",
]
