"""`nxr::select`: temporal events (the spans of a series where it is high, the bursts of an amplitude series, the switch-on and switch-off of an episode), the levels of one manifold (levels.py), and the selection class with its makers, resolvers, combinations and the independence of an atom (selection.py, stored.py: the bridge to the store)."""

from .events import Bursts, Spans, crossings, detectBursts, keepSpans, mad, median, mergeSpans
from .risefall import Fit, Stages, risefall, stagesOf
from .levels import Level, ProductLevel, dyadicLevel, kVertexLevel, levelComplex, lineLevel, productLevel, subjectTree, timeLevelOfBand, vertexLevel
from .selection import (Elements, Intervals, Line, MemberOfElement, ProductForm, Rule, Selection, Space, aboutOf, coarserCode, count, differenceOf, disjoint, distance,
                        dyadicGrid, elementsGrid, factorLabels, factorRefusal, fromLabels, hasLevels, independentCount, independentLevel, indices, intersectionOf, isGrid,
                        joint, labelAt, level, levelOrdinal, member, memberAt, memberIndices, memberLabel, membersAt, membersWithLabel, point, product, productCode,
                        productCodes, resolveBox, resolveDistances, resolveElements, resolveIntervals, resolveMemberOf, resolveProduct, resolveRule, rolledRadices,
                        rollupRefusal, setOf, setOfMembers, setOfSpans, span, spanAbout, tiled, unionOf)
from .stored import fromStored, selection_to_add_arguments

__all__ = ["Bursts", "Fit", "Level", "ProductLevel", "dyadicLevel", "kVertexLevel", "levelComplex", "lineLevel", "productLevel", "subjectTree", "timeLevelOfBand", "vertexLevel", "Spans", "Stages", "crossings", "detectBursts", "keepSpans", "mad", "median", "mergeSpans", "risefall", "stagesOf",
           "Elements", "Intervals", "Line", "MemberOfElement", "ProductForm", "Rule", "Selection", "Space", "aboutOf", "coarserCode", "count", "differenceOf", "disjoint", "distance",
           "dyadicGrid", "elementsGrid", "factorLabels", "factorRefusal", "fromLabels", "hasLevels", "independentCount", "independentLevel", "indices", "intersectionOf", "isGrid",
           "joint", "labelAt", "level", "levelOrdinal", "member", "memberAt", "memberIndices", "memberLabel", "membersAt", "membersWithLabel", "point", "product", "productCode",
           "productCodes", "resolveBox", "resolveDistances", "resolveElements", "resolveIntervals", "resolveMemberOf", "resolveProduct", "resolveRule", "rolledRadices",
           "rollupRefusal", "setOf", "setOfMembers", "setOfSpans", "span", "spanAbout", "tiled", "unionOf", "fromStored", "selection_to_add_arguments"]
