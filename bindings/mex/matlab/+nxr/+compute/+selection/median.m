function m = median(x)
%NXR.COMPUTE.SELECTION.MEDIAN  The median of a 1-D series (nxr::selection::median).
%   m = nxr.compute.selection.median(x)
%     x   a vector (any series). Returns the median over its values.
    arguments
        x {mustBeNumeric}
    end
    m = nxr_compute('compute.selection.median', x);
end
